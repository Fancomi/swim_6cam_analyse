"""
六路相机游泳分析统一入口：三套关键点方案（--plan A/B/C）共用同一套下游。

    --plan A   画布 detect + 原相机 RTMPose + mesh 反投影（交接原版）
    --plan B   画布 yolo26-pose 一体（detect+pose 单次前向）
    --plan C   画布 detect + 画布 RTMPose（两阶段，推荐）

三套方案只在"如何得到每人的框与关键点"上不同（见 plans.py），之后的
关键点插值、划水计数、速度估计、标注渲染完全共用 —— 因此换方案不影响
下游任何逻辑，指标也可直接对比。

    Stage1/2  由 plan 负责：-> all_boxes, raw_seq
    Stage3    关键点插值 -> 划水次数（肘角度波谷 / 手腕过零）+ 瞬时速度
    Stage4    叠加框/标签/骨架，H264 编码输出

Stage1/2 的结果缓存到 output_dir/cache.pkl，键是"所有影响该结果的参数 + 输入
视频/权重文件的 (大小, mtime)"的哈希：键一致才复用 —— 调信号参数、换绘制选项
都不必重跑 GPU，而换模型或改阈值一定会重算（见 cache_key）。

用法见 scripts/run.sh，或 `python -m swim_analyse.cli --help`。
"""

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import time

import cv2
import numpy as np

from .draw import draw_label, draw_skeleton, id_color
from .metrics import (SIGNALS, compute_speed, count_strokes, cumulative_counts,
                      save_signal_plots)
from .plans import PLANS
from .pose import KPT_THR, POSE_SCORE_THR, interpolate_keypoints
from .video import video_meta

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="六路相机游泳分析（三套关键点方案统一入口）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("方案")
    g.add_argument("--plan", required=True, choices=sorted(PLANS),
                   help="A=原相机RTMPose(交接版)  B=画布yolo-pose一体  C=画布两阶段")

    g = p.add_argument_group("输入")
    g.add_argument("--canvas-video", required=True, help="拼接后的全景视频")
    g.add_argument("--camera-videos", nargs="+", default=None,
                   help="六路原始相机视频（仅 Plan A 需要），顺序须与 mesh 一致")
    g.add_argument("--mesh", default=os.path.join(ROOT, "configs/pool_mesh.json"))
    g.add_argument("--max-frames", type=int, default=0, help="只处理前 N 帧（0=全部）")

    g = p.add_argument_group("模型")
    g.add_argument("--yolo-model", default=os.path.join(ROOT, "weights/yolo_swim_detect.pt"),
                   help="检测权重（Plan A/C）")
    g.add_argument("--pose-model", default=None,
                   help="yolo-pose 权重（Plan B）")
    g.add_argument("--pose-config", default=None,
                   help="RTMPose config（Plan A/C）")
    g.add_argument("--pose-checkpoint", default=None,
                   help="RTMPose 权重（Plan A/C）")
    g.add_argument("--device", default="0")

    g = p.add_argument_group("检测与跟踪")
    g.add_argument("--conf", type=float, default=0.25)
    g.add_argument("--iou", type=float, default=0.3,
                   help="检测 NMS 的 IoU；yolo26 end2end 权重下无效（NMS 已在图内，"
                        "ultralytics 会短路该参数），仅对传统 NMS 权重生效")
    g.add_argument("--containment", type=float, default=0.7,
                   help="包含率去重阈值：交集/自身面积 超过此值视为重复框")
    g.add_argument("--track-iou", type=float, default=0.3)
    g.add_argument("--track-max-lost", type=int, default=30)

    g = p.add_argument_group("几何（Plan A）")
    g.add_argument("--ppm", type=float, default=100.0, help="画布每米对应像素数")
    g.add_argument("--unit-scale", type=float, default=1.0)
    g.add_argument("--no-neg-v", dest="neg_v", action="store_false",
                   help="不翻转 mesh 的 V 轴（默认翻转）")

    g = p.add_argument_group("分析")
    g.add_argument("--stroke-type", default="freestyle",
                   choices=["freestyle", "backstroke", "butterfly", "breaststroke", "unknown"])
    g.add_argument("--signal", default="elbow_angle", choices=sorted(SIGNALS))
    g.add_argument("--kpt-thr", type=float, default=KPT_THR,
                   help="单个关键点的置信度阈值（同时影响插值、划水信号与骨架绘制）")
    g.add_argument("--pose-score-thr", type=float, default=POSE_SCORE_THR,
                   help="Plan A 换相机门限：17 点平均置信度低于此值改用次清晰相机重推")

    g = p.add_argument_group("输出")
    g.add_argument("--output-dir", required=True)
    g.add_argument("--draw-keypoints", action="store_true")
    g.add_argument("--signal-plots", action="store_true")
    g.add_argument("--codec", default="h264", choices=["h264", "mp4v"])
    g.add_argument("--cache", default=None)

    a = p.parse_args(argv)
    _check(p, a)
    return a


def _check(parser, a):
    """按 plan 校验必需参数，避免跑到一半才报错。"""
    if a.plan == "A":
        if not a.camera_videos:
            parser.error("Plan A 需要 --camera-videos（六路原相机视频）")
        if not (a.pose_config and a.pose_checkpoint):
            parser.error("Plan A 需要 --pose-config 与 --pose-checkpoint")
    elif a.plan == "B":
        if not a.pose_model:
            parser.error("Plan B 需要 --pose-model（yolo-pose 权重）")
    elif a.plan == "C":
        if not (a.pose_config and a.pose_checkpoint):
            parser.error("Plan C 需要 --pose-config 与 --pose-checkpoint（画布 RTMPose）")


# Stage1/2 的结果只取决于这些参数：按 plan 取它真正用到的那几项，Stage3/4 的
# 参数（signal、stroke-type、kpt-thr、绘制、codec）改动不会失效缓存。
_KEY_ARGS = {
    "*": ("plan", "device", "conf", "containment", "track_iou", "track_max_lost"),
    "A": ("yolo_model", "iou", "pose_config", "pose_checkpoint", "pose_score_thr",
          "mesh", "ppm", "unit_scale", "neg_v"),
    "B": ("pose_model",),
    "C": ("yolo_model", "iou", "pose_config", "pose_checkpoint"),
}
# 上述参数里指向文件的项：额外把 (大小, mtime) 计入，同名权重被覆盖也能发现
_KEY_FILES = ("yolo_model", "pose_model", "pose_checkpoint", "pose_config", "mesh")


def _stamp(path):
    """文件指纹 (路径, 大小, mtime_ns)；不存在时后两项为 None。

    mtime 取纳秒：秒级精度下"同一秒内被同尺寸文件覆盖"会算出相同 key 而静默
    复用旧缓存 —— 同架构 checkpoint 重训后字节数往往一模一样，并非纯理论风险。
    """
    if not path or not os.path.exists(path):
        return [path, None, None]
    st = os.stat(path)
    return [path, st.st_size, st.st_mtime_ns]


def cache_key(args, total):
    """Stage1/2 缓存键：相关参数 + 输入视频/权重文件指纹 的稳定哈希。"""
    # .get：新增 plan 未登记时按"只用公共参数"处理，不让 cache_key 崩在 Stage1 前
    payload = {k: getattr(args, k)
               for k in _KEY_ARGS["*"] + _KEY_ARGS.get(args.plan, ())}
    for k in _KEY_FILES:
        if k in payload:
            payload[k] = _stamp(payload[k])
    payload["total"] = total
    payload["canvas_video"] = _stamp(args.canvas_video)
    if PLANS[args.plan].needs_cameras:
        payload["camera_videos"] = [_stamp(p) for p in args.camera_videos]
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def load_cache(path, key):
    """读缓存，key 不符/旧格式/读不出来都当作 miss 返回 None（不抛异常）。"""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            cached = pickle.load(f)
    except Exception as e:                      # 截断、pickle 版本不兼容等
        print(f"[Cache] {path} 无法读取（{e}），重新计算")
        return None
    # 下游要取 all_boxes 与 raw_seq 两项，缺任一都不能算命中
    if not isinstance(cached, dict) or not {"all_boxes", "raw_seq"} <= cached.keys():
        print(f"[Cache] {path} 内容不完整（写入中断或非本程序产物），重新计算")
        return None
    if "key" not in cached:                     # 无 key 字段：早于缓存校验的产物
        print(f"[Cache] {path} 是旧版本产物（无校验键），重新计算")
        return None
    if cached["key"] != key:
        print(f"[Cache] 参数或输入文件已变（缓存 key={cached['key']}，"
              f"当前 {key}），重新计算")
        return None
    return cached


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    cache_path = args.cache or os.path.join(args.output_dir, "cache.pkl")

    w, h, fps, total = video_meta(args.canvas_video)
    if args.max_frames:
        total = min(total, args.max_frames)
    plan = PLANS[args.plan](args, canvas_h=h)
    print(f"[Plan {args.plan}] {plan.description}")
    print(f"[Meta] {w}x{h} {fps:.2f}fps 处理 {total} 帧 -> {args.canvas_video}")

    key = cache_key(args, total)
    cached = load_cache(cache_path, key)

    if cached:
        print(f"[Cache] 复用 {cache_path}（删除该文件可强制重跑）")
        all_boxes, raw_seq = cached["all_boxes"], cached["raw_seq"]
        if args.plan == "A":      # to_canvas 需要 projector，重建
            from .geometry import MultiCameraProjector
            plan.projector = MultiCameraProjector(
                args.mesh, args.camera_videos, canvas_h=h,
                ppm=args.ppm, unit_scale=args.unit_scale, neg_v=args.neg_v)
    else:
        t0 = time.time()
        all_boxes, raw_seq = plan.run(args.canvas_video, total)
        plan.report(time.time() - t0, total)
        with open(cache_path, "wb") as f:
            pickle.dump({"key": key, "plan": args.plan,
                         "all_boxes": all_boxes, "raw_seq": raw_seq,
                         "meta": (w, h, fps, total)}, f)
        print(f"[Cache] 已写 {cache_path}")
    print(f"[Stage1/2] {len(all_boxes)} 帧有检测，{len(raw_seq)} 个 track 有关键点")

    # ── Stage3 划水 + 速度 ──────────────────────────────────────────────────
    interp = interpolate_keypoints(raw_seq, kpt_thr=args.kpt_thr)
    strokes = count_strokes(interp, fps, args.stroke_type, args.signal,
                            kpt_thr=args.kpt_thr)
    cum_map = cumulative_counts(strokes, total)
    speed_samples, speed_map = compute_speed(all_boxes, fps, args.ppm, total)

    summary = {
        str(tid): {"strokes": res["count"],
                   "speed_mps": [[round(t, 2), round(v, 3)]
                                 for t, v in speed_samples.get(tid, [])]}
        for tid, res in sorted(strokes.items())
    }
    with open(os.path.join(args.output_dir, "result.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    for tid, res in sorted(strokes.items()):
        sp = [v for _, v in speed_samples.get(tid, [])]
        print(f"[Result] ID {tid}: 划水 {res['count']} 次"
              + (f", 均速 {np.mean(sp):.2f} m/s, 峰值 {np.max(sp):.2f} m/s" if sp else ""))
    print(f"[Stage3] {len(strokes)} 个 track，划水合计 "
          f"{sum(r['count'] for r in strokes.values())} 次")

    if args.signal_plots:
        save_signal_plots(strokes, os.path.join(args.output_dir, "signal_plots"),
                          fps, args.stroke_type, args.signal)

    # ── Stage4 渲染 ─────────────────────────────────────────────────────────
    canvas_kpts = plan.to_canvas(raw_seq, interp) if args.draw_keypoints else None
    out_video = os.path.join(
        args.output_dir,
        f"{os.path.splitext(os.path.basename(args.canvas_video))[0]}_plan{args.plan}.mp4")
    render(args.canvas_video, out_video, all_boxes, cum_map, (w, h, fps, total),
           canvas_kpts=canvas_kpts, speed_map=speed_map,
           kpt_thr=args.kpt_thr, codec=args.codec)
    print(f"[Done] Plan {args.plan} 完成 -> {args.output_dir}")


def render(canvas_video, out_path, all_boxes, cum_map, meta, canvas_kpts=None,
           speed_map=None, kpt_thr=KPT_THR, codec="h264"):
    """
    叠加标注并写出视频。

    codec='h264' 走 ffmpeg libx264（文件约为 mp4v 的一半，画质更好，且
    浏览器/播放器兼容性好）；imageio-ffmpeg 不可用时自动回退 opencv mp4v。

    这里用 -preset medium -crf 20（离线出片，画质优先）；C++ 实时链路的 Writer
    用 veryfast/crf23（编码不能拖慢采集），故两者产物的体积与画质不可直接对比。
    """
    w, h, fps, total = meta
    cap = cv2.VideoCapture(canvas_video)
    proc = writer = None
    if codec == "h264":
        try:
            import imageio_ffmpeg
            proc = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo",
                 "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                 "-pix_fmt", "yuv420p", out_path],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
        except ImportError:
            print("[Render] 警告：未安装 imageio-ffmpeg，回退 mp4v（体积约翻倍）。"
                  "装回：pip install imageio-ffmpeg==0.6.0")
    if proc is None:
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    import queue
    import threading

    t0 = time.time()
    # 读帧 / 画标注 / 写编码 三段并行，且用 memoryview 避免每帧 31.5 MB 的 tobytes 拷贝
    read_q = queue.Queue(maxsize=2)
    write_q = queue.Queue(maxsize=2)
    stop_ev = threading.Event()
    errors = []

    def _reader():
        try:
            for fi in range(total):
                if stop_ev.is_set():
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                read_q.put((fi, frame))
        except BaseException as exc:
            errors.append(exc)
            stop_ev.set()
        finally:
            read_q.put(None)

    def _writer():
        try:
            while True:
                item = write_q.get()
                if item is None:
                    break
                if proc:
                    proc.stdin.write(memoryview(item))
                else:
                    writer.write(item)
        except BaseException as exc:
            errors.append(exc)
            stop_ev.set()

    t_rd = threading.Thread(target=_reader, daemon=True)
    t_wr = threading.Thread(target=_writer, daemon=True)
    t_rd.start()
    t_wr.start()
    try:
        while True:
            item = read_q.get()
            if item is None:
                break
            if stop_ev.is_set():
                break
            fi, frame = item
            for tid, x1, y1, x2, y2, _c in all_boxes.get(fi, []):
                color = id_color(tid)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"ID:{tid} Strokes:{int(cum_map[tid][fi]) if tid in cum_map else 0}"
                spd = speed_map.get(tid) if speed_map else None
                if spd is not None and not np.isnan(spd[fi]):
                    label += f" Speed:{spd[fi]:.2f}m/s"
                draw_label(frame, (x1, y1), label, color)
                if canvas_kpts is not None:
                    entry = canvas_kpts.get(tid, {}).get(fi)
                    if entry is not None:
                        draw_skeleton(frame, *entry, thr=kpt_thr)
            write_q.put(frame)
            if (fi + 1) % 500 == 0:
                print(f"[Stage4] {fi+1}/{total} 已耗时 {time.time()-t0:.0f}s", flush=True)
    finally:
        stop_ev.set()
        while t_wr.is_alive():
            try:
                write_q.put(None, timeout=0.05)
                break
            except queue.Full:
                try:
                    write_q.get_nowait()
                except queue.Empty:
                    pass
        t_wr.join()
        # 若提前出错停止，排空 read_q 以免 reader 阻塞在 put()
        while t_rd.is_alive():
            try:
                read_q.get_nowait()
            except queue.Empty:
                t_rd.join(timeout=0.05)
        cap.release()
        if proc:
            proc.stdin.close()
            proc.wait()
        else:
            writer.release()
    if errors:
        raise errors[0]
    print(f"[Stage4] 完成 耗时 {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
