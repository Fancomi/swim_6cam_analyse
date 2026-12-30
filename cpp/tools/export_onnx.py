"""把 Plan C 的两个模型导出为 fp16 ONNX，供 TensorRT 构建 engine。

TensorRT 11 起强类型模式恒开、`BuilderFlag::kFP16` 已移除 —— 精度完全由 ONNX
自身的 dtype 决定，因此必须直接导出 fp16 的 ONNX，否则 engine 会跑 fp32。

两个模型的接口（C++ 侧按此对接）：

  detect  yolo26 (ultralytics)
      in   images     [1, 3, H, W]        fp16, RGB, /255, letterbox
      out  output0    [1, 300, 6]         x1,y1,x2,y2,conf,cls（letterbox 坐标系）
                                          yolo26 是 end2end 结构，NMS 已在图内。
                                          300 = max_det，走的是 topk：真实目标不足
                                          时余下槽位是低分候选（conf 接近 0 但非
                                          严格 0），下游只能按 conf 阈值过滤，
                                          不能以 conf==0 判结束
  pose    RTMPose-m
      in   input      [B, 3, 256, 192]    fp16, RGB, ImageNet 归一化
      out  simcc_x    [B, 17, 384]        384 = 192 * simcc_split_ratio
           simcc_y    [B, 17, 512]        512 = 256 * simcc_split_ratio

pose 的 batch 维动态（1..40），detect 固定 batch=1（画布每帧只有一张）。

用法：
    python cpp/tools/export_onnx.py --out cpp/models
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))


def export_detect(out_dir, weights, imgsz, half):
    """ultralytics 自带导出器：它会处理 head 的解码与输出拼接。"""
    from ultralytics import YOLO
    m = YOLO(weights)
    head = m.model.model[-1]
    if hasattr(head, 'one2one_cv2') and not getattr(head, 'end2end', False):
        m.model.end2end = True
        head.end2end = True
    path = m.export(format='onnx', imgsz=imgsz, half=half, simplify=True,
                    dynamic=False, opset=17, device=0)
    dst = os.path.join(out_dir, 'detect.onnx')
    os.replace(path, dst)
    print(f'[detect] {dst}  imgsz={imgsz} half={half}')
    return dst


class PoseWrap(torch.nn.Module):
    """只保留 backbone + head，剥掉 mmpose 的 data_preprocessor 与后处理。

    归一化在 C++ 的 CUDA kernel 里做（与 data_preprocessor 的 mean/std 一致），
    这样图像进 GPU 后无需回到 CPU。
    """

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head

    def forward(self, x):
        simcc_x, simcc_y = self.head(self.backbone(x))
        return simcc_x, simcc_y


def export_pose(out_dir, config, ckpt, max_batch, half):
    from swim_analyse.pose import RTMPoseEstimator
    est = RTMPoseEstimator(config, ckpt, '0')
    net = PoseWrap(est.model).eval().cuda()
    if half:
        net = net.half()
    w, h = est.model.cfg.codec['input_size']          # (192, 256)
    dummy = torch.randn(1, 3, h, w, device='cuda', dtype=torch.half if half else torch.float)

    dst = os.path.join(out_dir, 'pose.onnx')
    torch.onnx.export(
        net, dummy, dst, opset_version=17,
        input_names=['input'], output_names=['simcc_x', 'simcc_y'],
        dynamic_axes={'input': {0: 'batch'},
                      'simcc_x': {0: 'batch'}, 'simcc_y': {0: 'batch'}})
    with torch.no_grad():
        sx, sy = net(dummy)
    print(f'[pose] {dst}  输入 [B,3,{h},{w}] half={half} maxBatch={max_batch}')
    print(f'[pose] 输出 simcc_x {tuple(sx.shape)}  simcc_y {tuple(sy.shape)}')
    return dst


def main():
    p = argparse.ArgumentParser(description='Plan C 模型导出为 fp16 ONNX')
    p.add_argument('--out', default=os.path.join(ROOT, 'cpp/models'))
    p.add_argument('--detect-weights', default=os.path.join(ROOT, 'weights/yolo_swim_detect.pt'))
    p.add_argument('--detect-imgsz', type=int, nargs='+', default=[544, 1280],
                   help='必须与检测器训练时的 imgsz 一致（支持 1 个数方形或 2 个数 H W 矩形；'
                        '当前 5000 图主线 yolo_swim_detect 为 544 1280 矩形输入）')
    p.add_argument('--pose-config', default=os.path.join(ROOT, 'configs/rtmpose-m_canvas-192x256.py'))
    p.add_argument('--pose-ckpt', default=os.path.join(ROOT, 'weights/plans/planC_rtmpose_m_canvas.pth'))
    p.add_argument('--max-batch', type=int, default=40, help='pose 的最大人数')
    p.add_argument('--fp32', action='store_true', help='导出 fp32（默认 fp16）')
    p.add_argument('--only', choices=['detect', 'pose'], help='只导其中一个')
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    half = not a.fp32
    if a.only != 'pose':
        if len(a.detect_imgsz) == 1:
            det_sz = a.detect_imgsz[0]
        elif len(a.detect_imgsz) == 2:
            det_sz = tuple(a.detect_imgsz)
        else:
            p.error('--detect-imgsz 只能传 1 个整数（方形）或 2 个整数（H W 矩形）')
        export_detect(a.out, a.detect_weights, det_sz, half)
    if a.only != 'detect':
        export_pose(a.out, a.pose_config, a.pose_ckpt, a.max_batch, half)


if __name__ == '__main__':
    main()
