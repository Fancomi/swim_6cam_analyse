#!/usr/bin/env python3
"""Fixed panoramic 2560x1076 frame extractor for the 5,000-image swimmer detection dataset.

Supports three sources:
  1. legacy174 : all 174 historical panoramic images (20260629 yolo120 + extra_54)
  2. s0730     : 20260730 full 9,467-frame 6-cam session (0..2999 from merged_3000f.mp4,
                 3000..9466 sequentially decoded & stitched via cpp/models/stitch.lut)
  3. cos1229   : 20261229 COS recorded panoramic sessions (stratified uniform +
                 mined track-dropout/wall/low-conf/sparse hard cases via analysis.jsonl)
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np


OUT_W, OUT_H = 2560, 1076
JPG_PARAMS = [
    cv2.IMWRITE_JPEG_QUALITY, 95,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
]


def save_2560(img: np.ndarray, dst: Path) -> None:
    h, w = img.shape[:2]
    if (w, h) != (OUT_W, OUT_H):
        img = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst), img, JPG_PARAMS)
    if not ok or not dst.is_file() or dst.stat().st_size < 10_000:
        raise RuntimeError(f"Failed writing valid JPG: {dst}")


def load_manifest(out_root: Path) -> dict:
    mp = out_root / "manifest.json"
    if mp.is_file():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {"target_wh": [OUT_W, OUT_H], "records": {}}


def save_manifest(out_root: Path, manifest: dict) -> None:
    mp = out_root / "manifest.json"
    tmp = out_root / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(mp)


def extract_legacy174(out_root: Path, manifest: dict) -> int:
    src_root = Path("data/panoramic_2560/legacy_174")
    img_dir = out_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    items: List[Tuple[str, Path, str]] = []
    for p in sorted((src_root / "yolo_120" / "images" / "train").glob("*.jpg")):
        items.append((f"legacy174_yolo120_train_{p.stem}", p, "yolo120_train"))
    for p in sorted((src_root / "yolo_120" / "images" / "val").glob("*.jpg")):
        items.append((f"legacy174_yolo120_val_{p.stem}", p, "yolo120_val"))
    for batch_dir in sorted((src_root / "extra_54").iterdir()):
        if batch_dir.is_dir():
            for p in sorted(batch_dir.glob("*.jpg")):
                items.append((f"legacy174_{batch_dir.name}_{p.stem}", p, f"extra54_{batch_dir.name}"))

    n = 0
    for uid, src_p, sub in items:
        dst = img_dir / f"{uid}.jpg"
        if not dst.is_file():
            shutil.copy2(src_p, dst)
        manifest["records"][uid] = {
            "uid": uid, "source": "legacy174", "sub_source": sub,
            "frame_idx": None, "reason": "legacy_full_relabel",
            "rel_image": f"images/{uid}.jpg",
        }
        n += 1
    save_manifest(out_root, manifest)
    print(f"[legacy174] Prepared {n} images", flush=True)
    return n


def load_half_res_stitch_lut(lut_path: Path):
    """Load cpp/models/stitch.lut and stride-2 downsample maps straight to 2501x1051 for 4x faster CPU remap."""
    HEADER = struct.Struct("<8s8I I 28s")
    CAMERA = struct.Struct("<16s4I2Q")
    with lut_path.open("rb") as f:
        magic, ver, hsz, out_w, out_h, src_w, src_h, n_cams, csz, crc, _ = HEADER.unpack(f.read(HEADER.size))
        assert magic == b"SWSTLUT1", f"Bad LUT magic: {magic}"
        cams = []
        for _ in range(n_cams):
            cid_b, x, y, w, h, coff, woff = CAMERA.unpack(f.read(CAMERA.size))
            cams.append((cid_b.split(b"\0", 1)[0].decode("utf-8"), x, y, w, h, coff, woff))
        # Build half-res canvas (ceil(out_w/2) x ceil(out_h/2)) by sampling even canvas coords
        hw, hh = (out_w + 1) // 2, (out_h + 1) // 2
        layers = []
        for cid, x, y, w, h, coff, woff in cams:
            f.seek(coff)
            coords = np.frombuffer(f.read(w * h * 8), dtype="<f4").reshape(h, w, 2)
            f.seek(woff)
            wt = np.frombuffer(f.read(w * h * 2), dtype="<u2").reshape(h, w).astype(np.float32) / 65535.0
            # Align to even global coordinates inside [x, x+w) x [y, y+h)
            ox0 = 0 if (x % 2 == 0) else 1
            oy0 = 0 if (y % 2 == 0) else 1
            gx = (x + ox0) // 2
            gy = (y + oy0) // 2
            mx = np.ascontiguousarray(coords[oy0::2, ox0::2, 0])
            my = np.ascontiguousarray(coords[oy0::2, ox0::2, 1])
            wsub = np.ascontiguousarray(wt[oy0::2, ox0::2])
            layers.append((cid, gx, gy, mx.shape[1], mx.shape[0], mx, my, wsub))
    return hw, hh, layers


def extract_s0730(out_root: Path, manifest: dict, target_count: int = 1126, raw_0730_dir: Path | None = None) -> int:
    img_dir = out_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    merged_vid = Path("data/20260730/merged_3000f.mp4")
    raw_dir = raw_0730_dir or (Path.cwd().resolve().parent / "SWIM" / "20260730-4k-raw")
    lut_path = Path("cpp/models/stitch.lut")

    # Determine min common frame count across all 6 raw cameras
    raw_paths = {}
    min_frames = 999999
    for k in range(1, 7):
        cid = f"cam{k}"
        vp = raw_dir / f"20260730_170731_{cid}.mp4"
        cap = cv2.VideoCapture(str(vp))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        raw_paths[cid] = vp
        min_frames = min(min_frames, nf)
    max_fi = min_frames - 1  # ~9466
    print(f"[s0730] Common 6-cam frame range: 0..{max_fi} ({min_frames} frames)", flush=True)

    # 1. Include all 52 confirmed dropout hard-case frames from 0..2999
    selected: Dict[int, str] = {}
    hm_path = Path("data/panoramic_2560/hard_20260730/hard_cases_meta.json")
    if hm_path.is_file():
        hm = json.loads(hm_path.read_text(encoding="utf-8"))
        for item in hm.get("frames", []):
            fi = int(item["frame_idx"])
            if 0 <= fi <= max_fi:
                selected[fi] = "hard_dropout_mined"

    # 2. Fill remaining quota uniformly across entire 0..max_fi (avoiding duplicates)
    need = target_count - len(selected)
    if need > 0:
        grid = np.linspace(0, max_fi, num=target_count * 2, dtype=int)
        # First pass: exact linspace at target_count
        for fi in np.linspace(0, max_fi, num=target_count, dtype=int):
            if len(selected) >= target_count:
                break
            fi_i = int(fi)
            if fi_i not in selected:
                selected[fi_i] = "uniform_backbone"
        # Top-up with deterministic stride if any collided with hard frames
        for fi in grid:
            if len(selected) >= target_count:
                break
            fi_i = int(fi)
            if fi_i not in selected:
                selected[fi_i] = "uniform_fill"
        # Final fallback scan if still short
        fi_i = 0
        while len(selected) < target_count and fi_i <= max_fi:
            if fi_i not in selected:
                selected[fi_i] = "uniform_fill"
            fi_i += 1

    fis_early = sorted(fi for fi in selected if fi < 3000)
    fis_late = sorted(fi for fi in selected if fi >= 3000)
    print(f"[s0730] Selected {len(selected)} frames: {len(fis_early)} from merged_3000f (0..2999), {len(fis_late)} from 6-cam stitch (3000..{max_fi})", flush=True)

    # Part A: sequentially scan merged_3000f.mp4 (fast!)
    t0 = time.perf_counter()
    done_a = 0
    todo_early = [fi for fi in fis_early if not (img_dir / f"s0730_f{fi:05d}.jpg").is_file()]
    if todo_early:
        todo_set = set(todo_early)
        last_a = max(todo_early)
        cap = cv2.VideoCapture(str(merged_vid))
        for fi in range(last_a + 1):
            if fi in todo_set:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"merged_3000f read failed at {fi}")
                save_2560(frame, img_dir / f"s0730_f{fi:05d}.jpg")
                done_a += 1
                if done_a % 100 == 0:
                    print(f"  [s0730 early] {done_a}/{len(todo_early)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            else:
                if not cap.grab():
                    break
        cap.release()
    print(f"[s0730 early] Done {len(fis_early)} frames ({done_a} newly written) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Part B: sequentially grab + LUT-stitch frames 3000..max_fi from 6 raw 4K cameras
    t1 = time.perf_counter()
    todo_late = [fi for fi in fis_late if not (img_dir / f"s0730_f{fi:05d}.jpg").is_file()]
    done_b = 0
    if todo_late:
        hw, hh, layers = load_half_res_stitch_lut(lut_path)
        caps = {cid: cv2.VideoCapture(str(raw_paths[cid])) for cid, *_ in layers}
        # Seek all 6 caps near start_fi - 120? Better: sequential grab from 0? Wait: grabbing 3000 frames on 6 4K videos takes ~25s and is 100% frame-exact!
        # Let's seek to 2950? NO — H.264 seek can land off by 1-2 frames between cameras! Sequential grab from 0 guarantees 100.0% frame-lock across all 6 cams!
        todo_set = set(todo_late)
        last_b = max(todo_late)
        print(f"  [s0730 late] Sequential frame-locked scan 0..{last_b} across 6x 4K cams for {len(todo_late)} target frames...", flush=True)
        for fi in range(last_b + 1):
            if fi in todo_set:
                acc = np.zeros((hh, hw, 3), dtype=np.float32)
                for cid, gx, gy, gw, gh, mx, my, wt in layers:
                    ok, img = caps[cid].read()
                    if not ok:
                        raise RuntimeError(f"{cid} read failed at {fi}")
                    warped = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    acc[gy:gy + gh, gx:gx + gw] += warped.astype(np.float32) * wt[..., None]
                pano = np.clip(acc + 0.5, 0, 255).astype(np.uint8)
                save_2560(pano, img_dir / f"s0730_f{fi:05d}.jpg")
                done_b += 1
                if done_b % 100 == 0 or done_b == len(todo_late):
                    print(f"  [s0730 late] {done_b}/{len(todo_late)} @ fi={fi} ({time.perf_counter()-t1:.1f}s)", flush=True)
            else:
                for c in caps.values():
                    c.grab()
        for c in caps.values():
            c.release()
    print(f"[s0730 late] Done {len(fis_late)} frames ({done_b} newly stitched) in {time.perf_counter()-t1:.1f}s", flush=True)

    for fi, reason in sorted(selected.items()):
        uid = f"s0730_f{fi:05d}"
        manifest["records"][uid] = {
            "uid": uid, "source": "s0730",
            "sub_source": "merged_3000f" if fi < 3000 else "raw6cam_stitched",
            "frame_idx": fi, "reason": reason,
            "rel_image": f"images/{uid}.jpg",
        }
    save_manifest(out_root, manifest)
    print(f"[s0730] Total registered: {len(selected)} images", flush=True)
    return len(selected)


def _extract_video_chunk(args_tuple):
    vp_str, img_dir_str, sid, fis = args_tuple
    if not fis:
        return 0
    cap = cv2.VideoCapture(vp_str)
    start_fi = fis[0]
    end_fi = fis[-1]
    if start_fi > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_fi)
    todo_set = set(fis)
    img_dir = Path(img_dir_str)
    wrote = 0
    for fi in range(start_fi, end_fi + 1):
        if fi in todo_set:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{sid} read failed at {fi}")
            save_2560(frame, img_dir / f"cos1229_{sid}_f{fi:06d}.jpg")
            wrote += 1
        else:
            if not cap.grab():
                break
    cap.release()
    return wrote


def extract_cos1229(out_root: Path, manifest: dict, target_count: int = 3700) -> int:
    """Mine stratified uniform + hard-case frames from today's COS sessions using analysis.jsonl."""
    sessions_root = Path("output/cos_downloads/sessions")
    img_dir = out_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Verify all target sessions are complete (no .downloading temp files)
    sessions = []
    for sdir in sorted(sessions_root.iterdir()):
        if not sdir.is_dir():
            continue
        if list(sdir.glob("*.downloading*")):
            raise RuntimeError(f"Session {sdir.name} is still downloading! Wait until complete.")
        vp = sdir / "video.mp4"
        aj = sdir / "analysis.jsonl"
        rj = sdir / "recording.json"
        if not (vp.is_file() and aj.is_file() and rj.is_file()):
            continue
        rec = json.loads(rj.read_text(encoding="utf-8"))
        # Verify exact video byte size against recording.json
        exp_sz = next((int(f["size"]) for f in rec["files"] if f["path"] == "video.mp4"), None)
        if exp_sz and vp.stat().st_size != exp_sz:
            raise RuntimeError(f"Video size mismatch in {sdir.name}: {vp.stat().st_size} != {exp_sz}")
        sessions.append((sdir.name, sdir, int(rec["frames"])))

    total_frames = sum(nf for _, _, nf in sessions)
    print(f"[cos1229] Found {len(sessions)} verified complete sessions, total={total_frames} frames", flush=True)

    # Allocate target_count proportionally across sessions (with minimum 40 per small session)
    alloc = {}
    rem = target_count
    for sid, _, nf in sessions:
        q = max(30, int(round(target_count * nf / total_frames)))
        alloc[sid] = q
    # Fix rounding delta on largest session
    largest_sid = max(sessions, key=lambda x: x[2])[0]
    alloc[largest_sid] += target_count - sum(alloc.values())
    print(f"[cos1229] Session quotas: {alloc}", flush=True)

    total_written = 0
    for sid, sdir, nf in sessions:
        quota = alloc[sid]
        aj = sdir / "analysis.jsonl"
        vp = sdir / "video.mp4"
        t0 = time.perf_counter()

        # Stream-scan analysis.jsonl once to mine:
        #   - per-frame swimmer count (n_real)
        #   - track dropout frames (track lost==0 -> gap 1..30 -> lost==0)
        #   - wall activity frames (cx < 400 or cx > 4600)
        #   - low-confidence frames (min conf < 0.45)
        #   - sparse/empty negative frames (n_real <= 2)
        last_seen: Dict[int, int] = {}
        dropout_score: Dict[int, int] = collections.Counter()
        wall_score: Dict[int, int] = collections.Counter()
        lowconf_score: Dict[int, int] = collections.Counter()
        n_real_by_fi: Dict[int, int] = {}
        max_rec_fi = 0

        with aj.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                fi = int(row["rec_frame"])
                max_rec_fi = max(max_rec_fi, fi)
                persons = row.get("persons", [])
                n_real = int(row.get("n_real", len(persons)))
                n_real_by_fi[fi] = n_real
                for p in persons:
                    if int(p.get("lost", 0)) != 0:
                        continue
                    tid = int(p["id"])
                    if tid in last_seen:
                        gap = fi - last_seen[tid] - 1
                        if 1 <= gap <= 30:
                            mid_gap_fi = last_seen[tid] + (gap + 1) // 2
                            dropout_score[mid_gap_fi] += 1
                    last_seen[tid] = fi
                    box = p.get("box")
                    if box and len(box) >= 4:
                        cx = (float(box[0]) + float(box[2])) * 0.5
                        if cx < 420.0 or cx > 4580.0:
                            wall_score[fi] += 1
                    conf = float(p.get("conf", 1.0))
                    if conf < 0.48:
                        lowconf_score[fi] += 1

        # Verify real video frame count too
        cap = cv2.VideoCapture(str(vp))
        vid_nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        limit_fi = min(vid_nf - 1, max_rec_fi if max_rec_fi > 0 else vid_nf - 1)
        print(f"  [{sid}] scanned {len(n_real_by_fi)} rows in {time.perf_counter()-t0:.1f}s | "
              f"dropouts={len(dropout_score)} wall_frames={len(wall_score)} lowconf={len(lowconf_score)} vid_nf={vid_nf}", flush=True)

        # Stratified selection with minimum temporal spacing (min_gap frames) to prevent near-duplicate bursts
        min_gap = max(12, limit_fi // (quota * 2))
        selected: Dict[int, str] = {}
        taken_bins: Set[int] = set()

        def try_add(fi: int, reason: str, gap: int) -> bool:
            if fi < 0 or fi > limit_fi or fi in selected:
                return False
            b = fi // max(gap, 1)
            if b in taken_bins:
                return False
            selected[fi] = reason
            taken_bins.add(b)
            return True

        # Quota split: 58% uniform backbone, 22% track dropouts, 10% wall+lowconf hard cases, 5% sparse/neg, 5% extra uniform fill
        q_drop = int(quota * 0.22)
        q_hard = int(quota * 0.12)
        q_sparse = int(quota * 0.05)

        # 1) Mined track dropouts (highest priority corner cases!)
        cnt = 0
        for fi, _sc in dropout_score.most_common():
            if cnt >= q_drop:
                break
            if try_add(fi, "cos_hard_dropout", max(15, min_gap // 2)):
                cnt += 1

        # 2) Mined wall + low-confidence hard cases
        combined_hard = collections.Counter()
        for fi, v in wall_score.items():
            combined_hard[fi] += v * 2
        for fi, v in lowconf_score.items():
            combined_hard[fi] += v * 3
        cnt_h = 0
        for fi, _sc in combined_hard.most_common():
            if cnt_h >= q_hard:
                break
            if try_add(fi, "cos_hard_wall_lowconf", max(15, min_gap)):
                cnt_h += 1

        # 3) Sparse / near-empty negative-rich frames (n_real <= 2)
        sparse_fis = sorted(fi for fi, nr in n_real_by_fi.items() if nr <= 2 and 0 <= fi <= limit_fi)
        cnt_s = 0
        if sparse_fis and q_sparse > 0:
            idxs = np.linspace(0, len(sparse_fis) - 1, num=min(len(sparse_fis), q_sparse * 2), dtype=int)
            for idx in idxs:
                if cnt_s >= q_sparse:
                    break
                if try_add(sparse_fis[int(idx)], "cos_sparse_neg", max(20, min_gap)):
                    cnt_s += 1

        # 4) Uniform temporal backbone across entire session to reach exact quota
        for fi in np.linspace(0, limit_fi, num=quota * 2, dtype=int):
            if len(selected) >= quota:
                break
            fi_i = int(fi)
            if fi_i not in selected:
                selected[fi_i] = "cos_uniform_backbone"
        # Fallback if still short
        step = max(1, limit_fi // max(quota, 1))
        for fi_i in range(0, limit_fi + 1, step):
            if len(selected) >= quota:
                break
            if fi_i not in selected:
                selected[fi_i] = "cos_uniform_fill"

        print(f"  [{sid}] selected={len(selected)} (drop={cnt}, wall_lowconf={cnt_h}, sparse={cnt_s}, uniform={len(selected)-cnt-cnt_h-cnt_s})", flush=True)

        # Extract frames using parallel video chunks (6 workers for large 198k-frame video -> ~2-3 min!)
        t1 = time.perf_counter()
        todo = sorted(fi for fi in selected if not (img_dir / f"cos1229_{sid}_f{fi:06d}.jpg").is_file())
        wrote = 0
        if todo:
            n_chunks = 6 if len(todo) >= 300 else 1
            if n_chunks == 1:
                wrote = _extract_video_chunk((str(vp), str(img_dir), sid, todo))
            else:
                chunk_size = (len(todo) + n_chunks - 1) // n_chunks
                chunks = [todo[i:i + chunk_size] for i in range(0, len(todo), chunk_size)]
                print(f"  [{sid} extract] Launching {len(chunks)} parallel chunk extractors for {len(todo)} frames...", flush=True)
                with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
                    for c_wrote in ex.map(_extract_video_chunk, [(str(vp), str(img_dir), sid, c) for c in chunks]):
                        wrote += c_wrote
            print(f"  [{sid} extract] Wrote {wrote}/{len(todo)} frames in {time.perf_counter()-t1:.1f}s", flush=True)

        for fi, reason in sorted(selected.items()):
            uid = f"cos1229_{sid}_f{fi:06d}"
            manifest["records"][uid] = {
                "uid": uid, "source": "cos1229", "sub_source": sid,
                "frame_idx": fi, "reason": reason,
                "live_n_real": n_real_by_fi.get(fi),
                "rel_image": f"images/{uid}.jpg",
            }
        total_written += len(selected)
        save_manifest(out_root, manifest)

    print(f"[cos1229] Total registered: {total_written} images", flush=True)
    return total_written


def main() -> int:
    p = argparse.ArgumentParser(description="Extract 5,000 panoramic swimmer frames from 3 sources")
    p.add_argument("--out-root", default="data/swim_5k_dataset")
    p.add_argument("--source", required=True, choices=["legacy174", "s0730", "cos1229", "all_ready"])
    p.add_argument("--count-0730", type=int, default=1126)
    p.add_argument("--raw-0730-dir", default=None, help="Optional path to 20260730-4k-raw directory")
    p.add_argument("--count-cos", type=int, default=3700)
    args = p.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(out_root)

    if args.source in ("legacy174", "all_ready"):
        extract_legacy174(out_root, manifest)
    if args.source in ("s0730", "all_ready"):
        extract_s0730(out_root, manifest, target_count=args.count_0730,
                      raw_0730_dir=Path(args.raw_0730_dir) if args.raw_0730_dir else None)
    if args.source == "cos1229":
        extract_cos1229(out_root, manifest, target_count=args.count_cos)

    print(f"[manifest] Total images registered in {out_root}: {len(manifest['records'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
