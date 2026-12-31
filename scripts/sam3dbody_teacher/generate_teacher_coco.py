"""SAM 3D Body (Official DINOv3) Offline Teacher -> COCO17 Pseudo-Label Generator.

Supports two complementary data source modes in one pipeline:
  1. `6cam`: Synced 6x4K raw cameras + stitched panoramic canvas + pool_mesh.json.
     Uses Official SAM 3D Body on the clearest 4K raw camera (2.7x pixel area gain,
     eliminating canvas edge distortion) with automatic fallback to stitched canvas
     whenever a swimmer straddles a camera seam (mesh_cov < 12 and area_gain < 1.0).
  2. `canvas_gt`: Panoramic images with verified YOLO ground-truth bounding boxes
     (e.g., live field venues where only stitched canvas is recorded), applying strict
     edge-margin & in-box quality gates.

All predictions pass a multi-stage anti-hallucination Teacher Quality Gate before
exporting standard COCO17 keypoints JSON ready for RTMPose-m student distillation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from swim_analyse.geometry import MultiCameraProjector
from swim_analyse.tracking import filter_contained_boxes

# Verified MHR70 -> COCO17 mapping (asserted programmatically against mhr_names on load)
MHR70_TO_COCO17 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
COCO17_NAMES = [
    "nose", "left-eye", "right-eye", "left-ear", "right-ear",
    "left-shoulder", "right-shoulder", "left-elbow", "right-elbow",
    "left-wrist", "right-wrist", "left-hip", "right-hip",
    "left-knee", "right-knee", "left-ankle", "right-ankle",
]
COCO17_CAT_NAMES = [n.replace("-", "_") for n in COCO17_NAMES]
COCO17_SKELETON = [
    [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
    [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
    [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7],
]

# Drawing palette (BGR) for spot-check visualization
_L, _R, _B = (0, 235, 80), (0, 140, 255), (255, 200, 50)
_VIS_EDGES = [
    ((15, 13), _L), ((13, 11), _L), ((16, 14), _R), ((14, 12), _R),
    ((11, 12), _B), ((5, 11), _B), ((6, 12), _B), ((5, 6), _B),
    ((5, 7), _L), ((7, 9), _L), ((6, 8), _R), ((8, 10), _R),
    ((1, 2), _B), ((0, 1), _B), ((0, 2), _B), ((1, 3), _B), ((2, 4), _B),
]


def _default_intrinsics(w: int, h: int) -> tuple[float, float, float, float]:
    f = float(np.hypot(w, h))
    return (f, f, w / 2.0, h / 2.0)


def _to_gpu(obj: Any, device: str = "cuda") -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_gpu(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_gpu(v, device) for v in obj]
    return obj


def _mesh_box_coverage(projector, box_xyxy: tuple[float, float, float, float]) -> int:
    """Count how many of 12 perimeter sample points fall inside this camera's mesh."""
    x1, y1, x2, y2 = box_xyxy
    pts = (
        [(x1 + t * (x2 - x1), y1) for t in (0.0, 0.5, 1.0)]
        + [(x1 + t * (x2 - x1), y2) for t in (0.0, 0.5, 1.0)]
        + [(x1, y1 + t * (y2 - y1)) for t in (0.0, 0.5, 1.0)]
        + [(x2, y1 + t * (y2 - y1)) for t in (0.0, 0.5, 1.0)]
    )
    return sum(1 for cx, cy in pts if projector.canvas_to_source(cx, cy) is not None)


def _white_foam_ratio(img_bgr: np.ndarray, box_xyxy: tuple[float, float, float, float]) -> float:
    h, w = img_bgr.shape[:2]
    x1, y1 = max(0, int(box_xyxy[0])), max(0, int(box_xyxy[1]))
    x2, y2 = min(w, int(box_xyxy[2])), min(h, int(box_xyxy[3]))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 1.0
    return float(((crop[:, :, 0] > 185) & (crop[:, :, 1] > 185) & (crop[:, :, 2] > 185)).mean())


def verify_camera_alignment(
    proj: MultiCameraProjector,
    canvas_bgr: np.ndarray,
    cam_frames: list[np.ndarray],
    cam_names: list[str],
    min_corr: float = 0.80,
) -> list[dict[str, Any]]:
    """Verify every raw camera aligns with pool_mesh.json on the given frame."""
    report = []
    ch, cw = canvas_bgr.shape[:2]
    for ci, (p_cam, cf, name) in enumerate(zip(proj.projectors, cam_frames, cam_names)):
        sh, sw = cf.shape[:2]
        pts_c, pts_s = [], []
        for y in range(150, ch - 150, 60):
            for x in range(150, cw - 150, 90):
                pt = p_cam.canvas_to_source(x, y)
                if pt is not None:
                    sx, sy = int(round(pt[0])), int(round(pt[1]))
                    if 0 <= sx < sw and 0 <= sy < sh:
                        pts_c.append((x, y))
                        pts_s.append((sx, sy))
        c_vals = np.array([canvas_bgr[y, x] for x, y in pts_c], dtype=np.float32)
        s_vals = np.array([cf[y, x] for x, y in pts_s], dtype=np.float32)
        corr = float(np.corrcoef(c_vals.ravel(), s_vals.ravel())[0, 1]) if len(pts_c) >= 10 else 0.0
        mad = float(np.abs(c_vals - s_vals).mean()) if len(pts_c) >= 10 else 999.0
        report.append({"mesh_idx": ci, "cam_name": name, "n_pts": len(pts_c), "corr": round(corr, 4), "mad": round(mad, 2)})
        if corr < min_corr:
            raise RuntimeError(
                f"Camera alignment check failed at mesh[{ci}]={name}: corr={corr:.4f} < {min_corr}. "
                f"Verify --cam-order matches configs/pool_mesh.json and frame offset!"
            )
    return report


class OfficialSAM3DBodyTeacher:
    """Wrapper around Official Meta SAM 3D Body (DINOv3 ViT-H/16+ bf16) for batched teacher inference."""

    def __init__(self, sam_repo: Path, device: str = "cuda"):
        self.sam_repo = Path(sam_repo).resolve()
        self.device = device
        prev_cwd = Path.cwd()
        sys.path.insert(0, str(self.sam_repo / "src" / "python"))
        sys.path.insert(0, str(self.sam_repo / ".runtime" / "vendor" / "meta-sam3d"))
        os.chdir(self.sam_repo)
        try:
            from sam3dbody_ft.common.config import read_config
            from sam3dbody_ft.sam.dataset import model_crop
            from sam3dbody_ft.sam.model import load_model, predict
            from sam_3d_body.metadata.mhr70 import mhr_names

            for ci, mi in enumerate(MHR70_TO_COCO17):
                assert mhr_names[mi] == COCO17_NAMES[ci], f"MHR70 mismatch: {mhr_names[mi]} vs {COCO17_NAMES[ci]}"

            cfg = read_config("config/sam.json")
            self.crop_size = 512
            self.padding = float(cfg["rings_reference"]["crop_padding"])
            self.aspect = float(cfg["rings_reference"]["crop_aspect_prior"])
            self._model_crop = model_crop
            self._predict = predict

            t0 = time.perf_counter()
            self.model = load_model(cfg, device)
            self.model.requires_grad_(False).eval()
            print(
                f"[Teacher] Loaded Official SAM 3D Body (DINOv3 bf16) in {time.perf_counter() - t0:.1f}s | "
                f"VRAM={torch.cuda.memory_allocated() / 1024**2:.0f} MiB",
                flush=True,
            )
        finally:
            os.chdir(prev_cwd)

    def make_crop(self, img_bgr: np.ndarray, box_xyxy: tuple[float, float, float, float]) -> dict[str, Any]:
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = box_xyxy
        xywh = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
        return self._model_crop(img_bgr, xywh, _default_intrinsics(w, h), self.crop_size, self.padding, self.aspect)

    @torch.inference_mode()
    def infer_batch(self, items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """Return (kpts17_2d [B,17,2], kpts17_3d [B,17,3]) in native input image coordinates."""
        collated = _to_gpu(default_collate(items), self.device)
        out = self._predict(self.model, collated)
        k2d = out["pred_keypoints_2d"][:, MHR70_TO_COCO17].float().cpu().numpy()
        k3d = out["pred_keypoints_3d"][:, MHR70_TO_COCO17].float().cpu().numpy()
        return k2d, k3d


def evaluate_quality_gate(
    kpts17_native: np.ndarray,
    kpts17_3d: np.ndarray,
    native_box: tuple[float, float, float, float],
    kpts17_canvas: np.ndarray,
    canvas_box: tuple[float, float, float, float],
    canvas_wh: tuple[int, int],
    *,
    is_raw4k: bool,
    min_in_box_raw4k: float = 0.78,
    min_in_box_canvas: float = 0.88,
    min_valid_kpts: int = 14,
) -> tuple[bool, str, dict[str, Any]]:
    """Apply anatomical, geometric in-box, and projection quality gates to a Teacher prediction."""
    if not (np.isfinite(kpts17_native).all() and np.isfinite(kpts17_3d).all()):
        return False, "non_finite", {}

    sho_w = float(np.linalg.norm(kpts17_3d[5] - kpts17_3d[6]))
    torso_l = float(np.linalg.norm(0.5 * (kpts17_3d[5] + kpts17_3d[6]) - 0.5 * (kpts17_3d[11] + kpts17_3d[12])))
    if not (0.14 <= sho_w <= 0.55 and 0.25 <= torso_l <= 0.78):
        return False, "anatomy_3d", {"sho_w": round(sho_w, 3), "torso_l": round(torso_l, 3)}

    nx1, ny1, nx2, ny2 = native_box
    nbw, nbh = max(nx2 - nx1, 1.0), max(ny2 - ny1, 1.0)
    in_native = (
        (kpts17_native[:, 0] >= nx1 - 0.25 * nbw) & (kpts17_native[:, 0] <= nx2 + 0.25 * nbw) &
        (kpts17_native[:, 1] >= ny1 - 0.35 * nbh) & (kpts17_native[:, 1] <= ny2 + 0.35 * nbh)
    )
    in_box_ratio = float(in_native.mean())
    thr = min_in_box_raw4k if is_raw4k else min_in_box_canvas
    if in_box_ratio < thr:
        return False, "out_of_box", {"in_box_ratio": round(in_box_ratio, 3)}

    cw, ch = canvas_wh
    cx1, cy1, cx2, cy2 = canvas_box
    cbw, cbh = max(cx2 - cx1, 1.0), max(cy2 - cy1, 1.0)
    vis_mask = (
        np.isfinite(kpts17_canvas).all(axis=1)
        & (kpts17_canvas[:, 0] >= 0) & (kpts17_canvas[:, 0] < cw)
        & (kpts17_canvas[:, 1] >= 0) & (kpts17_canvas[:, 1] < ch)
        & (kpts17_canvas[:, 0] >= cx1 - 0.35 * cbw) & (kpts17_canvas[:, 0] <= cx2 + 0.35 * cbw)
        & (kpts17_canvas[:, 1] >= cy1 - 0.45 * cbh) & (kpts17_canvas[:, 1] <= cy2 + 0.45 * cbh)
    )
    n_valid = int(vis_mask.sum())
    if n_valid < min_valid_kpts:
        return False, "mesh_proj_or_oob", {"n_valid": n_valid}

    return True, "ok", {
        "sho_w": round(sho_w, 3),
        "torso_l": round(torso_l, 3),
        "in_box_ratio": round(in_box_ratio, 3),
        "n_valid": n_valid,
        "vis_mask": vis_mask,
    }


def _render_spotcheck_tile(
    img_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    kpts17: np.ndarray,
    vis_mask: np.ndarray | None,
    header: str,
    out_size: tuple[int, int] = (320, 196),
) -> np.ndarray:
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bw, bh = max(x2 - x1, 10.0), max(y2 - y1, 10.0)
    rx1, ry1 = max(0, int(x1 - bw * 0.25)), max(0, int(y1 - max(bh * 0.45, bw * 0.18)))
    rx2, ry2 = min(w_img, int(x2 + bw * 0.25)), min(h_img, int(y2 + max(bh * 0.45, bw * 0.18)))
    crop = img_bgr[ry1:ry2, rx1:rx2]
    ow, oh = out_size
    tile = np.full((oh, ow, 3), 20, dtype=np.uint8)
    if crop.size > 0:
        ch, cw = crop.shape[:2]
        sc = min(ow / max(cw, 1), (oh - 20) / max(ch, 1))
        nw, nh = max(1, int(cw * sc)), max(1, int(ch * sc))
        ox, oy = (ow - nw) // 2, 20 + (oh - 20 - nh) // 2
        tile[oy:oy + nh, ox:ox + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)

        bx1, by1 = int((x1 - rx1) * sc + ox), int((y1 - ry1) * sc + oy)
        bx2, by2 = int((x2 - rx1) * sc + ox), int((y2 - ry1) * sc + oy)
        cv2.rectangle(tile, (bx1, by1), (bx2, by2), (110, 130, 150), 1, cv2.LINE_AA)

        def ok(i: int) -> bool:
            if not np.isfinite(kpts17[i]).all():
                return False
            return True if vis_mask is None else bool(vis_mask[i])

        def pt(i: int) -> tuple[int, int]:
            return (int((kpts17[i, 0] - rx1) * sc + ox), int((kpts17[i, 1] - ry1) * sc + oy))

        for (i, j), col in _VIS_EDGES:
            if ok(i) and ok(j):
                cv2.line(tile, pt(i), pt(j), col, 2, cv2.LINE_AA)
        for i in range(17):
            if ok(i):
                p = pt(i)
                cv2.circle(tile, p, 3, (12, 16, 22), -1, cv2.LINE_AA)
                cv2.circle(tile, p, 2, _B if i < 5 else (_L if i % 2 else _R), -1, cv2.LINE_AA)

    cv2.rectangle(tile, (0, 0), (ow, 20), (16, 22, 32), -1)
    cv2.putText(tile, header[:44], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 238, 246), 1, cv2.LINE_AA)
    return tile


def _save_collage(tiles: list[np.ndarray], out_path: Path, cols: int = 4) -> None:
    if not tiles:
        return
    oh, ow = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.full((oh, ow, 3), 16, dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _read_yolo_boxes(label_path: Path, w: int, h: int) -> list[tuple[float, float, float, float, float]]:
    if not label_path.is_file():
        return []
    out = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, xc, yc, bw, bh = map(float, parts[:5])
        x1 = max(0.0, (xc - bw / 2.0) * w)
        y1 = max(0.0, (yc - bh / 2.0) * h)
        x2 = min(float(w), (xc + bw / 2.0) * w)
        y2 = min(float(h), (yc + bh / 2.0) * h)
        if x2 > x1 + 4 and y2 > y1 + 4:
            out.append((x1, y1, x2, y2, 1.0))
    return out


def _build_coco_skeleton(images: list[dict], annotations: list[dict]) -> dict[str, Any]:
    return {
        "info": {"description": "SAM 3D Body Official Offline Teacher COCO17 Swimming Keypoints"},
        "categories": [{
            "id": 1,
            "name": "person",
            "supercategory": "person",
            "keypoints": COCO17_CAT_NAMES,
            "skeleton": COCO17_SKELETON,
        }],
        "images": images,
        "annotations": annotations,
    }


def process_6cam_source(
    teacher: OfficialSAM3DBodyTeacher,
    det_model,
    source_cfg: dict[str, Any],
    out_img_dir: Path,
    *,
    batch_size: int,
    next_img_id: int,
    next_ann_id: int,
    kept_tiles: list[np.ndarray],
    rej_tiles: list[np.ndarray],
    max_tiles: int = 24,
) -> tuple[list[dict], list[dict], int, int, dict[str, Any]]:
    """Run hybrid Raw-4K + Seam-Fallback Official SAM 3D Body teacher on one 6-cam video source."""
    tag = source_cfg["tag"]
    canvas_video = source_cfg["canvas_video"]
    cam_paths = source_cfg["camera_videos"]
    cam_names = source_cfg["cam_order"]
    mesh_json = source_cfg["mesh_json"]
    frame_indices = list(range(source_cfg["start_frame"], source_cfg["end_frame"], source_cfg["stride"]))
    conf_thr = float(source_cfg.get("det_conf", 0.40))
    min_area = float(source_cfg.get("min_box_area", 2500.0))

    cap_c = cv2.VideoCapture(canvas_video)
    if not cap_c.isOpened():
        raise RuntimeError(f"Cannot open canvas video: {canvas_video}")
    cw = int(cap_c.get(cv2.CAP_PROP_FRAME_WIDTH))
    ch = int(cap_c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    proj = MultiCameraProjector(mesh_json, cam_paths, canvas_h=ch)
    cam_caps = [cv2.VideoCapture(p) for p in cam_paths]
    if not all(c.isOpened() for c in cam_caps):
        raise RuntimeError(f"Cannot open one of camera videos for {tag}")

    # Fast sequential reader: grab() forward when gap <= 45 frames (4-6x faster than H264 random seek!)
    cap_pos = {id(cap_c): 0, **{id(c): 0 for c in cam_caps}}

    def seek_read(cap, idx):
        cur = cap_pos[id(cap)]
        if idx < cur or idx - cur > 45:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            cur = idx
        while cur < idx:
            if not cap.grab():
                raise RuntimeError(f"Failed grabbing frame {cur} for {tag}")
            cur += 1
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading frame {idx} for {tag}")
        cap_pos[id(cap)] = idx + 1
        return frame

    # Verify camera alignment on the very first sampled frame
    f0 = frame_indices[0]
    align_report = verify_camera_alignment(
        proj, seek_read(cap_c, f0), [seek_read(c, f0) for c in cam_caps], cam_names
    )
    print(f"[{tag}] Verified 6-cam alignment @f{f0}: "
          + ", ".join(f"{r['cam_name']}={r['corr']:.3f}" for r in align_report), flush=True)

    images, annotations = [], []
    stats = Counter()
    t_start = time.perf_counter()

    for fi_pos, fi in enumerate(frame_indices):
        canvas = seek_read(cap_c, fi)
        res = det_model(canvas, conf=conf_thr, iou=0.3, verbose=False)[0]
        raw_boxes = []
        if res.boxes is not None and len(res.boxes):
            for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                raw_boxes.append((*map(float, b), float(c)))
        boxes = filter_contained_boxes(raw_boxes, 0.70)
        if not boxes:
            stats["empty_frames"] += 1
            continue

        # Decide routing (raw4k vs seam-fallback canvas) & load only needed 4K cameras
        candidates = []
        needed_cams = set()
        for b in boxes:
            x1, y1, x2, y2, conf = b
            c_area = (x2 - x1) * (y2 - y1)
            if c_area < min_area:
                stats["rej_small_box"] += 1
                continue
            foam = _white_foam_ratio(canvas, (x1, y1, x2, y2))
            if foam > 0.65 and conf < 0.65:
                stats["rej_pure_splash"] += 1
                continue
            cams = proj.rank_cameras((x1, y1, x2, y2))
            if not cams:
                stats["rej_no_mesh"] += 1
                continue
            ci, sbox = cams[0]
            s_area = max(1.0, (sbox[2] - sbox[0]) * (sbox[3] - sbox[1]))
            area_gain = s_area / max(c_area, 1.0)
            mesh_cov = _mesh_box_coverage(proj.projectors[ci], (x1, y1, x2, y2))
            use_canvas = (mesh_cov < 12 and area_gain < 1.0)
            if not use_canvas:
                needed_cams.add(ci)
            candidates.append({
                "canvas_box": (x1, y1, x2, y2),
                "det_conf": conf,
                "cam_idx": ci,
                "cam_name": cam_names[ci],
                "cam_box": tuple(float(v) for v in sbox),
                "area_gain": area_gain,
                "mesh_cov": mesh_cov,
                "route": "canvas_seam_fallback" if use_canvas else "raw4k",
            })

        if not candidates:
            continue

        cam_frames = {ci: seek_read(cam_caps[ci], fi) for ci in needed_cams}

        # Build SAM 3D Body crop batch
        crops = []
        for cand in candidates:
            if cand["route"] == "raw4k":
                crops.append(teacher.make_crop(cam_frames[cand["cam_idx"]], cand["cam_box"]))
            else:
                crops.append(teacher.make_crop(canvas, cand["canvas_box"]))

        # Batched GPU inference
        k2d_list, k3d_list = [], []
        for s_i in range(0, len(crops), batch_size):
            k2d_b, k3d_b = teacher.infer_batch(crops[s_i:s_i + batch_size])
            k2d_list.append(k2d_b)
            k3d_list.append(k3d_b)
        k2d_all = np.concatenate(k2d_list, axis=0)
        k3d_all = np.concatenate(k3d_list, axis=0)

        # Quality gate & collect kept annotations
        frame_anns = []
        for cand, k2d_nat, k3d in zip(candidates, k2d_all, k3d_all):
            is_raw4k = (cand["route"] == "raw4k")
            if is_raw4k:
                k2d_can = proj.source_points_to_canvas(cand["cam_idx"], k2d_nat)
                nat_box = cand["cam_box"]
            else:
                k2d_can = k2d_nat.copy()
                nat_box = cand["canvas_box"]

            ok, reason, meta = evaluate_quality_gate(
                k2d_nat, k3d, nat_box, k2d_can, cand["canvas_box"], (cw, ch), is_raw4k=is_raw4k
            )
            if not ok:
                stats[f"rej_{reason}"] += 1
                if len(rej_tiles) < max_tiles and (stats[f"rej_{reason}"] <= 8):
                    rej_tiles.append(_render_spotcheck_tile(
                        canvas, cand["canvas_box"], k2d_can, None,
                        f"REJ:{reason} {tag} f{fi} {cand['route'][:6]}",
                    ))
                continue

            stats[f"kept_{cand['route']}"] += 1
            vis_mask = meta["vis_mask"]
            kpts_flat = []
            for ki in range(17):
                if vis_mask[ki]:
                    kpts_flat.extend([round(float(k2d_can[ki, 0]), 2), round(float(k2d_can[ki, 1]), 2), 2])
                else:
                    kpts_flat.extend([0.0, 0.0, 0])
            x1, y1, x2, y2 = cand["canvas_box"]
            frame_anns.append({
                "id": next_ann_id,
                "image_id": next_img_id,
                "category_id": 1,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round((x2 - x1) * (y2 - y1), 1),
                "iscrowd": 0,
                "num_keypoints": meta["n_valid"],
                "keypoints": kpts_flat,
                "teacher_route": cand["route"],
                "teacher_cam": cand["cam_name"],
                "teacher_in_box": meta["in_box_ratio"],
            })
            next_ann_id += 1

            # Sample diverse kept tiles (include wall, seam fallback, and normal)
            near_wall = (x1 < 350 or x2 > cw - 350)
            if len(kept_tiles) < max_tiles and (
                cand["route"] == "canvas_seam_fallback"
                or near_wall
                or (fi_pos % max(1, len(frame_indices) // 8) == 0 and len(frame_anns) <= 2)
            ):
                lbl = f"OK {tag} f{fi} {'SEAM' if not is_raw4k else cand['cam_name']} {'WALL' if near_wall else ''}"
                kept_tiles.append(_render_spotcheck_tile(canvas, cand["canvas_box"], k2d_can, vis_mask, lbl))

        if not frame_anns:
            continue

        rel_name = f"{tag}_f{fi:05d}.jpg"
        cv2.imwrite(str(out_img_dir / rel_name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        images.append({
            "id": next_img_id,
            "file_name": rel_name,
            "width": cw,
            "height": ch,
            "source": tag,
            "frame_idx": fi,
        })
        annotations.extend(frame_anns)
        next_img_id += 1
        stats["kept_frames"] += 1

        if (fi_pos + 1) % 25 == 0 or (fi_pos + 1) == len(frame_indices):
            elapsed = time.perf_counter() - t_start
            kept_total = stats["kept_raw4k"] + stats["kept_canvas_seam_fallback"]
            fps = (fi_pos + 1) / max(elapsed, 1e-6)
            eta = (len(frame_indices) - fi_pos - 1) / max(fps, 1e-6)
            print(
                f"[{tag}] {fi_pos + 1}/{len(frame_indices)} frames | kept={kept_total} "
                f"(raw4k={stats['kept_raw4k']}, seam_fb={stats['kept_canvas_seam_fallback']}) | "
                f"{fps:.2f} fr/s | ETA {eta:.0f}s",
                flush=True,
            )

    cap_c.release()
    for c in cam_caps:
        c.release()

    return images, annotations, next_img_id, next_ann_id, {
        "tag": tag,
        "mode": "6cam",
        "alignment": align_report,
        "counts": dict(stats),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }


def process_canvas_gt_source(
    teacher: OfficialSAM3DBodyTeacher,
    source_cfg: dict[str, Any],
    out_img_dir: Path,
    *,
    batch_size: int,
    next_img_id: int,
    next_ann_id: int,
    kept_tiles: list[np.ndarray],
    rej_tiles: list[np.ndarray],
    max_tiles: int = 24,
) -> tuple[list[dict], list[dict], int, int, dict[str, Any]]:
    """Run Official SAM 3D Body Canvas Teacher on verified-box panoramic images (live field venues)."""
    tag = source_cfg["tag"]
    img_dir = Path(source_cfg["images_dir"])
    lbl_dir = Path(source_cfg["labels_dir"])
    prefixes = tuple(source_cfg.get("prefixes", ()))
    max_images = int(source_cfg.get("max_images", 0))
    edge_margin_frac = float(source_cfg.get("edge_margin_frac", 0.055))
    min_area_frac = float(source_cfg.get("min_area_frac", 0.00022))

    all_imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if prefixes:
        all_imgs = [p for p in all_imgs if p.name.startswith(prefixes)]
    # Keep only images with at least one verified swimmer box
    non_empty = []
    for p in all_imgs:
        lp = lbl_dir / f"{p.stem}.txt"
        if lp.is_file() and lp.stat().st_size > 0:
            non_empty.append((p, lp))

    if max_images > 0 and len(non_empty) > max_images:
        idxs = np.linspace(0, len(non_empty) - 1, max_images, dtype=int)
        non_empty = [non_empty[i] for i in idxs]

    print(f"[{tag}] Selected {len(non_empty)} verified-box field frames from {img_dir}", flush=True)

    images, annotations = [], []
    stats = Counter()
    t_start = time.perf_counter()

    for pos, (img_p, lbl_p) in enumerate(non_empty):
        img = cv2.imread(str(img_p))
        if img is None:
            stats["rej_read_err"] += 1
            continue
        ch, cw = img.shape[:2]
        boxes = _read_yolo_boxes(lbl_p, cw, ch)
        if not boxes:
            stats["empty_frames"] += 1
            continue

        min_area = cw * ch * min_area_frac
        edge_px = cw * edge_margin_frac
        candidates = []
        for x1, y1, x2, y2, conf in boxes:
            if (x2 - x1) * (y2 - y1) < min_area:
                stats["rej_small_box"] += 1
                continue
            if x1 < edge_px or x2 > cw - edge_px:
                stats["rej_canvas_edge_squash"] += 1
                continue
            candidates.append((x1, y1, x2, y2))

        if not candidates:
            continue

        crops = [teacher.make_crop(img, b) for b in candidates]
        k2d_list, k3d_list = [], []
        for s_i in range(0, len(crops), batch_size):
            k2d_b, k3d_b = teacher.infer_batch(crops[s_i:s_i + batch_size])
            k2d_list.append(k2d_b)
            k3d_list.append(k3d_b)
        k2d_all = np.concatenate(k2d_list, axis=0)
        k3d_all = np.concatenate(k3d_list, axis=0)

        frame_anns = []
        for box, k2d, k3d in zip(candidates, k2d_all, k3d_all):
            ok, reason, meta = evaluate_quality_gate(
                k2d, k3d, box, k2d, box, (cw, ch), is_raw4k=False
            )
            if not ok:
                stats[f"rej_{reason}"] += 1
                if len(rej_tiles) < max_tiles and stats[f"rej_{reason}"] <= 6:
                    rej_tiles.append(_render_spotcheck_tile(img, box, k2d, None, f"REJ:{reason} {tag}"))
                continue

            stats["kept_canvas_gt"] += 1
            vis_mask = meta["vis_mask"]
            kpts_flat = []
            for ki in range(17):
                if vis_mask[ki]:
                    kpts_flat.extend([round(float(k2d[ki, 0]), 2), round(float(k2d[ki, 1]), 2), 2])
                else:
                    kpts_flat.extend([0.0, 0.0, 0])
            x1, y1, x2, y2 = box
            frame_anns.append({
                "id": next_ann_id,
                "image_id": next_img_id,
                "category_id": 1,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round((x2 - x1) * (y2 - y1), 1),
                "iscrowd": 0,
                "num_keypoints": meta["n_valid"],
                "keypoints": kpts_flat,
                "teacher_route": "canvas_gt",
                "teacher_cam": "canvas",
                "teacher_in_box": meta["in_box_ratio"],
            })
            next_ann_id += 1

            if len(kept_tiles) < max_tiles and pos % max(1, len(non_empty) // 10) == 0 and len(frame_anns) == 1:
                kept_tiles.append(_render_spotcheck_tile(img, box, k2d, vis_mask, f"OK {tag} {img_p.stem[:16]}"))

        if not frame_anns:
            continue

        rel_name = f"{tag}_{img_p.name}"
        dst_img = out_img_dir / rel_name
        if not dst_img.exists():
            try:
                os.symlink(img_p.resolve(), dst_img)
            except OSError:
                cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        images.append({
            "id": next_img_id,
            "file_name": rel_name,
            "width": cw,
            "height": ch,
            "source": tag,
        })
        annotations.extend(frame_anns)
        next_img_id += 1
        stats["kept_frames"] += 1

        if (pos + 1) % 50 == 0 or (pos + 1) == len(non_empty):
            elapsed = time.perf_counter() - t_start
            fps = (pos + 1) / max(elapsed, 1e-6)
            eta = (len(non_empty) - pos - 1) / max(fps, 1e-6)
            print(
                f"[{tag}] {pos + 1}/{len(non_empty)} imgs | kept={stats['kept_canvas_gt']} | "
                f"{fps:.2f} img/s | ETA {eta:.0f}s",
                flush=True,
            )

    return images, annotations, next_img_id, next_ann_id, {
        "tag": tag,
        "mode": "canvas_gt",
        "counts": dict(stats),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }


def main():
    p = argparse.ArgumentParser(description="Official SAM 3D Body Offline Teacher -> COCO17 Dataset Builder")
    p.add_argument("--manifest", required=True, type=Path, help="JSON config describing train/val sources")
    p.add_argument("--sam-repo", required=True, type=Path, help="Path to SAM 3D Body repo with official assets")
    p.add_argument("--yolo-model", required=True, type=Path, help="YOLO detector weights for 6cam sources")
    p.add_argument("--out-dir", required=True, type=Path, help="Output COCO dataset directory")
    p.add_argument("--batch-size", type=int, default=24, help="SAM 3D Body GPU batch size")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    spec = json.loads(args.manifest.read_text(encoding="utf-8"))
    out_dir = args.out_dir.resolve()
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
    (out_dir / "spotcheck").mkdir(parents=True, exist_ok=True)

    teacher = OfficialSAM3DBodyTeacher(args.sam_repo, device=args.device)

    has_6cam = any(s["mode"] == "6cam" for sp in ("train", "val") for s in spec.get(sp, []))
    det_model = None
    if has_6cam:
        from ultralytics import YOLO
        det_model = YOLO(str(args.yolo_model))
        det_model.to(args.device)

    audit = {"manifest": str(args.manifest), "splits": {}}
    next_img_id, next_ann_id = 1, 1

    for split in ("train", "val"):
        sources = spec.get(split, [])
        if not sources:
            continue
        img_dir = out_dir / "images" / split
        img_dir.mkdir(parents=True, exist_ok=True)

        sp_images, sp_anns, sp_reports = [], [], []
        kept_tiles, rej_tiles = [], []
        for scfg in sources:
            if scfg["mode"] == "6cam":
                imgs, anns, next_img_id, next_ann_id, rep = process_6cam_source(
                    teacher, det_model, scfg, img_dir,
                    batch_size=args.batch_size,
                    next_img_id=next_img_id, next_ann_id=next_ann_id,
                    kept_tiles=kept_tiles, rej_tiles=rej_tiles,
                )
            elif scfg["mode"] == "canvas_gt":
                imgs, anns, next_img_id, next_ann_id, rep = process_canvas_gt_source(
                    teacher, scfg, img_dir,
                    batch_size=args.batch_size,
                    next_img_id=next_img_id, next_ann_id=next_ann_id,
                    kept_tiles=kept_tiles, rej_tiles=rej_tiles,
                )
            else:
                raise ValueError(f"Unsupported source mode: {scfg['mode']}")
            sp_images.extend(imgs)
            sp_anns.extend(anns)
            sp_reports.append(rep)

        coco_path = out_dir / "annotations" / f"person_keypoints_{split}.json"
        coco_path.write_text(json.dumps(_build_coco_skeleton(sp_images, sp_anns)), encoding="utf-8")
        _save_collage(kept_tiles, out_dir / "spotcheck" / f"{split}_kept.jpg", cols=4)
        _save_collage(rej_tiles, out_dir / "spotcheck" / f"{split}_rejected.jpg", cols=4)
        audit["splits"][split] = {
            "images": len(sp_images),
            "annotations": len(sp_anns),
            "sources": sp_reports,
        }
        print(f"=== SPLIT {split}: {len(sp_images)} images, {len(sp_anns)} teacher-labeled swimmers -> {coco_path} ===", flush=True)

    (out_dir / "teacher_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done! Audit saved to {out_dir / 'teacher_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
