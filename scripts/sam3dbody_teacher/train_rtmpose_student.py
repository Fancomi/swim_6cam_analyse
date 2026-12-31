"""Distill / Train Plan C Canvas RTMPose-m (192x256 SimCC) from SAM 3D Body Offline Teacher COCO17 data.

Builds the exact RTMPose-m model from configs/rtmpose-m_canvas-192x256.py, warm-starts from
the existing Plan C checkpoint (preserving meta.dataset_meta for 100% drop-in Python & C++
ONNX/TensorRT compatibility), pre-caches padded swimmer crops for high A800 throughput,
trains with overhead-swimming 360-deg rotation + horizontal flip + photometric augmentations
and EMA, and writes real-time metrics + ETA for live monitoring.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mmpose.codecs import SimCCLabel
from mmpose.structures.bbox import get_warp_matrix

FLIP_INDICES = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
ARMS_IDX = [5, 6, 7, 8, 9, 10]
INPUT_W, INPUT_H = 192, 256
SIMCC_RATIO = 2.0
SIGMA_X, SIGMA_Y = 4.9, 5.66
IMG_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMG_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
SIMCC_CODEC = SimCCLabel(
    input_size=(INPUT_W, INPUT_H),
    sigma=(SIGMA_X, SIGMA_Y),
    simcc_split_ratio=SIMCC_RATIO,
    normalize=False,
    use_dark=False,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _fix_aspect_ratio(bw: float, bh: float, aspect: float = INPUT_W / INPUT_H) -> tuple[float, float]:
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    return bw, bh


def _encode_simcc(kpts_xy: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use exact mmpose SimCCLabel.encode so target & logit scale match configs/rtmpose-m_canvas-192x256.py 100%."""
    enc = SIMCC_CODEC.encode(kpts_xy[None, :, :], weights[None, :])
    return (
        enc["keypoint_x_labels"][0].astype(np.float32),
        enc["keypoint_y_labels"][0].astype(np.float32),
        enc["keypoint_weights"][0].astype(np.float32),
    )


def prepare_crop_cache(coco_json: Path, img_root: Path, cache_dir: Path, split: str) -> list[dict[str, Any]]:
    """Pre-extract generous padded crops (up to 384px) so training runs at >1500 crops/sec on A800."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / f"{split}_index.json"
    if index_path.is_file():
        items = json.loads(index_path.read_text(encoding="utf-8"))
        print(f"[Cache] Reusing {len(items)} cached {split} crops from {cache_dir}", flush=True)
        return items

    coco = json.loads(coco_json.read_text(encoding="utf-8"))
    img_by_id = {im["id"]: im for im in coco["images"]}
    anns_by_img = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    crops_dir = cache_dir / split
    crops_dir.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.perf_counter()

    for pos, (img_id, anns) in enumerate(anns_by_img.items()):
        im_info = img_by_id[img_id]
        im_path = img_root / im_info["file_name"]
        img = cv2.imread(str(im_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        src_tag = im_info.get("source", "unknown")

        for ann in anns:
            bx, by, bw, bh = ann["bbox"]
            cx, cy = bx + bw * 0.5, by + bh * 0.5
            # Generous square region (2.2x max side) so +/-180 deg rotation + scale jitter never hits crop border
            half = max(bw, bh) * 1.15
            rx1 = max(0, int(math.floor(cx - half)))
            ry1 = max(0, int(math.floor(cy - half)))
            rx2 = min(iw, int(math.ceil(cx + half)))
            ry2 = min(ih, int(math.ceil(cy + half)))
            if rx2 - rx1 < 8 or ry2 - ry1 < 8:
                continue
            crop = img[ry1:ry2, rx1:rx2]
            # Cap crop max side at 448px to keep disk & decode blazing fast while preserving >2x target resolution
            ch, cw = crop.shape[:2]
            resize_s = min(1.0, 448.0 / max(ch, cw))
            if resize_s < 1.0:
                crop = cv2.resize(crop, (max(1, int(round(cw * resize_s))), max(1, int(round(ch * resize_s)))),
                                  interpolation=cv2.INTER_AREA)

            cname = f"{ann['id']:07d}.jpg"
            cv2.imwrite(str(crops_dir / cname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

            kpts = np.array(ann["keypoints"], dtype=np.float32).reshape(17, 3)
            kpts_local = kpts.copy()
            vis = kpts[:, 2] > 0
            kpts_local[vis, 0] = (kpts[vis, 0] - rx1) * resize_s
            kpts_local[vis, 1] = (kpts[vis, 1] - ry1) * resize_s

            near_wall = bool(bx < iw * 0.08 or (bx + bw) > iw * 0.92)
            records.append({
                "ann_id": ann["id"],
                "file": f"{split}/{cname}",
                "source": src_tag,
                "route": ann.get("teacher_route", "unknown"),
                "near_wall": near_wall,
                "resize_s": float(resize_s),
                "orig_box_wh": [float(bw), float(bh)],
                "local_box": [
                    float((bx - rx1) * resize_s),
                    float((by - ry1) * resize_s),
                    float(bw * resize_s),
                    float(bh * resize_s),
                ],
                "kpts_local": np.round(kpts_local, 2).tolist(),
            })

        if (pos + 1) % 200 == 0 or (pos + 1) == len(anns_by_img):
            print(f"[Cache:{split}] {pos + 1}/{len(anns_by_img)} images -> {len(records)} crops ({time.perf_counter() - t0:.1f}s)", flush=True)

    index_path.write_text(json.dumps(records), encoding="utf-8")
    return records


class SwimPoseCropDataset(Dataset):
    """Top-down RTMPose crop dataset with overhead-swimming 360-deg rotation & photometric augmentations."""

    def __init__(self, records: list[dict[str, Any]], cache_dir: Path, is_train: bool = True):
        self.records = records
        self.cache_dir = cache_dir
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        img = cv2.imread(str(self.cache_dir / r["file"]))
        if img is None:
            img = np.zeros((256, 256, 3), dtype=np.uint8)
        bx, by, bw, bh = r["local_box"]
        kpts = np.array(r["kpts_local"], dtype=np.float32)  # (17, 3)
        xy = kpts[:, :2].copy()
        vis = (kpts[:, 2] > 0).astype(np.float32)

        center = np.array([bx + bw * 0.5, by + bh * 0.5], dtype=np.float32)
        sw, sh = _fix_aspect_ratio(bw * 1.25, bh * 1.25)
        scale = np.array([max(sw, 12.0), max(sh, 12.0)], dtype=np.float32)
        rot = 0.0

        if self.is_train:
            # 1. Horizontal flip (swaps left/right indices accurately for overhead swimmers)
            if random.random() < 0.5:
                h_im, w_im = img.shape[:2]
                img = cv2.flip(img, 1)
                center[0] = (w_im - 1) - center[0]
                xy[:, 0] = (w_im - 1) - xy[:, 0]
                xy = xy[FLIP_INDICES]
                vis = vis[FLIP_INDICES]

            # 2. Scale & center shift jitter
            scale *= random.uniform(0.75, 1.25)
            center[0] += random.uniform(-0.12, 0.12) * scale[0]
            center[1] += random.uniform(-0.12, 0.12) * scale[1]

            # 3. Full 360-deg overhead rotation (preserves chirality; swimmers swim any direction!)
            if random.random() < 0.85:
                rot = random.uniform(-180.0, 180.0)

        M = get_warp_matrix(center, scale, rot, output_size=(INPUT_W, INPUT_H))
        warped = cv2.warpAffine(img, M, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

        # Transform keypoints with M
        ones = np.ones((17, 1), dtype=np.float32)
        xy_t = (np.hstack([xy, ones]) @ M.T).astype(np.float32)

        if self.is_train:
            # 4. Photometric jitter (water brightness/glare/underwater contrast + slight blur)
            if random.random() < 0.7:
                alpha = random.uniform(0.75, 1.28)
                beta = random.uniform(-22.0, 22.0)
                warped = np.clip(warped.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.25:
                k = random.choice((3, 5))
                warped = cv2.GaussianBlur(warped, (k, k), 0)
            # Random splash/occlusion patch (p=0.25) simulating white foam over a limb
            if random.random() < 0.25:
                pw = random.randint(14, 48)
                ph = random.randint(14, 48)
                px = random.randint(0, INPUT_W - pw)
                py = random.randint(0, INPUT_H - ph)
                val = random.randint(190, 245) if random.random() < 0.7 else random.randint(15, 60)
                warped[py:py + ph, px:px + pw] = val

        # BGR -> RGB + ImageNet normalization (EXACT match to PoseDataPreprocessor & C++ CUDA kernel!)
        rgb = warped[:, :, ::-1].astype(np.float32)
        rgb = (rgb - IMG_MEAN) / IMG_STD
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))

        tx, ty, tw = _encode_simcc(xy_t, vis)
        return {
            "img": tensor,
            "tx": torch.from_numpy(tx),
            "ty": torch.from_numpy(ty),
            "tw": torch.from_numpy(tw),
            "xy_t": torch.from_numpy(xy_t),
            "vis": torch.from_numpy(vis),
            "scale": torch.from_numpy(scale),
            "resize_s": torch.tensor(r["resize_s"], dtype=torch.float32),
            "orig_bh": torch.tensor(r["orig_box_wh"][1], dtype=torch.float32),
            "orig_diag": torch.tensor(math.hypot(r["orig_box_wh"][0], r["orig_box_wh"][1]), dtype=torch.float32),
            "source": r["source"],
            "near_wall": torch.tensor(1 if r["near_wall"] else 0, dtype=torch.int64),
        }


def simcc_kl_loss(model, pred_x: torch.Tensor, pred_y: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
    """Use model.head.loss_module (exact KLDiscretLoss beta=10.0, label_softmax=True) to preserve C++ TRT score calibration."""
    return model.head.loss_module((pred_x.float(), pred_y.float()), (tx.float(), ty.float()), tw.float())


@torch.inference_mode()
def evaluate_model(model, loader: DataLoader, device: str, flip_test: bool = True) -> dict[str, Any]:
    """Evaluate model in full eval mode (with flip_test matching production inference) on validation crops."""
    model.eval()
    all_px_err, arms_px_err, wall_px_err, all_scores = [], [], [], []
    pck5_hits, pck10_hits, pck20_hits, total_vis = 0, 0, 0, 0
    by_src = defaultdict(lambda: {"px": [], "pck10_h": 0, "pck10_n": 0})
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        img = batch["img"].to(device, non_blocking=True)
        tx = batch["tx"].to(device, non_blocking=True)
        ty = batch["ty"].to(device, non_blocking=True)
        tw = batch["tw"].to(device, non_blocking=True)

        sx, sy = model.head(model.backbone(img))
        total_loss += float(simcc_kl_loss(model, sx, sy, tx, ty, tw).item())
        n_batches += 1

        if flip_test:
            img_f = torch.flip(img, dims=[3])
            sxf, syf = model.head(model.backbone(img_f))
            sxf = torch.flip(sxf[:, FLIP_INDICES, :], dims=[2])
            syf = syf[:, FLIP_INDICES, :]
            sx = 0.5 * (sx + sxf)
            sy = 0.5 * (sy + syf)

        max_x, idx_x = sx.max(dim=-1)
        max_y, idx_y = sy.max(dim=-1)
        # Exact SimCC score = 0.5 * (max_x + max_y) matching mmpose SimCCLabel.decode & C++ TRT postproc!
        scores_b = (0.5 * (max_x + max_y)).float().cpu().numpy()
        px = idx_x.float().cpu().numpy() / SIMCC_RATIO  # (B, 17) in 192x256
        py = idx_y.float().cpu().numpy() / SIMCC_RATIO
        pred_xy = np.stack([px, py], axis=-1)  # (B, 17, 2)

        gt_xy = batch["xy_t"].numpy()
        vis = batch["vis"].numpy() > 0.5
        scales = batch["scale"].numpy()
        resize_s = batch["resize_s"].numpy()
        orig_bh = batch["orig_bh"].numpy()
        orig_diag = batch["orig_diag"].numpy()
        sources = batch["source"]
        near_wall = batch["near_wall"].numpy()

        for bi in range(len(gt_xy)):
            vm = vis[bi]
            if not vm.any():
                continue
            ratio_to_canvas = (scales[bi, 0] / INPUT_W) / max(float(resize_s[bi]), 1e-6)
            dists_canvas = np.linalg.norm(pred_xy[bi] - gt_xy[bi], axis=1) * ratio_to_canvas
            d_vis = dists_canvas[vm]

            all_px_err.append(float(d_vis.mean()))
            all_scores.append(float(scores_b[bi][vm].mean()))
            if near_wall[bi]:
                wall_px_err.append(float(d_vis.mean()))

            arm_mask = vm.copy()
            am = np.zeros(17, dtype=bool); am[ARMS_IDX] = True
            arm_mask &= am
            if arm_mask.any():
                arms_px_err.append(float(dists_canvas[arm_mask].mean()))

            dg = max(float(orig_diag[bi]), 40.0)
            pck5_hits += int((d_vis <= 0.05 * dg).sum())
            pck10_hits += int((d_vis <= 0.10 * dg).sum())
            pck20_hits += int((d_vis <= 0.20 * dg).sum())
            total_vis += int(vm.sum())

            src = sources[bi]
            by_src[src]["px"].append(float(d_vis.mean()))
            by_src[src]["pck10_h"] += int((d_vis <= 0.10 * dg).sum())
            by_src[src]["pck10_n"] += int(vm.sum())

    per_source = {
        k: {
            "n": len(v["px"]),
            "mean_px": round(float(np.mean(v["px"])), 2),
            "pck10_diag_pct": round(100.0 * v["pck10_h"] / max(v["pck10_n"], 1), 2),
        }
        for k, v in sorted(by_src.items())
    }
    return {
        "val_loss": round(total_loss / max(n_batches, 1), 4),
        "mean_px": round(float(np.mean(all_px_err)), 2) if all_px_err else None,
        "median_px": round(float(np.median(all_px_err)), 2) if all_px_err else None,
        "arms_px": round(float(np.mean(arms_px_err)), 2) if arms_px_err else None,
        "wall_px": round(float(np.mean(wall_px_err)), 2) if wall_px_err else None,
        "mean_kpt_score": round(float(np.mean(all_scores)), 3) if all_scores else None,
        "pck5_diag_pct": round(100.0 * pck5_hits / max(total_vis, 1), 2),
        "pck10_diag_pct": round(100.0 * pck10_hits / max(total_vis, 1), 2),
        "pck20_diag_pct": round(100.0 * pck20_hits / max(total_vis, 1), 2),
        "n_swimmers": len(all_px_err),
        "per_source": per_source,
    }


def save_mmpose_checkpoint(path: Path, state_dict: dict[str, torch.Tensor], base_meta: dict[str, Any], extra_meta: dict[str, Any]) -> None:
    meta = copy.deepcopy(base_meta)
    meta.update(extra_meta)
    torch.save({"meta": meta, "state_dict": state_dict}, str(path))


def main():
    p = argparse.ArgumentParser(description="Train Plan C RTMPose-m student from SAM 3D Body Teacher COCO17 data")
    p.add_argument("--data-dir", required=True, type=Path, help="Teacher COCO dataset dir (annotations/ + images/)")
    p.add_argument("--pose-config", required=True, type=Path, help="configs/rtmpose-m_canvas-192x256.py")
    p.add_argument("--init-ckpt", required=True, type=Path, help="Warm-start checkpoint (planC_rtmpose_m_canvas.pth)")
    p.add_argument("--out-dir", required=True, type=Path, help="Training run output directory")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    set_seed(args.seed)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data_dir.resolve() / "crop_cache"

    # 1. Pre-cache padded crops for maximum GPU throughput
    train_recs = prepare_crop_cache(
        args.data_dir / "annotations/person_keypoints_train.json",
        args.data_dir / "images/train",
        cache_dir, "train",
    )
    val_recs = prepare_crop_cache(
        args.data_dir / "annotations/person_keypoints_val.json",
        args.data_dir / "images/val",
        cache_dir, "val",
    )
    print(f"[Data] train={len(train_recs)} crops | val={len(val_recs)} crops", flush=True)

    train_loader = DataLoader(
        SwimPoseCropDataset(train_recs, cache_dir, is_train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        SwimPoseCropDataset(val_recs, cache_dir, is_train=False),
        batch_size=args.batch_size, shuffle=False, num_workers=max(2, args.workers // 2),
        pin_memory=True, drop_last=False, persistent_workers=(args.workers > 0),
    )

    # 2. Build exact mmpose RTMPose-m from config & load base meta + weights
    from mmpose.apis import init_model
    raw_ckpt = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=False)
    base_meta = raw_ckpt.get("meta", {})

    model = init_model(str(args.pose_config), None, device=args.device)
    model.load_state_dict(raw_ckpt.get("state_dict", raw_ckpt), strict=True)
    # Revert SyncBN to regular BN for single-GPU training stability
    from mmengine.model.utils import revert_sync_batchnorm
    model = revert_sync_batchnorm(model).to(args.device)

    ema_model = copy.deepcopy(model).eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, float(step + 1) / max(warmup_steps, 1))
        progress = float(step - warmup_steps) / max(total_steps - warmup_steps, 1)
        min_ratio = args.min_lr / args.lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=False)  # Use native bf16 autocast on A800

    # Write run config
    run_cfg = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(args.data_dir),
        "init_ckpt": str(args.init_ckpt),
        "train_crops": len(train_recs),
        "val_crops": len(val_recs),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_epochs": args.warmup_epochs,
        "ema_decay": args.ema_decay,
        "gpu": torch.cuda.get_device_name(0),
        "selection_metric": "val_mean_px (lower is better) + tie-break pck10_diag_pct",
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_path = out_dir / "metrics.jsonl"
    status_path = out_dir / "status.json"

    def write_status(state: str, epoch: int, best_val: dict, latest_val: dict, eta_sec: float | None, speed_sps: float | None):
        payload = {
            "state": state,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "epoch": epoch,
            "total_epochs": args.epochs,
            "best_val": best_val,
            "latest_val": latest_val,
            "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
            "train_samples_per_sec": round(speed_sps, 1) if speed_sps is not None else None,
        }
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(status_path)

    # 3. Epoch 0 baseline evaluation BEFORE any gradient step!
    base_val = evaluate_model(model, val_loader, args.device, flip_test=True)
    print(
        f"[Epoch 00/{args.epochs} BASELINE] val_mean={base_val['mean_px']:.2f}px | arms={base_val['arms_px']:.2f}px | "
        f"wall={base_val['wall_px']}px | PCK@5={base_val['pck5_diag_pct']:.1f}% | PCK@10={base_val['pck10_diag_pct']:.1f}% | "
        f"per_src={base_val['per_source']}",
        flush=True,
    )
    with metrics_path.open("w", encoding="utf-8") as mf:
        mf.write(json.dumps({"epoch": 0, "phase": "baseline", "lr": args.lr, "val": base_val}, ensure_ascii=False) + "\n")

    best_score = float("inf")
    best_val = {"epoch": 0, **base_val}
    write_status("running", 0, best_val, base_val, None, None)

    t_train_start = time.perf_counter()
    epoch_times = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_steps = 0

        for batch in train_loader:
            img = batch["img"].to(args.device, non_blocking=True)
            tx = batch["tx"].to(args.device, non_blocking=True)
            ty = batch["ty"].to(args.device, non_blocking=True)
            tw = batch["tw"].to(args.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sx, sy = model.head(model.backbone(img))
                loss = simcc_kl_loss(model, sx, sy, tx, ty, tw)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            scheduler.step()

            # Update EMA weights
            with torch.no_grad():
                d = min(args.ema_decay, 1.0 - 1.0 / (epoch * len(train_loader) + n_steps + 10.0))
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)
                for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b_cur)

            running_loss += float(loss.item())
            n_steps += 1

        train_sec = time.perf_counter() - t_ep
        train_loss = running_loss / max(n_steps, 1)
        speed_sps = (n_steps * args.batch_size) / max(train_sec, 1e-6)
        cur_lr = optimizer.param_groups[0]["lr"]

        # Evaluate EMA model
        val_res = evaluate_model(ema_model, val_loader, args.device, flip_test=True)
        ep_total_sec = time.perf_counter() - t_ep
        epoch_times.append(ep_total_sec)
        avg_ep_sec = float(np.mean(epoch_times[-5:]))
        eta_sec = avg_ep_sec * (args.epochs - epoch)

        is_best = val_res["mean_px"] is not None and val_res["mean_px"] < best_score
        if is_best:
            best_score = val_res["mean_px"]
            best_val = {"epoch": epoch, **val_res}
            save_mmpose_checkpoint(
                out_dir / "best_planC_sam3d_teacher.pth",
                {k: v.cpu() for k, v in ema_model.state_dict().items()},
                base_meta,
                {"epoch": epoch, "teacher": "Official SAM 3D Body (DINOv3 Raw4K+SeamFallback+FieldCanvas)", "val_mean_px": best_score},
            )

        save_mmpose_checkpoint(
            out_dir / "latest_planC_sam3d_teacher.pth",
            {k: v.cpu() for k, v in ema_model.state_dict().items()},
            base_meta,
            {"epoch": epoch, "teacher": "Official SAM 3D Body", "val_mean_px": val_res["mean_px"]},
        )

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "lr": round(cur_lr, 7),
            "train_sec": round(train_sec, 1),
            "epoch_sec": round(ep_total_sec, 1),
            "samples_per_sec": round(speed_sps, 1),
            "eta_sec": round(eta_sec, 1),
            "is_best": is_best,
            "val": val_res,
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_status("running", epoch, best_val, val_res, eta_sec, speed_sps)

        star = " ★BEST" if is_best else ""
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] loss={train_loss:.4f} lr={cur_lr:.2e} | "
            f"val_mean={val_res['mean_px']:.2f}px arms={val_res['arms_px']:.2f}px wall={val_res['wall_px']}px "
            f"sc={val_res['mean_kpt_score']:.3f} PCK@5={val_res['pck5_diag_pct']:.1f}% PCK@10={val_res['pck10_diag_pct']:.1f}% | "
            f"{speed_sps:.0f} smp/s | ETA {eta_sec:.0f}s{star}",
            flush=True,
        )

    write_status("complete", args.epochs, best_val, val_res, 0.0, speed_sps)
    print(
        f"\n=== TRAINING COMPLETE in {(time.perf_counter() - t_train_start)/60:.1f} min ===\n"
        f"Baseline (Epoch 0): mean={base_val['mean_px']:.2f}px, arms={base_val['arms_px']:.2f}px, "
        f"wall={base_val['wall_px']}px, PCK@5={base_val['pck5_diag_pct']:.1f}%, PCK@10={base_val['pck10_diag_pct']:.1f}%\n"
        f"Best (Epoch {best_val['epoch']}): mean={best_val['mean_px']:.2f}px, arms={best_val['arms_px']:.2f}px, "
        f"wall={best_val['wall_px']}px, PCK@5={best_val['pck5_diag_pct']:.1f}%, PCK@10={best_val['pck10_diag_pct']:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
