#!/usr/bin/env python3
"""Fixed 3x1 overlapping tile slicer for panoramic 2560x1076 swimmer images.

Slices all unlabeled images listed in <dataset_root>/manifest.json into 3 horizontal
overlapping tiles (Left / Center / Right, overlap_x=180px -> ~973x1076 each) and
records tile manifests in <dataset_root>/tiles_3x1/tile_manifests.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2


def to_wsl_path(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}/{s[3:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


JPG_PARAMS = [
    cv2.IMWRITE_JPEG_QUALITY, 92,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
]


def slice_one(args_tuple):
    uid, img_path, tile_dir, cols, rows, ox, oy, repo_root = args_tuple
    im = cv2.imread(str(img_path))
    if im is None:
        raise RuntimeError(f"Cannot read image: {img_path}")
    h, w = im.shape[:2]
    tile_dir.mkdir(parents=True, exist_ok=True)
    sx = (w - ox) / cols
    sy = (h - oy) / rows
    tiles = []
    for r in range(rows):
        y1 = int(round(r * sy))
        y2 = h if r == rows - 1 else int(round((r + 1) * sy + oy))
        for c in range(cols):
            x1 = int(round(c * sx))
            x2 = w if c == cols - 1 else int(round((c + 1) * sx + ox))
            tid = f"r{r}_c{c}"
            fp = tile_dir / f"{tid}.jpg"
            if not fp.is_file():
                cv2.imwrite(str(fp), im[y1:y2, x1:x2], JPG_PARAMS)
            tiles.append({
                "tile_id": tid, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "w": x2 - x1, "h": y2 - y1, "wsl_path": to_wsl_path(fp),
            })
    return uid, {"image_wh": [w, h], "tiles": tiles}


def main() -> int:
    p = argparse.ArgumentParser(description="Slice panoramic images into overlapping tiles for duagy labeling")
    p.add_argument("--dataset-root", default="data/swim_5k_dataset")
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--rows", type=int, default=1)
    p.add_argument("--overlap-x", type=int, default=180)
    p.add_argument("--overlap-y", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    repo_root = Path.cwd().resolve()
    ds = Path(args.dataset_root)
    manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    tiles_root = ds / f"tiles_{args.cols}x{args.rows}"
    tiles_root.mkdir(parents=True, exist_ok=True)
    tm_path = tiles_root / "tile_manifests.json"
    existing = json.loads(tm_path.read_text(encoding="utf-8")) if tm_path.is_file() else {}
    done_lbl_dir = ds / "labels_duagy" / "json"

    jobs = []
    for uid, rec in sorted(manifest["records"].items()):
        # Skip already-labeled images
        if (done_lbl_dir / f"{uid}.json").is_file():
            continue
        if uid in existing and all((tiles_root / uid / f"{t['tile_id']}.jpg").is_file() for t in existing[uid]["tiles"]):
            continue
        jobs.append((uid, ds / rec["rel_image"], tiles_root / uid, args.cols, args.rows, args.overlap_x, args.overlap_y, repo_root))

    t0 = time.perf_counter()
    print(f"[slice] {len(jobs)} images to slice into {args.cols}x{args.rows} tiles (existing={len(existing)})...", flush=True)
    if jobs:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for idx, (uid, meta) in enumerate(ex.map(slice_one, jobs), 1):
                existing[uid] = meta
                if idx % 250 == 0 or idx == len(jobs):
                    print(f"  [slice] {idx}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    tmp = tm_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    tmp.replace(tm_path)
    print(f"[slice] Saved {len(existing)} tile manifests to {tm_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
