#!/usr/bin/env python3
"""Audit integrity, label distribution, and exact duagy token spend for the 5,000-image dataset."""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import cv2


def main() -> int:
    p = argparse.ArgumentParser(description="Audit 5k labeled swimmer dataset and token costs")
    p.add_argument("--dataset-root", default="data/swim_5k_dataset")
    p.add_argument("--spot-check-dir", default="data/swim_5k_dataset/spot_check_vis")
    p.add_argument("--n-vis-per-source", type=int, default=3)
    args = p.parse_args()

    ds = Path(args.dataset_root)
    manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    recs = manifest["records"]
    img_dir = ds / "images"
    json_dir = ds / "labels_duagy" / "json"
    yolo_dir = ds / "labels_duagy" / "yolo"

    by_src = collections.defaultdict(lambda: {
        "images": 0, "labeled": 0, "missing_img": 0, "missing_lbl": 0,
        "boxes": 0, "wall_boxes": 0, "mid_boxes": 0, "zero_box_imgs": 0,
        "min_boxes": 10**9, "max_boxes": 0, "reasons": collections.Counter(),
    })

    valid_uids_by_src = collections.defaultdict(list)
    for uid, rec in sorted(recs.items()):
        src = rec["source"]
        st = by_src[src]
        st["images"] += 1
        st["reasons"][rec.get("reason", "unknown")] += 1
        ip = img_dir / f"{uid}.jpg"
        jp = json_dir / f"{uid}.json"
        yp = yolo_dir / f"{uid}.txt"
        if not ip.is_file() or ip.stat().st_size < 10_000:
            st["missing_img"] += 1
        if not (jp.is_file() and yp.is_file()):
            st["missing_lbl"] += 1
            continue
        obj = json.loads(jp.read_text(encoding="utf-8"))
        boxes = obj.get("boxes", [])
        W = float(obj.get("wh", [2560, 1076])[0])
        nb = len(boxes)
        st["labeled"] += 1
        st["boxes"] += nb
        st["min_boxes"] = min(st["min_boxes"], nb)
        st["max_boxes"] = max(st["max_boxes"], nb)
        if nb == 0:
            st["zero_box_imgs"] += 1
        for x1, y1, x2, y2 in boxes:
            cx = (x1 + x2) * 0.5 / W
            if cx < 0.08 or cx > 0.92:
                st["wall_boxes"] += 1
            else:
                st["mid_boxes"] += 1
        valid_uids_by_src[src].append(uid)

    # Exact token aggregation from token_usage.jsonl
    tok_log = ds / "token_usage.jsonl"
    tok = {
        "total_calls": 0, "retry_calls": 0, "worker_sec_sum": 0.0,
        "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0,
        "cache_read_tokens": 0, "total_tokens": 0,
        "by_source_est": {},
    }
    src_tok = collections.defaultdict(lambda: {"calls": 0, "imgs": 0, "total_tokens": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0})
    if tok_log.is_file():
        with tok_log.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                u = row.get("usage", {})
                tok["total_calls"] += 1
                if int(row.get("attempt", 1)) > 1:
                    tok["retry_calls"] += 1
                tok["worker_sec_sum"] += float(row.get("sec", 0.0))
                for k in ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens"):
                    tok[k] += int(u.get(k, 0))
                uids = row.get("uids", [])
                if uids:
                    first_src = recs.get(uids[0], {}).get("source", "unknown")
                    st = src_tok[first_src]
                    st["calls"] += 1
                    st["imgs"] += len(uids)
                    for k in ("total_tokens", "input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens"):
                        st[k] += int(u.get(k, 0))

    total_labeled = sum(s["labeled"] for s in by_src.values())
    total_boxes = sum(s["boxes"] for s in by_src.values())
    tok["worker_sec_sum"] = round(tok["worker_sec_sum"], 1)
    tok["avg_total_tokens_per_img"] = round(tok["total_tokens"] / max(total_labeled, 1), 1)
    tok["avg_input_tokens_per_img"] = round(tok["input_tokens"] / max(total_labeled, 1), 1)
    tok["avg_output_tokens_per_img"] = round(tok["output_tokens"] / max(total_labeled, 1), 1)
    tok["avg_thinking_tokens_per_img"] = round(tok["thinking_tokens"] / max(total_labeled, 1), 1)
    tok["avg_cache_read_tokens_per_img"] = round(tok["cache_read_tokens"] / max(total_labeled, 1), 1)
    tok["by_source_est"] = dict(src_tok)

    # Render random visual spot-checks per source
    vis_dir = Path(args.spot_check_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    spot_files = []
    for src, uids in sorted(valid_uids_by_src.items()):
        sample = rng.sample(uids, min(args.n_vis_per_source, len(uids)))
        for uid in sample:
            im = cv2.imread(str(img_dir / f"{uid}.jpg"))
            if im is None:
                continue
            h, w = im.shape[:2]
            for k, line in enumerate((yolo_dir / f"{uid}.txt").read_text(encoding="utf-8").splitlines(), 1):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                _, cx, cy, bw, bh = map(float, parts[:5])
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(im, str(k), (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            out_vis = vis_dir / f"{uid}.jpg"
            cv2.imwrite(str(out_vis), cv2.resize(im, (1600, 672)), [cv2.IMWRITE_JPEG_QUALITY, 90])
            spot_files.append(str(out_vis))

    clean_by_src = {}
    for src, st in by_src.items():
        d = dict(st)
        d["reasons"] = dict(st["reasons"])
        d["avg_boxes_per_img"] = round(st["boxes"] / max(st["labeled"], 1), 2)
        if d["min_boxes"] == 10**9:
            d["min_boxes"] = 0
        clean_by_src[src] = d

    report = {
        "total_registered": len(recs),
        "total_labeled": total_labeled,
        "total_boxes": total_boxes,
        "avg_boxes_per_img": round(total_boxes / max(total_labeled, 1), 2),
        "by_source": clean_by_src,
        "token_usage": tok,
        "spot_check_files": spot_files,
    }
    (ds / "audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
