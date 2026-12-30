#!/usr/bin/env python3
"""Fixed, resumable, concurrent duagy (no-proxy) swimmer bounding-box labeling pipeline.

Features:
  - Runs pure Linux `duagy --upstream-proxy off` subprocesses with all proxy env vars stripped
  - Batches N panoramic images (default 4 images x 3x1 tiles = 12 tiles) per worker call to
    amortize system prompt tokens and maximize prompt-cache hits
  - Merges cross-tile overlapping boxes cleanly (preferring unclipped complete detections)
  - Writes per-image atomic JSON + standard YOLO `.txt` labels
  - Cleans up each image's temporary tile JPGs immediately after verified labeling
  - Records exact per-batch token usage (input, output, thinking, cache_read, total) & latency
    into `token_usage.jsonl` and live `token_summary.json`
  - 100% resumable: restarts automatically skip already-labeled images and retry failed/missing ones
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple


PROMPT_HEADER = (
    "You are a precision swimming-pool swimmer bounding-box annotator.\n"
    "Read ALL listed overhead swimming pool images in parallel using read_file (do NOT run any shell command or write any files).\n"
    "For EACH image, detect EVERY visible human swimmer in the water:\n"
    "- Include swimmers resting/clinging/turning at the left and right pool walls, upright treaders, partially submerged or splashing swimmers, and split close head-to-toe swimmers into separate boxes.\n"
    "- Exclude lane lines, lane buoys, pool-bottom black T-marks, glare/reflections, and people walking outside the water.\n"
    "- Use exact [ymin, xmin, ymax, xmax] integer coordinates normalized to 0..1000 relative to that image.\n\n"
    "Images:\n"
)

PROMPT_FOOTER = (
    "\n\nReturn ONLY a valid raw JSON object (no markdown fences, no commentary) mapping each exact key string "
    "to a list of [ymin, xmin, ymax, xmax] boxes, e.g.:\n"
    '{"key1": [[120, 45, 195, 130]], "key2": []}'
)


def _iou_contain(a: List[float], b: List[float]) -> Tuple[float, float]:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(aa + bb - inter, 1e-6), inter / min(aa, bb)


def merge_tile_boxes(meta: dict, tile_preds: Dict[str, List[List[float]]], edge_margin: int = 8) -> List[List[float]]:
    W, H = meta["image_wh"]
    tmap = {t["tile_id"]: t for t in meta["tiles"]}
    cands = []
    for tid, boxes in tile_preds.items():
        t = tmap.get(tid)
        if not t or not isinstance(boxes, list):
            continue
        tw, th = t["w"], t["h"]
        for raw in boxes:
            if not isinstance(raw, (list, tuple)) or len(raw) < 4:
                continue
            try:
                ymin, xmin, ymax, xmax = map(float, raw[:4])
            except (TypeError, ValueError):
                continue
            ymin, ymax = max(0.0, min(1000.0, ymin)), max(0.0, min(1000.0, ymax))
            xmin, xmax = max(0.0, min(1000.0, xmin)), max(0.0, min(1000.0, xmax))
            lx1, ly1, lx2, ly2 = xmin / 1000.0 * tw, ymin / 1000.0 * th, xmax / 1000.0 * tw, ymax / 1000.0 * th
            if lx2 <= lx1 + 3 or ly2 <= ly1 + 3:
                continue
            clipped = (
                (t["x1"] > 0 and lx1 <= edge_margin) or (t["x2"] < W and lx2 >= tw - edge_margin)
                or (t["y1"] > 0 and ly1 <= edge_margin) or (t["y2"] < H and ly2 >= th - edge_margin)
            )
            gx1, gy1, gx2, gy2 = t["x1"] + lx1, t["y1"] + ly1, t["x1"] + lx2, t["y1"] + ly2
            area = (gx2 - gx1) * (gy2 - gy1)
            # Guard against degenerate gigantic full-frame or tiny 1-pixel hallucination boxes
            if area < 350.0 or (gx2 - gx1) > W * 0.35 or (gy2 - gy1) > H * 0.45:
                continue
            cands.append({"xyxy": [gx1, gy1, gx2, gy2], "area": area, "clipped": clipped})

    cands.sort(key=lambda c: (not c["clipped"], c["area"]), reverse=True)
    clusters: List[List[dict]] = []
    for c in cands:
        placed = False
        for cl in clusters:
            iou, cont = _iou_contain(c["xyxy"], cl[0]["xyxy"])
            if iou >= 0.35 or cont >= 0.65:
                cl.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])

    merged = []
    for cl in clusters:
        uncl = [c for c in cl if not c["clipped"]]
        if len(uncl) >= 2:
            xyxy = [round(sum(c["xyxy"][k] for c in uncl) / len(uncl), 1) for k in range(4)]
        elif len(uncl) == 1:
            xyxy = [round(v, 1) for v in uncl[0]["xyxy"]]
        else:
            xyxy = [
                round(min(c["xyxy"][0] for c in cl), 1),
                round(min(c["xyxy"][1] for c in cl), 1),
                round(max(c["xyxy"][2] for c in cl), 1),
                round(max(c["xyxy"][3] for c in cl), 1),
            ]
        merged.append(xyxy)
    return merged


def write_yolo_txt(path: Path, boxes: List[List[float]], w: int, h: int) -> None:
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1 = max(0.0, min(float(w), x1))
        y1 = max(0.0, min(float(h), y1))
        x2 = max(0.0, min(float(w), x2))
        y2 = max(0.0, min(float(h), y2))
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            continue
        cx, cy = (x1 + x2) * 0.5 / w, (y1 + y2) * 0.5 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp.replace(path)


def invoke_duagy(model: str, effort: str, tile_items: List[Tuple[str, str, str]], timeout_s: int = 300) -> Tuple[dict, dict, float, str]:
    listing = "\n".join(f'- key="{uid}__{tid}" path="{p}"' for uid, tid, p in tile_items)
    prompt = PROMPT_HEADER + listing + PROMPT_FOOTER
    env = {k: v for k, v in os.environ.items()
           if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
    cmd = [
        "duagy", "--upstream-proxy", "off", "--",
        "--model", model,
        "--effort", effort,
        "--disable-slash-commands",
        "--dangerously-skip-permissions",
        "--output-format", "json",
        f"--print={prompt}",
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"duagy exit {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
    lines = [ln for ln in p.stdout.strip().splitlines() if ln.strip()]
    outer = json.loads(lines[-1])
    if outer.get("status") != "SUCCESS":
        raise RuntimeError(f"duagy status={outer.get('status')}: {str(outer)[:300]}")
    usage = outer.get("usage", {})
    resp = outer.get("response", "").strip()
    m = re.search(r"\{[\s\S]*\}", resp)
    if not m:
        raise RuntimeError(f"Missing JSON in duagy response: {resp[:250]}")
    parsed = json.loads(m.group(0))
    if not isinstance(parsed, dict):
        raise RuntimeError("Parsed JSON is not a dict")
    return parsed, usage, dt, outer.get("conversation_id", "")


def main() -> int:
    p = argparse.ArgumentParser(description="Fixed concurrent duagy (no-proxy) panoramic labeling pipeline")
    p.add_argument("--dataset-root", default="data/swim_5k_dataset")
    p.add_argument("--grid", default="3x1")
    p.add_argument("--model", default="gemini-4-neon-low")
    p.add_argument("--effort", default="low")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--sources", default="all", help="Comma-separated source filter (e.g. legacy174,s0730 or all)")
    p.add_argument("--max-images", type=int, default=0, help="0 = all pending images")
    p.add_argument("--keep-tiles", action="store_true", help="Do not delete temp tile JPGs after verified save")
    p.add_argument("--retries", type=int, default=3)
    args = p.parse_args()

    ds = Path(args.dataset_root)
    manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    tiles_root = ds / f"tiles_{args.grid}"
    tile_manifests = json.loads((tiles_root / "tile_manifests.json").read_text(encoding="utf-8"))
    out_json_dir = ds / "labels_duagy" / "json"
    out_yolo_dir = ds / "labels_duagy" / "yolo"
    out_json_dir.mkdir(parents=True, exist_ok=True)
    out_yolo_dir.mkdir(parents=True, exist_ok=True)
    tok_log_path = ds / "token_usage.jsonl"
    tok_sum_path = ds / "token_summary.json"

    src_filter = None if args.sources == "all" else set(s.strip() for s in args.sources.split(",") if s.strip())
    pending = []
    already = 0
    for uid, rec in sorted(manifest["records"].items()):
        if src_filter and rec["source"] not in src_filter:
            continue
        if (out_json_dir / f"{uid}.json").is_file() and (out_yolo_dir / f"{uid}.txt").is_file():
            already += 1
            continue
        if uid not in tile_manifests:
            continue
        pending.append(uid)

    if args.max_images > 0:
        pending = pending[:args.max_images]

    print(f"[labeler] model={args.model} effort={args.effort} grid={args.grid} batch={args.batch_size} workers={args.workers}", flush=True)
    print(f"[labeler] already_done={already} | pending={len(pending)}", flush=True)
    if not pending:
        return 0

    batches = [pending[i:i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
    lock = threading.Lock()
    stats = {
        "done_imgs": 0, "failed_imgs": 0, "done_batches": 0, "total_boxes": 0,
        "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0, "total_tokens": 0,
        "duagy_calls": 0, "retries_used": 0,
    }
    t_start = time.perf_counter()

    def process_batch(b_idx: int, uids: List[str]) -> List[str]:
        """Process a batch of UIDs; returns any UIDs that still failed after batch retries."""
        remaining = list(uids)
        for attempt in range(1, args.retries + 1):
            if not remaining:
                break
            tile_items = []
            for uid in remaining:
                for t in tile_manifests[uid]["tiles"]:
                    tile_items.append((uid, t["tile_id"], t["wsl_path"]))
            try:
                parsed, usage, dt, conv_id = invoke_duagy(args.model, args.effort, tile_items, timeout_s=300)
                log_entry = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "batch_idx": b_idx, "attempt": attempt, "n_imgs": len(remaining),
                    "uids": remaining, "model": args.model, "grid": args.grid,
                    "conv_id": conv_id, "sec": round(dt, 2), "usage": usage,
                }
                succeeded = []
                still_missing = []
                for uid in remaining:
                    meta = tile_manifests[uid]
                    keys_ok = all(f"{uid}__{t['tile_id']}" in parsed for t in meta["tiles"])
                    if not keys_ok:
                        still_missing.append(uid)
                        continue
                    tp = {t["tile_id"]: parsed[f"{uid}__{t['tile_id']}"] for t in meta["tiles"]}
                    merged = merge_tile_boxes(meta, tp)
                    W, H = meta["image_wh"]
                    # Suspicious zero-detection guard when live recorder saw >=5 swimmers (retry once)
                    rec = manifest["records"][uid]
                    live_n = rec.get("live_n_real")
                    if attempt == 1 and len(merged) == 0 and (live_n is not None and live_n >= 5):
                        still_missing.append(uid)
                        continue
                    out_obj = {
                        "uid": uid, "source": rec["source"], "sub_source": rec.get("sub_source"),
                        "frame_idx": rec.get("frame_idx"), "reason": rec.get("reason"),
                        "wh": [W, H], "model": args.model, "grid": args.grid,
                        "n_boxes": len(merged), "boxes": merged, "raw_tiles": tp,
                    }
                    jp = out_json_dir / f"{uid}.json"
                    jtmp = jp.with_suffix(".tmp")
                    jtmp.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")
                    jtmp.replace(jp)
                    write_yolo_txt(out_yolo_dir / f"{uid}.txt", merged, W, H)
                    if not args.keep_tiles:
                        shutil.rmtree(tiles_root / uid, ignore_errors=True)
                    succeeded.append((uid, len(merged)))

                with lock:
                    with tok_log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
                    stats["duagy_calls"] += 1
                    stats["input_tokens"] += int(usage.get("input_tokens", 0))
                    stats["output_tokens"] += int(usage.get("output_tokens", 0))
                    stats["thinking_tokens"] += int(usage.get("thinking_tokens", 0))
                    stats["cache_read_tokens"] += int(usage.get("cache_read_tokens", 0))
                    stats["total_tokens"] += int(usage.get("total_tokens", 0))
                    stats["done_imgs"] += len(succeeded)
                    stats["total_boxes"] += sum(nb for _, nb in succeeded)
                    if attempt > 1:
                        stats["retries_used"] += 1
                remaining = still_missing
            except Exception as exc:
                with lock:
                    stats["retries_used"] += 1
                print(f"  [warn] batch {b_idx} attempt {attempt}/{args.retries} failed ({len(remaining)} imgs): {str(exc)[:180]}", flush=True)
                time.sleep(min(20, 4 * attempt))

        with lock:
            stats["done_batches"] += 1
            stats["failed_imgs"] += len(remaining)
            if stats["done_batches"] % 10 == 0 or stats["done_batches"] == len(batches):
                elapsed = time.perf_counter() - t_start
                rate = stats["done_imgs"] / max(elapsed / 60.0, 1e-6)
                tpi = stats["total_tokens"] / max(stats["done_imgs"], 1)
                eta_m = (len(pending) - stats["done_imgs"] - stats["failed_imgs"]) / max(rate, 1e-6)
                print(
                    f"[progress] {stats['done_imgs']}/{len(pending)} done (fail={stats['failed_imgs']}) | "
                    f"avg_boxes={stats['total_boxes']/max(stats['done_imgs'],1):.1f} | "
                    f"{rate:.1f} img/min (ETA {eta_m:.1f}m) | "
                    f"tokens={stats['total_tokens']/1e6:.2f}M ({tpi:.0f}/img, cache={stats['cache_read_tokens']/1e6:.2f}M)",
                    flush=True,
                )
                save_token_summary(tok_log_path, tok_sum_path, out_json_dir)
        return remaining

    all_failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_batch, i, b) for i, b in enumerate(batches)]
        for f in as_completed(futs):
            all_failed.extend(f.result())

    # Single-image fallback pass for any stubborn failed UIDs
    if all_failed:
        print(f"[fallback] Retrying {len(all_failed)} failed images individually...", flush=True)
        still_bad = []
        for idx, uid in enumerate(all_failed):
            rem = process_batch(90000 + idx, [uid])
            still_bad.extend(rem)
        all_failed = still_bad

    summary = save_token_summary(tok_log_path, tok_sum_path, out_json_dir)
    print("[done] Run summary:", json.dumps(summary, ensure_ascii=False), flush=True)
    if all_failed:
        print(f"[warn] Still failed {len(all_failed)} UIDs: {all_failed[:20]}", flush=True)
        return 2
    return 0


def save_token_summary(tok_log_path: Path, tok_sum_path: Path, out_json_dir: Path) -> dict:
    """Aggregate exact lifetime token usage across ALL runs from token_usage.jsonl."""
    agg = {
        "total_calls": 0, "total_sec_worker_sum": 0.0,
        "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0,
        "cache_read_tokens": 0, "total_tokens": 0,
        "by_model": {},
    }
    if tok_log_path.is_file():
        with tok_log_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                u = row.get("usage", {})
                agg["total_calls"] += 1
                agg["total_sec_worker_sum"] += float(row.get("sec", 0.0))
                for k in ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens"):
                    agg[k] += int(u.get(k, 0))
                m = row.get("model", "unknown")
                bm = agg["by_model"].setdefault(m, {"calls": 0, "total_tokens": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0})
                bm["calls"] += 1
                for k in ("total_tokens", "input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens"):
                    bm[k] += int(u.get(k, 0))
    n_labeled = len(list(out_json_dir.glob("*.json"))) if out_json_dir.is_dir() else 0
    agg["labeled_images_total"] = n_labeled
    agg["avg_total_tokens_per_labeled_img"] = round(agg["total_tokens"] / max(n_labeled, 1), 1)
    agg["avg_input_tokens_per_labeled_img"] = round(agg["input_tokens"] / max(n_labeled, 1), 1)
    agg["avg_output_tokens_per_labeled_img"] = round(agg["output_tokens"] / max(n_labeled, 1), 1)
    agg["avg_thinking_tokens_per_labeled_img"] = round(agg["thinking_tokens"] / max(n_labeled, 1), 1)
    agg["avg_cache_read_tokens_per_labeled_img"] = round(agg["cache_read_tokens"] / max(n_labeled, 1), 1)
    agg["total_sec_worker_sum"] = round(agg["total_sec_worker_sum"], 1)
    tmp = tok_sum_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(tok_sum_path)
    return agg


if __name__ == "__main__":
    sys.exit(main())
