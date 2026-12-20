#!/usr/bin/env python3
"""SAM 3 as detector and tracker on the WildLIFT tracking sequences (text prompt only, no boxes given).

  python run_sam3_tracks.py --bundle /storage2/.../wildlife27_bundle --out_dir /storage2/.../wildlife27_sam3 \
      --ckpt .../sam3.pt

Same SAM 3 use as in WildBox and the WildDepth mask run (run_sam3_masks.py): video predictor, one session per
sequence, the species prompt on frame 0, one propagation in both directions.
Output per sequence, <out_dir>/<animal>/<seq>/:
  pred.txt     MOT format, one line per object and frame: frame (1-based), id, x, y, w, h, score, -1, -1, -1.
               Box = extent of the object's mask, in the coordinates of the ground truth (--gt_size, 512x288),
               with w = xmax - xmin and h = ymax - ymin as in WildLIFT's eval_tracking.load_pred.
  labels.npz   labels uint8 (S, H, W) at frame size, obj_ids, frames  (for looking at the masks)
  run.json     prompt, objects, seconds, peak GPU memory
Resumable: sequences with a run.json are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wdcommon import gpu_budget_gb  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sam3_repo", default="/storage3/3DOM/vshukla/sam3")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--gt_size", type=int, nargs=2, default=[512, 288], help="width height of the ground-truth coordinates")
    ap.add_argument("--only", nargs="*", default=[], help="<animal>/<seq> names; default: all")
    ap.add_argument("--gpu_mem_gb", type=float, default=0.0)
    a = ap.parse_args()

    bundle = Path(a.bundle)
    seqs = json.loads((bundle / "sequences.json").read_text())
    if a.only:
        seqs = [s for s in seqs if s["key"] in a.only]
        if len(seqs) != len(a.only):
            sys.exit(f"unknown sequence in --only; known: {[s['key'] for s in json.loads((bundle / 'sequences.json').read_text())]}")

    import torch
    from PIL import Image
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget_gb, source = gpu_budget_gb(a.gpu_mem_gb)
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget_gb / total_gb), 0)
    print(f"{torch.cuda.get_device_name(0)} {total_gb:.1f} GB; capped at {budget_gb:.1f} GB ({source})", flush=True)
    sys.path.insert(0, a.sam3_repo)
    from sam3.model_builder import build_sam3_video_predictor
    if a.ckpt and not Path(a.ckpt).is_file():
        sys.exit(f"checkpoint not found: {a.ckpt}")
    kw = {"checkpoint_path": a.ckpt} if a.ckpt else {}
    predictor = build_sam3_video_predictor(gpus_to_use=list(range(torch.cuda.device_count())), **kw)

    done = 0
    try:
        for s in seqs:
            out = Path(a.out_dir) / s["key"]
            if (out / "run.json").is_file():
                continue
            img_dir = bundle / s["key"] / "images"
            names = s["frames"]
            with Image.open(img_dir / f"{names[0]}.jpg") as im:
                W, H = im.size
            sx, sy = a.gt_size[0] / W, a.gt_size[1] / H
            labels = np.zeros((len(names), H, W), np.uint8)
            key, lines = {}, []
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            with tempfile.TemporaryDirectory(prefix="sam3_wl_") as tmp:
                for i, n in enumerate(names):
                    os.symlink(os.path.abspath(img_dir / f"{n}.jpg"), os.path.join(tmp, f"{i:06d}.jpg"))
                sid = predictor.handle_request(request=dict(
                    type="start_session", resource_path=tmp,
                    offload_video_to_cpu=False, offload_state_to_cpu=False))["session_id"]
                predictor.handle_request(request=dict(
                    type="add_prompt", session_id=sid, frame_index=0, text=s["prompt"]))
                for resp in predictor.handle_stream_request(request=dict(
                        type="propagate_in_video", session_id=sid, propagation_direction="both")):
                    fi, o = resp["frame_index"], resp["outputs"]
                    ids, masks = o.get("out_obj_ids"), o.get("out_binary_masks")
                    if ids is None or masks is None or len(ids) == 0:
                        continue
                    masks = masks.cpu().numpy() if hasattr(masks, "cpu") else np.asarray(masks)
                    probs = o.get("out_probs")
                    probs = probs.cpu().numpy() if hasattr(probs, "cpu") else probs
                    for j, (oid, m) in enumerate(zip(ids, masks)):
                        oid = int(oid.item()) if hasattr(oid, "item") else int(oid)
                        m = np.asarray(m).reshape(m.shape[-2:]).astype(bool)
                        if m.shape != (H, W):
                            sys.exit(f"mask shape {m.shape} differs from the frame {(H, W)}")
                        if not m.any():
                            continue
                        if oid not in key:
                            if len(key) >= 255:
                                continue
                            key[oid] = len(key) + 1
                        labels[fi][m] = key[oid]
                        ys, xs = np.where(m)
                        score = float(np.ravel(probs[j])[0]) if probs is not None and j < len(probs) else 1.0
                        lines.append((fi + 1, key[oid], xs.min() * sx, ys.min() * sy,
                                      (xs.max() - xs.min()) * sx, (ys.max() - ys.min()) * sy, score))
                predictor.handle_request(request=dict(type="close_session", session_id=sid))
            secs = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30
            out.mkdir(parents=True, exist_ok=True)
            lines.sort()
            (out / "pred.txt").write_text("".join(
                f"{f},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{sc:.4f},-1,-1,-1\n" for f, i, x, y, w, h, sc in lines))
            np.savez_compressed(out / "labels.npz", labels=labels,
                                obj_ids=np.array(sorted(key, key=key.get), int), frames=np.array(names))
            (out / "run.json").write_text(json.dumps({
                "key": s["key"], "prompt": s["prompt"], "frames": len(names), "objects": len(key),
                "boxes": len(lines), "seconds": secs, "peak_gb": peak, "frame_size": [W, H], "gt_size": a.gt_size}))
            done += 1
            print(f"  {s['key']:<26s} prompt {s['prompt']!r:<13} {len(names):3d} fr  objects {len(key):2d}  "
                  f"boxes {len(lines):4d}  {secs:5.0f}s  peak {peak:.1f} GB", flush=True)
    finally:
        predictor.shutdown()
    print(f"done: {done} new sequences")


if __name__ == "__main__":
    main()
