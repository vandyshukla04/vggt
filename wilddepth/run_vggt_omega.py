#!/usr/bin/env python3
"""VGGT-Omega runner: one prediction file per clip, in the common format (see wdcommon.py).

  python run_vggt_omega.py --repo /storage2/.../repos/vggt-omega \
      --ckpt /storage2/.../checkpoints/vggt_omega/vggt_omega_1b_416_reproduce.pt --clips clips/*.json

Uses the benchmark checkpoint with the preprocessing its authors prescribe for it (reproduction.md):
load_and_preprocess_images(..., image_resolution=416), mode "balanced", patch 16. A 1920x1080 frame
becomes 560x320 (resize only, no crop). Resumable; GPU allocations capped at what the slurm job
reserved, minus 1 GB.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wdcommon import gpu_budget_gb, load_clips, pred_path  # noqa: E402

METHOD = "vggt_omega"
METRIC = False          # depth is predicted up to scale


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="vggt-omega repository root")
    ap.add_argument("--ckpt", required=True, help="vggt_omega_1b_416_reproduce.pt")
    ap.add_argument("--image_resolution", type=int, default=416, help="416 for the reproduction checkpoint, 512 for 1B-512")
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--gpu_mem_gb", type=float, default=0.0,
                    help="GPU memory reserved for this job; default: read the shards from slurm")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--weights", default="fp32", choices=["fp32", "half"],
                    help="half casts the aggregator weights to the autocast dtype (small GPUs only)")
    a = ap.parse_args()

    import torch
    sys.path.insert(0, a.repo)
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils import load_fn as LF

    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget_gb, source = gpu_budget_gb(a.gpu_mem_gb)
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget_gb / total_gb), 0)
    print(f"{torch.cuda.get_device_name(0)} {total_gb:.1f} GB; capped at {budget_gb:.1f} GB ({source})", flush=True)

    model = VGGTOmega()
    if a.ckpt == "RANDOM":                      # code-path tests only: no weights
        print("WARNING: random weights (test mode)", flush=True)
    else:
        state = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=False)
        state = state.get("model", state) if isinstance(state, dict) else state
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"checkpoint: {len(state)} tensors, {len(missing)} missing, {len(unexpected)} unexpected", flush=True)
        if any(k.startswith(("aggregator", "dense_head")) for k in missing):
            sys.exit("checkpoint does not cover the aggregator/dense head: " + str(missing[:5]))
    model.camera_head = None                    # depth only
    if a.weights == "half":
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model.aggregator = model.aggregator.to(amp)
    model = model.cuda().eval()

    done = 0
    for cpath in a.clips:
        C = load_clips(cpath)
        root, release = C["root"], C["release"]
        for clip in C["clips"]:
            out = pred_path(a.preds_dir, METHOD, release, clip["id"])
            if out.is_file():
                continue
            if a.limit and done >= a.limit:
                return
            W, H = clip["image_size"]
            if not 0.5 <= H / W <= 2.0:
                sys.exit(f"{clip['id']}: aspect ratio {H / W:.2f} would be centre-cropped by the loader; not handled")
            th, tw = LF._balanced_target_shape(H / W, a.image_resolution, 16)
            geom = np.array([tw / W, th / H, 0.0, 0.0], dtype=np.float32)

            t0 = time.time()
            imgs = LF.load_and_preprocess_images([str(root / f["rgb"]) for f in clip["frames"]],
                                                 image_resolution=a.image_resolution).cuda()
            load_s = time.time() - t0
            assert tuple(imgs.shape[-2:]) == (th, tw), (imgs.shape, th, tw)

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            try:
                with torch.inference_mode():
                    pr = model(imgs)
            except torch.cuda.OutOfMemoryError:
                sys.exit(f"out of memory within the {budget_gb:.1f} GB cap on {clip['id']} "
                         f"({clip['n_frames']} frames); request more shards. Other jobs unaffected.")
            torch.cuda.synchronize()
            forward_s = time.time() - t0
            peak_gb = torch.cuda.max_memory_allocated() / 2**30

            depth = pr["depth"][0].float()
            if depth.ndim == 4:                 # (S, h, w, 1)
                depth = depth[..., 0]
            conf = pr["depth_conf"][0].float()
            if conf.ndim == 4:
                conf = conf[..., 0]
            assert tuple(depth.shape) == (clip["n_frames"], th, tw), depth.shape
            depth = depth.cpu().numpy().astype(np.float16)
            conf = conf.cpu().numpy().astype(np.float16)
            del pr, imgs
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, depth=depth, conf=conf, geom=geom,
                     frames=np.array([f["stem"] for f in clip["frames"]]),
                     metric=METRIC, forward_s=forward_s, load_s=load_s, peak_gb=peak_gb)
            done += 1
            print(f"  {release}/{clip['id']:<34s} {clip['n_frames']:3d} fr  load {load_s:5.1f}s  "
                  f"fwd {forward_s:5.1f}s  peak {peak_gb:4.1f} GB", flush=True)
    print(f"done: {done} new clips")


if __name__ == "__main__":
    main()
