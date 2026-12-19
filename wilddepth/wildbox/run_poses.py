#!/usr/bin/env python3
"""Camera poses of pi3 or CUT3R on the WildBox segments, on exactly the frames VGGT used.

  python run_poses.py --method pi3   --repo .../repos/Pi3   --manifest manifest.json --index index.json --out_dir poses
  python run_poses.py --method cut3r --repo .../repos/CUT3R --ckpt .../cut3r_512_dpt_4_64.pth ...

Saves ONE small file per segment, <out_dir>/<method>/<video>__<segN>.npz:
  pose (S,4,4) camera-to-world, frame_numbers (S,), frames (S,), forward_s, load_s, peak_gb, size (h,w).
No depth maps and no point clouds, except for the segments named with --keep_depth (depth float16, added to
the same file). Preprocessing and inference are those of the WildDepth runners (run_pi3.py, run_cut3r.py):
pi3 resized to <=255,000 pixels; CUT3R long side 512 through its `inference` routine, as in WildLIFT.
Resumable; GPU allocations capped at what the slurm job reserved, minus 1 GB.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wdcommon import gpu_budget_gb  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["pi3", "cut3r"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", default="", help="CUT3R: cut3r_512_dpt_4_64.pth")
    ap.add_argument("--model", default="yyfz233/Pi3", help="pi3: Hugging Face name or local folder")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--index", required=True, help="index.json written by check_data.py")
    ap.add_argument("--out_dir", default="poses")
    ap.add_argument("--only", nargs="*", default=[], help="<video>/<segN> names; default: every segment")
    ap.add_argument("--keep_depth", nargs="*", default=[], help="<video>/<segN> names whose depth is also saved")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu_mem_gb", type=float, default=0.0)
    a = ap.parse_args()

    M = json.loads(Path(a.manifest).read_text())["segments"]
    index = json.loads(Path(a.index).read_text())
    keys = a.only or sorted(M)
    unknown = [k for k in keys if k not in M]
    if unknown:
        sys.exit(f"not in the manifest: {unknown}")
    absent = [k for k in keys if k not in index]
    if absent:
        print(f"{len(absent)} segments are not in the index and are skipped, e.g. {absent[:3]}", flush=True)
    keys = [k for k in keys if k in index]

    import torch
    from PIL import Image

    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget_gb, source = gpu_budget_gb(a.gpu_mem_gb)
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget_gb / total_gb), 0)
    print(f"{torch.cuda.get_device_name(0)} {total_gb:.1f} GB; capped at {budget_gb:.1f} GB ({source})", flush=True)

    if a.method == "pi3":
        from torchvision import transforms
        from run_pi3 import pi3_geometry
        sys.path.insert(0, a.repo)
        from pi3.models.pi3 import Pi3
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        model = Pi3.from_pretrained(a.model).cuda().eval()
        to_tensor = transforms.ToTensor()
    else:
        if not a.ckpt:
            sys.exit("--ckpt is required for cut3r")
        from run_cut3r import cut3r_geometry, use_direct_rope
        sys.path.insert(0, str(Path(a.repo) / "src"))
        from dust3r.inference import inference
        from dust3r.model import ARCroco3DStereo
        from dust3r.utils.camera import pose_encoding_to_camera
        from dust3r.utils.image import load_images
        model = ARCroco3DStereo.from_pretrained(a.ckpt).cuda().eval()
        if hasattr(model.config, "model_update_type"):
            model.config.model_update_type = "cut3r"
        print(f"RoPE: {use_direct_rope(model)}", flush=True)

    out_dir = Path(a.out_dir) / a.method
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for key in keys:
        out = out_dir / (key.replace("/", "__") + ".npz")
        if out.is_file():
            continue
        if a.limit and done >= a.limit:
            break
        seg = Path(index[key])
        names = M[key]["frames"]
        paths = [seg / n for n in names]
        with Image.open(paths[0]) as im:
            W, H = im.size

        t0 = time.time()
        if a.method == "pi3":
            _, (h, w) = pi3_geometry(W, H)
            frames = []
            for p in paths:
                with Image.open(p) as im:
                    frames.append(to_tensor(im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)))
            imgs = torch.stack(frames).cuda()
        else:
            _, (h, w) = cut3r_geometry(W, H, 512)
            imgs = load_images([str(p) for p in paths], size=512, verbose=False)
            views = []
            for i, im in enumerate(imgs):
                assert tuple(im["img"].shape[-2:]) == (h, w), (im["img"].shape, h, w)
                views.append({
                    "img": im["img"], "ray_map": torch.full((1, 6, h, w), torch.nan),
                    "true_shape": torch.from_numpy(im["true_shape"]), "idx": i, "instance": str(i),
                    "camera_pose": torch.from_numpy(np.eye(4, dtype=np.float32))[None],
                    "img_mask": torch.tensor(True)[None], "ray_mask": torch.tensor(False)[None],
                    "update": torch.tensor(True)[None], "reset": torch.tensor(False)[None]})
        load_s = time.time() - t0

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            with torch.no_grad():
                if a.method == "pi3":
                    with torch.autocast("cuda", dtype=dtype):
                        res = model(imgs[None])
                else:
                    outputs, _ = inference(views, model, "cuda", verbose=False)
        except torch.cuda.OutOfMemoryError:
            sys.exit(f"out of memory within the {budget_gb:.1f} GB cap on {key} ({len(names)} frames); "
                     f"request more shards. Other jobs unaffected.")
        torch.cuda.synchronize()
        forward_s = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 2**30

        keep = key in a.keep_depth
        extra = {}
        if a.method == "pi3":
            if "camera_poses" not in res:
                sys.exit(f"pi3 output has no 'camera_poses'; keys: {sorted(res)}")
            pose = res["camera_poses"][0].float().cpu().numpy()                    # camera-to-world
            if keep:
                extra["depth"] = res["local_points"][0, ..., 2].float().cpu().numpy().astype(np.float16)
            del res, imgs
        else:
            pose = np.stack([pose_encoding_to_camera(p["camera_pose"].clone())[0].float().cpu().numpy()
                             for p in outputs["pred"]])                            # camera-to-world, as in demo.py
            if keep:
                extra["depth"] = np.stack([p["pts3d_in_self_view"][0, ..., 2].float().cpu().numpy()
                                           for p in outputs["pred"]]).astype(np.float16)
            del outputs, views, imgs
        torch.cuda.empty_cache()
        pose = pose.reshape(len(names), 4, 4).astype(np.float64)
        if not np.isfinite(pose).all():
            sys.exit(f"non-finite pose in {key}")
        np.savez(out, pose=pose, frames=np.array(names),
                 frame_numbers=np.array([int(re.search(r"(\d+)", Path(n).stem).group(1)) for n in names]),
                 campaign=M[key]["campaign"], segment=key, method=a.method, size=np.array([h, w]),
                 forward_s=forward_s, load_s=load_s, peak_gb=peak_gb, **extra)
        done += 1
        print(f"  {key:<44s} {len(names):3d} fr  {w}x{h}  load {load_s:5.1f}s  fwd {forward_s:5.1f}s  "
              f"peak {peak_gb:4.1f} GB{'  +depth' if keep else ''}", flush=True)
    print(f"done: {done} new segments")


if __name__ == "__main__":
    main()
