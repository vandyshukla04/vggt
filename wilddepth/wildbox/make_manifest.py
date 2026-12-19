#!/usr/bin/env python3
"""Laptop: list the WildBox segments and the exact frames VGGT used, for the runs on the cluster.

  python make_manifest.py --root /mnt/d/3DBOX/Data/WildBox/data --skip arxiv --out manifest.json

One entry per <campaign>/<video>/<segN> that has vggt_results/cameras.json: the image names in the order
of cameras.json. The other models get exactly these frames.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--skip", nargs="*", default=[])
ap.add_argument("--out", default="manifest.json")
a = ap.parse_args()
root = Path(a.root)
segs = {}
for cj in sorted(root.rglob("vggt_results/cameras.json")):
    parts = cj.relative_to(root).parts
    if set(a.skip) & set(parts):
        continue
    seg = cj.parent.parent
    key = f"{seg.parent.name}/{seg.name}"                      # <video>/<segN>: unique over the campaigns
    assert key not in segs, f"duplicate {key}"
    cams = json.loads(cj.read_text())["cameras"]
    segs[key] = {"campaign": parts[0], "frames": [c["image_name"] for c in cams]}
Path(a.out).write_text(json.dumps({"root": str(root), "skipped": a.skip, "segments": segs}))
print(f"{len(segs)} segments, {sum(len(s['frames']) for s in segs.values())} frames -> {a.out}")
