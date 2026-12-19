#!/usr/bin/env python3
"""Cluster, no GPU: find the manifest's segments under a data folder and say what is missing or extra.

  python check_data.py --manifest manifest.json --data_root /storage3/.../wildbox/archive --out index.json

A segment folder is any folder that directly holds frame_*.jpg and whose path ends in <video>/<segN>.
Writes index.json (segment -> folder) for the runner. Changes nothing under data_root.
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

PRUNE = {"sam3_masks", "vggt_results", "kitti_labels", "__pycache__"}

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--data_root", required=True)
ap.add_argument("--out", default="index.json")
a = ap.parse_args()
M = json.loads(Path(a.manifest).read_text())["segments"]
root = Path(a.data_root)

found = {}                                   # <video>/<segN> -> [folders]
tops = Counter()
for d, dirs, files in os.walk(root):
    dirs[:] = [x for x in dirs if x not in PRUNE]
    jpgs = [f for f in files if f.startswith("frame_") and f.lower().endswith(".jpg")]
    if jpgs:
        p = Path(d)
        found.setdefault(f"{p.parent.name}/{p.name}", []).append((p, set(jpgs)))
        tops[p.relative_to(root).parts[0]] += 1
        dirs[:] = []

index, missing, incomplete, twice = {}, [], [], []
for key, seg in M.items():
    hits = found.get(key, [])
    full = [p for p, names in hits if set(seg["frames"]) <= names]
    if not hits:
        missing.append(key)
    elif not full:
        p, names = hits[0]
        incomplete.append((key, len(set(seg["frames"]) - names), len(seg["frames"])))
    else:
        index[key] = str(full[0])
        if len(full) > 1:
            twice.append((key, [str(p) for p in full]))
extra = sorted(k for k in found if k not in M)

print(f"data_root: {root}")
print(f"segment folders found, by top-level folder: {dict(tops)}")
print(f"manifest segments: {len(M)}   usable (all frames present): {len(index)}   "
      f"missing: {len(missing)}   frames missing: {len(incomplete)}   present more than once: {len(twice)}")
print(f"segment folders NOT in the manifest (extra): {len(extra)}")
for k in missing[:40]:
    print("  missing    ", M[k]["campaign"], k)
for k, n, t in incomplete[:40]:
    print(f"  incomplete  {M[k]['campaign']} {k}: {n} of {t} frames absent")
for k, ps in twice[:10]:
    print("  twice      ", k, ps)
for k in extra[:60]:
    print("  extra      ", ", ".join(str(p.relative_to(root)) for p, _ in found[k]))
if len(extra) > 60:
    print(f"  ... and {len(extra) - 60} more extra")
Path(a.out).write_text(json.dumps(index, indent=0))
print(f"wrote {a.out} ({len(index)} segments)")
