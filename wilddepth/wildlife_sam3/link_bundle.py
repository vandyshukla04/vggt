#!/usr/bin/env python3
"""Cluster, no GPU: build the bundle from frames that are already on the cluster, with symlinks (no copy).

  python link_bundle.py --frames_root /storage2/3DOM/vshukla/repos/vggt/wd_data \
      --out /storage2/3DOM/vshukla/data/wildlife27_bundle

sequences.json (in this folder) names every frame and its size in bytes on the laptop. A frame is accepted
only if a file of that name and exactly that size exists under <frames_root>/<animal>/<seq>/ (giraffes may
be in `gira`). Nothing is written unless every frame of every sequence is found; the ground truth is not
needed on the cluster.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

ALT = {"giraffes": ["giraffes", "gira"], "rhinos": ["rhinos", "rhino"]}

ap = argparse.ArgumentParser()
ap.add_argument("--frames_root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--where", nargs="*", default=[], metavar="KEY=FOLDER",
                help="folder (relative to frames_root) of a sequence stored elsewhere, e.g. elephants/elep-8_1=elep-8")
a = ap.parse_args()
here = Path(__file__).resolve().parent
seqs = json.loads((here / "sequences.json").read_text())
root = Path(a.frames_root)
print("top-level folders:", sorted(p.name for p in root.iterdir() if p.is_dir()))

where = dict(w.split("=", 1) for w in a.where)
plan, bad = [], 0
for s in seqs:
    animal, seq = s["key"].split("/")
    cands = [root / where[s["key"]]] if s["key"] in where else [root / d / seq for d in ALT.get(animal, [animal])]
    dirs = [d for d in cands if d.is_dir()]
    if not dirs:
        print(f"  {s['key']:<26} folder not found"); bad += 1
        continue
    d = dirs[0]
    absent = [n for n in s["frames"] if not (d / f"{n}.jpg").is_file()]
    differ = [n for n, b in zip(s["frames"], s["bytes"])
              if (d / f"{n}.jpg").is_file() and (d / f"{n}.jpg").stat().st_size != b]
    status = "ok" if not absent and not differ else f"{len(absent)} frames absent, {len(differ)} differ in size"
    print(f"  {s['key']:<26} {len(s['frames']):3d} frames  {status}   ({d})")
    if absent or differ:
        bad += 1
    else:
        plan.append((s, d))
if bad:
    raise SystemExit(f"{bad} of {len(seqs)} sequences are not identical to the laptop's; nothing written")

out = Path(a.out)
for s, d in plan:
    img = out / s["key"] / "images"
    img.mkdir(parents=True, exist_ok=True)
    for n in s["frames"]:
        dst = img / f"{n}.jpg"
        if not dst.exists():
            os.symlink((d / f"{n}.jpg").resolve(), dst)
shutil.copyfile(here / "sequences.json", out / "sequences.json")
print(f"all {len(seqs)} sequences identical in name and size; bundle of symlinks written to {out}")
