#!/usr/bin/env python3
"""Laptop: collect the WildLIFT tracking sequences (frames + ground truth) into one folder for the cluster.

  python make_bundle.py --out /mnt/d/WildDepth/wildlife27_bundle

Per sequence <out>/<animal>/<seq>/: images/<frame_name>.jpg (the frames named in the ground truth's
metadata.json, in that order), gt.txt and metadata.json (copied unchanged). <out>/sequences.json lists
the sequences with the text prompt, the frame names and whether the sequence is one of the paper's 27.
The prompt per species is the one of the WildDepth SAM 3 run (run_sam3_masks.py), fixed before any result.
"""
import argparse
import json
import shutil
from pathlib import Path

GT_ROOT = Path("/mnt/d/3DBOX/Results_13_04_26_CUT3R/results/paper_final/gt_annotations")
FRAME_ROOT = Path("/home/shuklva/CUT3R/examples/wd_data")
GT_TO_FRAME = {"giraffes": "gira"}
PROMPT = {"giraffes": "giraffe", "zebras": "zebra", "zebras_KABR": "zebra", "elephants": "elephant",
          "rhinos": "rhinoceros", "rhinos_cami": "rhinoceros"}
NOT_IN_PAPER = {"elephants/elep-2_1"}          # has ground truth, not in the 27-sequence tracking table

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
seqs = []
for adir in sorted(GT_ROOT.iterdir()):
    if adir.name not in PROMPT:
        continue
    for sdir in sorted(adir.iterdir()):
        if not (sdir / "gt.txt").is_file():
            continue
        names = json.loads((sdir / "metadata.json").read_text())["frame_names"]
        src = FRAME_ROOT / GT_TO_FRAME.get(adir.name, adir.name) / sdir.name
        dst = out / adir.name / sdir.name
        (dst / "images").mkdir(parents=True, exist_ok=True)
        for n in names:
            f = src / f"{n}.jpg"
            assert f.is_file(), f"frame missing: {f}"
            if not (dst / "images" / f.name).is_file():
                shutil.copyfile(f, dst / "images" / f.name)
        shutil.copyfile(sdir / "gt.txt", dst / "gt.txt")
        shutil.copyfile(sdir / "metadata.json", dst / "metadata.json")
        key = f"{adir.name}/{sdir.name}"
        seqs.append({"key": key, "prompt": PROMPT[adir.name], "frames": names, "paper27": key not in NOT_IN_PAPER})
(out / "sequences.json").write_text(json.dumps(seqs))
print(f"{len(seqs)} sequences ({sum(s['paper27'] for s in seqs)} in the paper's table), "
      f"{sum(len(s['frames']) for s in seqs)} frames -> {out}")
