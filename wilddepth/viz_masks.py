#!/usr/bin/env python3
"""Contact sheets of the SAM 3 masks: one JPEG per snippet, one row per clip, the first, middle and last
frame of the clip with every mask drawn in its own colour and numbered.

  python viz_masks.py --clips clips/*.json --out results/mask_sheets [--seq Rhino_1 ...]

Also prints one line per clip (objects, mean score per object, share of frames in which each object has a
mask, LiDAR points inside the masks) and lists the clips with no object. CPU only; numpy and Pillow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from wdcommon import load_clips, pred_path, read_depth

PW, PH = 640, 360
COLS = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                 [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [170, 110, 40]])


def panel(rgb_path, lab, text):
    im = Image.open(rgb_path).convert("RGB").resize((PW, PH), Image.BILINEAR)
    H, W = lab.shape
    small = lab[(np.arange(PH) * H // PH)[:, None], (np.arange(PW) * W // PW)[None, :]]
    a = np.asarray(im).astype(float)
    on = small > 0
    a[on] = 0.45 * a[on] + 0.55 * COLS[(small[on] - 1) % len(COLS)]
    im = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for k in np.unique(small[on]):
        ys, xs = np.nonzero(small == k)
        d.text((int(xs.mean()), int(ys.mean())), str(int(k)), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    d.rectangle([0, 0, 8 + 7 * len(text), 15], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--masks_dir", default="/storage2/3DOM/vshukla/data/WildDepth_masks")
    ap.add_argument("--out", default="results/mask_sheets")
    ap.add_argument("--seq", nargs="*", default=[], help="only snippets whose name ends with one of these")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    empty, missing = [], 0
    for cl in a.clips:
        C = load_clips(cl)
        root, release, scale = C["root"], C["release"], C.get("depth_scale", 0.001)
        by_seq = {}
        for clip in C["clips"]:
            if a.seq and not any(clip["seq"].split("/")[-1] == s for s in a.seq):
                continue
            by_seq.setdefault(clip["seq"], []).append(clip)
        for seq, clips in sorted(by_seq.items()):
            rows = []
            for clip in clips:
                p = pred_path(a.masks_dir, "", release, clip["id"])
                if not p.is_file():
                    missing += 1
                    continue
                z = np.load(p, allow_pickle=False)
                labels, scores = z["labels"], z["scores"]
                n, S = len(z["obj_ids"]), len(labels)
                presence = [float((labels == k).any(axis=(1, 2)).mean()) for k in range(1, n + 1)]
                pts = 0                                          # LiDAR points inside any mask, 3 frames
                picks = [0, S // 2, S - 1]
                for i in picks:
                    d = read_depth(root / clip["frames"][i]["depth"], scale)
                    pts += int(((d > 0) & (labels[i] > 0)).sum())
                desc = "  ".join(f"{k}:{z['prompts'][k-1]} s={scores[k-1]:.2f} in {100*presence[k-1]:.0f}%"
                                 for k in range(1, n + 1))
                print(f"  {release}/{clip['id']:<34s} objects {n}  lidar pts in masks (3 frames) {pts:5d}  {desc}")
                if n == 0:
                    empty.append(f"{release}/{clip['id']}")
                start = clip["id"].split("@")[-1]
                rows.append([panel(root / clip["frames"][i]["rgb"], labels[i],
                                   f"@{start} f{i}  obj {n}  ids {[int(k) for k in np.unique(labels[i]) if k]}")
                             for i in picks])
            if not rows:
                continue
            sheet = Image.new("RGB", (3 * PW, len(rows) * PH))
            for r, row in enumerate(rows):
                for c, im in enumerate(row):
                    sheet.paste(im, (c * PW, r * PH))
            f = out / f"{release}__{seq.replace('/', '__')}.jpg"
            sheet.save(f, quality=85)
            print(f"wrote {f}")
    print(f"\nclips without a mask file: {missing}")
    print(f"clips with no object ({len(empty)}):")
    for e in empty:
        print("  ", e)


if __name__ == "__main__":
    main()
