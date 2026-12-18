#!/usr/bin/env python3
"""Per-animal task, Step 1: one inspection sheet per snippet.

  python inspect_snippets.py --clips clips/*.json --seq Rhino_1 Rhino_2 Rhino_3 Rhino_4 zebra_4 Ankle_cow_4 \
      --method pi3 --out results/inspection

Four frames per snippet (spread over its clips). Per frame, left to right: the RGB frame; the LiDAR
points drawn on it, coloured by depth; the histogram of LiDAR depth (log axis, with the 2nd/50th/98th
percentiles); one model's depth map with the same colours. CPU only; needs numpy and Pillow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from viz_clip import PH, PW, cmap, dots, label
from wdcommon import load_clips, pred_path, read_depth, sample_at


def histogram(g):
    img = Image.new("RGB", (PW, PH), (250, 250, 250))
    d = ImageDraw.Draw(img)
    lo, hi = np.log10(max(g.min(), 0.1)), np.log10(g.max())
    h, edges = np.histogram(np.log10(g), bins=60, range=(lo, hi + 1e-6))
    x0, x1, y0, y1 = 40, PW - 15, PH - 35, 30
    for i, c in enumerate(h):
        xa = x0 + (x1 - x0) * i / 60
        d.rectangle([xa, y0 - (y0 - y1) * c / max(h.max(), 1), xa + (x1 - x0) / 60 - 1, y0], fill=(60, 110, 180))
    for m in (0.5, 1, 2, 5, 10, 20, 50, 100, 200):
        if lo <= np.log10(m) <= hi:
            xm = x0 + (x1 - x0) * (np.log10(m) - lo) / (hi - lo + 1e-6)
            d.line([xm, y0, xm, y0 + 5], fill=(0, 0, 0))
            d.text((xm - 8, y0 + 8), f"{m:g} m", fill=(0, 0, 0))
    p = np.percentile(g, [2, 50, 98])
    d.text((x0, 8), f"LiDAR depth: {g.size} px   2% {p[0]:.1f} m   median {p[1]:.1f} m   98% {p[2]:.1f} m   "
                    f"min {g.min():.2f} m   <1 m: {100*np.mean(g < 1):.1f}%", fill=(0, 0, 0))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--method", default="pi3")
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--out", default="results/inspection")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cpath in a.clips:
        C = load_clips(cpath)
        root, release = C["root"], C["release"]
        by_seq = {}
        for c in C["clips"]:
            if any(c["seq"].split("/")[-1].lower() == s.lower() for s in a.seq):
                by_seq.setdefault(c["seq"], []).append(c)
        for seq, cl in by_seq.items():
            picks = [(cl[round(i * (len(cl) - 1) / 3)], [0, 32, 64, 95][i]) for i in range(4)]
            rows = []
            for clip, fi in picks:
                fi = min(fi, clip["n_frames"] - 1)
                f = clip["frames"][fi]
                W, H = clip["image_size"]
                rgb = Image.open(root / f["rgb"]).convert("RGB").resize((PW, PH), Image.BILINEAR)
                gt = read_depth(root / f["depth"], C["depth_scale"])
                vs, us = np.nonzero(np.isfinite(gt) & (gt > 0))
                g = gt[vs, us]
                if g.size < 20:
                    continue
                lo, hi = np.log(np.percentile(g, 2)), np.log(np.percentile(g, 98))
                norm = lambda d: (np.log(np.maximum(d, 1e-6)) - lo) / max(hi - lo, 1e-6)
                pp = pred_path(a.preds_dir, a.method, release, clip["id"])
                if pp.is_file():
                    z = np.load(pp)
                    d = z["depth"][fi].astype(np.float32)
                    p, inside = sample_at(d, us, vs, z["geom"])
                    s = float(np.median(g[inside][p > 1e-6]) / np.median(p[p > 1e-6]))
                    dm = label(Image.fromarray(cmap(norm(d * s))).resize((PW, PH), Image.NEAREST),
                               f"{a.method} depth, same colours (frame scale x{s:.2f})")
                else:
                    dm = label(Image.new("RGB", (PW, PH), (40, 40, 40)), f"{a.method}: no prediction")
                rows.append([label(rgb.copy(), f"{release} {clip['id']} frame {fi} ({f['stem']})"),
                             label(dots(rgb, us, vs, cmap(norm(g)), W, H), "LiDAR on the frame (dark = near)"),
                             histogram(g), dm])
            if not rows:
                continue
            sheet = Image.new("RGB", (4 * PW, len(rows) * PH))
            for r, row in enumerate(rows):
                for c, im in enumerate(row):
                    sheet.paste(im, (c * PW, r * PH))
            name = f"{release}__{seq.replace('/', '__')}.png"
            sheet.save(out / name)
            print(f"  {name}", flush=True)


if __name__ == "__main__":
    main()
