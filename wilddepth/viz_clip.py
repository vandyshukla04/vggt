#!/usr/bin/env python3
"""Visual check: for chosen clips, the frame, the LiDAR points and every method's depth, side by side.

  python viz_clip.py --clips clips/*.json --seq Rhino_1 donkey_3 camel_4 \
      --methods vggt cut3r ttt3r pi3 page4d vggt_omega --out viz

One PNG per (clip, frame). Top row: the RGB frame, and the LiDAR depth drawn on it. Then one row per
method: its depth map (scaled to metres with this frame's median scale, same colours as the LiDAR
panel) and its error at the LiDAR points (blue = predicted too near, red = too far, white = right;
full colour at a factor of 2). CPU only; needs numpy and Pillow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from wdcommon import load_clips, pred_path, read_depth, sample_at

PW, PH = 640, 360                       # panel size
ANCH = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)  # viridis


def cmap(t):
    """t in [0,1] -> RGB uint8 (viridis-like), NaN -> dark grey."""
    t = np.asarray(t, float)
    bad = ~np.isfinite(t)
    x = np.clip(np.where(bad, 0, t), 0, 1) * (len(ANCH) - 1)
    i = np.minimum(x.astype(int), len(ANCH) - 2)
    f = (x - i)[..., None]
    out = ANCH[i] * (1 - f) + ANCH[i + 1] * f
    out[bad] = 40
    return out.astype(np.uint8)


def diverge(e):
    """e in [-1,1] -> blue (negative) / white / red (positive)."""
    e = np.clip(np.asarray(e, float), -1, 1)[..., None]
    white, blue, red = np.array([255.0] * 3), np.array([30.0, 60, 220]), np.array([220.0, 40, 30])
    return np.where(e < 0, white + (blue - white) * -e, white + (red - white) * e).astype(np.uint8)


def dots(img, us, vs, cols, W, H, r=1):
    """Draw coloured squares at original-pixel positions onto a PW x PH panel."""
    a = np.asarray(img).copy()
    x = np.clip((us * PW / W).astype(int), r, PW - 1 - r)
    y = np.clip((vs * PH / H).astype(int), r, PH - 1 - r)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            a[y + dy, x + dx] = cols
    return Image.fromarray(a)


def label(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 + 7 * len(text), 15], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--seq", nargs="+", required=True, help="text matched against the snippet name")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--out", default="viz")
    ap.add_argument("--per_seq", type=int, default=2, help="clips per matching snippet (first, last, then evenly)")
    ap.add_argument("--frames", default="0,48,95", help="frame positions within the clip")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_img = 0
    for cpath in a.clips:
        C = load_clips(cpath)
        root, release = C["root"], C["release"]
        by_seq = {}
        for c in C["clips"]:
            if any(s.lower() in c["seq"].lower() for s in a.seq):
                by_seq.setdefault(c["seq"], []).append(c)
        for seq, cl in by_seq.items():
            pick = sorted({round(i * (len(cl) - 1) / max(a.per_seq - 1, 1)) for i in range(min(a.per_seq, len(cl)))})
            for clip in [cl[i] for i in pick]:
                preds = {}
                for m in a.methods:
                    pp = pred_path(a.preds_dir, m, release, clip["id"])
                    if pp.is_file():
                        preds[m] = np.load(pp)
                W, H = clip["image_size"]
                for fi in sorted({min(int(x), clip["n_frames"] - 1) for x in a.frames.split(",")}):
                    f = clip["frames"][fi]
                    rgb = Image.open(root / f["rgb"]).convert("RGB").resize((PW, PH), Image.BILINEAR)
                    gt = read_depth(root / f["depth"], C["depth_scale"])
                    vs, us = np.nonzero(np.isfinite(gt) & (gt > 0.1))
                    g = gt[vs, us]
                    if g.size < 20:
                        continue
                    lo, hi = np.log(np.percentile(g, 2)), np.log(np.percentile(g, 98))
                    norm = lambda d: (np.log(np.maximum(d, 1e-6)) - lo) / max(hi - lo, 1e-6)
                    rows = [[label(rgb.copy(), f"{release} {clip['id']} frame {fi} ({f['stem']})"),
                             label(dots(rgb, us, vs, cmap(norm(g)), W, H),
                                   f"LiDAR {g.size} pts, {np.percentile(g, 2):.1f}-{np.percentile(g, 98):.1f} m (dark=near)")]]
                    for m in a.methods:
                        if m not in preds:
                            blank = Image.new("RGB", (PW, PH), (40, 40, 40))
                            rows.append([label(blank.copy(), f"{m}: no prediction"), blank])
                            continue
                        d = preds[m]["depth"][fi].astype(np.float32)
                        p, inside = sample_at(d, us, vs, preds[m]["geom"])
                        gi = g[inside]
                        ok = p > 1e-6
                        s = float(np.median(gi[ok]) / np.median(p[ok]))
                        pm = p[ok] * s
                        absrel = float(np.mean(np.abs(pm - gi[ok]) / gi[ok]))
                        d1 = float(np.mean(np.maximum(pm / gi[ok], gi[ok] / pm) < 1.25))
                        dm = Image.fromarray(cmap(norm(d * s))).resize((PW, PH), Image.NEAREST)
                        err = dots(Image.new("RGB", (PW, PH), (90, 90, 90)), us[inside][ok], vs[inside][ok],
                                   diverge(np.log2(pm / gi[ok])), W, H)
                        rows.append([label(dm, f"{m} depth (frame scale x{s:.2f})"),
                                     label(err, f"{m} error: AbsRel {absrel:.2f}  d1 {d1:.2f}  (blue near, red far)")])
                    sheet = Image.new("RGB", (2 * PW, len(rows) * PH))
                    for r, (l, rr) in enumerate(rows):
                        sheet.paste(l, (0, r * PH))
                        sheet.paste(rr, (PW, r * PH))
                    name = f"{release}__{clip['id'].replace('/', '__')}__f{fi:02d}.jpg"
                    sheet.save(out / name, quality=88)
                    n_img += 1
                    print(f"  {name}", flush=True)
    print(f"wrote {n_img} images to {out}/")


if __name__ == "__main__":
    main()
