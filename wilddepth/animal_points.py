#!/usr/bin/env python3
"""Per-animal task, Step 3: the LiDAR points of every animal in every frame.

  python animal_points.py --clips clips/*.json --out results/animal_points.csv [--sheets 20]

One row per animal-frame: release, snippet, clip, frame, track (label in the clip's mask file), prompt,
SAM 3 score, mask area, eroded area, LiDAR points before and after the outlier rule, median LiDAR depth,
MAD, tolerance used, share of the eroded mask's width and height that the points span, points in the
ring outside the mask, contrast (ring median depth / animal median depth), elongation (first / second PCA
eigenvalue of the 3D points). Settings come from per_animal_config.json.

--sheets N also draws N random animal-frames (seeded) to <out folder>/animal_point_checks/: the mask
outline, kept points green, rejected points red, ring points blue. CPU only.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from wdanimals import backproject, elongation, erode, load_config, load_K, object_points
from wdcommon import load_clips, pred_path, read_depth

COLS = ["release", "snippet", "clip", "frame", "stem", "track", "prompt", "score", "mask_area", "eroded_area",
        "n_before", "n_after", "median_depth_m", "mad_m", "tol_m", "span_w", "span_h", "ring_n", "contrast",
        "elongation"]


def clip_rows(job):
    root, release, scale, clip, masks_dir, cfg, K = job
    p = pred_path(masks_dir, "", release, clip["id"])
    if not p.is_file():
        return clip["id"], None
    z = np.load(p, allow_pickle=False)
    labels, prompts, scores = z["labels"], z["prompts"], z["scores"]
    rows = []
    for i, f in enumerate(clip["frames"]):
        ks = [int(k) for k in np.unique(labels[i]) if k]
        if not ks:
            continue
        d = read_depth(root / f["depth"], scale)
        for k in ks:
            o = object_points(labels[i], d, k, cfg)
            el = elongation(backproject(o["us"], o["vs"], o["g"], K)) if o["n_after"] >= 3 else float("nan")
            rows.append([release, clip["seq"], clip["id"], i, f["stem"], k, str(prompts[k - 1]),
                         f"{float(scores[k - 1]):.3f}", o["mask_area"], o["eroded_area"], o["n_before"],
                         o["n_after"], f"{o['median_depth']:.3f}", f"{o['mad']:.3f}", f"{o['tol']:.3f}",
                         f"{o['span_w']:.3f}", f"{o['span_h']:.3f}", o["ring_n"], f"{o['contrast']:.3f}", f"{el:.2f}"])
    return clip["id"], rows


def draw_check(root, scale, clip, masks_dir, release, row, cfg, out):
    i, k = int(row[3]), int(row[5])
    lab = np.load(pred_path(masks_dir, "", release, clip["id"]), allow_pickle=False)["labels"][i]
    f = clip["frames"][i]
    o = object_points(lab, read_depth(root / f["depth"], scale), k, cfg)
    img = np.asarray(Image.open(root / f["rgb"]).convert("RGB"))
    x0, y0, x1, y1 = o["bbox"]
    pad = cfg["ring_outer_px"] + 10
    a, b = max(x0 - pad, 0), max(y0 - pad, 0)
    c, e = min(x1 + pad, img.shape[1]), min(y1 + pad, img.shape[0])
    s = max(1, int(round(700 / max(c - a, e - b))))                     # integer zoom
    crop = np.repeat(np.repeat(img[b:e, a:c], s, 0), s, 1).copy()
    m = np.repeat(np.repeat(lab[b:e, a:c] == k, s, 0), s, 1)
    crop[m & ~erode(m, 1)] = (255, 255, 0)                              # mask outline
    im = Image.fromarray(crop)
    d = ImageDraw.Draw(im)
    r = max(1, s // 2 + 1)

    def dots(us, vs, col):
        for u, v in zip(us, vs):
            x, y = (u - a + 0.5) * s, (v - b + 0.5) * s
            d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    dots(o["ring_us"], o["ring_vs"], (0, 120, 255))
    dots(o["us_all"][~o["keep"]], o["vs_all"][~o["keep"]], (255, 0, 0))
    dots(o["us"], o["vs"], (0, 220, 0))
    txt = [f"{release} {clip['id']} f{i} track {k} ({row[6]})",
           f"pts {o['n_before']} -> {o['n_after']}  median {o['median_depth']:.1f} m  tol {o['tol']:.2f} m",
           f"span {o['span_w']:.2f} x {o['span_h']:.2f}  contrast {o['contrast']:.2f} (ring {o['ring_n']})",
           "green kept, red rejected, blue ring, yellow mask outline"]
    sheet = Image.new("RGB", (max(im.width, 420), im.height + 14 * len(txt) + 6))
    dd = ImageDraw.Draw(sheet)
    for j, t in enumerate(txt):
        dd.text((4, 3 + 14 * j), t, fill=(255, 255, 255))
    sheet.paste(im, (0, 14 * len(txt) + 6))
    name = f"{release}__{clip['id'].replace('/', '__')}__f{i:02d}__t{k}.jpg"
    sheet.save(out / name, quality=90)
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--masks_dir", default="/storage2/3DOM/vshukla/data/WildDepth_masks")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="results/animal_points.csv")
    ap.add_argument("--sheets", type=int, default=0)
    ap.add_argument("--min_sheet_points", type=int, default=10, help="only draw animal-frames with at least this many points")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)

    jobs, index = [], {}
    for cl in a.clips:
        C = load_clips(cl)
        K = load_K(C["root"])
        for clip in C["clips"]:
            jobs.append((C["root"], C["release"], C.get("depth_scale", 0.001), clip, a.masks_dir, cfg, K))
            index[(C["release"], clip["id"])] = jobs[-1]
    pool = multiprocessing.Pool(a.workers) if a.workers > 1 else None
    rows, missing = [], []
    for n, (cid, r) in enumerate((pool.imap(clip_rows, jobs) if pool else map(clip_rows, jobs)), 1):
        if r is None:
            missing.append(cid)
        else:
            rows += r
        if n % 50 == 0:
            print(f"  {n}/{len(jobs)} clips, {len(rows)} animal-frames", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(COLS); w.writerows(rows)
    nb = np.array([r[10] for r in rows] or [0]); na = np.array([r[11] for r in rows] or [0])
    print(f"wrote {out}: {len(rows)} animal-frames from {len(jobs) - len(missing)} clips; {len(missing)} clips without a mask file")
    print(f"  with any LiDAR point: {(nb > 0).sum()}   points removed by the outlier rule: "
          f"{(nb - na).sum()} of {nb.sum()} ({100 * (nb - na).sum() / max(nb.sum(), 1):.1f} %)")

    if a.sheets:
        sd = out.parent / "animal_point_checks"; sd.mkdir(exist_ok=True)
        cand = [r for r in rows if r[10] >= a.min_sheet_points]
        pick = np.random.default_rng(a.seed).choice(len(cand), min(a.sheets, len(cand)), replace=False) if cand else []
        for j in pick:
            r = cand[j]
            root, release, scale, clip, masks_dir, _, _ = index[(r[0], r[2])]
            print("  check sheet", draw_check(root, scale, clip, masks_dir, release, r, cfg, sd))


if __name__ == "__main__":
    main()
