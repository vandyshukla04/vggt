#!/usr/bin/env python3
"""Per-animal task, Step 6: how an animal's depth, range, depth order, axis and box change when a
model's depth replaces the LiDAR depth.

  python evaluate_animals.py --clips clips/*.json --eval_json results/eval.json \\
      --methods vggt cut3r ttt3r pi3 page4d vggt_omega --out results/per_animal_<date>

For every animal-frame (wdanimals.object_points, settings in per_animal_config.json) and method:
  g = LiDAR depths of the animal, p = the model's depth at the same pixels times the clip scale that
  evaluate.py found (read from --eval_json). G, P = both back-projected with the WildDepth intrinsics.
  depth measures (n >= n_depth): abs_rel = mean |p-g|/g; range_ratio = median(p)/median(g);
      relief = IQR(p)/IQR(g).
  shape measures (n >= n_shape, points span >= shape_min_span of the eroded mask in width and height):
      box agreement with WildLIFT's box fit (its outlier filter, then PCA box, no telemetry constraint):
      iou, centre distance / LiDAR box diagonal, three dimension ratios (model / LiDAR), rotation difference;
      axis_angle between the first PCA axes (only when the LiDAR points' elongation >= min_elongation).
Three tables: <out>_animals.csv (one row per animal-frame and method), <out>_pairs.csv (depth order of
animal pairs whose LiDAR median depths differ by more than order_min_rel_diff), <out>_background.csv
(AbsRel of the LiDAR points farther than background_dilate_px from every mask, per frame and method;
only frames that contain at least one animal mask).
A parquet copy of the animal table is written when pandas and pyarrow are installed. CPU only.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
from pathlib import Path

import numpy as np

from wdanimals import (axis_angle_deg, backproject, box_iou, dilate, elongation, load_config, load_K, object_points,
                       pca_axes, pca_box, rotation_diff_deg, wildlift_filter)
from wdcommon import load_clips, pred_path, read_depth, sample_at

A_COLS = ["release", "snippet", "clip", "frame", "track", "prompt", "method", "n", "median_depth_m", "span_w",
          "span_h", "elongation", "contrast", "depth_ok", "shape_ok", "axis_ok", "abs_rel", "range_ratio",
          "relief", "axis_angle", "iou", "centre_rel", "dim_ratio_1", "dim_ratio_2", "dim_ratio_3", "rot_diff"]
P_COLS = ["release", "snippet", "clip", "frame", "track_a", "track_b", "method", "lidar_a", "lidar_b",
          "pred_a", "pred_b", "correct"]
B_COLS = ["release", "snippet", "clip", "frame", "method", "n", "abs_rel"]
NAN = float("nan")


def iqr(x):
    return float(np.percentile(x, 75) - np.percentile(x, 25))


def measures(o, p, g, us, vs, K, cfg):
    """All measures of one animal-frame for one method. p, g, us, vs: the points both have."""
    n = int(g.size)
    depth_ok = n >= cfg["n_depth"]
    shape_ok = n >= cfg["n_shape"] and o["span_w"] >= cfg["shape_min_span"] and o["span_h"] >= cfg["shape_min_span"]
    r = dict(n=n, depth_ok=int(depth_ok), shape_ok=int(shape_ok), axis_ok=0, abs_rel=NAN, range_ratio=NAN,
             relief=NAN, axis_angle=NAN, iou=NAN, centre_rel=NAN, dim_ratio_1=NAN, dim_ratio_2=NAN,
             dim_ratio_3=NAN, rot_diff=NAN, elongation=NAN, med_p=NAN)
    if n == 0:
        return r
    r["med_p"] = float(np.median(p))
    if depth_ok:
        r["abs_rel"] = float(np.mean(np.abs(p - g) / g))
        r["range_ratio"] = r["med_p"] / float(np.median(g))
        ig = iqr(g)
        r["relief"] = iqr(p) / ig if ig > 0 else NAN
    if shape_ok:
        G, P = backproject(us, vs, g, K), backproject(us, vs, p, K)
        r["elongation"] = elongation(G)
        if r["elongation"] >= cfg["min_elongation"]:
            r["axis_ok"] = 1
            r["axis_angle"] = axis_angle_deg(pca_axes(G)[1][:, 0], pca_axes(P)[1][:, 0])
        bg, bp = pca_box(wildlift_filter(G)), pca_box(wildlift_filter(P))
        if bg is not None and bp is not None:
            r["iou"] = box_iou(bg, bp)
            r["centre_rel"] = float(np.linalg.norm(bp[0] - bg[0]) / np.linalg.norm(bg[1]))
            for j in range(3):
                r[f"dim_ratio_{j + 1}"] = float(bp[1][j] / bg[1][j]) if bg[1][j] > 0 else NAN
            r["rot_diff"] = rotation_diff_deg(bg[2], bp[2])
    return r


def eval_clip(job):
    root, release, dscale, clip, a, cfg, K, scales = job
    mp = pred_path(a.masks_dir, "", release, clip["id"])
    methods = [m for m in a.methods if (release, clip["id"]) in scales.get(m, {})
               and pred_path(a.preds_dir, m, release, clip["id"]).is_file()]
    if not mp.is_file() or not methods:
        return clip["id"], mp.is_file(), [], [], []
    z = np.load(mp, allow_pickle=False)
    labels, prompts = z["labels"], z["prompts"]
    preds = {}
    for m in methods:
        pr = np.load(pred_path(a.preds_dir, m, release, clip["id"]))
        assert list(pr["frames"]) == [f["stem"] for f in clip["frames"]], f"frame order differs: {clip['id']} {m}"
        preds[m] = (pr["depth"].astype(np.float32), pr["geom"], float(np.exp(scales[m][(release, clip["id"])])))
    A, PR, B = [], [], []
    base = [release, clip["seq"], clip["id"]]
    for i, f in enumerate(clip["frames"]):
        d = read_depth(root / f["depth"], dscale)
        ks = [int(k) for k in np.unique(labels[i]) if k]
        objs = {k: object_points(labels[i], d, k, cfg) for k in ks}
        # background: LiDAR points away from every mask
        far = ~dilate(labels[i] > 0, cfg["background_dilate_px"]) if ks else np.ones(d.shape, bool)
        bv, bu = np.nonzero(far & np.isfinite(d) & (d > cfg["min_depth_m"]))
        bgd = d[bv, bu]
        for m, (depth, geom, sc) in preds.items():
            if ks and bgd.size:                      # background only in frames that contain an animal
                p, inside = sample_at(depth[i], bu, bv, geom)
                p = p * sc; g = bgd[inside]; ok = p > 1e-6
                if ok.sum() >= cfg["n_depth"]:
                    B.append(base + [i, m, int(ok.sum()), f"{float(np.mean(np.abs(p[ok] - g[ok]) / g[ok])):.5f}"])
            med = {}
            for k, o in objs.items():
                if o["n_after"] == 0:
                    continue
                p, inside = sample_at(depth[i], o["us"], o["vs"], geom)
                p = p * sc
                ok = p > 1e-6
                g, us, vs = o["g"][inside][ok], o["us"][inside][ok], o["vs"][inside][ok]
                r = measures(o, p[ok], g, us, vs, K, cfg)
                if r["depth_ok"]:
                    med[k] = (float(np.median(g)), r["med_p"])
                A.append(base + [i, k, str(prompts[k - 1]), m, r["n"], f"{o['median_depth']:.3f}",
                                 f"{o['span_w']:.3f}", f"{o['span_h']:.3f}", f"{r['elongation']:.2f}",
                                 f"{o['contrast']:.3f}", r["depth_ok"], r["shape_ok"], r["axis_ok"]]
                         + [f"{r[c]:.5f}" for c in A_COLS[16:]])
            kk = sorted(med)
            for x in range(len(kk)):
                for y in range(x + 1, len(kk)):
                    (ga, pa), (gb, pb) = med[kk[x]], med[kk[y]]
                    if abs(ga - gb) / min(ga, gb) > cfg["order_min_rel_diff"]:
                        PR.append(base + [i, kk[x], kk[y], m, f"{ga:.3f}", f"{gb:.3f}", f"{pa:.3f}", f"{pb:.3f}",
                                          int((pa < pb) == (ga < gb) and pa != pb)])
    return clip["id"], True, A, PR, B


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--eval_json", required=True, help="evaluate.py output: source of each clip's scale")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--masks_dir", default="/storage2/3DOM/vshukla/data/WildDepth_masks")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True, help="output prefix, e.g. results/per_animal_2026-12-19")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if cfg["alignment"] != "clip":
        raise SystemExit("only the clip-level scale is implemented")
    E = json.loads(Path(a.eval_json).read_text())["methods"]
    scales = {m: {(c["release"], c["id"]): c["log_scale"] for c in E[m]["clips"]} for m in a.methods if m in E}
    for m in a.methods:
        if m not in scales:
            raise SystemExit(f"{m} is not in {a.eval_json}")
    jobs = []
    for cl in a.clips:
        C = load_clips(cl)
        K = load_K(C["root"])
        jobs += [(C["root"], C["release"], C.get("depth_scale", 0.001), clip, a, cfg, K, scales) for clip in C["clips"]]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    files = {k: open(f"{out}_{k}.csv", "w", newline="") for k in ("animals", "pairs", "background")}
    w = {k: csv.writer(fh) for k, fh in files.items()}
    w["animals"].writerow(A_COLS); w["pairs"].writerow(P_COLS); w["background"].writerow(B_COLS)
    pool = multiprocessing.Pool(a.workers) if a.workers > 1 else None
    n_rows = [0, 0, 0]; no_mask = []
    for n, (cid, has_mask, A, PR, B) in enumerate((pool.imap(eval_clip, jobs) if pool else map(eval_clip, jobs)), 1):
        if not has_mask:
            no_mask.append(cid)
        w["animals"].writerows(A); w["pairs"].writerows(PR); w["background"].writerows(B)
        n_rows = [n_rows[0] + len(A), n_rows[1] + len(PR), n_rows[2] + len(B)]
        if n % 25 == 0:
            print(f"  {n}/{len(jobs)} clips  rows: animals {n_rows[0]} pairs {n_rows[1]} background {n_rows[2]}", flush=True)
    for fh in files.values():
        fh.close()
    Path(f"{out}_config.json").write_text(json.dumps({"config": cfg, "methods": a.methods, "eval_json": a.eval_json,
                                                      "clips": a.clips, "clips_without_masks": no_mask}, indent=1))
    print(f"wrote {out}_animals.csv ({n_rows[0]} rows), _pairs.csv ({n_rows[1]}), _background.csv ({n_rows[2]}), "
          f"_config.json; {len(no_mask)} clips without a mask file")
    try:
        import pandas as pd
        pd.read_csv(f"{out}_animals.csv").to_parquet(f"{out}.parquet")
        print(f"wrote {out}.parquet")
    except Exception as e:                                               # pandas or pyarrow missing
        print(f"no parquet copy ({type(e).__name__}); the CSV files are the result")


if __name__ == "__main__":
    main()
