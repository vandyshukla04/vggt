#!/usr/bin/env python3
"""Per-animal task, Step 8: figure material. Three animal-frames of the reference model: good, typical and
poor by box IoU (the 90th, 50th and 10th percentile of its IoU over all animal-frames with shape measures).

  python figure_animals.py --clips clips/*.json --prefix results/per_animal_<date> --eval_json results/eval.json \\
      --method cut3r --out results/figure_animals

Per example: <name>.png with three panels (RGB crop with the mask outline; top view; side view, both with
the LiDAR points and box in green and the model's points and box in orange, in metres) and <name>.npz with
the points, boxes and measures, for redrawing in the paper's style. CPU only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from wdanimals import backproject, erode, load_config, load_K, object_points, pca_box, wildlift_filter
from wdcommon import load_clips, pred_path, read_depth, sample_at

PS = 520                                                       # panel size
GREEN, ORANGE = (0, 170, 60), (235, 120, 0)
EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]


def corners(box):
    c, d, R = box
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * d / 2
    return c + s @ R.T


def view(G, P, bg, bp, ax, title):
    """Orthographic view on axes ax = (horizontal, vertical, flip vertical)."""
    h, v, flip = ax
    allp = np.vstack([G, P, corners(bg), corners(bp)])
    lo, hi = allp[:, [h, v]].min(0), allp[:, [h, v]].max(0)
    span = max((hi - lo).max(), 1e-6) * 1.1
    mid = (lo + hi) / 2
    im = Image.new("RGB", (PS, PS), (255, 255, 255))
    d = ImageDraw.Draw(im)

    def px(X):
        x = (X[:, h] - mid[0]) / span * PS + PS / 2
        y = (X[:, v] - mid[1]) / span * PS + PS / 2
        return np.stack([x, PS - y if flip else y], 1)
    for X, col in ((G, GREEN), (P, ORANGE)):
        for x, y in px(X):
            d.point((x, y), fill=col)
    for box, col in ((bg, GREEN), (bp, ORANGE)):
        q = px(corners(box))
        for i, j in EDGES:
            d.line([tuple(q[i]), tuple(q[j])], fill=col, width=2)
    bar = 10 ** np.floor(np.log10(span / 3))                    # scale bar: a round length
    bar = bar * (5 if span / 3 > 5 * bar else 2 if span / 3 > 2 * bar else 1)
    L = bar / span * PS
    d.line([(15, PS - 15), (15 + L, PS - 15)], fill=(0, 0, 0), width=3)
    d.text((15, PS - 32), f"{bar:g} m", fill=(0, 0, 0))
    d.text((8, 6), title, fill=(0, 0, 0))
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--eval_json", required=True)
    ap.add_argument("--method", default="cut3r")
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--masks_dir", default="/storage2/3DOM/vshukla/data/WildDepth_masks")
    ap.add_argument("--out", default="results/figure_animals")
    a = ap.parse_args()
    cfg = json.loads(Path(f"{a.prefix}_config.json").read_text())["config"]
    rows = [r for r in csv.DictReader(open(f"{a.prefix}_animals.csv"))
            if r["method"] == a.method and r["shape_ok"] == "1" and np.isfinite(float(r["iou"]))]
    if not rows:
        raise SystemExit("no animal-frame with a box for this method")
    iou = np.array([float(r["iou"]) for r in rows])
    order = np.argsort(iou, kind="stable")
    picks = {"good": order[int(round(0.9 * (len(order) - 1)))], "typical": order[len(order) // 2],
             "poor": order[int(round(0.1 * (len(order) - 1)))]}
    print(f"{a.method}: {len(rows)} animal-frames with a box; IoU percentiles 10/50/90: "
          f"{np.percentile(iou, 10):.3f} / {np.percentile(iou, 50):.3f} / {np.percentile(iou, 90):.3f}")
    clipsets = {}
    for cl in a.clips:
        C = load_clips(cl)
        clipsets[C["release"]] = (C, {c["id"]: c for c in C["clips"]})
    scale = {(c["release"], c["id"]): float(np.exp(c["log_scale"]))
             for c in json.loads(Path(a.eval_json).read_text())["methods"][a.method]["clips"]}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for tag, j in picks.items():
        r = rows[j]
        C, by_id = clipsets[r["release"]]
        clip = by_id[r["clip"]]
        i, k = int(r["frame"]), int(r["track"])
        f = clip["frames"][i]
        lab = np.load(pred_path(a.masks_dir, "", r["release"], clip["id"]), allow_pickle=False)["labels"][i]
        o = object_points(lab, read_depth(C["root"] / f["depth"], C.get("depth_scale", 0.001)), k, cfg)
        pr = np.load(pred_path(a.preds_dir, a.method, r["release"], clip["id"]))
        p, inside = sample_at(pr["depth"][i].astype(np.float32), o["us"], o["vs"], pr["geom"])
        p = p * scale[(r["release"], clip["id"])]
        ok = p > 1e-6
        us, vs, g, p = o["us"][inside][ok], o["vs"][inside][ok], o["g"][inside][ok], p[ok]
        K = load_K(C["root"])
        G, P = backproject(us, vs, g, K), backproject(us, vs, p, K)
        bg, bp = pca_box(wildlift_filter(G)), pca_box(wildlift_filter(P))
        img = np.asarray(Image.open(C["root"] / f["rgb"]).convert("RGB"))
        x0, y0, x1, y1 = o["bbox"]
        pad = 30
        A, B = max(x0 - pad, 0), max(y0 - pad, 0)
        Cx, Cy = min(x1 + pad, img.shape[1]), min(y1 + pad, img.shape[0])
        crop = img[B:Cy, A:Cx].copy()
        m = lab[B:Cy, A:Cx] == k
        crop[m & ~erode(m, 1.5)] = (255, 255, 0)
        ci = Image.fromarray(crop)
        s = PS / max(ci.size)
        ci = ci.resize((max(1, int(ci.width * s)), max(1, int(ci.height * s))), Image.BILINEAR)
        sheet = Image.new("RGB", (3 * PS, PS + 22), (255, 255, 255))
        sheet.paste(ci, ((PS - ci.width) // 2, 22 + (PS - ci.height) // 2))
        sheet.paste(view(G, P, bg, bp, (0, 2, True), "top view (x right, depth up)"), (PS, 22))
        sheet.paste(view(G, P, bg, bp, (2, 1, False), "side view (depth right, down is down)"), (2 * PS, 22))
        ImageDraw.Draw(sheet).text((6, 5), f"{tag}: {r['release']} {r['clip']} frame {i} track {k} ({r['prompt']})  {a.method}  "
                                   f"IoU {float(r['iou']):.3f}  range ratio {float(r['range_ratio']):.2f}  axis angle {float(r['axis_angle']):.0f} deg  "
                                   f"n {r['n']}   green = LiDAR, orange = model", fill=(0, 0, 0))
        name = f"{tag}__{a.method}__{r['release']}__{r['clip'].replace('/', '__')}__f{i:02d}__t{k}"
        sheet.save(out / f"{name}.png")
        np.savez_compressed(out / f"{name}.npz", G=G, P=P, us=us, vs=vs, crop=crop, crop_origin=np.array([A, B]),
                            box_lidar_centre=bg[0], box_lidar_dims=bg[1], box_lidar_R=bg[2],
                            box_model_centre=bp[0], box_model_dims=bp[1], box_model_R=bp[2],
                            row=json.dumps(r))
        print(f"  {tag:<8s} {name}.png")


if __name__ == "__main__":
    main()
