#!/usr/bin/env python3
"""Per-animal task, Step 7: aggregate the Step 6 tables.

  python aggregate_animals.py --prefix results/per_animal_<date>

Levels: animal-frames are averaged within a track, tracks within a clip, clips within a snippet; every
snippet then counts once. (Depth order: pairs within a clip, clips within a snippet. Background: frames
within a clip, clips within a snippet.) Reported over snippets: median with quartiles, and mean with a
95 % bootstrap interval. Splits: release; animal depth 0-15, 15-40, 40+ m (LiDAR median of the
animal-frame); each with and without the clips and snippets excluded in per_animal_config.json.
Pooled over animal-frames: share with range error within 10 % and 25 %, axis angle under 15 degrees,
box IoU over 0.5. Writes <prefix>_aggregates.json and prints the tables.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MEAS = ["abs_rel", "range_abs_log", "range_log", "relief", "axis_angle", "iou", "centre_rel",
        "dim_ratio_1", "dim_ratio_2", "dim_ratio_3", "rot_diff"]
BINS = [("0-15 m", 0, 15), ("15-40 m", 15, 40), ("40+ m", 40, 1e9)]


def bootstrap(v, n=2000, seed=0):
    v = np.asarray(v, float)
    if v.size < 2:
        return [float("nan")] * 2
    m = np.random.default_rng(seed).choice(v, (n, v.size)).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def over_snippets(per_snip: dict) -> dict:
    v = np.array([x for x in per_snip.values() if np.isfinite(x)])
    if v.size == 0:
        return {"n_snippets": 0}
    return {"n_snippets": int(v.size), "median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "mean": float(v.mean()), "ci95": bootstrap(v)}


def nested_mean(items, depth):
    """items: list of (keys tuple, value). Mean within the last key, then the one before, ... down to `depth` keys."""
    cur = defaultdict(list)
    for k, v in items:
        if np.isfinite(v):
            cur[k].append(v)
    cur = {k: float(np.mean(v)) for k, v in cur.items()}
    while cur and len(next(iter(cur))) > depth:
        nxt = defaultdict(list)
        for k, v in cur.items():
            nxt[k[:-1]].append(v)
        cur = {k: float(np.mean(v)) for k, v in nxt.items()}
    return cur


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--config", default=None, help="default: <prefix>_config.json written by evaluate_animals.py")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config or f"{a.prefix}_config.json").read_text())
    cfg = cfg.get("config", cfg)
    ex_clips = {tuple(x) if isinstance(x, list) else x for x in cfg.get("excluded_clips", [])}
    ex_snips = {tuple(x) if isinstance(x, list) else x for x in cfg.get("excluded_snippets", [])}

    def excluded(r):
        return ((r["release"], r["clip"]) in ex_clips or r["clip"] in ex_clips
                or (r["release"], r["snippet"]) in ex_snips or r["snippet"] in ex_snips)

    A = list(csv.DictReader(open(f"{a.prefix}_animals.csv")))
    for r in A:
        for c in ("abs_rel", "range_ratio", "relief", "axis_angle", "iou", "centre_rel", "dim_ratio_1",
                  "dim_ratio_2", "dim_ratio_3", "rot_diff", "median_depth_m"):
            r[c] = float(r[c])
        r["range_log"] = float(np.log(r["range_ratio"])) if r["range_ratio"] > 0 else float("nan")
        r["range_abs_log"] = abs(r["range_log"])
        r["ex"] = excluded(r)
    PR = list(csv.DictReader(open(f"{a.prefix}_pairs.csv")))
    BG = list(csv.DictReader(open(f"{a.prefix}_background.csv")))
    for r in PR + BG:
        r["ex"] = excluded(r)
    methods = list(dict.fromkeys(r["method"] for r in A))
    releases = sorted({r["release"] for r in A})

    def summary(m, keep):
        rows = [r for r in A if r["method"] == m and keep(r)]
        out = {"n_animal_frames": {c: int(sum(np.isfinite(r[c]) for r in rows)) for c in ("abs_rel", "axis_angle", "iou")},
               "n_tracks": len({(r["release"], r["clip"], r["track"]) for r in rows if np.isfinite(r["abs_rel"])})}
        for c in MEAS:
            out[c] = over_snippets(nested_mean(
                [((r["release"], r["snippet"], r["clip"], r["track"]), r[c]) for r in rows], 2))
        pr = [r for r in PR if r["method"] == m and keep(r)]
        out["order_acc"] = over_snippets(nested_mean(
            [((r["release"], r["snippet"], r["clip"]), float(r["correct"])) for r in pr], 2))
        out["n_pairs"] = len(pr)
        bg = [r for r in BG if r["method"] == m and keep(r)]
        out["background_abs_rel"] = over_snippets(nested_mean(
            [((r["release"], r["snippet"], r["clip"]), float(r["abs_rel"])) for r in bg], 2))

        def share(c, test):
            v = np.array([r[c] for r in rows if np.isfinite(r[c])])
            return {"n": int(v.size), "share": float(np.mean(test(v))) if v.size else float("nan")}
        out["pooled"] = {"range_within_10pct": share("range_ratio", lambda v: np.abs(v - 1) <= 0.10),
                         "range_within_25pct": share("range_ratio", lambda v: np.abs(v - 1) <= 0.25),
                         "axis_angle_under_15deg": share("axis_angle", lambda v: v < 15),
                         "iou_over_0.5": share("iou", lambda v: v > 0.5)}
        return out

    res = {"config": cfg, "methods": {}}
    for m in methods:
        R = {}
        for tag, base in (("all", lambda r: True), ("without_excluded", lambda r: not r["ex"])):
            S = {"overall": summary(m, base)}
            for rel in releases:
                S[f"release={rel}"] = summary(m, lambda r, rel=rel: base(r) and r["release"] == rel)
            for name, lo, hi in BINS:   # pairs and background rows have no animal depth: bins cover animal measures only
                S[f"depth={name}"] = summary(m, lambda r, lo=lo, hi=hi: base(r) and ("median_depth_m" not in r or lo <= r["median_depth_m"] < hi))
            R[tag] = S
        res["methods"][m] = R
    Path(f"{a.prefix}_aggregates.json").write_text(json.dumps(res, indent=1))

    def cell(d, pct=False):
        if not d.get("n_snippets"):
            return "      -      "
        k = 100 if pct else 1
        return f"{k*d['median']:.3g} [{k*d['q25']:.3g}, {k*d['q75']:.3g}]"
    heads = [("abs_rel", "animal AbsRel"), ("background_abs_rel", "backgr. AbsRel"), ("range_abs_log", "|log range|"),
             ("relief", "relief"), ("order_acc", "order acc."), ("axis_angle", "axis angle"), ("iou", "box IoU"),
             ("centre_rel", "centre/diag")]
    for tag in ("all", "without_excluded"):
        if tag == "without_excluded" and not (ex_clips or ex_snips):
            print("\n(no exclusions in the config: 'without excluded' equals 'all')")
            break
        print(f"\n== {tag}: median [quartiles] over snippets")
        print(f"{'method':<11s}" + "".join(f"{h:>22s}" for _, h in heads) + "   snippets (depth/shape)  animal-frames (depth/axis/box)")
        for m in methods:
            o = res["methods"][m][tag]["overall"]
            nf = o["n_animal_frames"]
            print(f"{m:<11s}" + "".join(f"{cell(o[k]):>22s}" for k, _ in heads)
                  + f"   {o['abs_rel'].get('n_snippets', 0)}/{o['iou'].get('n_snippets', 0)}"
                  + f"   {nf['abs_rel']}/{nf['axis_angle']}/{nf['iou']}")
    print(f"\nwrote {a.prefix}_aggregates.json (splits by release and animal depth, means with CI, pooled shares)")


if __name__ == "__main__":
    main()
