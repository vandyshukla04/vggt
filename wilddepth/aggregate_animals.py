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
    v = np.sort(np.asarray(v, float))            # sorted: the interval does not depend on the row order
    if v.size < 2:
        return [float("nan")] * 2
    m = np.random.default_rng(seed).choice(v, (n, v.size)).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _unused_over_snippets(per_snip: dict) -> dict:
    v = np.array([x for x in per_snip.values() if np.isfinite(x)])
    if v.size == 0:
        return {"n_snippets": 0}
    return {"n_snippets": int(v.size), "median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "mean": float(v.mean()), "ci95": bootstrap(v)}


class Table:
    """One CSV as arrays, with integer ids for the grouping levels (snippet > clip > track)."""

    def __init__(self, path, value_cols, track_col=None):
        cols = defaultdict(list)
        with open(path) as fh:
            rd = csv.reader(fh)
            head = next(rd)
            ix = {c: i for i, c in enumerate(head)}
            need = ["release", "snippet", "clip", "method"] + ([track_col] if track_col else []) + value_cols
            for row in rd:
                for c in need:
                    cols[c].append(row[ix[c]])
        self.n = len(cols["release"])
        self.release = np.array(cols["release"]); self.method = np.array(cols["method"])
        self.snippet = np.array(cols["snippet"]); self.clip = np.array(cols["clip"])
        self.v = {c: np.array(cols[c], float) for c in value_cols}

        def ids(*arrs):
            key = np.char.add(np.char.add(arrs[0], "|"), arrs[1]) if len(arrs) > 1 else arrs[0]
            for x in arrs[2:]:
                key = np.char.add(np.char.add(key, "|"), x)
            return np.unique(key, return_inverse=True)[1]
        self.snip_id = ids(self.release, self.snippet)
        self.clip_id = ids(self.release, self.clip)
        self.track_id = ids(self.release, self.clip, np.array(cols[track_col])) if track_col else None

    def snippet_means(self, value, sel, levels):
        """Mean within the finest level, then upwards to the snippet. levels: list of id arrays, finest first,
        ending with snip_id. Returns the array of snippet means."""
        ok = sel & np.isfinite(value)
        if not ok.any():
            return np.zeros(0)
        val, ids = value[ok], [l[ok] for l in levels]
        for j in range(len(ids) - 1):
            u, first, inv = np.unique(ids[j], return_index=True, return_inverse=True)
            val = np.bincount(inv, val) / np.bincount(inv)
            ids = [None] * (j + 1) + [l[first] for l in ids[j + 1:]]
        u, inv = np.unique(ids[-1], return_inverse=True)
        return np.bincount(inv, val) / np.bincount(inv)


def stats(v) -> dict:
    v = np.asarray(v, float)
    if v.size == 0:
        return {"n_snippets": 0}
    return {"n_snippets": int(v.size), "median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "mean": float(v.mean()), "ci95": bootstrap(v)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--config", default=None, help="default: <prefix>_config.json written by evaluate_animals.py")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config or f"{a.prefix}_config.json").read_text())
    cfg = cfg.get("config", cfg)
    ex_clips = [tuple(x) if isinstance(x, list) else x for x in cfg.get("excluded_clips", [])]
    ex_snips = [tuple(x) if isinstance(x, list) else x for x in cfg.get("excluded_snippets", [])]

    def excluded(T):
        ex = np.zeros(T.n, bool)
        for arr, items in ((T.clip, ex_clips), (T.snippet, ex_snips)):
            for it in items:
                ex |= ((T.release == it[0]) & (arr == it[1])) if isinstance(it, tuple) else (arr == it)
        return ex

    base_cols = ["abs_rel", "range_ratio", "relief", "axis_angle", "iou", "centre_rel", "dim_ratio_1",
                 "dim_ratio_2", "dim_ratio_3", "rot_diff", "median_depth_m"]
    A = Table(f"{a.prefix}_animals.csv", base_cols, track_col="track")
    with np.errstate(divide="ignore", invalid="ignore"):
        A.v["range_log"] = np.where(A.v["range_ratio"] > 0, np.log(A.v["range_ratio"]), np.nan)
    A.v["range_abs_log"] = np.abs(A.v["range_log"])
    PR = Table(f"{a.prefix}_pairs.csv", ["correct"])
    BG = Table(f"{a.prefix}_background.csv", ["abs_rel"])
    exA, exP, exB = excluded(A), excluded(PR), excluded(BG)
    methods = list(dict.fromkeys(A.method.tolist()))
    releases = sorted(set(A.release.tolist()))

    def summary(m, keepA, keepP, keepB):
        sel = (A.method == m) & keepA
        fin = {c: sel & np.isfinite(A.v[c]) for c in ("abs_rel", "axis_angle", "iou")}
        out = {"n_animal_frames": {c: int(f.sum()) for c, f in fin.items()},
               "n_tracks": int(np.unique(A.track_id[fin["abs_rel"]]).size)}
        for c in MEAS:
            out[c] = stats(A.snippet_means(A.v[c], sel, [A.track_id, A.clip_id, A.snip_id]))
        sp = (PR.method == m) & keepP
        out["order_acc"] = stats(PR.snippet_means(PR.v["correct"], sp, [PR.clip_id, PR.snip_id]))
        out["n_pairs"] = int(sp.sum())
        sb = (BG.method == m) & keepB
        out["background_abs_rel"] = stats(BG.snippet_means(BG.v["abs_rel"], sb, [BG.clip_id, BG.snip_id]))

        def share(c, test):
            v = A.v[c][sel & np.isfinite(A.v[c])]
            return {"n": int(v.size), "share": float(np.mean(test(v))) if v.size else float("nan")}
        out["pooled"] = {"range_within_10pct": share("range_ratio", lambda v: np.abs(v - 1) <= 0.10),
                         "range_within_25pct": share("range_ratio", lambda v: np.abs(v - 1) <= 0.25),
                         "axis_angle_under_15deg": share("axis_angle", lambda v: v < 15),
                         "iou_over_0.5": share("iou", lambda v: v > 0.5)}
        return out

    res = {"config": cfg, "methods": {}}
    for m in methods:
        R = {}
        for tag, (kA, kP, kB) in (("all", (np.ones(A.n, bool), np.ones(PR.n, bool), np.ones(BG.n, bool))),
                                  ("without_excluded", (~exA, ~exP, ~exB))):
            S = {"overall": summary(m, kA, kP, kB)}
            for rel in releases:
                S[f"release={rel}"] = summary(m, kA & (A.release == rel), kP & (PR.release == rel), kB & (BG.release == rel))
            d = A.v["median_depth_m"]
            for name, lo, hi in BINS:   # pairs and background have no single animal depth: not split by depth
                S[f"depth={name}"] = summary(m, kA & (d >= lo) & (d < hi), kP, kB)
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
