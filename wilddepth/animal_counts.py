#!/usr/bin/env python3
"""Per-animal task, Step 4: how many animal-frames, tracks and snippets pass each point threshold.

  python animal_counts.py --points results/animal_points.csv

Counts per release at 30 / 100 / 300 LiDAR points (after the outlier rule), then the counts under the
settings of per_animal_config.json: depth measures (n_depth), shape measures (n_shape and span), and the
axis angle (shape measures and elongation). Ends with the decision point of the task sheet: fewer than
about 20 snippets with any animal-frame at the shape threshold -> report depth, range and order only.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

from wdanimals import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default="results/animal_points.csv")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rows = list(csv.DictReader(open(a.points)))
    for r in rows:
        r["n"] = int(r["n_after"]); r["sw"] = float(r["span_w"]); r["sh"] = float(r["span_h"])
        r["el"] = float(r["elongation"])
    releases = sorted({r["release"] for r in rows})

    def count(test, label):
        print(f"\n{label}")
        print(f"  {'release':<20s}{'animal-frames':>14s}{'tracks':>9s}{'clips':>8s}{'snippets':>10s}")
        tot = defaultdict(set); nf = 0
        for rel in releases + ["ALL"]:
            sel = [r for r in rows if (rel == "ALL" or r["release"] == rel) and test(r)]
            tr = {(r["release"], r["clip"], r["track"]) for r in sel}
            cl = {(r["release"], r["clip"]) for r in sel}
            sn = {(r["release"], r["snippet"]) for r in sel}
            print(f"  {rel:<20s}{len(sel):>14d}{len(tr):>9d}{len(cl):>8d}{len(sn):>10d}")
        return len({(r["release"], r["snippet"]) for r in rows if test(r)})

    count(lambda r: True, "all animal-frames with a mask")
    for n in (1, 30, 100, 300):
        count(lambda r, n=n: r["n"] >= n, f"at least {n} LiDAR point(s)")
    sp = cfg["shape_min_span"]
    count(lambda r: r["n"] >= cfg["n_depth"], f"depth measures: n >= {cfg['n_depth']}")
    shape = lambda r: r["n"] >= cfg["n_shape"] and r["sw"] >= sp and r["sh"] >= sp
    n_shape_snips = count(shape, f"shape measures: n >= {cfg['n_shape']} and span >= {sp} in width and height")
    count(lambda r: r["n"] >= cfg["n_shape"], f"  (for comparison: n >= {cfg['n_shape']} without the span rule)")
    count(lambda r: shape(r) and r["el"] >= cfg["min_elongation"],
          f"axis angle: shape measures and elongation >= {cfg['min_elongation']}")
    print(f"\ndecision point: {n_shape_snips} snippets have an animal-frame at the shape threshold "
          f"-> {'shape measures can be reported' if n_shape_snips >= 20 else 'report depth, range and order only'}")
    no_pts = sorted({(r["release"], r["snippet"]) for r in rows} - {(r["release"], r["snippet"]) for r in rows if r["n"] >= cfg["n_depth"]})
    print(f"snippets with masks but no animal-frame at n_depth ({len(no_pts)}): " + ", ".join(f"{a}/{b}" for a, b in no_pts))


if __name__ == "__main__":
    main()
