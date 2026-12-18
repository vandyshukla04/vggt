#!/usr/bin/env python3
"""Per-animal task, Step 0: depth convention of the LiDAR PNGs, intrinsics, and a scene-level recheck.

  python step0_conventions.py --clips clips/*.json --eval results/eval.json --method cut3r
  python step0_conventions.py --selftest

1. Intrinsics: prints calibration/intrinsic_1080p_rectified.txt of each release and the horizontal FOV.
2. Convention: a LiDAR PNG value is either Z (distance along the optical axis) or range (distance along
   the ray). They differ by up to 1/cos(half FOV) at the image edge. Test: back-project the LiDAR pixels
   of the lower image half under both readings and fit a plane (RANSAC). Flat ground is a plane only
   under the correct reading, so the reading with the smaller residual is the convention. Frames where
   the ground is not flat or not visible give no clear answer; the script reports the vote over frames.
3. Recheck: recomputes clip-scale AbsRel for three clips of one method and compares with the JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wdcommon import load_clips, pred_path, read_depth


def load_K(release_root: Path) -> np.ndarray:
    return np.loadtxt(release_root / "calibration" / "intrinsic_1080p_rectified.txt").reshape(3, 3)


def backproject(us, vs, d, K, reading):
    """Pixel centres + depth value -> camera-frame points, reading the value as 'z' or 'range'."""
    x = (us + 0.5 - K[0, 2]) / K[0, 0]
    y = (vs + 0.5 - K[1, 2]) / K[1, 1]
    z = d if reading == "z" else d / np.sqrt(1.0 + x * x + y * y)
    return np.stack([x * z, y * z, z], axis=1)


def plane_residual(P, rng, iters=200, thr_rel=0.01):
    """RANSAC plane; returns (inlier share, median |distance| / median depth) for the best plane."""
    best = (0.0, np.inf)
    scale = np.median(P[:, 2])
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        dist = np.abs((P - a) @ (n / nn))
        inl = float(np.mean(dist < thr_rel * scale))
        if inl > best[0]:
            best = (inl, float(np.median(dist) / scale))
    return best


def convention_vote(clipsets, n_frames, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for C in clipsets:
        K = load_K(C["root"])
        frames = [(c, f) for c in C["clips"] for f in c["frames"][::48]]
        for i in rng.choice(len(frames), min(n_frames, len(frames)), replace=False):
            clip, f = frames[i]
            gt = read_depth(C["root"] / f["depth"], C["depth_scale"])
            vs, us = np.nonzero((gt > 0.1) & (np.arange(gt.shape[0])[:, None] > 0.55 * gt.shape[0]))
            if us.size < 500:
                continue
            sel = rng.choice(us.size, min(us.size, 4000), replace=False)
            d = gt[vs[sel], us[sel]]
            rz = plane_residual(backproject(us[sel], vs[sel], d, K, "z"), rng)
            rr = plane_residual(backproject(us[sel], vs[sel], d, K, "range"), rng)
            rows.append((C["release"], clip["id"], f["stem"], rz, rr))
    return rows


def recheck(clipsets, eval_json, method, preds_dir):
    import evaluate as E
    R = json.loads(Path(eval_json).read_text())
    ref = {(r["release"], r["id"]): r["clip_abs_rel"] for r in R["methods"][method]["clips"]}
    a = argparse.Namespace(min_depth=R["config"]["min_depth"], max_depth=R["config"]["max_depth"],
                           min_points=R["config"]["min_points"])
    n = 0
    for C in clipsets:
        for clip in C["clips"][:: max(1, len(C["clips"]) // 2)][:1]:
            pp = pred_path(preds_dir, method, C["release"], clip["id"])
            if not pp.is_file():
                continue
            r = E.score_clip(clip, E.load_gt(clip, C["root"], C["depth_scale"], a), np.load(pp), a)
            new = r["stats"]["clip"].result()["abs_rel"]
            old = ref[(C["release"], clip["id"])]
            print(f"  {C['release']} {clip['id']}: recomputed {new:.6f}  JSON {old:.6f}  "
                  f"{'MATCH' if abs(new - old) < 1e-9 else 'DIFFERS'}")
            n += 1
    print(f"  {n} clips rechecked")


def selftest():
    rng = np.random.default_rng(0)
    K = np.array([[900.0, 0, 960], [0, 1070.0, 540], [0, 0, 1]])
    us = rng.uniform(0, 1920, 4000); vs = rng.uniform(620, 1080, 4000)
    x = (us + 0.5 - 960) / 900; y = (vs + 0.5 - 540) / 1070
    z = 1.5 / y                                   # ground plane 1.5 m below a level camera
    for truth in ("z", "range"):
        d = z if truth == "z" else z * np.sqrt(1 + x * x + y * y)
        rz = plane_residual(backproject(us, vs, d, K, "z"), rng)
        rr = plane_residual(backproject(us, vs, d, K, "range"), rng)
        got = "z" if rz[1] < rr[1] else "range"
        print(f"  stored as {truth:<5s}: residual z-reading {rz[1]:.5f}, range-reading {rr[1]:.5f} -> detected {got}"
              f"  {'OK' if got == truth else 'WRONG'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--eval", default="results/eval.json")
    ap.add_argument("--method", default="cut3r")
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--n_frames", type=int, default=40, help="frames per release for the convention test")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    clipsets = [load_clips(c) for c in a.clips]
    print("== 1. intrinsics (rectified 1080p)")
    for C in clipsets:
        K = load_K(C["root"])
        W = C["clips"][0]["image_size"][0]
        print(f"  {C['release']:<18s} fx {K[0,0]:.1f} fy {K[1,1]:.1f} cx {K[0,2]:.1f} cy {K[1,2]:.1f}  "
              f"horizontal FOV {2*np.degrees(np.arctan(W/2/K[0,0])):.1f} deg  "
              f"range/Z at the image corner {np.sqrt(1+(W/2/K[0,0])**2+(540/K[1,1])**2):.2f}")
    print("== 2. depth convention (plane fit to LiDAR points in the lower image half)")
    rows = convention_vote(clipsets, a.n_frames)
    for rel in sorted({r[0] for r in rows}):
        rr = [r for r in rows if r[0] == rel]
        clear = [r for r in rr if max(r[3][0], r[4][0]) > 0.5 and abs(np.log(r[3][1] / r[4][1])) > np.log(1.5)]
        vz = sum(r[3][1] < r[4][1] for r in clear)
        print(f"  {rel:<18s} frames {len(rr)}, clear {len(clear)}: Z fits better in {vz}, range fits better in {len(clear)-vz}; "
              f"median residual z {np.median([r[3][1] for r in rr]):.4f}, range {np.median([r[4][1] for r in rr]):.4f}")
    print("== 3. scene-level recheck against", a.eval)
    recheck(clipsets, a.eval, a.method, a.preds_dir)


if __name__ == "__main__":
    main()
