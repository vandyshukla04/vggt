"""Per-animal analysis: the LiDAR points of one animal in one frame. Used by Step 3 (animal_points.py)
and Step 6 (evaluate_animals.py), so both work on exactly the same points."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def load_config(path=None) -> dict:
    return json.loads(Path(path or HERE / "per_animal_config.json").read_text())


def load_K(release_root: Path) -> np.ndarray:
    return np.loadtxt(Path(release_root) / "calibration" / "intrinsic_1080p_rectified.txt").reshape(3, 3)


def backproject(us, vs, z, K) -> np.ndarray:
    """Pixel centres and Z depth -> camera-frame points (x right, y down, z forward)."""
    x = (us + 0.5 - K[0, 2]) / K[0, 0]
    y = (vs + 0.5 - K[1, 2]) / K[1, 1]
    return np.stack([x * z, y * z, z], axis=1)


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def elongation(P: np.ndarray) -> float:
    """First / second PCA eigenvalue of a 3D point set (nan with fewer than 3 points)."""
    if len(P) < 3:
        return float("nan")
    w = np.linalg.eigvalsh(np.cov((P - P.mean(0)).T))[::-1]
    return float(w[0] / w[1]) if w[1] > 0 else float("inf")


def object_points(lab: np.ndarray, depth: np.ndarray, k: int, cfg: dict) -> dict | None:
    """LiDAR points of object k in one frame.
    lab: (H,W) instance labels, 0 = background. depth: (H,W) LiDAR Z depth in metres, 0 = no point.
    Steps: erode the mask; take the LiDAR pixels inside; drop depths farther than
    min(max_tol, max(min_tol, factor * 1.4826 * MAD)) from their median. The contrast is the median LiDAR depth
    in a ring outside the mask (ring_inner..ring_outer px from it, no other mask) over the median inside.
    Returns None when the object is not in the frame."""
    m = lab == k
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return None
    H, W = lab.shape
    pad = cfg["ring_outer_px"] + 2
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
    mc = m[y0:y1, x0:x1].astype(np.uint8)
    anyc = (lab[y0:y1, x0:x1] > 0).astype(np.uint8)
    dc = depth[y0:y1, x0:x1]
    valid = np.isfinite(dc) & (dc > cfg["min_depth_m"])
    # the image border is not an object boundary: pixels outside the image count as mask for the erosion
    er = cv2.erode(mc, _disk(cfg["erosion_px"]), borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    out = dict(mask_area=int(ys.size), eroded_area=int(er.sum()), bbox=(int(xs.min()), int(ys.min()),
               int(xs.max()), int(ys.max())), crop=(int(x0), int(y0)), eroded=er)
    vv, uu = np.nonzero(er & valid)
    g = dc[vv, uu].astype(np.float64)
    out.update(n_before=int(g.size), us_all=uu + x0, vs_all=vv + y0, g_all=g)
    if g.size:
        med = float(np.median(g))
        mad = float(np.median(np.abs(g - med)))
        tol = min(cfg["outlier_max_tol_m"], max(cfg["outlier_min_tol_m"], cfg["outlier_mad_factor"] * 1.4826 * mad))
        keep = np.abs(g - med) <= tol
    else:
        med = mad = tol = float("nan")
        keep = np.zeros(0, bool)
    us, vs, gk = uu[keep] + x0, vv[keep] + y0, g[keep]
    ey, ex = np.nonzero(er)
    if gk.size and ey.size:
        span_w = (us.max() - us.min() + 1) / (ex.max() - ex.min() + 1)
        span_h = (vs.max() - vs.min() + 1) / (ey.max() - ey.min() + 1)
    else:
        span_w = span_h = 0.0
    ring = (cv2.dilate(mc, _disk(cfg["ring_outer_px"])).astype(bool)
            & ~cv2.dilate(anyc, _disk(cfg["ring_inner_px"])).astype(bool) & valid)
    rv, ru = np.nonzero(ring)
    rd = dc[rv, ru]
    out.update(keep=keep, us=us, vs=vs, g=gk, n_after=int(gk.size), median_all=med, mad=mad, tol=tol,
               median_depth=float(np.median(gk)) if gk.size else float("nan"),
               span_w=float(span_w), span_h=float(span_h), ring_us=ru + x0, ring_vs=rv + y0, ring_n=int(rd.size),
               contrast=float(np.median(rd) / np.median(gk)) if rd.size and gk.size else float("nan"))
    return out
