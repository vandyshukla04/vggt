"""Per-animal analysis: the LiDAR points of one animal in one frame. Used by Step 3 (animal_points.py)
and Step 6 (evaluate_animals.py), so both work on exactly the same points."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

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


def erode(m: np.ndarray, r: float) -> np.ndarray:
    """Pixels of m farther than r px from every pixel outside m. Outside the image counts as inside m:
    the image border is not an object boundary."""
    return distance_transform_edt(m) > r if not m.all() else m.astype(bool)


def dilate(m: np.ndarray, r: float) -> np.ndarray:
    """Pixels within r px of m."""
    return distance_transform_edt(~m.astype(bool)) <= r if m.any() else np.zeros(m.shape, bool)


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
    mc = m[y0:y1, x0:x1]
    anyc = lab[y0:y1, x0:x1] > 0
    dc = depth[y0:y1, x0:x1]
    valid = np.isfinite(dc) & (dc > cfg["min_depth_m"])
    er = erode(mc, cfg["erosion_px"])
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
    ring = dilate(mc, cfg["ring_outer_px"]) & ~dilate(anyc, cfg["ring_inner_px"]) & valid
    rv, ru = np.nonzero(ring)
    rd = dc[rv, ru]
    out.update(keep=keep, us=us, vs=vs, g=gk, n_after=int(gk.size), median_all=med, mad=mad, tol=tol,
               median_depth=float(np.median(gk)) if gk.size else float("nan"),
               span_w=float(span_w), span_h=float(span_h), ring_us=ru + x0, ring_vs=rv + y0, ring_n=int(rd.size),
               contrast=float(np.median(rd) / np.median(gk)) if rd.size and gk.size else float("nan"))
    return out


# ----------------------------------------------------------------------------- boxes (as WildLIFT fits them)
def wildlift_filter(P: np.ndarray, factor: float = 1.5) -> np.ndarray:
    """WildLIFT's outlier filter before the box fit (wildlift/rt/pipeline.py, filter_outliers, IQR mode):
    keep points whose distance to the centroid lies in [Q1 - factor*IQR, Q3 + factor*IQR]."""
    if len(P) < 10:
        return P
    d = np.linalg.norm(P - P.mean(0), axis=1)
    q1, q3 = np.percentile(d, 25), np.percentile(d, 75)
    return P[(d >= max(0.0, q1 - factor * (q3 - q1))) & (d <= q3 + factor * (q3 - q1))]


def pca_axes(P: np.ndarray):
    """Centroid and principal axes (columns, largest variance first) of a point set."""
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    return c, v[:, ::-1], w[::-1]


def pca_box(P: np.ndarray):
    """WildLIFT's box (compute_oriented_bbox_pca): PCA axes, min/max extent along each.
    Returns (centre, dimensions, rotation with the axes as columns) or None with fewer than 3 points."""
    if len(P) < 3:
        return None
    c, R, _ = pca_axes(P)
    t = (P - c) @ R
    lo, hi = t.min(0), t.max(0)
    return c + R @ ((lo + hi) / 2), hi - lo, R


def _grid_share(da, Ra, ca, db, Rb, cb, n):
    t = (np.arange(n) + 0.5) / n - 0.5
    g = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3) * da
    q = ((g @ Ra.T + ca) - cb) @ Rb
    return float(np.mean(np.all(np.abs(q) <= db / 2 + 1e-12, axis=1)))


def box_iou(A, B) -> float:
    """3D IoU of two oriented boxes (centre, dimensions, rotation with axes as columns). Exact: the
    intersection is the convex body cut out by the 12 face planes. Computed in the frame of box A scaled
    to a unit cube, which keeps thin boxes well conditioned. 0 if one box has no volume, nan if both have none."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError
    (ca, da, Ra), (cb, db, Rb) = A, B
    va, vb = float(np.prod(da)), float(np.prod(db))
    if not (va > 0 or vb > 0):
        return float("nan")
    if not (va > 0 and vb > 0):                # one box is flat (no volume): no shared volume
        return 0.0
    # x = A-frame coordinates divided by A's dimensions: A is |x_i| <= 0.5
    M = (Rb.T @ Ra) * da                       # B-frame coordinates = M x + t
    t = Rb.T @ (ca - cb)
    N = np.vstack([np.eye(3), -np.eye(3), M, -M])
    off = np.concatenate([np.full(6, 0.5), db / 2 - t, db / 2 + t])        # N x <= off
    norm = np.linalg.norm(N, axis=1)
    # largest ball inside all half-spaces: centre = interior point, radius <= 0 means no overlap
    r = linprog([0, 0, 0, -1], A_ub=np.hstack([N, norm[:, None]]), b_ub=off,
                bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    if not r.success or r.x[3] <= 1e-9:
        return 0.0
    try:
        hs = HalfspaceIntersection(np.hstack([N, -off[:, None]]), r.x[:3])
        share = ConvexHull(hs.intersections).volume          # share of A's volume (A is a unit cube here)
    except QhullError:
        share = _grid_share(da, Ra, ca, db, Rb, cb, 48)
    inter = va * min(share, 1.0)
    return float(inter / (va + vb - inter))


def axis_angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Angle between two axes, direction ignored: 0..90 degrees."""
    return float(np.degrees(np.arccos(np.clip(abs(float(u @ v)), 0.0, 1.0))))


def rotation_diff_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Smallest rotation angle between two box frames with the axes kept in order; an axis and its opposite
    are the same axis (PCA does not fix the sign), so the minimum over sign flips is taken."""
    best = 180.0
    for s in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        a = Ra * np.array([s[0], s[1], 1.0])
        a[:, 2] = np.cross(a[:, 0], a[:, 1])
        b = Rb.copy(); b[:, 2] = np.cross(b[:, 0], b[:, 1])
        best = min(best, float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))))
    return best
