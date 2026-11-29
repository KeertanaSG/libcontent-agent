"""Pure geometry for room measurement (no models, no I/O), unit-tested in tests/test_roomgeom.py.

Pipeline used by the room stage:
  rotation_between(f0, f1, K)   relative camera rotation for a turn-on-the-spot pan, from a feature homography
                                (pure rotation: H = K R K^-1). Returns None when the motion is not rotation-like.
  backproject(depth, K, step)   depth map -> 3-D points in camera coordinates (x right, y down, z forward).
  fit_plane_ransac(points)      robust plane fit.
  footprint(xy)                 room outline from wall points seen from above: minimum-area rectangle, plus a
                                polygon when the outline is clearly not rectangular.
"""

from __future__ import annotations

from dataclasses import dataclass

import os

import cv2
import numpy as np


def intrinsics(focal_px: float, w: int, h: int) -> np.ndarray:
    return np.array([[focal_px, 0, w / 2], [0, focal_px, h / 2], [0, 0, 1]], dtype=np.float64)


def rotation_between(img0: np.ndarray, img1: np.ndarray, K: np.ndarray, min_inlier_ratio: float = 0.5
                     ) -> np.ndarray | None:
    """R such that a viewing direction in camera 0 maps to camera 1: d1 = R d0. None if not a clean rotation."""
    g0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY) if img0.ndim == 3 else img0
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1
    orb = cv2.ORB_create(3000)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 50 or len(k1) < 50:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(matches) < 40:
        return None
    p0 = np.float32([k0[m.queryIdx].pt for m in matches])
    p1 = np.float32([k1[m.trainIdx].pt for m in matches])
    H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if H is None or mask.mean() < min_inlier_ratio:
        return None
    R = np.linalg.inv(K) @ H @ K
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        return None
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return R if angle < 60 else None


def backproject(depth: np.ndarray, K: np.ndarray, step: int = 4, max_depth: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """Returns (points Nx3 in camera coords, image rows of each point)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth[::step, ::step]
    pts = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1).reshape(-1, 3)
    rows = v.reshape(-1)
    ok = (pts[:, 2] > 0.2) & (pts[:, 2] < max_depth)
    return pts[ok], rows[ok]


def fit_plane_ransac(pts: np.ndarray, iters: int = 500, thresh: float = 0.03, seed: int = 0
                     ) -> tuple[np.ndarray, float, np.ndarray]:
    """(unit normal n, offset d, inlier mask) with n.p + d = 0 on the plane."""
    rng = np.random.default_rng(seed)
    best_inl = None
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(pts @ n - n @ s[0]) < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl
    c = pts[best_inl].mean(0)
    _, _, vt = np.linalg.svd(pts[best_inl] - c, full_matrices=False)  # full U would be N x N (8 GB at 45k points)
    n = vt[-1] / np.linalg.norm(vt[-1])
    return n, float(-n @ c), best_inl


@dataclass
class Footprint:
    length_m: float
    width_m: float
    rect_area_m2: float
    area_m2: float              # polygon area when non-rectangular, else the rectangle area
    perimeter_m: float
    shape: str
    corners: list[list[float]]


def footprint(xy: np.ndarray, trim_pct: float = 2.0) -> Footprint:
    """Room outline from wall points projected on the floor. The outer trim drops stray far points (e.g. depth through
    a window). Rectangle = cv2.minAreaRect of the hull; if the hull fills < 85% of it, report the simplified polygon."""
    c = np.median(xy, axis=0)
    r = np.linalg.norm(xy - c, axis=1)
    keep = xy[r <= np.percentile(r, 100 - trim_pct)].astype(np.float32)
    hull = cv2.convexHull(keep)
    (cx, cy), (a, b), ang = cv2.minAreaRect(hull)
    rect_area = float(a * b)
    hull_area = float(cv2.contourArea(hull))
    length, width = max(a, b), min(a, b)
    if rect_area > 0 and hull_area / rect_area < 0.85:
        poly = cv2.approxPolyDP(hull, 0.05 * cv2.arcLength(hull, True), True)
        return Footprint(length, width, rect_area, float(cv2.contourArea(poly)), float(cv2.arcLength(poly, True)),
                         f"polygon ({len(poly)} corners)", poly.reshape(-1, 2).round(3).tolist())
    box = cv2.boxPoints(((cx, cy), (a, b), ang))
    return Footprint(length, width, rect_area, rect_area, 2 * (a + b), "rectangle", box.round(3).tolist())


def camera_to_world_from_device(alpha: float, beta: float, gamma: float, screen_deg: float = 0.0) -> np.ndarray:
    """Camera-to-world rotation (OpenCV camera axes: x right, y down, z out of the back camera) from a browser
    DeviceOrientationEvent (W3C: R_world_device = Rz(alpha) Rx(beta) Ry(gamma), world z up) and the screen orientation
    angle. The captured video follows the screen, so the device frame is first turned by -screen angle about its z."""
    def rx(d):
        c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def ry(d):
        c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def rz(d):
        c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    return rz(alpha) @ rx(beta) @ ry(gamma) @ rz(-screen_deg) @ np.diag([1.0, -1.0, -1.0])


def matched_points(img0: np.ndarray, img1: np.ndarray, max_feats: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    """ORB matches between two frames that survive a homography RANSAC (pixel coords). Empty arrays if too few."""
    g0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY) if img0.ndim == 3 else img0
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1
    orb = cv2.ORB_create(max_feats)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    empty = np.zeros((0, 2), np.float32)
    if d0 is None or d1 is None or len(k0) < 30 or len(k1) < 30:
        return empty, empty
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(m) < 30:
        return empty, empty
    p0 = np.float32([k0[x.queryIdx].pt for x in m])
    p1 = np.float32([k1[x.trainIdx].pt for x in m])
    H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if H is None or mask.sum() < 25:
        return empty, empty
    keep = mask.ravel().astype(bool)
    return p0[keep], p1[keep]


def focal_from_rotations(pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], w: int, h: int) -> float | None:
    """Focal length (px) that best explains feature motion given known camera rotations (from the phone's sensor).
    Each pair is (points in frame a, matching points in frame b, R with d_b = R d_a). For a pure rotation the image
    motion is the homography K R K^-1, which depends only on the focal length once the principal point is the image
    centre, so a 1-D search suffices. Returns None if the evidence is too thin or the optimum sits at the search edge."""
    pairs = [p for p in pairs if len(p[0]) >= 25 and np.degrees(np.arccos(np.clip((np.trace(p[2]) - 1) / 2, -1, 1))) > 2]
    if len(pairs) < 4:
        return None
    cands = np.geomspace(0.4 * w, 3.0 * w, 120)
    errs = []
    for f in cands:
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        Ki = np.linalg.inv(K)
        e = []
        for pa, pb, R in pairs:
            H = K @ R @ Ki
            q = cv2.perspectiveTransform(pa.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
            e.append(np.median(np.linalg.norm(q - pb, axis=1)))
        errs.append(float(np.median(e)))
    i = int(np.argmin(errs))
    if i in (0, len(cands) - 1):
        return None
    return float(cands[i])


def footprint_radial(xy: np.ndarray, bins: int = 72, q: float | None = None, min_pts: int = 15) -> Footprint | None:
    """Room outline for a turn on the spot (camera at the origin, inside the room): in each angular sector the wall is
    taken at the q-quantile of horizontal distance of wall-height points (furniture sits nearer, stray points through
    windows farther). Sectors with too few points are filled by interpolation. Rectangle vs polygon rule as footprint()."""
    import os
    q = float(os.getenv("ROOM_WALL_QUANTILE", "0.85")) if q is None else q
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    rad = np.linalg.norm(xy, axis=1)
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    r = np.full(bins, np.nan)
    for k in range(bins):
        sel = (ang >= edges[k]) & (ang < edges[k + 1])
        if sel.sum() >= min_pts:
            r[k] = np.quantile(rad[sel], q)
    ok = ~np.isnan(r)
    if ok.sum() < bins * 0.6:
        return None
    centres = (edges[:-1] + edges[1:]) / 2
    r = np.interp(centres, centres[ok], r[ok], period=2 * np.pi)
    poly = np.stack([r * np.cos(centres), r * np.sin(centres)], -1).astype(np.float32)
    (cx, cy), (a, b), angd = cv2.minAreaRect(poly)
    rect_area = float(a * b)
    area = float(cv2.contourArea(poly))
    length, width = max(a, b), min(a, b)
    if rect_area > 0 and area / rect_area < 0.85:
        simp = cv2.approxPolyDP(poly, 0.03 * cv2.arcLength(poly, True), True)
        return Footprint(length, width, rect_area, area, float(cv2.arcLength(simp, True)),
                         f"polygon ({len(simp)} corners)", simp.reshape(-1, 2).round(3).tolist())
    box = cv2.boxPoints(((cx, cy), (a, b), angd))
    return Footprint(length, width, rect_area, rect_area, 2 * (a + b), "rectangle", box.round(3).tolist())


def grid_points_normals(depth: np.ndarray, K: np.ndarray, step: int = 4, max_depth: float = 12.0
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Camera-frame points and unit surface normals (facing the camera) on a pixel grid of a depth map."""
    z = depth[::step, ::step].astype(np.float64)
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)
    n = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    flip = np.sum(n * X, axis=-1) > 0                 # make normals face the camera
    n[flip] *= -1
    ok = (z > 0.2) & (z < max_depth) & np.isfinite(n).all(-1)
    return X[ok], n[ok]


def _peak(values: np.ndarray, lo: float, hi: float, bin_m: float = 0.04, w: np.ndarray | None = None
          ) -> tuple[float | None, int]:
    if len(values) < 30:
        return None, 0
    hist, e = np.histogram(values, bins=max(5, int((hi - lo) / bin_m)), range=(lo, hi), weights=w)
    hist = np.convolve(hist, np.ones(3), "same")
    k = int(np.argmax(hist))
    return float((e[k] + e[k + 1]) / 2), int(hist[k])


def _outer_wall(coord: np.ndarray, w: np.ndarray | None = None, bin_m: float = 0.05, rel: float = 0.3,
                min_count: int = 40, lo: float = 0.3, hi: float = 15.0, near: float | None = None,
                ) -> tuple[float | None, int]:
    """Position of a wall (or the ceiling) on one side: the farthest density peak with at least `rel` of the strongest
    peak's support. Points are weighted by the surface area they stand for (w ~ range^2), so a far wall is not
    outvoted by a near cabinet front just because it covers fewer pixels. Furniture sits nearer than the wall;
    scraps seen through a doorway are farther but small."""
    keep = (coord > lo) & (coord < hi)
    coord = coord[keep]
    if len(coord) < min_count:
        return None, 0
    w = None if w is None else w[keep]
    hist, e = np.histogram(coord, bins=int((hi - lo) / bin_m), range=(lo, hi), weights=w)
    hist = np.convolve(hist, np.ones(3), "same")
    cnt, _ = np.histogram(coord, bins=int((hi - lo) / bin_m), range=(lo, hi))
    cnt = np.convolve(cnt, np.ones(3), "same")
    top = hist.max()
    peaks = [k for k in range(1, len(hist) - 1)
             if hist[k] >= hist[k - 1] and hist[k] >= hist[k + 1] and hist[k] >= rel * top and cnt[k] >= min_count]
    if not peaks:
        return None, 0
    k = peaks[-1]
    if near is not None:
        # Walls stand at or beyond where the visible floor/ceiling stop (furniture can hide the floor's edge, never
        # push it past the wall): the first strong peak at or beyond that edge, else the outermost.
        mode = os.getenv("ROOM_WALL_PICK", "extent_out")
        pos = [(e[j] + e[j + 1]) / 2 for j in peaks]
        if mode == "extent":
            k = min(peaks, key=lambda j: abs((e[j] + e[j + 1]) / 2 - near))
        else:
            beyond = [j for j, x in zip(peaks, pos) if x >= near - 0.15]
            k = beyond[0] if beyond else peaks[-1]
    return float((e[k] + e[k + 1]) / 2), int(cnt[k])


def manhattan_room(P: np.ndarray, N: np.ndarray, rel: float | None = None) -> dict | None:
    """Rectangular room from gravity-aligned points P (z up, camera near the origin) and their normals N.
    Floor: densest level of up-facing surfaces below the camera. Ceiling: the highest strong level of down-facing
    surfaces (shelf undersides and cabinet tops sit lower). Wall angle: dominant horizontal normal direction modulo
    90 degrees. Each of the four walls: the outer strong peak of wall points facing back towards the camera. All
    densities are weighted by the area each point stands for (range^2). None when the floor or a wall is missing.
    ROOM_WALL_REL / ROOM_WALL_WEIGHT (area|none) exist for the benchmark's parameter study."""
    import os
    rel = float(os.getenv("ROOM_WALL_REL", "0.5")) if rel is None else rel
    w = np.sum(P * P, axis=1) if os.getenv("ROOM_WALL_WEIGHT", "area") == "area" else np.ones(len(P))
    fsel = (N[:, 2] > 0.9) & (P[:, 2] < -0.3)
    floor_z, fcount = _peak(P[fsel][:, 2], -4, 0, w=w[fsel])
    if floor_z is None:
        return None
    csel = (N[:, 2] < -0.9) & (P[:, 2] > 0.3)
    ceil_z, ccount = _outer_wall(P[csel][:, 2], w[csel], bin_m=0.04, rel=rel, lo=0.3, hi=4.0)
    h = P[:, 2] - floor_z
    top = (ceil_z - floor_z - 0.15) if ceil_z is not None else 2.2
    wall = (np.abs(N[:, 2]) < 0.3) & (h > 0.15) & (h < top)
    if wall.sum() < 200:
        return None
    phi = np.arctan2(N[wall, 1], N[wall, 0]) % (np.pi / 2)
    hist, e = np.histogram(phi, bins=90, range=(0, np.pi / 2), weights=w[wall])
    hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(7), "same")[3:-3]
    theta = float((e[np.argmax(hist)] + e[np.argmax(hist) + 1]) / 2)
    c, s = np.cos(theta), np.sin(theta)
    x, y, ww = P[wall, 0], P[wall, 1], w[wall]
    u, v = x * c + y * s, -x * s + y * c
    nu, nv = N[wall, 0] * c + N[wall, 1] * s, -N[wall, 0] * s + N[wall, 1] * c
    near = {"+u": None, "-u": None, "+v": None, "-v": None}
    if os.getenv("ROOM_WALL_PICK", "extent_out") in ("extent", "extent_out"):
        # walls stand where the floor and ceiling surfaces stop: robust extent of horizontal surfaces on each side
        hz = (np.abs(N[:, 2]) > 0.9) & ((h < 0.1) | (h > top - 0.05))
        hu, hv = P[hz, 0] * c + P[hz, 1] * s, -P[hz, 0] * s + P[hz, 1] * c
        if hz.sum() > 500:
            near = {"+u": float(np.percentile(hu, 99)), "-u": float(-np.percentile(hu, 1)),
                    "+v": float(np.percentile(hv, 99)), "-v": float(-np.percentile(hv, 1))}
    sides = {"+u": _outer_wall(u[nu < -0.7], ww[nu < -0.7], rel=rel, near=near["+u"]),
             "-u": _outer_wall(-u[nu > 0.7], ww[nu > 0.7], rel=rel, near=near["-u"]),
             "+v": _outer_wall(v[nv < -0.7], ww[nv < -0.7], rel=rel, near=near["+v"]),
             "-v": _outer_wall(-v[nv > 0.7], ww[nv > 0.7], rel=rel, near=near["-v"])}
    if any(p is None for p, _ in sides.values()):
        return None
    u1, u0, v1, v0 = sides["+u"][0], -sides["-u"][0], sides["+v"][0], -sides["-v"][0]
    du, dv = u1 - u0, v1 - v0
    corners_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    corners = [[round(a * c - b * s, 3), round(a * s + b * c, 3)] for a, b in corners_uv]
    return {"length_m": max(du, dv), "width_m": min(du, dv), "area_m2": du * dv, "perimeter_m": 2 * (du + dv),
            "corners": corners, "theta_deg": round(np.degrees(theta), 1), "floor_z": floor_z, "ceiling_z": ceil_z,
            "height_m": (ceil_z - floor_z) if ceil_z is not None else None,
            "support": {k: n for k, (_, n) in sides.items()}, "floor_support": fcount, "ceiling_support": ccount}
