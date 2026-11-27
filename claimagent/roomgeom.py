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
