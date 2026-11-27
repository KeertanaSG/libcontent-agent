"""Room geometry on synthetic data with known answers (checks the code, not real-world accuracy)."""

from __future__ import annotations

import cv2
import numpy as np

from claimagent.roomgeom import fit_plane_ransac, footprint, intrinsics, rotation_between


def _yaw(deg: float) -> np.ndarray:
    t = np.radians(deg)
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])


def test_rotation_from_pure_pan():
    rng = np.random.default_rng(1)
    img = (rng.random((720, 1280)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(cv2.resize(img[::8, ::8], (1280, 720), interpolation=cv2.INTER_NEAREST), (3, 3), 0)
    K = intrinsics(1000, 1280, 720)
    R_true = _yaw(12)
    H = K @ R_true @ np.linalg.inv(K)
    img1 = cv2.warpPerspective(img, H, (1280, 720))
    R = rotation_between(img, img1, K)
    assert R is not None
    angle = np.degrees(np.arccos(np.clip((np.trace(R @ R_true.T) - 1) / 2, -1, 1)))
    assert angle < 1.0


def _walls(corners, n=400, noise=0.02, rng=np.random.default_rng(2)):
    pts = []
    for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
        t = rng.random(n)[:, None]
        pts.append(np.array([x0, y0]) * (1 - t) + np.array([x1, y1]) * t)
    return np.vstack(pts) + rng.normal(0, noise, (len(corners) * n, 2))


def test_rectangle_room_with_furniture_and_window_noise():
    rng = np.random.default_rng(3)
    walls = _walls([(0, 0), (4, 0), (4, 3), (0, 3)])
    furniture = rng.uniform([0.5, 0.5], [3.5, 2.5], (300, 2))
    through_window = rng.uniform([4.5, 1], [9, 2], (20, 2))   # few far points seen through a window
    fp = footprint(np.vstack([walls, furniture, through_window]))
    assert fp.shape == "rectangle"
    assert abs(fp.length_m - 4) / 4 < 0.05 and abs(fp.width_m - 3) / 3 < 0.05


def test_l_shaped_room_reported_as_polygon():
    walls = _walls([(0, 0), (5, 0), (5, 2), (2, 2), (2, 4), (0, 4)])
    fp = footprint(walls, trim_pct=0)
    true_area = 5 * 2 + 2 * 2
    # convex-hull outline cannot follow the inner corner; polygon area is reported and the shape flagged
    assert fp.shape.startswith("polygon") and abs(fp.area_m2 - true_area) / true_area < 0.25


def test_plane_fit_recovers_floor():
    rng = np.random.default_rng(4)
    floor = np.column_stack([rng.uniform(-2, 2, 500), np.full(500, 1.5), rng.uniform(1, 6, 500)])
    floor += rng.normal(0, 0.005, floor.shape)
    clutter = rng.uniform([-2, -1, 1], [2, 1.4, 6], (200, 3))
    n, d, inl = fit_plane_ransac(np.vstack([floor, clutter]))
    assert abs(abs(n[1]) - 1) < 0.01 and abs(abs(d) - 1.5) < 0.02 and inl[:500].mean() > 0.95
