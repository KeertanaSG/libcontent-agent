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


def test_device_orientation_portrait_facing_north():
    from claimagent.roomgeom import camera_to_world_from_device
    R = camera_to_world_from_device(0, 90, 0, 0)            # phone upright, screen towards the user
    assert np.allclose(R @ [0, 0, 1], [0, 1, 0], atol=1e-6)   # back camera looks north (world +y)
    assert np.allclose(R @ [0, 1, 0], [0, 0, -1], atol=1e-6)  # image down = world down


def test_device_orientation_turn_and_landscape():
    from claimagent.roomgeom import camera_to_world_from_device
    R = camera_to_world_from_device(90, 90, 0, 0)           # turned 90 deg anticlockwise (seen from above)
    assert np.allclose(R @ [0, 0, 1], [-1, 0, 0], atol=1e-6)
    # landscape (screen angle 90): image down must still be world down when the phone is held sideways upright
    R = camera_to_world_from_device(0, 0, -90, 90)
    assert np.allclose(R @ [0, 1, 0], [0, 0, -1], atol=1e-6)
    assert abs((R @ [0, 0, 1])[2]) < 1e-6                     # camera level


def _synthetic_room(L=5.0, W=3.5, H=2.5, cam=(0.6, -0.4), cam_h=1.4, rot_deg=20, seed=0):
    """Points + camera-facing normals of a box room (camera at the origin, z up), a cabinet front 0.9 m inside the
    +x wall, and a scrap of hallway wall seen through a door beyond the -y wall."""
    rng = np.random.default_rng(seed)
    pts, nrm = [], []

    def add(p, n):
        pts.append(p); nrm.append(np.repeat([n], len(p), 0))
    x0, x1 = -L / 2 - cam[0], L / 2 - cam[0]
    y0, y1 = -W / 2 - cam[1], W / 2 - cam[1]
    zf, zc = -cam_h, H - cam_h
    n = 4000
    add(np.c_[np.full(n, x1), rng.uniform(y0, y1, n), rng.uniform(zf, zc, n)], [-1, 0, 0])
    add(np.c_[np.full(n, x0), rng.uniform(y0, y1, n), rng.uniform(zf, zc, n)], [1, 0, 0])
    add(np.c_[rng.uniform(x0, x1, n), np.full(n, y1), rng.uniform(zf, zc, n)], [0, -1, 0])
    add(np.c_[rng.uniform(x0, x1, n), np.full(n, y0), rng.uniform(zf, zc, n)], [0, 1, 0])
    add(np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), np.full(n, zf)], [0, 0, 1])
    add(np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), np.full(n, zc)], [0, 0, -1])
    add(np.c_[np.full(n // 2, x1 - 0.9), rng.uniform(y0, y0 + 1.2, n // 2), rng.uniform(zf, zf + 1.8, n // 2)], [-1, 0, 0])
    add(np.c_[rng.uniform(0, 0.8, 200), np.full(200, y0 - 2.0), rng.uniform(zf, zf + 2, 200)], [0, 1, 0])
    P, N = np.vstack(pts), np.vstack(nrm)
    P += rng.normal(0, 0.02, P.shape)
    a = np.radians(rot_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return P @ R.T, N @ R.T


def test_manhattan_room_recovers_box_despite_clutter():
    from claimagent.roomgeom import manhattan_room
    P, N = _synthetic_room()
    box = manhattan_room(P, N, rel=0.3)
    assert box is not None
    assert abs(box["length_m"] - 5.0) < 0.1 and abs(box["width_m"] - 3.5) < 0.1
    assert abs(box["height_m"] - 2.5) < 0.08 and abs(box["area_m2"] - 17.5) < 0.8
