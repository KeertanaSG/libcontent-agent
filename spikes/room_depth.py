"""Block 2 room spike: single-frame room geometry from a monocular depth model.

  uv run python spikes/room_depth.py <frame.jpg> [--out spikes/out/room]

Depth Pro gives per-pixel depth and a field-of-view estimate. We back-project to a point cloud, find the floor plane
(RANSAC on the lower image), express points in floor coordinates, find the ceiling, and report camera height, ceiling
height and how far the visible walls extend. Absolute scale here is the depth model's own; in the real stage it is
corrected with a marker or books of known height. This spike only checks the geometry is plausible.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import DepthProForDepthEstimation, DepthProImageProcessor


def ransac_plane(pts: np.ndarray, iters: int = 400, thresh: float = 0.03, rng=np.random.default_rng(0)):
    best, best_inl = None, None
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = -n @ s[0]
        inl = np.abs(pts @ n + d) < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best, best_inl = (n, d), inl
    n, d = best
    # refine with least squares on inliers
    P = pts[best_inl]
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    return n / np.linalg.norm(n), -n @ c, best_inl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=Path("spikes/out/room"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    t0 = time.perf_counter()
    proc = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
    model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf").to(dev).eval()
    t_load = time.perf_counter() - t0

    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    t0 = time.perf_counter()
    with torch.no_grad():
        inputs = proc(images=img, return_tensors="pt").to(dev)
        out = model(**inputs)
    post = proc.post_process_depth_estimation(out, target_sizes=[(H, W)])[0]
    t_inf = time.perf_counter() - t0
    depth = post["predicted_depth"].float().cpu().numpy()
    fov = float(post["field_of_view"]) if post.get("field_of_view") is not None else None
    f = float(post["focal_length"]) if post.get("focal_length") is not None else W / (2 * np.tan(np.radians(35)))

    # back-project (camera coords: x right, y down, z forward), subsample for speed
    step = 4
    v, u = np.mgrid[0:H:step, 0:W:step]
    z = depth[::step, ::step]
    x = (u - W / 2) * z / f
    y = (v - H / 2) * z / f
    pts = np.stack([x, y, z], -1).reshape(-1, 3)
    rows = v.reshape(-1)
    ok = (pts[:, 2] > 0.2) & (pts[:, 2] < 30)

    # floor: plane in the bottom 30% of the image, normal roughly along image "down"
    cand = pts[ok & (rows > 0.7 * H)]
    n, d, _ = ransac_plane(cand)
    if n[1] > 0:  # make the normal point up (camera y is down)
        n, d = -n, -d
    cam_height = d  # distance from camera origin to floor plane along the up normal
    # floor frame: up = n, forward = camera z projected on the floor
    fwd = np.array([0, 0, 1.0]) - n * n[2]
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, n)
    P = pts[ok]
    heights = P @ n + d                       # height above floor
    F = np.stack([P @ right, P @ fwd], -1)    # floor-plane coordinates

    # ceiling: plane among points high above the floor in the top 25% of the image
    top = ok & (rows < 0.25 * H)
    hc = (pts[top] @ n + d)
    ceiling_h = float(np.percentile(hc[hc > 1.8], 90)) if (hc > 1.8).sum() > 50 else None

    walls = (heights > 0.3) & (heights < 2.0)
    fwd_extent = float(np.percentile(F[walls, 1], 98))
    left_extent = float(-np.percentile(F[walls, 0], 2))
    right_extent = float(np.percentile(F[walls, 0], 98))

    # top-down plot
    scale_px = 40
    canvas = np.full((800, 800, 3), 255, np.uint8)
    for (a, b), hgt in zip(F[::3], heights[::3]):
        px, py = int(400 + a * scale_px), int(760 - b * scale_px)
        if 0 <= px < 800 and 0 <= py < 800:
            col = (200, 200, 200) if hgt < 0.1 else ((0, 0, 255) if hgt < 2.0 else (255, 0, 0))
            canvas[py, px] = col
    cv2.circle(canvas, (400, 760), 6, (0, 0, 0), -1)
    cv2.putText(canvas, "camera; grey=floor red=walls/furniture blue=high; 1 m = 40 px", (10, 20), 0, 0.45, (0, 0, 0), 1)
    cv2.imwrite(str(args.out / f"{args.image.stem}_topdown.png"), canvas)
    dvis = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / np.percentile(depth, 98)), cv2.COLORMAP_TURBO)
    cv2.imwrite(str(args.out / f"{args.image.stem}_depth.jpg"), dvis)

    res = {"image": str(args.image), "device": dev, "load_s": round(t_load, 1), "infer_s": round(t_inf, 1),
           "fov_deg": fov, "focal_px": round(f, 1), "camera_height_m": round(float(cam_height), 2),
           "ceiling_height_m": None if ceiling_h is None else round(ceiling_h, 2),
           "visible_extent_m": {"forward": round(fwd_extent, 2), "left": round(left_extent, 2), "right": round(right_extent, 2)},
           "floor_normal_cam": [round(float(c), 3) for c in n]}
    (args.out / f"{args.image.stem}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
