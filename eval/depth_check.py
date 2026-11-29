"""Depth-model accuracy against laser-mesh depth (ARKitScenes), to choose the room stage's depth source.

For sampled turn frames of each scene, true depth is rendered from the scan mesh with the frame's recorded pose and
intrinsics (z-buffer of mesh vertices). For each model:
  scale_ratio   median(model / true) per frame          1.0 = metric scale right
  scale_spread  p90/p10 of scale_ratio across frames     1.0 = consistent from frame to frame
  absrel_shape  mean |model*k - true| / true, k = per-frame median ratio: shape error once scale is fixed
  floor_vs_wall per frame: median ratio on floor pixels / on wall-band pixels: 1.0 = no distortion between them

  uv run --with plyfile python eval/depth_check.py --models depthpro dav2-indoor-large --frames 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arkit_room as A  # noqa: E402
from claimagent import depth as D  # noqa: E402

SCENES = ["42445441", "47430485", "47333920"]


def render_truth(scene: str, V: np.ndarray, T: np.ndarray, ts: float, K: np.ndarray, W: int, H: int):
    i = int(np.argmin(np.abs(T[:, 0] - ts)))
    R, t = A._rotvec_to_R(T[i, 1:4]), T[i, 4:7]
    Pc = V @ R.T + t
    z = Pc[:, 2]
    ok = z > 0.1
    u = np.round(K[0, 0] * Pc[ok, 0] / z[ok] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Pc[ok, 1] / z[ok] + K[1, 2]).astype(int)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zz, wz = z[ok][m], V[ok][m][:, 2]
    order = np.argsort(-zz)                      # far first, near overwrites
    depth = np.full((H, W), np.nan)
    height = np.full((H, W), np.nan)
    depth[v[m][order], u[m][order]] = zz[order]
    height[v[m][order], u[m][order]] = wz[order]
    return depth, height


def main() -> None:
    from plyfile import PlyData
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["depthpro"])
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    a = ap.parse_args()
    out = {}
    for model in a.models:
        rows = []
        for sc in a.scenes:
            v = PlyData.read(str(A.DATA / sc / f"{sc}_3dod_mesh.ply"))["vertex"]
            V = np.c_[v["x"], v["y"], v["z"]].astype(np.float64)
            floor_z = A._layer(V[:, 2], *np.percentile(V[:, 2], [0.5, 40]))
            pin = next((A.DATA / sc / "vga_wide_intrinsics").glob("*.pincam")).read_text().split()
            W, H, fx, fy, cx, cy = map(float, pin)
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            t_abs, T = A._track(sc)
            win = A.turn_window(sc)
            fr = [x for x in A.vga_frames(sc) if win[0] <= x[0] - t_abs[0] <= win[1]]
            for ts, f in [fr[int(i)] for i in np.linspace(0, len(fr) - 1, a.frames)]:
                gt, hz = render_truth(sc, V, T, ts, K, int(W), int(H))
                r = D.estimate(cv2.imread(str(f)), model=model)
                dep = r.depth if r.depth.shape == gt.shape else cv2.resize(r.depth, (int(W), int(H)))
                g = np.isfinite(gt) & (gt > 0.2) & (dep > 0)
                if g.sum() < 500:
                    continue
                ratio = dep[g] / gt[g]
                k = 1 / np.median(ratio)
                fl = g & (np.abs(hz - floor_z) < 0.08)
                wl = g & (hz > floor_z + 0.5) & (hz < floor_z + 1.8)
                fvw = (float(np.median(dep[fl] / gt[fl]) / np.median(dep[wl] / gt[wl]))
                       if fl.sum() > 200 and wl.sum() > 200 else None)
                rows.append({"scene": sc, "frame": f.name, "scale_ratio": float(np.median(ratio)),
                             "absrel_shape": float(np.mean(np.abs(dep[g] * k - gt[g]) / gt[g])),
                             "floor_vs_wall": fvw, "model_focal": r.focal_px, "true_focal": fx})
        sr = np.array([x["scale_ratio"] for x in rows])
        fv = np.array([x["floor_vs_wall"] for x in rows if x["floor_vs_wall"] is not None])
        out[model] = {"frames": len(rows),
                      "scale_ratio_median": round(float(np.median(sr)), 2),
                      "scale_spread_p90_p10": round(float(np.percentile(sr, 90) / np.percentile(sr, 10)), 2),
                      "absrel_shape_mean": round(float(np.mean([x["absrel_shape"] for x in rows])), 3),
                      "floor_vs_wall_median": round(float(np.median(fv)), 2) if len(fv) else None,
                      "floor_vs_wall_spread": (round(float(np.percentile(fv, 90) / np.percentile(fv, 10)), 2)
                                               if len(fv) > 3 else None),
                      "per_scene_scale": {sc: round(float(np.median([x["scale_ratio"] for x in rows
                                                                     if x["scene"] == sc])), 2)
                                          for sc in a.scenes if any(x["scene"] == sc for x in rows)}}
        print(model, json.dumps(out[model]), flush=True)
    bench = A.REPO_ROOT / "datasets" / "bench"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "report_depth_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
