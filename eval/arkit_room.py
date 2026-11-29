"""Room-measurement and item benchmark on Apple ARKitScenes (public, research licence; NOT the submission ground truth).

Each ARKitScenes capture is an iPad video of a real home plus a gravity-aligned 3D mesh of the scanned space and
labelled 3D boxes for 17 furniture/appliance classes. That gives what no stock-footage site has: real room dimensions
and an item list for the same video.

Ground truth (from the mesh, metres, z up):
  floor / ceiling height = densest horizontal layers near the bottom / top of the mesh
  footprint              = occupancy of all mesh points between floor and ceiling on a 5 cm grid, holes filled
  floor area             = footprint area; length/width = its minimum-area rectangle
  wall area              = footprint perimeter (polygon simplified to 10 cm) x ceiling height (gross, like ours)
  Caveat: the mesh covers what the capturer scanned, which in open-plan homes can run into the next room.

System input (what a live sweep would give): the video only.
  The capture is a walk-around, not the turn-on-the-spot our agent asks for. To simulate that turn we use the
  dataset's camera track ONLY to choose which time window to feed in (the one with the most turning and least walking);
  the room stage itself sees just those video frames and never the poses or the mesh.
  Items: frames sampled across the whole video go to the normal items stage.

  uv run --with plyfile python eval/arkit_room.py 42445441 [47430485 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from claimagent.config import REPO_ROOT, get_settings  # noqa: E402
from claimagent.ingest_video import frame_quality  # noqa: E402
from claimagent.instrument import summarize  # noqa: E402
from claimagent.runs import Run  # noqa: E402

DATA = REPO_ROOT / "datasets" / "arkitscenes"

# ARKitScenes class -> our item category; fixtures we deliberately exclude (built-in) map to None.
CLASS_MAP = {"cabinet": {"storage", "furniture", "shelving"}, "table": {"table"}, "chair": {"seating"},
             "sofa": {"seating"}, "stool": {"seating"}, "shelf": {"shelving", "storage"}, "tv_monitor": {"electronics"},
             "bed": {"furniture"}, "refrigerator": {"appliance"}, "oven": {"appliance"}, "stove": {"appliance"},
             "washer": {"appliance"}, "dishwasher": {"appliance"},
             "sink": None, "toilet": None, "bathtub": None, "fireplace": None}


# ------------------------------------------------------------------ ground truth from the mesh
def _layer(z: np.ndarray, lo: float, hi: float) -> float:
    sel = z[(z >= lo) & (z <= hi)]
    h, e = np.histogram(sel, bins=max(10, int((hi - lo) / 0.02)))
    i = int(np.argmax(h))
    return float((e[i] + e[i + 1]) / 2)


def mesh_truth(scene: str) -> dict:
    from plyfile import PlyData
    v = PlyData.read(str(DATA / scene / f"{scene}_3dod_mesh.ply"))["vertex"]
    P = np.c_[v["x"], v["y"], v["z"]].astype(np.float64)
    z = P[:, 2]
    zlo, zhi = np.percentile(z, [0.5, 99.5])
    floor = _layer(z, zlo, zlo + 0.4 * (zhi - zlo))
    ceil = _layer(z, zhi - 0.4 * (zhi - zlo), zhi)
    # ceiling counts only if it is a real dense layer (scanned), not just the tallest furniture
    ceil_pts = np.sum(np.abs(z - ceil) < 0.05)
    height = ceil - floor if ceil_pts > 0.02 * len(z) else None
    g = 0.05
    mn = P[:, :2].min(0)

    def grid(pts):
        ij = np.floor((pts[:, :2] - mn) / g).astype(int)
        m = np.zeros(np.floor((P[:, :2].max(0) - mn) / g).astype(int) + 1, np.uint8)
        m[ij[:, 0], ij[:, 1]] = 255
        return m

    def disk(m):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(m / g) | 1, int(m / g) | 1))

    # Floor seen in the scan, grown 30 cm to reach under furniture standing against the walls, limited to cells that
    # hold any mesh point (so it stops at the walls), holes filled. Then an opening with a 1.2 m disk cuts off
    # hallways/doorways and stray points seen through doors; the largest remaining region is the room.
    floor_m = grid(P[np.abs(z - floor) < 0.06])
    any_m = cv2.morphologyEx(grid(P[(z > floor - 0.05) & (z < floor + 2.0)]), cv2.MORPH_CLOSE, disk(0.15))
    # Furniture hides much of the floor, so the room is everything the scan saw from floor to 2 m (bounded by the
    # walls), holes filled; the floor layer is only used for the floor height above.
    room_m = any_m
    del floor_m
    cnts, _ = cv2.findContours(room_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(room_m)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, disk(1.2))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    # (the opening rounds the room's corners slightly: < 2% of the area, conservative)
    filled = np.where(lab == k, 255, 0).astype(np.uint8)
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area = float((filled > 0).sum() * g * g)
    dbg = cv2.cvtColor(any_m, cv2.COLOR_GRAY2BGR) // 3
    dbg[filled > 0] = (0, 160, 0)
    cv2.imwrite(str(DATA / scene / "truth_footprint.png"), cv2.resize(dbg, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    poly = cv2.approxPolyDP(c, 0.10 / g, True)
    perim = float(cv2.arcLength(poly, True) * g)
    (_, _), (a, b), _ = cv2.minAreaRect(c.astype(np.float32))
    L, W = max(a, b) * g, min(a, b) * g
    return {"floor_z": round(floor, 3), "length_m": round(L, 2), "width_m": round(W, 2),
            "height_m": round(height, 2) if height else None,
            "floor_area_m2": round(area, 2), "wall_area_m2": round(perim * height, 2) if height else None,
            "rect_fill": round(area / (L * W), 2), "corners": int(len(poly))}


def mesh_wall_truth(scene: str, win) -> dict | None:
    """Tape-measure-style truth: wall-to-wall distances from the laser mesh's own wall planes. Vertex normals come
    from the mesh faces and are turned to face the turn centre; the four walls are then found as in
    roomgeom.manhattan_room (dominant wall angle, outer strong plane per side) on this complete, metric geometry.
    An overlay (truth_walls.png) is written for visual checking, since this shares the system's wall logic."""
    from plyfile import PlyData
    from claimagent.roomgeom import manhattan_room
    ply = PlyData.read(str(DATA / scene / f"{scene}_3dod_mesh.ply"))
    v = ply["vertex"]
    V = np.c_[v["x"], v["y"], v["z"]].astype(np.float64)
    F = np.vstack(ply["face"]["vertex_indices"]).astype(np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    t_abs, T = _track(scene)
    sel = (T[:, 0] - t_abs[0] >= win[0]) & (T[:, 0] - t_abs[0] <= win[1])
    C = np.array([-_rotvec_to_R(x[1:4]).T @ x[4:7] for x in T[sel]]).mean(0)
    P = V - C
    flip = np.sum(vn * P, axis=1) > 0          # face the turn centre
    vn[flip] *= -1
    box = manhattan_room(P, vn, rel=0.5)
    if box is None:
        return None
    # overlay
    g = 0.05
    mn = P[:, :2].min(0)
    ij = np.floor((P[:, :2] - mn) / g).astype(int)
    img = np.zeros(tuple(ij.max(0) + 1) + (3,), np.uint8)
    img[ij[:, 0], ij[:, 1]] = (90, 90, 90)
    cs = np.array(box["corners"])
    pts = np.int32([[(y - mn[1]) / g, (x - mn[0]) / g] for x, y in cs])
    cv2.polylines(img, [pts], True, (0, 220, 0), 1)
    cv2.imwrite(str(DATA / scene / "truth_walls.png"), cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    return {"length_m": round(box["length_m"], 2), "width_m": round(box["width_m"], 2),
            "floor_area_m2": round(box["area_m2"], 2), "height_m": round(box["height_m"], 2) if box["height_m"] else None,
            "wall_area_m2": round(box["perimeter_m"] * box["height_m"], 2) if box["height_m"] else None}


def item_truth(scene: str) -> Counter:
    ann = json.loads((DATA.parent / "arkitscenes" / "ann" / f"{scene}.json").read_text()) \
        if (DATA / "ann" / f"{scene}.json").exists() else \
        json.loads(next((DATA / scene).glob("*annotation*.json")).read_text())
    return Counter(o["label"] for o in ann["data"])


# ------------------------------------------------------------------ choose the turn window from the camera track
def _rotvec_to_R(r: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(r.reshape(3, 1))
    return R


def turn_window(scene: str, max_spread_m: float = 0.8) -> tuple[float, float, float, float]:
    """(start_s, end_s, yaw_coverage_deg, spread_m) of the window with the most heading change while the camera stays
    within max_spread_m of one spot. Times are seconds from the start of the track (= start of the video)."""
    T = np.loadtxt(DATA / scene / "lowres_wide.traj")
    t = T[:, 0] - T[0, 0]
    Rs = [_rotvec_to_R(r) for r in T[:, 1:4]]
    # The track is world->camera: camera centre c = -R^T t, viewing direction R^T [0,0,1].
    C = np.array([-R.T @ tr for R, tr in zip(Rs, T[:, 4:7])])
    fwd = np.array([R.T @ np.array([0, 0, 1.0]) for R in Rs])
    yaw = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
    best = (0.0, 0.0, 0.0, 0.0)
    j = 0
    n = len(t)
    for i in range(n):
        j = max(j, i)
        while j + 1 < n and np.max(np.linalg.norm(C[i:j + 2, :2] - C[i:j + 2, :2].mean(0), axis=1)) <= max_spread_m:
            j += 1
        cov = float(np.degrees(yaw[i:j + 1].max() - yaw[i:j + 1].min()))
        if cov > best[2] + 1:
            spread = float(np.max(np.linalg.norm(C[i:j + 1, :2] - C[i:j + 1, :2].mean(0), axis=1)))
            best = (float(t[i]), float(t[j]), cov, spread)
    return best


# ------------------------------------------------------------------ build a run from the video
import os
ORACLE_POSITION = os.getenv("ORACLE_POSITION") == "1"
PAN_MS_OFFSET = 10_000_000   # turn frames live on their own timeline so the room_pan window holds only them
TRACK_TO_CV = np.eye(3)   # the track is world->camera in OpenCV axes already: `check_axes` gives 0.33 deg median
                          # disagreement with image homographies (1.73 deg with an ARKit y/z flip)


def _track(scene: str):
    T = np.loadtxt(DATA / scene / "lowres_wide.traj")
    return T[:, 0], T


def track_R_wc(T: np.ndarray, ts_abs: float) -> np.ndarray:
    """Camera-to-world rotation (OpenCV camera axes) at an absolute track timestamp. Rotation only; the position is
    never used, matching what a phone's orientation sensor provides."""
    i = int(np.argmin(np.abs(T[:, 0] - ts_abs)))
    return (TRACK_TO_CV @ _rotvec_to_R(T[i, 1:4])).T


def vga_frames(scene: str) -> list[tuple[float, Path]]:
    out = []
    for f in (DATA / scene / "vga_wide").glob("*.png"):
        out.append((float(f.stem.split("_")[-1]), f))
    return sorted(out)


def build_run(scene: str, win: tuple[float, float], sensor: bool, items_frames: int = 24, tag: str = "") -> Run:
    """Items: frames sampled across the whole .mov. Turn: the dataset's 640x480 frames (exactly timestamped against
    the motion track) inside the turn window at ~3 fps; with sensor=True each carries the track's rotation as R_wc."""
    video = DATA / scene / f"{scene}.mov"
    import shutil
    from claimagent.config import RUNS_DIR
    shutil.rmtree(RUNS_DIR / f"arkit_{scene}{tag}", ignore_errors=True)   # frames/index.jsonl appends: start clean
    run = Run.create(f"arkit_{scene}{tag}")
    item_paths = []
    if not video.exists():          # held-out room scenes: no video downloaded, room stage only
        items_frames = 0
        dur = float(np.ptp(_track(scene)[0]))
    cap = cv2.VideoCapture(str(video))
    if video.exists():
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    for ts in (np.linspace(0.5, dur - 0.5, items_frames) if items_frames else []):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        if max(fr.shape[:2]) > 1920:
            sc = 1920 / max(fr.shape[:2])
            fr = cv2.resize(fr, (int(fr.shape[1] * sc), int(fr.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        ms = int(ts * 1000)
        rel = f"frames/f_{ms:09d}.jpg"
        cv2.imwrite(str(run.root / rel), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        run.append_jsonl("frames/index.jsonl", {"ms": ms, "path": rel, "w": fr.shape[1], "h": fr.shape[0],
                                                 **frame_quality(fr), "shelf": None})
        item_paths.append(rel)
    cap.release()
    t_abs, T = _track(scene)
    t0 = t_abs[0]
    last = -1.0
    for ts_abs, f in vga_frames(scene):
        rel_s = ts_abs - t0
        if not (win[0] <= rel_s <= win[1]) or rel_s - last < 1 / 3 - 1e-3:
            continue
        last = rel_s
        fr = cv2.imread(str(f))
        ms = PAN_MS_OFFSET + int(rel_s * 1000)
        rel = f"frames/f_{ms:09d}.jpg"
        cv2.imwrite(str(run.root / rel), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        entry = {"ms": ms, "path": rel, "w": fr.shape[1], "h": fr.shape[0], **frame_quality(fr), "shelf": None}
        if sensor:
            entry["R_wc"] = np.round(track_R_wc(T, ts_abs), 5).tolist()
            if ORACLE_POSITION:   # diagnostic only: how much error comes from the capturer walking during the turn
                i = int(np.argmin(np.abs(T[:, 0] - ts_abs)))
                R = _rotvec_to_R(T[i, 1:4])
                c = -R.T @ T[i, 4:7]
                entry["t_w"] = np.round(c, 4).tolist()
        run.append_jsonl("frames/index.jsonl", entry)
    run.append_jsonl("events.jsonl", {"ms": PAN_MS_OFFSET, "type": "room_pan",
                                      "start_ms": PAN_MS_OFFSET + int(win[0] * 1000),
                                      "end_ms": PAN_MS_OFFSET + int(win[1] * 1000)})
    run.write_json("sweep.json", {"id": run.root.name, "captured_at": "", "device": "ARKitScenes iPad video",
                                  "duration_s": round(dur, 1), "country": "US"})
    run.write_stage("keyframes", {"segments": [], "room_frames": item_paths, "review": []})
    return run


def check_axes(scene: str, n: int = 40) -> dict:
    """Agreement between image-homography rotations and track rotations (via TRACK_TO_CV) on consecutive turn frames."""
    from claimagent.roomgeom import intrinsics, rotation_between
    t_abs, T = _track(scene)
    win = turn_window(scene)
    fr = [(ts, f) for ts, f in vga_frames(scene) if win[0] <= ts - t_abs[0] <= win[1]][::3][:n]
    pin = next((DATA / scene / "vga_wide_intrinsics").glob("*.pincam"))
    w, h, fx, fy, cx, cy = map(float, pin.read_text().split())
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    res = []
    for (ta, fa), (tb, fb) in zip(fr, fr[1:]):
        Ri = rotation_between(cv2.imread(str(fa)), cv2.imread(str(fb)), K)
        if Ri is None:
            continue
        Rt = track_R_wc(T, tb).T @ track_R_wc(T, ta)          # d_b = R d_a, same convention as rotation_between
        res.append(float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ri @ Rt.T)[0]))))
    return {"pairs": len(res), "median_disagreement_deg": round(float(np.median(res)), 2) if res else None}


def true_scale_factor(scene: str, win, n: int = 8) -> float:
    """1 / median(model depth / laser depth) over n turn frames: the correction a perfect scale reference would apply."""
    from plyfile import PlyData
    from depth_check import render_truth
    from claimagent import depth as D
    v = PlyData.read(str(DATA / scene / f"{scene}_3dod_mesh.ply"))["vertex"]
    V = np.c_[v["x"], v["y"], v["z"]].astype(np.float64)
    W, H, fx, fy, cx, cy = map(float, next((DATA / scene / "vga_wide_intrinsics").glob("*.pincam")).read_text().split())
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    t_abs, T = _track(scene)
    fr = [x for x in vga_frames(scene) if win[0] <= x[0] - t_abs[0] <= win[1]]
    ratios = []
    for ts, f in [fr[int(i)] for i in np.linspace(0, len(fr) - 1, n)]:
        gt, _ = render_truth(scene, V, T, ts, K, int(W), int(H))
        dep = D.estimate(cv2.imread(str(f))).depth
        g = np.isfinite(gt) & (gt > 0.2)
        if g.sum() > 500:
            ratios.append(np.median(dep[g] / gt[g]))
    return float(1 / np.median(ratios))


def score_items(found: list[dict], truth: Counter) -> dict:
    ours = Counter()
    for it in found:
        ours[it["category"]] += int(it.get("quantity", 1) or 1)
    rows, hit, tot = [], 0, 0
    pool = ours.copy()
    for cls, n in sorted(truth.items(), key=lambda kv: -kv[1]):
        cats = CLASS_MAP.get(cls)
        if cats is None:
            rows.append({"class": cls, "truth": n, "matched": None, "note": "built-in fixture, excluded by design"})
            continue
        m = 0
        for c in cats:
            take = min(n - m, pool[c])
            pool[c] -= take
            m += take
        hit += m
        tot += n
        rows.append({"class": cls, "truth": n, "matched": m})
    return {"recall": round(hit / tot, 2) if tot else None, "matched": hit, "truth_movable": tot, "rows": rows,
            "ours_by_category": dict(ours)}


def pct(a, b):
    return None if a is None or b in (None, 0) else round((a - b) / b * 100, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--skip-items", action="store_true")
    ap.add_argument("--mode", choices=["images", "sensor", "both"], default="both")
    ap.add_argument("--items-only", action="store_true", help="only the items stage (no room), scored vs labels")
    a = ap.parse_args()
    from claimagent.cli import run_stage
    settings = get_settings()
    out = []
    if a.items_only:
        for sc in a.scenes:
            run = build_run(sc, turn_window(sc)[:2], sensor=False, tag="_items")
            run_stage("items", run, settings)
            res = {"scene": sc, **score_items(run.read_stage("items")["items"], item_truth(sc)),
                   "cost": summarize(run)["cost_usd"]}
            out.append(res)
            print(json.dumps(res, ensure_ascii=False), flush=True)
        (REPO_ROOT / "datasets" / "bench" / "report_arkit_items.json").write_text(json.dumps(out, indent=1))
        return
    for sc in a.scenes:
        gt = mesh_truth(sc)
        win = turn_window(sc)
        modes = ["images", "sensor"] if a.mode == "both" else [a.mode]
        for i, mode in enumerate(modes):
            run = build_run(sc, win[:2], sensor=(mode == "sensor"), tag=f"_{mode}")
            do_items = not a.skip_items and i == 0
            if do_items:
                run_stage("items", run, settings)
            run_stage("room", run, settings)
            room = run.read_stage("room")
            r, diag = room["room"], room.get("diagnostics", {})
            part = diag.get("partial_view_not_reported") or {}
            res = {"scene": sc, "mode": mode, "truth": gt, "wall_rel": os.getenv("ROOM_WALL_REL", "0.5"),
                   "wall_weight": os.getenv("ROOM_WALL_WEIGHT", "area"),
                   "frame_scale": os.getenv("ROOM_FRAME_SCALE", "floor"), "depth_model": os.getenv("DEPTH_MODEL", "default"),
                   "turn_window_s": [round(win[0], 1), round(win[1], 1)], "track_turn_deg": round(win[2]),
                   "track_spread_m": round(win[3], 2),
                   "system": {k: r.get(k) for k in ("length_m", "width_m", "height_m", "floor_area_m2", "wall_area_m2",
                                                    "shape", "confidence", "scale_method")},
                   "system_coverage_deg": round(diag.get("coverage_deg") or 0),
                   "chained": f"{diag.get('chained_frames')}/{diag.get('turn_frames')}",
                   "scale_factor": diag.get("scale_factor"), "partial_view": part,
                   "review": [x["reason"] for x in room.get("review", [])],
                   "err_pct": {k: pct(r.get(k) if r.get(k) is not None else part.get(k), gt.get(k))
                               for k in ("floor_area_m2", "wall_area_m2", "height_m", "length_m", "width_m")},
                   "cost": summarize(run)["cost_usd"]}
            # "with a perfect scale reference" (what a marker would give): the depth model's true scale error on
            # this scene's turn frames, measured against laser-mesh depth; lengths x k, areas x k^2. Diagnostic only.
            if mode == "sensor" and r.get("floor_area_m2"):
                k = true_scale_factor(sc, win)
                res["perfect_scale"] = {"k": round(k, 3), "err_pct": {
                    key: pct(r[key] * (k * k if key.endswith("area_m2") else k), gt.get(key))
                    for key in ("floor_area_m2", "wall_area_m2", "height_m", "length_m", "width_m")
                    if r.get(key) is not None}}
            wt = mesh_wall_truth(sc, win)
            if wt:
                res["truth_walls"] = wt
                res["err_pct_vs_walls"] = {k: pct(r.get(k), wt.get(k)) for k in
                                           ("floor_area_m2", "wall_area_m2", "height_m", "length_m", "width_m")}
            if do_items and run.has_stage("items"):
                res["items"] = score_items(run.read_stage("items")["items"], item_truth(sc))
            out.append(res)
            print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    bench = REPO_ROOT / "datasets" / "bench"
    bench.mkdir(parents=True, exist_ok=True)
    tag = os.getenv("BENCH_TAG", "")
    (bench / f"report_arkit_room{('_' + tag) if tag else ''}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
