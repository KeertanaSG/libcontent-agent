"""Stage: room. Room dimensions, floor area, wall area and shelved wall area from the same sweep.

Input:  frames (+ events.jsonl {"type": "room_pan", "start_ms", "end_ms"} marking the turn-on-the-spot segment the live
        agent asks for), stages/spines.json + identify.json (books as scale references), stages/items.json (shelving)
Output: stages/room.json {"room": Room, "diagnostics": {...}, "review": [...]}, stages/room_topdown.png

1. Pan frames: the room_pan segment, else keyframes' room_frames, else the items stage's frames, else evenly sampled.
2. Chain camera rotations between consecutive pan frames from feature homographies (roomgeom.rotation_between).
   Frames where the motion is not rotation-like split the chain; the longest chain is used.
3. Depth Pro on each chained frame -> points in camera 0's frame -> floor plane (RANSAC) -> heights above floor.
4. Outline from wall-height points (roomgeom.footprint). Angular coverage of the pan is computed; under 300 degrees
   the outline is only the camera's viewing wedge, so dimensions and areas are left empty (kept in diagnostics).
5. Ceiling: plane parallel to the floor among high points; if the ceiling was never in view, height is left empty.
6. Scale: the depth model's metres are corrected by s = true / model size of a marker (solvePnP distance vs depth)
   or, failing that, of books whose catalogue height is known. With neither, s = 1 and confidence is low.
7. Wall area = perimeter x ceiling height (gross; openings not subtracted). Shelved wall area = front faces of
   shelving items (width x height from depth at the item's box) x quantity.
"""

from __future__ import annotations

from statistics import median

import cv2
import numpy as np

from .. import depth as depthmod
from ..config import Settings
from ..runs import Run
from ..roomgeom import backproject, fit_plane_ransac, footprint, intrinsics, rotation_between
from ..scale import ARUCO_DICT

M2_TO_FT2 = 10.7639
MAX_PAN_FRAMES = 12


def _pan_frames(run: Run) -> list[str]:
    frames = run.read_jsonl("frames/index.jsonl")
    seg = next((e for e in reversed(run.read_jsonl("events.jsonl")) if e.get("type") == "room_pan"), None)
    if seg:
        sel = [f["path"] for f in frames if seg["start_ms"] <= f["ms"] <= seg.get("end_ms", 1e12)]
    elif run.read_jsonl("events.jsonl"):
        sel = []   # a real sweep without a room turn: do not guess the room from shelf frames
    elif run.has_stage("keyframes") and run.read_stage("keyframes").get("room_frames"):
        sel = run.read_stage("keyframes")["room_frames"]
    elif run.has_stage("items"):
        sel = run.read_stage("items")["frames_used"]
    else:
        sel = [f["path"] for f in frames]
    if len(sel) > MAX_PAN_FRAMES:
        sel = [sel[int(i)] for i in np.linspace(0, len(sel) - 1, MAX_PAN_FRAMES)]
    return sel


def _longest_rotation_chain(imgs: list[np.ndarray], K: np.ndarray) -> tuple[list[int], list[np.ndarray]]:
    """Indices of the longest run of consecutive frames linked by clean rotations, and each frame's rotation
    relative to the first frame of that run (d_i = R_i d_0)."""
    best: tuple[list[int], list[np.ndarray]] = ([0], [np.eye(3)])
    cur_idx, cur_R = [0], [np.eye(3)]
    small = [cv2.resize(i, (960, int(960 * i.shape[0] / i.shape[1]))) for i in imgs]
    Ks = K.copy()
    Ks[:2] *= 960 / imgs[0].shape[1]
    for i in range(1, len(imgs)):
        R = rotation_between(small[i - 1], small[i], Ks)
        if R is None:
            if len(cur_idx) > len(best[0]):
                best = (cur_idx, cur_R)
            cur_idx, cur_R = [i], [np.eye(3)]
        else:
            cur_idx.append(i)
            cur_R.append(R @ cur_R[-1])
    if len(cur_idx) > len(best[0]):
        best = (cur_idx, cur_R)
    return best


def _coverage_deg(Rs: list[np.ndarray], up: np.ndarray, hfov_deg: float) -> float:
    """Union of horizontal angles seen by the chained frames."""
    seen = np.zeros(360, bool)
    for R in Rs:
        fwd = R.T @ np.array([0, 0, 1.0])
        fwd = fwd - up * (fwd @ up)
        yaw = np.degrees(np.arctan2(fwd[0], fwd[2]))
        for a in np.arange(yaw - hfov_deg / 2, yaw + hfov_deg / 2):
            seen[int(round(a)) % 360] = True
    return float(seen.sum())


def _marker_scale(img: np.ndarray, dep: np.ndarray, K: np.ndarray, marker_cm: float) -> float | None:
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None or not len(ids):
        return None
    c = max(corners, key=lambda c: cv2.contourArea(c.reshape(-1, 2)))
    s = marker_cm / 100 / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
    ok, _, tvec = cv2.solvePnP(obj, c.reshape(4, 2).astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    mask = np.zeros(dep.shape, np.uint8)
    cv2.fillConvexPoly(mask, c.reshape(4, 2).astype(np.int32), 1)
    model_z = float(np.median(dep[mask.astype(bool)]))
    return float(tvec[2, 0]) / model_z if model_z > 0 else None


def _book_scale(run: Run, depth_cache: dict) -> tuple[float | None, int]:
    if not (run.has_stage("spines") and run.has_stage("identify")):
        return None, 0
    ident = {b["id"]: b for b in run.read_stage("identify")["books"]}
    refs = [b for b in run.read_stage("spines")["books"] if b["orientation"] == "upright"
            and ident.get(b["id"], {}).get("catalogue_height_cm")]
    by_img: dict[str, list[dict]] = {}
    for b in refs:
        by_img.setdefault(b["frame_ref"], []).append(b)
    ratios = []
    for image, books in sorted(by_img.items(), key=lambda kv: -len(kv[1]))[:2]:
        img = cv2.imread(str(run.root / image))
        d = depth_cache.setdefault(image, depthmod.estimate(img))
        for b in books:
            x0, y0, x1, y1 = (int(v) for v in b["bbox_px"])
            z = float(np.median(d.depth[y0:y1, x0:x1]))
            est_cm = z * (y1 - y0) / d.focal_px * 100
            if est_cm > 0:
                ratios.append(ident[b["id"]]["catalogue_height_cm"] / est_cm)
    if len(ratios) < 3:
        return None, len(ratios)
    m = median(ratios)
    kept = [r for r in ratios if abs(r - m) / m <= 0.15]  # drop other-edition references
    return (median(kept), len(kept)) if len(kept) >= 3 else (None, len(kept))


def run(run: Run, settings: Settings) -> dict:
    paths = _pan_frames(run)
    if not paths:
        review = [{"ref_id": "room", "reason": "No room turn was filmed; room not measured"}]
        run.write_stage("room", {"room": {"scale_method": "", "confidence": 0}, "diagnostics": {"pan_frames": []},
                                 "review": review})
        return {"room": None, "reason": review[0]["reason"]}
    imgs = [cv2.imread(str(run.root / p)) for p in paths]
    h, w = imgs[0].shape[:2]
    depth_cache: dict = {}
    first = depth_cache.setdefault(paths[0], depthmod.estimate(imgs[0]))
    K = intrinsics(first.focal_px, w, h)
    idx, Rs = _longest_rotation_chain(imgs, K)
    for i in idx:
        depth_cache.setdefault(paths[i], depthmod.estimate(imgs[i]))
    focal = median(depth_cache[paths[i]].focal_px for i in idx)
    K = intrinsics(focal, w, h)
    hfov = float(np.degrees(2 * np.arctan(w / 2 / focal)))

    world, low = [], []
    for i, R in zip(idx, Rs):
        pts, rows = backproject(depth_cache[paths[i]].depth, K)
        pw = pts @ R              # camera i -> camera 0 frame (R^T applied to column vectors)
        world.append(pw)
        low.append(pw[rows > 0.65 * h])
    P = np.vstack(world)
    floor_pts = np.vstack(low)
    if len(floor_pts) < 200:
        review = [{"ref_id": "room", "reason": "Too little floor visible in the room-turn frames; room not measured"}]
        run.write_stage("room", {"room": {"scale_method": "", "confidence": 0}, "diagnostics": {"pan_frames": paths},
                                 "review": review})
        return {"room": None, "reason": review[0]["reason"]}
    n, d, _ = fit_plane_ransac(floor_pts)
    if n[1] > 0:                  # camera y points down; make the floor normal point up
        n, d = -n, -d
    heights = P @ n + d
    fwd = np.array([0, 0, 1.0]) - n * n[2]
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, n)
    wall = (heights > 0.3) & (heights < 2.0)
    if wall.sum() < 50:
        review = [{"ref_id": "room", "reason": "No wall points found in the room-turn frames; room not measured"}]
        run.write_stage("room", {"room": {"scale_method": "", "confidence": 0}, "diagnostics": {"pan_frames": paths},
                                 "review": review})
        return {"room": None, "reason": review[0]["reason"]}
    fp = footprint(np.stack([P[wall] @ right, P[wall] @ fwd], -1))
    coverage = _coverage_deg(Rs, n, hfov)

    high = P[heights > 1.8]
    ceiling = None
    if len(high) > 300:
        cn, cd, inl = fit_plane_ransac(high, thresh=0.05)
        if abs(cn @ n) > 0.95 and inl.sum() > 200:
            ceiling = float(np.median(high[inl] @ n + d))

    review, scale_method, s = [], "", None
    for i in idx:
        s = _marker_scale(imgs[i], depth_cache[paths[i]].depth, K, settings.marker_size_cm)
        if s:
            scale_method = f"ArUco marker ({settings.marker_size_cm} cm) distance vs depth model; factor {s:.3f}"
            break
    if not s:
        s, nref = _book_scale(run, depth_cache)
        if s:
            scale_method = f"{nref} books of known catalogue height vs depth model; factor {s:.3f}"
    if not s:
        s = 1.0
        scale_method = "depth model only (Depth Pro), uncalibrated: no marker or reference books in view"
        review.append({"ref_id": "room", "reason": "Room scale not calibrated (no marker, no reference books)"})

    L, Wd = fp.length_m * s, fp.width_m * s
    floor_area = fp.area_m2 * s * s
    height = ceiling * s if ceiling else None
    wall_area = fp.perimeter_m * s * height if height else None

    shelved = 0.0
    if run.has_stage("items"):
        for it in run.read_stage("items")["items"]:
            if it["category"] != "shelving" or len(it.get("bbox_px", [])) != 4:
                continue
            img = cv2.imread(str(run.root / it["frame_ref"]))
            dres = depth_cache.setdefault(it["frame_ref"], depthmod.estimate(img))
            x0, y0, x1, y1 = (int(v) for v in it["bbox_px"])
            z = float(np.median(dres.depth[y0:y1, x0:x1])) * s
            shelved += (z * (x1 - x0) / dres.focal_px) * (z * (y1 - y0) / dres.focal_px) * it.get("quantity", 1)

    partial = coverage < 300
    conf = (0.8 if not partial else 0.35) * (0.9 if "ArUco" in scale_method else 0.8 if "books" in scale_method else 0.5)
    if height is None:
        conf -= 0.15
        review.append({"ref_id": "room", "reason": "Ceiling not captured (tilt up during the room turn); height and wall area left empty"})
    if partial:
        review.append({"ref_id": "room", "reason": f"Room turn covered {coverage:.0f} deg of 360; dimensions and areas not "
                                                   "reported (partial view kept in diagnostics only)"})
    if fp.shape != "rectangle":
        review.append({"ref_id": "room", "reason": f"Outline is {fp.shape}; floor area uses the polygon, not length x width"})

    # top-down evidence image
    canvas = np.full((800, 800, 3), 255, np.uint8)
    xy = np.stack([P @ right, P @ fwd], -1) * s
    pxm = 700 / max(L, Wd, 1)
    off = np.array([400, 400]) - np.median(xy[wall], 0) * pxm
    for (a, b), hh in zip(xy[::4], heights[::4]):
        px, py = int(off[0] + a * pxm), int(800 - (off[1] + b * pxm))
        if 0 <= px < 800 and 0 <= py < 800:
            canvas[py, px] = (210, 210, 210) if hh < 0.1 else (0, 0, 230) if hh < 2.0 else (230, 0, 0)
    corners = np.array(fp.corners) * s
    cv2.polylines(canvas, [np.int32([(off[0] + a * pxm, 800 - (off[1] + b * pxm)) for a, b in corners])], True, (0, 150, 0), 2)
    cv2.imwrite(str(run.root / "stages" / "room_topdown.png"), canvas)

    r2 = lambda v: None if v is None else round(v, 2)  # noqa: E731
    partial_view = {"length_m": r2(L), "width_m": r2(Wd), "floor_area_m2": r2(floor_area), "wall_area_m2": r2(wall_area)}
    if partial:
        # A partial view's outline is the camera's viewing wedge, not the room: report nothing rather than a wrong number.
        L = Wd = floor_area = wall_area = None
    room = {
        "length_m": r2(L), "width_m": r2(Wd), "height_m": r2(height),
        "floor_area_m2": r2(floor_area), "wall_area_m2": r2(wall_area), "shelved_wall_area_m2": r2(shelved or None),
        "floor_area_ft2": r2(floor_area * M2_TO_FT2) if floor_area else None,
        "wall_area_ft2": r2(wall_area * M2_TO_FT2) if wall_area else None,
        "shelved_wall_area_ft2": r2(shelved * M2_TO_FT2) if shelved else None,
        "scale_method": scale_method, "confidence": round(max(conf, 0.05), 2), "shape": fp.shape,
        "frame_refs": [paths[i] for i in idx] + ["stages/room_topdown.png"],
    }
    diag = {"pan_frames": paths, "chained": [paths[i] for i in idx], "coverage_deg": coverage, "hfov_deg": round(hfov, 1),
            "focal_px": round(focal, 1), "scale_factor": round(s, 3), "ceiling_model_m": r2(ceiling),
            "camera_height_m": round(d * s, 2), "footprint_corners_m": (corners.round(2)).tolist(),
            "partial_view_not_reported": partial_view if partial else None}
    run.write_stage("room", {"room": room, "diagnostics": diag, "review": review})
    return {"room": room, "coverage_deg": coverage, "chained_frames": len(idx), "scale_factor": round(s, 3)}
