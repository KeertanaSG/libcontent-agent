"""Stage: room. Room dimensions, floor area, wall area and shelved wall area from the same sweep.

Input:  frames (+ events.jsonl {"type": "room_pan", "start_ms", "end_ms"} marking the turn-on-the-spot segment the live
        agent asks for), stages/spines.json + identify.json (books as scale references), stages/items.json (shelving)
Output: stages/room.json {"room": Room, "diagnostics": {...}, "review": [...]}, stages/room_topdown.png

1. Pan frames: the room_pan segment, else keyframes' room_frames, else the items stage's frames, else evenly sampled.
2. Camera rotation per frame: from the phone's orientation sensor when the frames carry it (live app), else chained
   from feature homographies over ALL turn frames (roomgeom.rotation_between), bridging up to MAX_GAP frames that do
   not link (blank walls, blur); the longest chain is used. Depth runs on <= MAX_PAN_FRAMES frames spread along it.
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

import os
from statistics import median

import cv2
import numpy as np

from .. import depth as depthmod
from ..config import Settings
from ..runs import Run
from ..roomgeom import (Footprint, backproject, fit_plane_ransac, focal_from_rotations, footprint, footprint_radial,
                        grid_points_normals, intrinsics, manhattan_room, matched_points, rotation_between)
from ..scale import ARUCO_DICT

M2_TO_FT2 = 10.7639
MAX_PAN_FRAMES = 12


MAX_CHAIN_FRAMES = 240     # frames used to link rotations (cheap); depth runs on at most MAX_PAN_FRAMES of them
MAX_GAP = 4                # consecutive frames that may fail to link (blank wall, blur) before the chain breaks


def _pan_frames(run: Run) -> list[dict]:
    """Frame-index entries of the room turn, in time order (all of them; selection for depth happens later)."""
    frames = run.read_jsonl("frames/index.jsonl")
    by_path = {f["path"]: f for f in frames}
    seg = next((e for e in reversed(run.read_jsonl("events.jsonl")) if e.get("type") == "room_pan"), None)
    if seg:
        sel = [f for f in frames if seg["start_ms"] <= f["ms"] <= seg.get("end_ms", 1e12)]
    elif run.read_jsonl("events.jsonl"):
        sel = []   # a real sweep without a room turn: do not guess the room from shelf frames
    elif run.has_stage("keyframes") and run.read_stage("keyframes").get("room_frames"):
        sel = [by_path[p] for p in run.read_stage("keyframes")["room_frames"] if p in by_path]
    elif run.has_stage("items"):
        sel = [by_path[p] for p in run.read_stage("items")["frames_used"] if p in by_path]
    else:
        sel = frames
    if len(sel) > MAX_CHAIN_FRAMES:
        sel = [sel[int(i)] for i in np.linspace(0, len(sel) - 1, MAX_CHAIN_FRAMES)]
    return sel


def _sensor_rotations(entries: list[dict]) -> list[np.ndarray] | None:
    """Rotations from the phone's orientation sensor, if every frame carries one.
    Each entry's "R_wc" is the camera-to-world rotation (OpenCV camera axes) at capture time. Returns R_i with
    d_i = R_i d_0 (a direction in camera 0 expressed in camera i), the same convention as the image chain."""
    if not entries or not all(isinstance(e.get("R_wc"), list) for e in entries):
        return None
    R0 = np.asarray(entries[0]["R_wc"], float)
    return [np.asarray(e["R_wc"], float).T @ R0 for e in entries]


def _longest_rotation_chain(imgs: list[np.ndarray], K: np.ndarray) -> tuple[list[int], list[np.ndarray]]:
    """Indices of the longest run of frames linked by clean rotations, and each frame's rotation relative to the first
    frame of that run (d_i = R_i d_0). A frame that does not link to the chain's last three frames is skipped; after
    MAX_GAP skipped frames in a row (e.g. a long blank wall) the chain breaks."""
    small = [cv2.resize(i, (960, int(960 * i.shape[0] / i.shape[1]))) for i in imgs]
    Ks = K.copy()
    Ks[:2] *= 960 / imgs[0].shape[1]
    best: tuple[list[int], list[np.ndarray]] = ([0], [np.eye(3)])
    cur_idx, cur_R, skipped = [0], [np.eye(3)], 0
    for i in range(1, len(imgs)):
        linked = False
        for k in range(len(cur_idx) - 1, max(-1, len(cur_idx) - 4), -1):
            R = rotation_between(small[cur_idx[k]], small[i], Ks)
            if R is not None:
                cur_idx.append(i)
                cur_R.append(R @ cur_R[k])
                linked, skipped = True, 0
                break
        if linked:
            continue
        skipped += 1
        if skipped > MAX_GAP:
            if len(cur_idx) > len(best[0]):
                best = (cur_idx, cur_R)
            cur_idx, cur_R, skipped = [i], [np.eye(3)], 0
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


def _book_scale(run: Run, depth_cache: dict, focal: float | None = None) -> tuple[float | None, int]:
    if not (run.has_stage("spines") and run.has_stage("identify")):
        return None, 0
    ident = {b["id"]: b for b in run.read_stage("identify")["books"]}
    refs = [b for b in run.read_stage("spines")["books"] if b["orientation"] == "upright"
            and ident.get(b["id"], {}).get("catalogue_height_cm")]
    by_img: dict[str, list[dict]] = {}
    for b in refs:
        if str(b.get("frame_ref", "")).startswith("frames/"):   # stitched panoramas have no single focal length
            by_img.setdefault(b["frame_ref"], []).append(b)
    ratios = []
    for image, books in sorted(by_img.items(), key=lambda kv: -len(kv[1]))[:2]:
        img = cv2.imread(str(run.root / image))
        d = depth_cache.setdefault(image, depthmod.estimate(img))
        for b in books:
            x0, y0, x1, y1 = (int(v) for v in b["bbox_px"])
            z = float(np.median(d.depth[y0:y1, x0:x1]))
            fpx = d.focal_px if d.focal_px and focal is None else (focal or img.shape[1] / (2 * np.tan(np.radians(30))))
            est_cm = z * (y1 - y0) / fpx * 100
            if est_cm > 0:
                ratios.append(ident[b["id"]]["catalogue_height_cm"] / est_cm)
    if len(ratios) < 3:
        return None, len(ratios)
    m = median(ratios)
    kept = [r for r in ratios if abs(r - m) / m <= 0.15]  # drop other-edition references
    return (median(kept), len(kept)) if len(kept) >= 3 else (None, len(kept))


def _sensor_geometry(run: Run, entries, chain_idx, pick, paths, imgs, depth_cache, K, focal, settings) -> dict:
    """Room geometry when every turn frame carries the phone's orientation (gravity + heading).

    1. Each frame's depth (Depth Anything V2 Metric Indoor by default) and surface normals are rotated into one
       gravity-aligned frame (z up) with the sensor rotation; the camera is assumed to turn on the spot.
    2. Manhattan fit (roomgeom.manhattan_room): floor and ceiling from up/down-facing surfaces, wall angle from the
       dominant wall normal, each wall at the outer density peak of wall points facing the camera. Clutter in front of a
       wall and scraps seen through doorways do not move it, unlike a point-cloud hull.
    3. Scale: ArUco marker in a turn frame, else books of known catalogue height (same camera, self-calibrated focal),
       else the depth model's own metres (measured 1.15x too far on ARKitScenes; flagged for review).
    A radial outline is computed as a cross-check; if it covers much less than the rectangle, the room is flagged as
    not rectangular (L-shape / open plan)."""
    Ps, Ns, metric = [], [], []
    for j, p in zip(pick, paths):
        e = entries[chain_idx[j]]
        R_wc = np.asarray(e["R_wc"], float)
        dr = depth_cache[p]
        dep = dr.depth * (focal / dr.focal_px) if dr.focal_px else dr.depth  # Depth Pro depth ~ its assumed focal
        X, Nc = grid_points_normals(dep, K)
        pw, nw = X @ R_wc.T, Nc @ R_wc.T
        if e.get("t_w") is not None:   # benchmark diagnostic only (phones do not report position)
            pw = pw + (np.asarray(e["t_w"], float) - np.asarray(entries[chain_idx[pick[0]]]["t_w"], float))
        Ps.append(pw)
        Ns.append(nw)
        metric.append(dep)
    P, N = np.vstack(Ps), np.vstack(Ns)
    box = manhattan_room(P, N)
    if box is None:
        return {"reason": "Could not find the floor and four walls in the room-turn frames (keep some floor in view "
                          "and turn a full circle); room not measured"}
    # metric scale
    k, scale_method, review = None, "", []
    for img, dep in zip(imgs, metric):
        m = _marker_scale(img, dep, K, settings.marker_size_cm)
        if m:
            k = m
            scale_method = f"ArUco marker ({settings.marker_size_cm} cm) in a room-turn frame; depth x {m:.3f}"
            break
    if k is None:
        kb, nref = _book_scale(run, depth_cache, focal)
        if kb:
            k = kb
            scale_method = f"{nref} books of known catalogue height (same camera); depth x {kb:.3f}"
    if k is None:
        k = 1.0
        scale_method = f"depth model's metric output ({depthmod.default_model()}), no marker or reference books"
        review.append({"ref_id": "room", "reason": "Room scale from the depth model alone (measured ~15% long on "
                                                   "laser-scanned rooms); put the marker in view during the turn"})
    P = P * k
    heights = P[:, 2] - box["floor_z"] * k
    fp = Footprint(box["length_m"] * k, box["width_m"] * k, box["area_m2"] * k * k, box["area_m2"] * k * k,
                   box["perimeter_m"] * k, "rectangle", (np.asarray(box["corners"]) * k).round(3).tolist())
    wall = (np.abs(N[:, 2]) < 0.3) & (heights > 0.15) & (heights < 2.2)
    radial = footprint_radial(P[wall][:, :2], q=0.7)
    if radial is not None and radial.area_m2 < 0.8 * fp.area_m2:
        review.append({"ref_id": "room", "reason": f"Room may not be rectangular (outline covers "
                                                   f"{radial.area_m2 / fp.area_m2:.0%} of the fitted rectangle); "
                                                   "floor area is the rectangle and may be high"})
        fp = Footprint(fp.length_m, fp.width_m, fp.rect_area_m2, fp.area_m2, fp.perimeter_m,
                       "rectangle fitted to a possibly non-rectangular room", fp.corners)
    ceiling = box["height_m"] * k if box["height_m"] else None
    return {"P": P, "heights": heights, "right": np.array([1.0, 0, 0]), "fwd": np.array([0, 1.0, 0]), "fp": fp,
            "wall": wall, "ceiling": ceiling, "scale_method": scale_method, "review": review,
            "camera_height": -box["floor_z"] * k,
            "diag": {"manhattan": {kk: vv for kk, vv in box.items() if kk != "corners"}, "scale_k": round(k, 3),
                     "radial_area_m2": round(radial.area_m2 * 1, 2) if radial else None}}


def run(run: Run, settings: Settings) -> dict:
    entries = _pan_frames(run)
    if not entries:
        review = [{"ref_id": "room", "reason": "No room turn was filmed; room not measured"}]
        run.write_stage("room", {"room": {"scale_method": "", "confidence": 0}, "diagnostics": {"pan_frames": []},
                                 "review": review})
        return {"room": None, "reason": review[0]["reason"]}
    all_paths = [e["path"] for e in entries]
    depth_cache: dict = {}
    img0 = cv2.imread(str(run.root / all_paths[0]))
    h, w = img0.shape[:2]
    first = depth_cache.setdefault(all_paths[0], depthmod.estimate(img0))
    K = intrinsics(first.focal_px or w / (2 * np.tan(np.radians(30))), w, h)   # 60 deg guess if the model has none
    sensor = _sensor_rotations(entries)
    if sensor is not None:
        rotation_source = "phone orientation sensor"
        chain_idx, chain_R = list(range(len(entries))), sensor
    else:
        rotation_source = "image feature homographies"
        chain_idx, chain_R = _longest_rotation_chain([cv2.imread(str(run.root / p)) for p in all_paths], K)
    # depth on at most MAX_PAN_FRAMES frames. With the sensor: one frame per 360/MAX_PAN_FRAMES-degree slice of
    # heading (the sharpest within the slice's middle half), because people pause, turn back or loop, so frames evenly
    # spaced in time can bunch on one side (held-out ARKitScenes v1: 142-214 degrees covered from 300+ degree turns).
    # Without it: evenly along the chain.
    pick = sorted({int(round(v)) for v in np.linspace(0, len(chain_idx) - 1, min(MAX_PAN_FRAMES, len(chain_idx)))})
    if sensor is not None:
        yaw = np.array([np.degrees(np.arctan2(*(np.asarray(entries[chain_idx[j]]["R_wc"]) @ [0, 0, 1.0])[[1, 0]]))
                        for j in range(len(chain_idx))]) % 360
        sharp = np.array([entries[chain_idx[j]].get("blur_var", 0) or 0 for j in range(len(chain_idx))], float)
        width = 360 / MAX_PAN_FRAMES
        by_slice = []
        for k in range(MAX_PAN_FRAMES):
            d = np.abs((yaw - (k + 0.5) * width + 180) % 360 - 180)
            inside = np.where(d <= width / 4)[0]
            if len(inside):
                by_slice.append(int(inside[np.argmax(sharp[inside])]))
            elif d.min() <= width / 2:
                by_slice.append(int(np.argmin(d)))
        if len(by_slice) >= 4:
            pick = sorted(set(by_slice))
    paths = [all_paths[chain_idx[j]] for j in pick]
    Rs = [chain_R[j] for j in pick]
    idx = list(range(len(paths)))
    imgs = [cv2.imread(str(run.root / p)) for p in paths]
    for i in idx:
        depth_cache.setdefault(paths[i], depthmod.estimate(imgs[i]))
    focal_dp = median(depth_cache[paths[i]].focal_px or K[0, 0] for i in idx)
    focal, focal_source = focal_dp, "depth model estimate"
    if sensor is not None:
        # Known rotations + feature motion pin down the focal length (Depth Pro's guess was 33% high on ARKitScenes).
        # Depth Pro's metric depth is proportional to the focal it assumes, so each depth map is rescaled to match.
        # Pairs 8-30 degrees apart: rotation dominates the image motion there (adjacent frames ~2 degrees apart gave
        # 521-744 px against a true 537 px on ARKitScenes; these pairs give a stable 607-617 px, the +13% coming
        # from the capturer walking during the turn). RANSAC seeded so the estimate is repeatable.
        cv2.setRNGSeed(0)
        grey = {}
        def g(k):
            if k not in grey:
                grey[k] = cv2.imread(str(run.root / all_paths[k]), cv2.IMREAD_GRAYSCALE)
            return grey[k]
        pairs = []
        stride = max(1, len(all_paths) // 60)
        for a in range(0, len(all_paths) - 1, stride):
            for b in range(a + 1, min(len(all_paths), a + 60)):
                Rab = sensor[b] @ sensor[a].T
                ang = np.degrees(np.arccos(np.clip((np.trace(Rab) - 1) / 2, -1, 1)))
                if 8 <= ang <= 30:
                    pa, pb = matched_points(g(a), g(b))
                    pairs.append((pa, pb, Rab))
                    break
            if len(pairs) >= 40:
                break
        f_sc = focal_from_rotations(pairs, w, h)
        if f_sc:
            focal, focal_source = f_sc, f"self-calibrated from phone rotation vs feature motion ({len(pairs)} frame pairs)"
    K = intrinsics(focal, w, h)
    hfov = float(np.degrees(2 * np.arctan(w / 2 / focal)))

    if sensor is not None:
        geo = _sensor_geometry(run, entries, chain_idx, pick, paths, imgs, depth_cache, K, focal, settings)
        if geo.get("reason"):
            review = [{"ref_id": "room", "reason": geo["reason"]}]
            run.write_stage("room", {"room": {"scale_method": "", "confidence": 0},
                                     "diagnostics": {"pan_frames": paths, **geo.get("diag", {})}, "review": review})
            return {"room": None, "reason": geo["reason"]}
        P, heights, right, fwd, fp = geo["P"], geo["heights"], geo["right"], geo["fwd"], geo["fp"]
        wall, ceiling, s, scale_method, review = geo["wall"], geo["ceiling"], 1.0, geo["scale_method"], geo["review"]
        d = geo["camera_height"]
        # headings straight from the sensor's world frame (measuring them in a tilted first camera's axes
        # under-counted: 169 degrees for 12 frames spaced every 30 degrees)
        seen = np.zeros(360, bool)
        for pth in paths:
            e = next(x for x in entries if x["path"] == pth)
            fw = np.asarray(e["R_wc"], float) @ np.array([0, 0, 1.0])
            yaw_d = np.degrees(np.arctan2(fw[1], fw[0]))
            for a_ in np.arange(yaw_d - hfov / 2, yaw_d + hfov / 2):
                seen[int(round(a_)) % 360] = True
        coverage = float(seen.sum())
    else:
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
        wall_xy = np.stack([P[wall] @ right, P[wall] @ fwd], -1)
        fp = footprint(wall_xy)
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
            fpx = focal if dres.focal_px is None else dres.focal_px
            shelved += (z * (x1 - x0) / fpx) * (z * (y1 - y0) / fpx) * it.get("quantity", 1)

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
    diag = {"rotation_source": rotation_source, "focal_source": focal_source, "focal_depth_model_px": round(focal_dp, 1), "turn_frames": len(all_paths), "chained_frames": len(chain_idx),
            "pan_frames": paths, "chained": [paths[i] for i in idx], "coverage_deg": coverage, "hfov_deg": round(hfov, 1),
            "focal_px": round(focal, 1), "scale_factor": round(s, 3), "ceiling_model_m": r2(ceiling),
            "camera_height_m": round(d * s, 2), "footprint_corners_m": (corners.round(2)).tolist(),
            "partial_view_not_reported": partial_view if partial else None,
            **(geo.get("diag", {}) if sensor is not None else {})}
    run.write_stage("room", {"room": room, "diagnostics": diag, "review": review})
    return {"room": room, "coverage_deg": coverage, "chained_frames": len(idx), "scale_factor": round(s, 3)}
