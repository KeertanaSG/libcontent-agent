"""Geometry checks for claimagent.scale on synthetic images. These prove the code computes what it claims; they say
nothing about real-world accuracy, which is measured against tape-measured spines."""

from __future__ import annotations

import cv2
import numpy as np

from claimagent.scale import catalogue_scale, detect_marker, leave_one_out

PX_PER_CM = 20.0


def _scene(tilt: float):
    """White canvas at 20 px/cm with a 10 cm ArUco marker and a 3 x 22 cm 'spine', then a perspective warp."""
    w, h = 1600, 1000
    img = np.full((h, w), 255, np.uint8)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, int(10 * PX_PER_CM))
    img[400:600, 200:400] = marker
    sx0, sy0 = 900, 300
    sw, sh = int(3 * PX_PER_CM), int(22 * PX_PER_CM)
    img[sy0:sy0 + sh, sx0:sx0 + sw] = 40
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0, 0], [w, tilt * h], [w, h - tilt * h], [0, h]])  # right side shrinks: camera yaw
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, H, (w, h), borderValue=255)
    corners = cv2.perspectiveTransform(np.float32([[[sx0, sy0]], [[sx0 + sw, sy0]], [[sx0 + sw, sy0 + sh]],
                                                   [[sx0, sy0 + sh]]]), H).reshape(-1, 2)
    bbox = [float(corners[:, 0].min()), float(corners[:, 1].min()), float(corners[:, 0].max()), float(corners[:, 1].max())]
    return cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR), bbox


def test_marker_scale_fronto_parallel():
    img, bbox = _scene(0.0)
    s = detect_marker(img, 10.0)
    assert s is not None and s.method == "aruco"
    w_cm, h_cm = s.box_cm(bbox)
    assert abs(h_cm - 22) / 22 < 0.02 and abs(w_cm - 3) / 3 < 0.05


def test_marker_homography_handles_tilt():
    img, bbox = _scene(0.08)
    s = detect_marker(img, 10.0)
    _, h_cm = s.box_cm(bbox)
    assert abs(h_cm - 22) / 22 < 0.05
    # a uniform px/cm taken at the marker would be off on the far side of a tilted image
    naive = (bbox[3] - bbox[1]) / (s.marker_side_px / 10.0)
    assert abs(naive - 22) / 22 > abs(h_cm - 22) / 22


def _ref(i, h_px, cat):
    return {"id": f"b{i}", "bbox_px": [0, 0, 30, h_px], "catalogue_height_cm": cat}


def test_catalogue_scale_drops_other_edition():
    refs = [_ref(1, 230, 23), _ref(2, 240, 24), _ref(3, 210, 21), _ref(4, 230, 17)]  # b4 = pocket-edition record
    s = catalogue_scale(refs)
    assert s.refs_dropped == ["b4"] and abs(s.px_per_cm - 10) < 0.01


def test_leave_one_out_reports_error():
    refs = [_ref(1, 230, 23), _ref(2, 240, 24), _ref(3, 210, 21), _ref(4, 200, 20)]
    loo = leave_one_out(refs)
    assert len(loo) == 4 and all(abs(r["err_pct"]) < 1 for r in loo)
    assert catalogue_scale(refs[:2]) is None  # fewer than 3 references -> no catalogue scale
