"""Metric scale for spine measurement. Never "the model estimated it": every centimetre comes from one of these methods,
recorded per shelf image as `scale_method`.

1. aruco      A printed ArUco marker of known size is visible. Its four corners give a homography from the image to a
              metric plane; spine box corners are mapped through it. Handles camera tilt. Assumes spines are roughly in
              the marker's plane (marker taped to the shelf front; spines set back a few cm add a small scale error).
2. catalogue  No marker: identified books whose catalogue record lists a height act as rulers. pixels-per-cm =
              median(box height px / catalogue height cm). References more than 15% from the median are dropped
              (usually a different edition than the one on the shelf) and the median recomputed. Needs >= 3 refs.
3. format     Fewer than 3 references: assume the median upright spine on the shelf is a 21.5 cm trade paperback.
              Low confidence; every line it produces goes to the review queue.

Accuracy without a tape measure: `leave_one_out` predicts each reference book's height from the other references and
compares it with the catalogue value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50
FORMAT_PRIOR_HEIGHT_CM = 21.5
REF_OUTLIER_PCT = 15.0
MIN_REFS = 3


@dataclass
class Scale:
    method: str                       # aruco | catalogue | format
    confidence: float
    px_per_cm: float | None = None    # catalogue / format: uniform scale
    homography: np.ndarray | None = None  # aruco: image px -> cm
    refs_used: list[str] = field(default_factory=list)
    refs_dropped: list[str] = field(default_factory=list)
    detail: str = ""
    marker_side_px: float | None = None  # aruco only

    def box_cm(self, bbox: list[float]) -> tuple[float, float]:
        """(width_cm, height_cm) of an axis-aligned image box."""
        x0, y0, x1, y1 = bbox
        if self.homography is not None:
            pts = np.array([[[(x0 + x1) / 2, y0]], [[(x0 + x1) / 2, y1]], [[x0, (y0 + y1) / 2]], [[x1, (y0 + y1) / 2]]],
                           dtype=np.float64)
            top, bottom, left, right = cv2.perspectiveTransform(pts, self.homography).reshape(-1, 2)
            return float(np.linalg.norm(right - left)), float(np.linalg.norm(bottom - top))
        return (x1 - x0) / self.px_per_cm, (y1 - y0) / self.px_per_cm


def detect_marker(img: np.ndarray, marker_cm: float) -> Scale | None:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None
    # Use the largest marker in view (closest, most pixels per cm). Corner order: TL, TR, BR, BL.
    best = max(corners, key=lambda c: cv2.contourArea(c.reshape(-1, 2).astype(np.float32)))
    src = best.reshape(4, 2).astype(np.float64)
    dst = np.array([[0, 0], [marker_cm, 0], [marker_cm, marker_cm], [0, marker_cm]], dtype=np.float64)
    side_px = float(np.mean([np.linalg.norm(src[i] - src[(i + 1) % 4]) for i in range(4)]))
    # Confidence falls when the marker is small in the image (corner localisation error is ~1 px).
    conf = float(np.clip((side_px - 20) / 80, 0.3, 0.95))
    return Scale("aruco", conf, homography=cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)),
                 detail=f"marker side {side_px:.0f} px = {marker_cm} cm", marker_side_px=side_px)


def _ref_ratio(ref: dict) -> float:
    x0, y0, x1, y1 = ref["bbox_px"]
    return (y1 - y0) / ref["catalogue_height_cm"]


def catalogue_scale(refs: list[dict]) -> Scale | None:
    """refs: upright identified books with bbox_px and catalogue_height_cm."""
    if len(refs) < MIN_REFS:
        return None
    ratios = {r["id"]: _ref_ratio(r) for r in refs}
    m = median(ratios.values())
    keep = {k: v for k, v in ratios.items() if abs(v - m) / m * 100 <= REF_OUTLIER_PCT}
    if len(keep) < MIN_REFS:
        return None
    px_per_cm = median(keep.values())
    spread = float(np.std(list(keep.values())) / px_per_cm)
    conf = float(np.clip(0.9 - spread * 3 - (0.1 if len(keep) < 5 else 0), 0.3, 0.85))
    return Scale("catalogue", conf, px_per_cm=px_per_cm, refs_used=sorted(keep),
                 refs_dropped=sorted(set(ratios) - set(keep)),
                 detail=f"{len(keep)} reference books, spread {spread:.1%}")


def format_scale(upright_boxes: list[list[float]]) -> Scale | None:
    if not upright_boxes:
        return None
    h_px = median(b[3] - b[1] for b in upright_boxes)
    return Scale("format", 0.3, px_per_cm=h_px / FORMAT_PRIOR_HEIGHT_CM,
                 detail=f"median upright spine assumed {FORMAT_PRIOR_HEIGHT_CM} cm")


def leave_one_out(refs: list[dict]) -> list[dict]:
    """For each reference, scale from the others -> predicted height vs catalogue height."""
    out = []
    for r in refs:
        others = [o for o in refs if o["id"] != r["id"]]
        s = catalogue_scale(others)
        if s is None:
            continue
        _, h = s.box_cm(r["bbox_px"])
        out.append({"id": r["id"], "predicted_cm": round(h, 1), "catalogue_cm": r["catalogue_height_cm"],
                    "err_pct": round((h - r["catalogue_height_cm"]) / r["catalogue_height_cm"] * 100, 1)})
    return out
