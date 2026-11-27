"""Stage: shelves. One image per shelf: stitch the shelf segment's frames into a panorama so each book appears once.

Input:  stages/keyframes.json
Output: stages/shelves.json {"shelves": [{"shelf", "panorama", "source_frames", "stitch_ok", "method"}], "review": [...]}
        stages/pano_<shelf>.jpg

OpenCV's Stitcher in SCANS mode (affine, suited to a flat shelf front filmed while panning). Up to 12 frames, spread
evenly over the segment. If stitching fails, the sharpest single frame is used and the shelf is flagged: books outside
that frame would be missed, so the count for that shelf may be low.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import Settings
from ..runs import Run

MAX_STITCH_FRAMES = 12


def _stitch(imgs: list[np.ndarray]) -> np.ndarray | None:
    stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
    stitcher.setPanoConfidenceThresh(0.6)
    status, pano = stitcher.stitch(imgs)
    return pano if status == cv2.Stitcher_OK and pano is not None and pano.size else None


def run(run: Run, settings: Settings) -> dict:
    segs = run.read_stage("keyframes")["segments"]
    blur = {f["path"]: f.get("blur_var", 0) for f in run.read_jsonl("frames/index.jsonl")}
    shelves, review = [], []
    for seg in segs:
        if seg["skipped"]:
            review.append({"ref_id": seg["shelf"], "reason": "Owner asked to skip this shelf (not theirs); not inventoried"})
            continue
        frames = seg["frames"]
        if not frames:
            review.append({"ref_id": seg["shelf"], "reason": "No sharp frames for this shelf; not inventoried"})
            continue
        if len(frames) > MAX_STITCH_FRAMES:
            frames = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, MAX_STITCH_FRAMES)]
        out_rel = f"stages/pano_{seg['shelf']}.jpg"
        pano = _stitch([cv2.imread(str(run.root / p)) for p in frames]) if len(frames) > 1 else None
        if pano is not None:
            cv2.imwrite(str(run.root / out_rel), pano, [cv2.IMWRITE_JPEG_QUALITY, 93])
            shelves.append({"shelf": seg["shelf"], "panorama": out_rel, "source_frames": frames, "stitch_ok": True,
                            "method": f"stitched {len(frames)} frames"})
            continue
        best = max(frames, key=lambda p: blur.get(p, 0))
        shelves.append({"shelf": seg["shelf"], "panorama": best, "source_frames": [best], "stitch_ok": False,
                        "method": "single sharpest frame" + (" (stitching failed)" if len(frames) > 1 else "")})
        if len(frames) > 1:
            review.append({"ref_id": seg["shelf"], "reason": "Stitching failed; one frame used, books outside it may be missed"})
    run.write_stage("shelves", {"shelves": shelves, "review": review})
    return {"shelves": len(shelves), "stitched": sum(s["stitch_ok"] for s in shelves),
            "fallback": sum(not s["stitch_ok"] for s in shelves)}
