"""Build a run folder from a recorded phone video, for developing and testing the offline stages.

The live app writes the same layout during a real sweep. This tool exists so identification, measurement and pricing
can be built and scored on a recorded test sweep before the live agent is finished. The submitted demo uses the live app.

  uv run python -m claimagent.ingest_video path/to/sweep.mp4 [--fps 3] [--id test1] [--country IN]
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .runs import Run


def frame_quality(bgr: np.ndarray) -> dict:
    """Same metrics the browser computes live: sharpness (variance of Laplacian on a 640 px copy) and glare share."""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (640, int(640 * h / w))) if w > 640 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return {
        "blur_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
        "glare_pct": round(float((gray >= 250).mean() * 100), 2),
    }


def ingest(video: Path, sweep_id: str, fps: float, country: str) -> Run:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_ms = 1000.0 / fps
    run = Run.create(sweep_id)
    next_ms, last_ms, count = 0.0, 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        last_ms = ms
        if ms + 1e-6 < next_ms:
            continue
        next_ms += step_ms
        rel = f"frames/f_{int(ms):07d}.jpg"
        cv2.imwrite(str(run.root / rel), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        run.append_jsonl("frames/index.jsonl", {"ms": int(ms), "path": rel, "w": frame.shape[1], "h": frame.shape[0],
                                                 **frame_quality(frame), "shelf": None})
        count += 1
    cap.release()
    shutil.copy2(video, run.root / f"sweep{video.suffix.lower()}")
    run.write_json("sweep.json", {
        "id": sweep_id, "captured_at": datetime.fromtimestamp(video.stat().st_mtime, timezone.utc).isoformat(),
        "device": "recorded video (ingest_video)", "duration_s": round(last_ms / 1000, 1),
        "country": country.upper(), "source_video": video.name, "source_fps": src_fps, "sample_fps": fps,
    })
    print(f"{count} frames -> {run.root}")
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--id", default=None)
    ap.add_argument("--country", default="IN")
    args = ap.parse_args()
    sweep_id = args.id or f"video_{datetime.now():%Y%m%d_%H%M%S}"
    ingest(args.video, sweep_id, args.fps, args.country)


if __name__ == "__main__":
    main()
