"""Build a run folder from still images (each image becomes one frame). Development aid for testing stages on
hand-picked shelf photos; real sweeps come from the live app.

  uv run python -m claimagent.ingest_images img1.jpg img2.jpg --id easy --country IN
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .ingest_video import frame_quality
from .runs import Run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--country", default="IN")
    args = ap.parse_args()
    run = Run.create(args.id)
    for i, src in enumerate(args.images):
        img = cv2.imread(str(src))
        if img is None:
            raise SystemExit(f"Cannot read {src}")
        rel = f"frames/f_{i:07d}.jpg"
        shutil.copy2(src, run.root / rel)
        run.append_jsonl("frames/index.jsonl", {"ms": i, "path": rel, "w": img.shape[1], "h": img.shape[0],
                                                 **frame_quality(img), "shelf": None, "source": src.name})
    run.write_json("sweep.json", {"id": args.id, "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "device": "still images (ingest_images)", "duration_s": 0,
                                  "country": args.country.upper()})
    print(f"{len(args.images)} images -> {run.root}")


if __name__ == "__main__":
    main()
