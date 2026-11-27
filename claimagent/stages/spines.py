"""Stage: spines. Find every spine on each shelf image and read its visible text (no catalogue matching here).

Input (first that exists):
  stages/shelves.json    one stitched panorama per shelf row (the normal path)
  stages/keyframes.json  best frame per shelf segment (if stitching has not run)
  frames/index.jsonl     every frame as its own "shelf" (development only: the same book in two frames is counted twice)
Output: stages/spines.json
  {"source": "...", "reader_model": "...", "shelves": [...],
   "books": [{"id": "A1-003", "shelf": "A1", "position": 3, "row": 0, "frame_ref": "...", "bbox_px": [x0,y0,x1,y1],
              "orientation": "upright|flat", "spine_text": "", "title": "", "author": "", "publisher": "",
              "legible": bool, "crop": "stages/crops/A1-003.jpg"}]}
How: claimagent.vision.ClaudeSpineReader.read_shelf (Sonnet 5.5, vertical tiles, merged at seams).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2

from ..config import Settings
from ..runs import Run
from ..vision import ClaudeSpineReader

CROP_PAD_PX = 6


def shelf_images(run: Run) -> tuple[str, list[dict]]:
    """List of {"shelf": label, "image": path relative to the run root}."""
    if run.has_stage("shelves"):
        return "shelves", [{"shelf": s["shelf"], "image": s["panorama"]} for s in run.read_stage("shelves")["shelves"]]
    if run.has_stage("keyframes"):
        segs = run.read_stage("keyframes")["segments"]
        return "keyframes", [{"shelf": s["shelf"], "image": s["frames"][0]} for s in segs if s.get("frames")]
    frames = run.read_jsonl("frames/index.jsonl")
    return "frames (dev: duplicates across frames not merged)", [
        {"shelf": f"F{i + 1:02d}", "image": f["path"]} for i, f in enumerate(frames)]


def run(run: Run, settings: Settings) -> dict:
    source, shelves = shelf_images(run)
    reader = ClaudeSpineReader(settings, run)
    crops_dir = run.root / "stages" / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    def one(shelf: dict) -> list[dict]:
        img = cv2.imread(str(run.root / shelf["image"]))
        if img is None:
            raise FileNotFoundError(run.root / shelf["image"])
        h, w = img.shape[:2]
        books = []
        for pos, b in enumerate(reader.read_shelf(img), start=1):
            book_id = f"{shelf['shelf']}-{pos:03d}"
            x0, y0, x1, y1 = (int(v) for v in b["bbox_px"])
            crop = img[max(0, y0 - CROP_PAD_PX):min(h, y1 + CROP_PAD_PX), max(0, x0 - CROP_PAD_PX):min(w, x1 + CROP_PAD_PX)]
            crop_rel = f"stages/crops/{book_id}.jpg"
            cv2.imwrite(str(run.root / crop_rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            books.append({"id": book_id, "shelf": shelf["shelf"], "position": pos, "row": b.get("row", 0),
                          "frame_ref": shelf["image"], "bbox_px": b["bbox_px"], "orientation": b["orientation"],
                          "spine_text": b["spine_text"], "title": b["title"], "author": b["author"],
                          "publisher": b["publisher"], "legible": b["legible"], "crop": crop_rel})
        return books

    with ThreadPoolExecutor(max_workers=4) as pool:
        books = [b for shelf_books in pool.map(one, shelves) for b in shelf_books]

    out = {"source": source, "reader_model": settings.spine_read_model, "shelves": shelves, "books": books}
    run.write_stage("spines", out)
    return {"source": source, "shelves": len(shelves), "books": len(books), "legible": sum(b["legible"] for b in books)}
