"""Block 2 spike: how well does a vision model find and read book spines in one frame?

  uv run python spikes/spine_read.py <image> [--models gemini-3.8-flash gemini-2.5-pro] [--grid 1x1 2x2]

For each model x tiling it saves <out>/<model>_<grid>.json and an overlay .jpg (green = legible text read, orange = spine
found but unreadable) and prints spine count, legible count, latency and tokens. Scoring against hand-read titles is done
by spikes/score_spines.py so the answer key never influences the prompt.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Literal

import cv2
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from claimagent.config import get_settings  # noqa: E402

PROMPT = """You are inventorying books for an insurance claim. Find EVERY book in this image, one entry per physical book:
upright books, books lying flat, books in stacks, and books cut off at the image edge if at least half the spine is visible.

For each book return:
- box_2d: tight box around the visible spine as [ymin, xmin, ymax, xmax], integers scaled 0-1000.
- orientation: "upright" or "flat".
- spine_text: ALL text you can actually read on the spine, exactly as printed, in its original language. Do not translate.
- title, author, publisher: only the parts of spine_text that are clearly that field. Empty string if not printed or not readable.
- legible: true only if you could read the title with confidence.

Rules: never guess or complete a title from memory. If the text is too small, blurred, at an angle or hidden, give the box
and leave the text fields empty with legible=false. Two identical copies are two entries. Labels on the shelf are not books."""


class Spine(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] scaled 0-1000")
    orientation: Literal["upright", "flat"]
    spine_text: str
    title: str
    author: str
    publisher: str
    legible: bool


class SpineList(BaseModel):
    books: list[Spine]


def tiles(w: int, h: int, rows: int, cols: int, overlap: float = 0.12):
    """Yield (x0, y0, x1, y1) tiles covering the image with fractional overlap between neighbours."""
    tw, th = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            x0 = max(0, int(c * tw - overlap * tw)); x1 = min(w, int((c + 1) * tw + overlap * tw))
            y0 = max(0, int(r * th - overlap * th)); y1 = min(h, int((r + 1) * th + overlap * th))
            yield x0, y0, x1, y1


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _x_iou(a, b) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])); union = max(a[2], b[2]) - min(a[0], b[0])
    return inter / union if union else 0.0


def _y_iou(a, b) -> float:
    inter = max(0, min(a[3], b[3]) - max(a[1], b[1])); union = max(a[3], b[3]) - min(a[1], b[1])
    return inter / union if union else 0.0


def _same_book(a: dict, b: dict) -> bool:
    """Tile seams cut spines into pieces whose 2-D IoU is low. Upright spines are the same book when they share the
    same horizontal span and touch vertically; flat books when they share the same vertical band and touch horizontally."""
    if a["orientation"] != b["orientation"]:
        return False
    A, B = a["bbox_px"], b["bbox_px"]
    if a["orientation"] == "flat":
        return _y_iou(A, B) >= 0.5 and min(A[2], B[2]) - max(A[0], B[0]) > -20
    return _x_iou(A, B) >= 0.6 and max(A[1], B[1]) - min(A[3], B[3]) < 40


def dedupe(books: list[dict]) -> list[dict]:
    """Merge pieces of the same book seen in overlapping tiles: union box, keep the most legible reading."""
    kept: list[dict] = []
    for b in sorted(books, key=lambda b: (b["legible"], len(b["spine_text"])), reverse=True):
        for k in kept:
            if _same_book(k, b):
                K, B = k["bbox_px"], b["bbox_px"]
                k["bbox_px"] = [min(K[0], B[0]), min(K[1], B[1]), max(K[2], B[2]), max(K[3], B[3])]
                break
        else:
            kept.append(dict(b))
    return kept


def read_tile(client, model: str, jpg: bytes) -> tuple[SpineList, dict]:
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=SpineList, temperature=0,
        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
    )
    t0 = time.perf_counter()
    for attempt in range(5):  # 503 "high demand" and 429 bursts are common; back off and retry
        try:
            resp = client.models.generate_content(
                model=model, config=cfg,
                contents=[types.Part.from_bytes(data=jpg, mime_type="image/jpeg"), PROMPT],
            )
            break
        except genai.errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == 4:
                raise
            time.sleep(2 ** attempt * 2)
    um = resp.usage_metadata
    stats = {"seconds": round(time.perf_counter() - t0, 2),
             "input_tokens": um.prompt_token_count or 0, "output_tokens": (um.candidates_token_count or 0) + (um.thoughts_token_count or 0)}
    return SpineList.model_validate_json(resp.text), stats


CLAUDE_BOX_RULE = ("- box_2d: tight box around the visible spine as [ymin, xmin, ymax, xmax] in PIXELS of this image "
                   "(image is {w}x{h}).")


def read_tile_claude(client, model: str, jpg: bytes, w: int, h: int) -> tuple[SpineList, dict]:
    """Claude variant. Claude reports coordinates in image pixels, so the prompt asks for pixels and we rescale to 0-1000
    afterwards to share the Gemini code path."""
    import base64
    prompt = PROMPT.replace(
        "- box_2d: tight box around the visible spine as [ymin, xmin, ymax, xmax], integers scaled 0-1000.",
        CLAUDE_BOX_RULE.format(w=w, h=h))
    t0 = time.perf_counter()
    resp = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # re-runs on Anthropic's recommended model if a safety classifier declines
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(jpg).decode()}},
            {"type": "text", "text": prompt},
        ]}],
        output_format=SpineList,
        timeout=180,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError(f"Claude returned no parsed output (stop_reason={resp.stop_reason})")
    parsed = resp.parsed_output
    for s in parsed.books:  # pixels -> 0-1000 so run() treats both providers alike
        if len(s.box_2d) == 4:
            ymin, xmin, ymax, xmax = s.box_2d
            s.box_2d = [round(ymin / h * 1000), round(xmin / w * 1000), round(ymax / h * 1000), round(xmax / w * 1000)]
    stats = {"seconds": round(time.perf_counter() - t0, 2),
             "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    return parsed, stats


def run(image: Path, model: str, grid: str, out: Path, client) -> dict:
    img = cv2.imread(str(image))
    h, w = img.shape[:2]
    rows, cols = (int(x) for x in grid.split("x"))
    books, totals = [], {"seconds": 0.0, "input_tokens": 0, "output_tokens": 0, "calls": 0}

    def call(box):
        x0, y0, x1, y1 = box
        ok, buf = cv2.imencode(".jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        if model.startswith("claude-"):
            return box, *read_tile_claude(client["claude"], model, buf.tobytes(), x1 - x0, y1 - y0)
        return box, *read_tile(client["gemini"], model, buf.tobytes())

    from concurrent.futures import ThreadPoolExecutor
    t_wall = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:  # tiles are independent: wall time ~= slowest tile
        results = list(pool.map(call, list(tiles(w, h, rows, cols))))
    for (x0, y0, x1, y1), result, stats in results:
        totals["input_tokens"] += stats["input_tokens"]
        totals["output_tokens"] += stats["output_tokens"]
        totals["calls"] += 1
        cw, ch = x1 - x0, y1 - y0
        for s in result.books:
            if len(s.box_2d) != 4:
                continue
            ymin, xmin, ymax, xmax = s.box_2d
            bbox = [x0 + xmin / 1000 * cw, y0 + ymin / 1000 * ch, x0 + xmax / 1000 * cw, y0 + ymax / 1000 * ch]
            books.append({**s.model_dump(exclude={"box_2d"}), "bbox_px": [round(v, 1) for v in bbox]})
    totals["seconds"] = round(time.perf_counter() - t_wall, 1)
    books = dedupe(books) if rows * cols > 1 else books
    books.sort(key=lambda b: (round(b["bbox_px"][1] / (h / 6)), b["bbox_px"][0]))  # rough reading order

    overlay = img.copy()
    for b in books:
        x0, y0, x1, y1 = (int(v) for v in b["bbox_px"])
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 200, 0) if b["legible"] else (0, 140, 255), 2)
    stem = f"{model}_{grid}"
    cv2.imwrite(str(out / f"{stem}.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
    summary = {"model": model, "grid": grid, "image": str(image), "spines": len(books),
               "legible": sum(b["legible"] for b in books), "flat": sum(b["orientation"] == "flat" for b in books), **totals}
    (out / f"{stem}.json").write_text(json.dumps({"summary": summary, "books": books}, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--models", nargs="+", default=["gemini-3.8-flash"])
    ap.add_argument("--grid", nargs="+", default=["1x1"])
    ap.add_argument("--out", type=Path, default=Path("spikes/out"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s = get_settings()
    client = {"gemini": genai.Client(api_key=s.google_api_key,
                                     http_options=types.HttpOptions(timeout=120_000))}  # ms; the stuck run had no timeout
    if any(m.startswith("claude-") for m in args.models):
        import anthropic
        client["claude"] = anthropic.Anthropic(api_key=s.anthropic_api_key or None)  # None -> SDK credential chain
    for model in args.models:
        for grid in args.grid:
            try:
                s = run(args.image, model, grid, args.out, client)
                print(f"{model:22} {grid:4} spines={s['spines']:3} legible={s['legible']:3} flat={s['flat']:2} "
                      f"{s['seconds']:6.1f}s in={s['input_tokens']} out={s['output_tokens']} calls={s['calls']}")
            except Exception as e:  # keep comparing other models
                print(f"{model:22} {grid:4} FAILED {type(e).__name__}: {str(e)[:200]}")


if __name__ == "__main__":
    main()
