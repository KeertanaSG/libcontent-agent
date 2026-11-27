"""Stage: measure. Spine height and thickness in centimetres, and shelf run, from the spine boxes plus a metric scale.

Input:  stages/spines.json (boxes per shelf image), stages/identify.json (catalogue heights), the shelf images
Output: stages/measure.json
  {"scales": {image: {method, confidence, detail, refs_used, refs_dropped, loo: [...], loo_mape_pct}},
   "books": [{"id", "spine_height_cm", "spine_thickness_cm", "measure_method", "measure_confidence"}],
   "shelf_run_m": {shelf: m}, "review": [...]}
Scale per image, first that works (see claimagent.scale): ArUco marker -> catalogue-height references -> format prior.
Neighbouring upright boxes that overlap are first split at the strongest vertical edge inside the overlap
(resolve_overlaps). Upright book: height = box height, thickness = box width. Flat book: height = box width, thickness = box height.
A reference book is measured with a scale built from the OTHER references, so its own catalogue height never sets
its measurement (no circularity). Measured vs catalogue height > 15% apart -> review queue.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

import cv2
import numpy as np

from ..config import Settings
from ..runs import Run
from ..scale import Scale, catalogue_scale, detect_marker, format_scale, leave_one_out


def resolve_overlaps(books: list[dict], img) -> dict[str, list[float]]:
    """Two physical books cannot share space, but model boxes for neighbouring upright spines overlap (Block 2: summed
    box widths exceeded the visible shelf by 10-33%, inflating thickness ~13%). For each overlapping neighbour pair in
    the same row, cut at the strongest vertical edge inside the overlap (the dark seam between two spines); if the
    overlap is under 3 px, cut at its midpoint. Returns {id: adjusted bbox}. Flat books are left as boxed."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    edge = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    adjusted = {b["id"]: list(b["bbox_px"]) for b in books}
    rows: dict[int, list[dict]] = defaultdict(list)
    for b in books:
        if b["orientation"] == "upright":
            rows[b.get("row", 0)].append(b)
    for row in rows.values():
        row.sort(key=lambda b: b["bbox_px"][0])
        for left, right in zip(row, row[1:]):
            L, R = adjusted[left["id"]], adjusted[right["id"]]
            o0, o1 = R[0], L[2]
            if o1 <= o0:
                continue  # no overlap
            if o1 - o0 < 3:
                cut = (o0 + o1) / 2
            else:
                y0, y1 = int(max(L[1], R[1])), int(min(L[3], R[3]))
                band = edge[max(0, y0):max(y0 + 1, y1), int(o0):int(np.ceil(o1)) + 1]
                cut = o0 + float(np.argmax(band.sum(axis=0))) if band.size else (o0 + o1) / 2
            L[2], R[0] = cut, cut
    return adjusted


def _scale_for_image(img, books: list[dict], ident: dict[str, dict], settings: Settings) -> tuple[Scale | None, list[dict]]:
    marker = detect_marker(img, settings.marker_size_cm)
    refs = [{"id": b["id"], "bbox_px": b["bbox_px"], "catalogue_height_cm": ident[b["id"]]["catalogue_height_cm"]}
            for b in books if b["orientation"] == "upright" and ident.get(b["id"], {}).get("status") == "identified"
            and ident[b["id"]].get("catalogue_height_cm")]
    if marker:
        return marker, refs
    return (catalogue_scale(refs) or format_scale([b["bbox_px"] for b in books if b["orientation"] == "upright"])), refs


def run(run: Run, settings: Settings) -> dict:
    spines = run.read_stage("spines")["books"]
    ident = {b["id"]: b for b in run.read_stage("identify")["books"]} if run.has_stage("identify") else {}
    by_image: dict[str, list[dict]] = defaultdict(list)
    for b in spines:
        by_image[b["frame_ref"]].append(b)

    scales_out, books_out, review = {}, [], []
    for image, books in by_image.items():
        img = cv2.imread(str(run.root / image))
        boxes = resolve_overlaps(books, img)
        books = [{**b, "bbox_px": boxes[b["id"]]} for b in books]
        scale, refs = _scale_for_image(img, books, ident, settings)
        loo = leave_one_out(refs) if refs else []
        loo_by_id = {r["id"]: r for r in loo}
        scales_out[image] = {
            "method": scale.method if scale else "none", "confidence": scale.confidence if scale else 0,
            "detail": scale.detail if scale else "no marker, no references, no upright spines",
            "refs_used": scale.refs_used if scale else [], "refs_dropped": scale.refs_dropped if scale else [],
            "loo": loo, "loo_mape_pct": round(mean(abs(r["err_pct"]) for r in loo), 1) if loo else None,
        }
        if scale is None:
            for b in books:
                books_out.append({"id": b["id"], "spine_height_cm": None, "spine_thickness_cm": None,
                                  "measure_method": "", "measure_confidence": 0})
                review.append({"ref_id": b["id"], "reason": "No metric scale for this image; not measured"})
            continue
        if scale.method == "format":
            review.append({"ref_id": image, "reason": f"Scale from book-format prior only ({scale.detail}); "
                                                      "all spine sizes in this image are rough"})
        for b in books:
            s = scale
            if scale.method == "catalogue" and b["id"] in scale.refs_used:
                # measure a reference with a scale built from the other references
                others = [r for r in refs if r["id"] != b["id"]]
                s = catalogue_scale(others) or scale
            w_cm, h_cm = s.box_cm(b["bbox_px"])
            height, thick = (h_cm, w_cm) if b["orientation"] == "upright" else (w_cm, h_cm)
            books_out.append({"id": b["id"], "spine_height_cm": round(height, 1), "spine_thickness_cm": round(thick, 1),
                              "measure_method": s.method, "measure_confidence": round(s.confidence, 2),
                              "bbox_measured_px": [round(v, 1) for v in b["bbox_px"]]})
            cat_h = ident.get(b["id"], {}).get("catalogue_height_cm")
            if cat_h and abs(height - cat_h) / cat_h * 100 > settings.dimension_disagreement_pct:
                review.append({"ref_id": b["id"], "reason": (
                    f"Measured height {height:.1f} cm vs catalogue {cat_h:.1f} cm: different edition or box error")})

    shelf_run = defaultdict(float)
    orient = {b["id"]: (b["shelf"], b["orientation"]) for b in spines}
    for b in books_out:
        shelf, o = orient[b["id"]]
        if o == "upright" and b["spine_thickness_cm"] is not None:
            shelf_run[shelf] += b["spine_thickness_cm"] / 100
    out = {"scales": scales_out, "books": books_out, "shelf_run_m": {k: round(v, 3) for k, v in shelf_run.items()},
           "review": review}
    run.write_stage("measure", out)
    all_loo = [abs(r["err_pct"]) for s in scales_out.values() for r in s["loo"]]
    return {"images": len(scales_out), "methods": {k: v["method"] for k, v in scales_out.items()},
            "loo_mape_pct": round(mean(all_loo), 1) if all_loo else None, "loo_n": len(all_loo),
            "books_measured": sum(b["spine_height_cm"] is not None for b in books_out)}
