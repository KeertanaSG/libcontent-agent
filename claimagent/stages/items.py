"""Stage: items. Detect, de-duplicate, measure and price non-book contents.

Input:  frames/index.jsonl (+ stages/keyframes.json "room_frames" when present), events.jsonl (user facts, e.g. "print")
Output: stages/items.json
  {"frames_used": [...], "items": [Item...], "questions": [{"ref_id", "question"}], "review": [...]}

1. Frames: up to ITEMS_MAX_FRAMES, the sharpest frame in each equal time slice of the sweep (or keyframes' room_frames).
2. Detection: one multi-frame Claude call lists each distinct item once with its clearest frame (vision.detect_items).
   Identical items are one line with a quantity.
3. Dimensions: only from a metric scale visible in that frame (ArUco marker homography). Otherwise left empty and
   queued for review; the room stage may fill them from the 3-D reconstruction. No model-estimated sizes.
4. Pricing (Serper Google Shopping, local market, else fallback market converted): brand/model legible -> "priced"
   at the listing nearest the median; otherwise "range" = 25th-75th percentile of matching listings, with the low,
   high and median listings' URLs. Art/portraits -> "needs_appraisal" unless the user said it is a print.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2

from ..config import FALLBACK_COUNTRY, Settings, locale_for
from ..instrument import record_api_call
from ..pricing import fx_rate, price_item, select_item_listings, serper_shopping
from ..runs import Run
from ..scale import detect_marker
from ..vision import detect_items

CALL_WIDTH = 1280  # frames are downscaled for the multi-image call; boxes are scaled back to full resolution


def choose_frames(run: Run, n: int) -> list[str]:
    """n frames spread over the whole sweep (sharpest in each time bucket). Room frames from keyframes are preferred.
    Bug fixed 2026-11-29: room frames used to be cut to the FIRST n, so items late in the sweep were never seen."""
    frames = run.read_jsonl("frames/index.jsonl")
    if run.has_stage("keyframes") and run.read_stage("keyframes").get("room_frames"):
        by_path = {f["path"]: f for f in frames}
        frames = [by_path.get(p, {"path": p}) for p in run.read_stage("keyframes")["room_frames"]]
    if len(frames) <= n:
        return [f["path"] for f in frames]
    size = len(frames) / n
    picks = []
    for i in range(n):
        bucket = frames[int(i * size):int((i + 1) * size)] or frames[-1:]
        picks.append(max(bucket, key=lambda f: f.get("blur_var", 0))["path"])
    return picks


def facts_for_items(run: Run, detected: list) -> dict[str, list[str]]:
    """The live agent records owner facts as free text ({"about": "portrait above the desk", "fact": "print"}).
    Each fact goes to the detected item whose description/category best matches "about" (token_set_ratio >= 55);
    unmatched facts are returned under "" so they can be reported, never silently applied."""
    from rapidfuzz import fuzz

    from ..catalogue import norm
    out: dict[str, list[str]] = {}
    for e in run.read_jsonl("events.jsonl"):
        if e.get("type") != "user_fact":
            continue
        about = norm(e.get("about", ""))
        scores = [(fuzz.token_set_ratio(about, norm(f"{d.description} {d.category}")), f"I{i + 1:02d}")
                  for i, d in enumerate(detected)]
        best = max(scores, default=(0, ""))
        out.setdefault(best[1] if best[0] >= 55 else "", []).append(f"{e.get('about', '')}: {e.get('fact', '')}")
    return out


def run(run: Run, settings: Settings) -> dict:
    locale, fallback = locale_for(settings.country), locale_for(FALLBACK_COUNTRY)
    paths = choose_frames(run, settings.items_max_frames)
    full = [cv2.imread(str(run.root / p)) for p in paths]
    scale_f = CALL_WIDTH / full[0].shape[1] if full[0].shape[1] > CALL_WIDTH else 1.0
    small = [cv2.resize(f, None, fx=scale_f, fy=scale_f, interpolation=cv2.INTER_AREA) if scale_f < 1 else f for f in full]
    detected = detect_items(settings, run, small, settings.items_model)
    rate_fb, fx_src, _, _ = fx_rate(fallback.currency, locale.currency)
    facts = facts_for_items(run, detected)

    def search(query: str, gl: str):
        listings, secs = serper_shopping(query, gl)
        if secs:
            record_api_call(run, "items", "serper", secs)
        return listings

    def one(idx_det):
        idx, d = idx_det
        item_id = f"I{idx + 1:02d}"
        review: list[dict] = []
        fi = min(max(d.frame, 0), len(paths) - 1)
        bbox = [v / scale_f for v in (d.box_2d[1], d.box_2d[0], d.box_2d[3], d.box_2d[2])] if len(d.box_2d) == 4 else []
        item = {"id": item_id, "category": d.category, "description": d.description, "brand_model": d.brand_model,
                "frame_ref": paths[fi], "material": d.material, "quantity": max(1, d.quantity),
                "confidence": round(d.confidence, 2), "question_for_user": d.question_for_user,
                "bbox_px": [round(v, 1) for v in bbox], "dimensions_cm": {"w": None, "h": None, "d": None},
                "measure_method": "", "status": "range", "replacement_cost": {}}

        marker = detect_marker(full[fi], settings.marker_size_cm) if bbox else None
        if marker:
            w_cm, h_cm = marker.box_cm(bbox)
            item["dimensions_cm"] = {"w": round(w_cm), "h": round(h_cm), "d": None}
            item["measure_method"] = "aruco (item assumed in the marker's plane; approximate)"
        else:
            review.append({"ref_id": item_id, "reason": "No metric scale in this item's frame; dimensions not measured"})

        said = facts.get(item_id, [])
        if d.category == "art" and not any("print" in f.lower() for f in said):
            item["status"] = "needs_appraisal"
            review.append({"ref_id": item_id, "reason": "Art/portrait: needs appraisal unless the owner confirms it is a print"
                                                        + (f" (ask: {d.question_for_user})" if d.question_for_user else "")})
            return item, review
        if said:
            item["user_fact"] = "; ".join(said)

        query = d.brand_model or d.shopping_query or d.description
        local = select_item_listings(search(query, locale.serper_gl), query, d.brand_model, locale.currency)
        price, rate, converted = price_item(local, bool(d.brand_model)), 1.0, False
        if price is None and locale.country != fallback.country:
            remote = select_item_listings(search(query, fallback.serper_gl), query, d.brand_model, fallback.currency)
            price, rate, converted = price_item(remote, bool(d.brand_model)), rate_fb, True
        if price is None:
            item["replacement_cost"] = {"low": None, "high": None, "source": "", "url": "", "retrieved_at": ""}
            review.append({"ref_id": item_id, "reason": f"No matching listings for {query!r}; excluded from item totals"})
            return item, review
        item["status"] = price.status
        item["replacement_cost"] = {
            "low": round(price.low * rate, 2), "high": round(price.high * rate, 2),
            "source": f"Google Shopping via Serper: {price.n} matching listings for {query!r} (median: {price.cite.source})",
            "url": price.cite.url, "retrieved_at": price.cite.retrieved_at,
            "low_url": price.low_listing.url, "high_url": price.high_listing.url,
            "sample_size": price.n, "converted": converted,
            "fx_rate": rate if converted else None, "fx_source": fx_src if converted else "",
        }
        if price.status == "range":
            review.append({"ref_id": item_id, "reason": "Brand/model not visible; priced as a sourced range"})
        if price.n < 3:
            review.append({"ref_id": item_id, "reason": f"Price rests on only {price.n} matching listing(s)"})
        if converted:
            review.append({"ref_id": item_id, "reason": f"No local listings; converted from {fallback.currency}"})
        if d.confidence < settings.review_confidence_below:
            review.append({"ref_id": item_id, "reason": f"Low detection confidence ({d.confidence:.2f})"})
        return item, review

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(one, enumerate(detected)))
    items = [it for it, _ in results]
    review = [r for _, rv in results for r in rv]
    questions = [{"ref_id": it["id"], "question": it["question_for_user"]} for it in items if it["question_for_user"]]
    for f in facts.get("", []):
        review.append({"ref_id": "owner", "reason": f"Owner said '{f}' but it did not match any detected item"})
    run.write_stage("items", {"frames_used": paths, "items": items, "questions": questions, "review": review})
    return {"frames": len(paths), "items": len(items), "units": sum(i["quantity"] for i in items),
            "by_status": {s: sum(i["status"] == s for i in items) for s in ("priced", "range", "needs_appraisal")},
            "questions": len(questions)}
