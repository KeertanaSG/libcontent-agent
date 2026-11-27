"""Stage: assemble. Merge stage outputs into claim_packet.json, compute totals in code, build the review queue.

Input:  sweep.json, stages/{spines,identify,measure,price,items,room}.json (any missing stage is treated as empty)
Output: claim_packet.json (also stages/assemble.json with merge diagnostics)

Totals rules (the brief: totals are computed in code from the lines, never by a model):
  book_count           every detected book line, whatever its status
  books_identified     status == "identified"
  books_unidentified   status == "unidentified"
  books_needs_appraisal (added) status == "needs_appraisal"; never priced, never in money totals
  shelf_run_m          sum of spine thickness of upright books with a measured thickness, in metres.
                       Flat/stacked books are excluded because their width on the shelf is not their thickness.
  books_*_cost/value   sum over status == "identified" lines that have that figure
  items_*              sum of (low|high x quantity) over items with status priced|range that have low/high;
                       priced items have low == high
  excluded_from_totals number of book + item lines that add nothing to any money total
"""

from __future__ import annotations

import json

from pathlib import Path

from ..config import Settings, locale_for
from ..instrument import summarize
from ..runs import Run
from ..schema import Book, ClaimPacket, Item, ReviewEntry, Room, Sweep, Totals


def _by_id(stage_data: dict | None, key: str = "books") -> dict[str, dict]:
    if not stage_data:
        return {}
    return {row["id"]: row for row in stage_data.get(key, [])}


def _optional_stage(run: Run, stage: str) -> dict | None:
    return run.read_stage(stage) if run.has_stage(stage) else None


def merge_books(spines: dict | None, identify: dict | None, measure: dict | None, price: dict | None) -> list[Book]:
    """Detected spines define which books exist. Later stages can only add fields to those ids, never create books."""
    ident, meas, priced = _by_id(identify), _by_id(measure), _by_id(price)
    books: list[Book] = []
    for det in (spines or {}).get("books", []):
        row = {k: det[k] for k in ("id", "shelf", "position", "frame_ref", "bbox_px", "orientation") if k in det}
        for source in (ident.get(det["id"]), meas.get(det["id"]), priced.get(det["id"])):
            if source:
                row.update({k: v for k, v in source.items() if k != "id"})
        books.append(Book.model_validate(row))
    return books


def compute_totals(books: list[Book], items: list[Item]) -> Totals:
    t = Totals(book_count=len(books))
    excluded = 0
    for b in books:
        if b.status == "identified":
            t.books_identified += 1
        elif b.status == "unidentified":
            t.books_unidentified += 1
        else:
            t.books_needs_appraisal += 1

        if b.orientation != "flat" and b.spine_thickness_cm is not None:
            t.shelf_run_m += b.spine_thickness_cm / 100

        counted = False
        if b.status == "identified":
            if b.replacement_cost.amount is not None:
                t.books_replacement_cost += b.replacement_cost.amount
                counted = True
            if b.used_value.amount is not None:
                t.books_used_value += b.used_value.amount
                counted = True
        if not counted:
            excluded += 1

    for it in items:
        rc = it.replacement_cost
        if it.status in ("priced", "range") and rc.low is not None and rc.high is not None:
            t.items_replacement_cost_low += rc.low * it.quantity
            t.items_replacement_cost_high += rc.high * it.quantity
        else:
            excluded += 1

    t.excluded_from_totals = excluded
    t.shelf_run_m = round(t.shelf_run_m, 3)
    for field in ("books_replacement_cost", "books_used_value", "items_replacement_cost_low", "items_replacement_cost_high"):
        setattr(t, field, round(getattr(t, field), 2))
    return t


def build_review_queue(run_root: Path, books: list[Book], items: list[Item], room: Room,
                       stage_reviews: list[dict], settings: Settings) -> list[ReviewEntry]:
    """Every line the system is not confident in, with the reason. Stage-specific reasons come first, then generic checks."""
    queue: list[ReviewEntry] = [ReviewEntry.model_validate(r) for r in stage_reviews]

    def add(ref_id: str, reason: str) -> None:
        queue.append(ReviewEntry(ref_id=ref_id, reason=reason))

    def frame_missing(ref: str) -> bool:
        return bool(ref) and not (run_root / ref.split("#")[0]).exists()

    for b in books:
        if not b.frame_ref or frame_missing(b.frame_ref):
            add(b.id, f"frame_ref missing or not on disk: {b.frame_ref!r}")
        if b.status == "unidentified":
            add(b.id, "Unidentified: spine not readable or no catalogue record matched the visible text")
        elif b.status == "needs_appraisal":
            add(b.id, f"Needs human appraisal: {b.appraisal_reason or 'flagged as rare/signed/high value'}")
        else:
            if b.id_confidence < settings.review_confidence_below:
                add(b.id, f"Low identification confidence ({b.id_confidence:.2f})")
            if b.replacement_cost.amount is None:
                add(b.id, "No replacement price found; excluded from replacement total")
            elif b.replacement_cost.converted:
                add(b.id, f"Replacement price converted from {b.replacement_cost.original_currency}")
            if b.used_value.amount is None:
                add(b.id, "No used price found; excluded from used total")
            elif b.used_value.converted:
                add(b.id, f"Used price converted from {b.used_value.original_currency}")
        if b.spine_height_cm is None or b.spine_thickness_cm is None:
            add(b.id, "Spine not measured")

    for it in items:
        if not it.frame_ref or frame_missing(it.frame_ref):
            add(it.id, f"frame_ref missing or not on disk: {it.frame_ref!r}")
        if it.status == "needs_appraisal":
            add(it.id, "Needs human appraisal (art/portrait not confirmed as a print, or high value)")
        elif it.replacement_cost.low is None:
            add(it.id, "No price found; excluded from item totals")
        elif it.status == "range":
            add(it.id, "Brand/model unknown; priced as a sourced range")
        if it.confidence < settings.review_confidence_below:
            add(it.id, f"Low detection/classification confidence ({it.confidence:.2f})")

    if room.floor_area_m2 is None:
        add("room", "Room not measured")
    elif room.confidence < settings.review_confidence_below:
        add("room", f"Low room measurement confidence ({room.confidence:.2f}); method: {room.scale_method}")
    return consolidate(queue)


def consolidate(queue: list[ReviewEntry]) -> list[ReviewEntry]:
    """One entry per line: an adjuster should see each book/item once with every reason, not three separate rows.
    Order of first appearance is kept; duplicate reasons are dropped; reasons are joined with ' | '."""
    reasons: dict[str, list[str]] = {}
    for e in queue:
        lst = reasons.setdefault(e.ref_id, [])
        if e.reason not in lst:
            lst.append(e.reason)
    return [ReviewEntry(ref_id=k, reason=" | ".join(v)) for k, v in reasons.items()]


COMPARISON_BOOKS = 10


def locale_comparison(run: Run, books: list[Book], home_currency: str) -> dict:
    """Pick up to 10 identified books priced in the home market and put the second market's prices beside them.
    Books with a home replacement price come first so the comparison shows real side-by-side figures."""
    other = sorted(run.root.glob("stages/price_*.json"))
    if not other:
        return {}
    data = json.loads(other[0].read_text())
    theirs = {b["id"]: b for b in data.get("books", [])}
    ident = [b for b in books if b.status == "identified" and b.id in theirs]
    ident.sort(key=lambda b: (b.replacement_cost.amount is None, b.used_value.amount is None, b.id))
    rows = []
    for b in ident[:COMPARISON_BOOKS]:
        t = theirs[b.id]
        rows.append({"id": b.id, "title": b.title,
                     "home": {"replacement": b.replacement_cost.model_dump(), "used": b.used_value.model_dump()},
                     "other": {"replacement": t.get("replacement_cost") or {}, "used": t.get("used_value") or {},
                               "status": t.get("status", "")}})
    return {"home_currency": home_currency, "other_country": data.get("country"), "other_currency": data.get("currency"),
            "source_file": str(other[0].relative_to(run.root)), "books": rows}


def run(run: Run, settings: Settings) -> dict:
    meta = run.read_json("sweep.json", default={}) or {}
    country = meta.get("country") or settings.country
    sweep = Sweep(
        id=run.id,
        captured_at=meta.get("captured_at", ""),
        device=meta.get("device", ""),
        duration_s=meta.get("duration_s", 0),
        country=country,
        currency=locale_for(country).currency,
    )

    stages = {s: _optional_stage(run, s) for s in ("spines", "identify", "measure", "price", "items", "room")}
    books = merge_books(stages["spines"], stages["identify"], stages["measure"], stages["price"])
    items = [Item.model_validate(i) for i in (stages["items"] or {}).get("items", [])]
    room = Room.model_validate((stages["room"] or {}).get("room", {}))

    upstream = [_optional_stage(run, s) for s in ("keyframes", "shelves")]  # e.g. skipped shelves, failed stitching
    stage_reviews = [r for s in [*upstream, *stages.values()] if s for r in s.get("review", [])]
    packet = ClaimPacket(
        sweep=sweep, room=room, books=books, items=items,
        totals=compute_totals(books, items),
        review_queue=build_review_queue(run.root, books, items, room, stage_reviews, settings),
        run_stats=summarize(run),
        locale_comparison=locale_comparison(run, books, sweep.currency),
    )
    run.write_json("claim_packet.json", packet.model_dump(mode="json"))
    diagnostics = {
        "stages_present": [s for s, d in stages.items() if d is not None],
        "book_lines": len(books), "item_lines": len(items), "review_entries": len(packet.review_queue),
    }
    run.write_stage("assemble", diagnostics)
    return diagnostics
