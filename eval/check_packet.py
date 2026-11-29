"""Claim-packet validator: contract, totals, traceability. Recomputes totals independently of assemble.py.

  uv run python eval/check_packet.py [run_id ...]     (default: every runs/*/claim_packet.json)

Checks
  contract      validates against claimagent.schema.ClaimPacket and the brief's required keys
  totals        book/item sums, counts and shelf run recomputed from the lines match packet.totals (to 0.01)
  frames        every book / item / room frame_ref exists on disk
  prices        every priced book line has amount + source + url + retrieved date; converted lines carry fx details;
                every priced item has source/url evidence
  review        every review entry points at an existing line id (or room / catalogue / a shelf label)
  rules         needs_appraisal lines carry no price in totals; unidentified books carry no title
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from claimagent.config import RUNS_DIR  # noqa: E402
from claimagent.schema import ClaimPacket  # noqa: E402

BRIEF_KEYS = {"sweep": {"id", "captured_at", "device", "duration_s", "country", "currency"},
              "room": {"length_m", "width_m", "height_m", "floor_area_m2", "wall_area_m2", "shelved_wall_area_m2"}}


def check(root: Path) -> dict:
    p = json.loads((root / "claim_packet.json").read_text())
    problems: list[str] = []
    try:
        ClaimPacket.model_validate(p)
    except Exception as e:  # noqa: BLE001
        problems.append(f"schema: {str(e).splitlines()[0][:160]}")
    for sec, keys in BRIEF_KEYS.items():
        missing = keys - set(p.get(sec, {}))
        if missing:
            problems.append(f"contract: {sec} missing {sorted(missing)}")
    for k in ("books", "items", "totals", "review_queue"):
        if k not in p:
            problems.append(f"contract: missing {k}")
    books, items, t = p.get("books", []), p.get("items", []), p.get("totals", {})

    rc = sum(b["replacement_cost"]["amount"] for b in books
             if b.get("status") == "identified" and (b.get("replacement_cost") or {}).get("amount") is not None)
    uv = sum(b["used_value"]["amount"] for b in books
             if b.get("status") == "identified" and (b.get("used_value") or {}).get("amount") is not None)
    lo = sum((i["replacement_cost"].get("low") or 0) * i.get("quantity", 1) for i in items
             if i.get("status") in ("priced", "range"))
    hi = sum((i["replacement_cost"].get("high") or 0) * i.get("quantity", 1) for i in items
             if i.get("status") in ("priced", "range"))
    run_m = sum(b["spine_thickness_cm"] / 100 for b in books
                if b.get("orientation") != "flat" and b.get("spine_thickness_cm") is not None)
    for name, mine in (("books_replacement_cost", rc), ("books_used_value", uv), ("items_replacement_cost_low", lo),
                       ("items_replacement_cost_high", hi), ("shelf_run_m", run_m)):
        if abs((t.get(name) or 0) - mine) > 0.011 + 1e-6 * abs(mine):
            problems.append(f"totals: {name} {t.get(name)} != recomputed {round(mine, 3)}")
    if t.get("book_count") != len(books):
        problems.append(f"totals: book_count {t.get('book_count')} != {len(books)} lines")

    def exists(ref: str) -> bool:
        return bool(ref) and (root / ref).exists()
    bad_frames = [b["id"] for b in books if not exists(b.get("frame_ref", ""))]
    bad_frames += [i["id"] for i in items if not exists(i.get("frame_ref", ""))]
    bad_frames += [f"room:{r}" for r in (p.get("room") or {}).get("frame_refs", []) if not exists(r)]
    if bad_frames:
        problems.append(f"frames: {len(bad_frames)} missing, e.g. {bad_frames[:4]}")

    for b in books:
        for k in ("replacement_cost", "used_value"):
            pr = b.get(k) or {}
            if pr.get("amount") is None:
                continue
            if not (pr.get("source") and pr.get("url") and pr.get("retrieved_at")):
                problems.append(f"prices: {b['id']} {k} lacks source/url/date")
            if pr.get("converted") and not (pr.get("fx_rate") and pr.get("original_currency")):
                problems.append(f"prices: {b['id']} {k} converted without fx details")
        if b.get("status") == "needs_appraisal" and (b.get("replacement_cost") or {}).get("amount") is not None:
            problems.append(f"rules: {b['id']} needs_appraisal but priced")
        if b.get("status") == "unidentified" and b.get("title"):
            problems.append(f"rules: {b['id']} unidentified but has a title")
    for i in items:
        pr = i.get("replacement_cost") or {}
        if i.get("status") in ("priced", "range") and not (pr.get("source") or pr.get("url") or pr.get("low_url")):
            problems.append(f"prices: item {i['id']} priced without a source")

    # besides line ids: room, catalogue outages, unmatched owner facts, and shelf labels (A1, U2) for coverage gaps
    ids = {b["id"] for b in books} | {i["id"] for i in items} | {"room", "catalogue", "sweep", "pricing", "items", "owner"}
    import re
    orphan = [r["ref_id"] for r in p.get("review_queue", [])
              if r["ref_id"] not in ids and not re.fullmatch(r"[A-Z]\d{1,2}", r["ref_id"])]
    if orphan:
        problems.append(f"review: {len(orphan)} entries point at unknown ids, e.g. {orphan[:4]}")
    return {"run": root.name, "books": len(books), "items": len(items), "review": len(p.get("review_queue", [])),
            "ok": not problems, "problems": problems}


def main() -> None:
    roots = [RUNS_DIR / a for a in sys.argv[1:]] or sorted(x.parent for x in RUNS_DIR.glob("*/claim_packet.json"))
    results = [check(r) for r in roots]
    for r in results:
        print(("OK  " if r["ok"] else "FAIL"), r["run"], f"books={r['books']} items={r['items']} review={r['review']}")
        for pr in r["problems"]:
            print("      ", pr)
    print(f"{sum(r['ok'] for r in results)}/{len(results)} packets pass")


if __name__ == "__main__":
    main()
