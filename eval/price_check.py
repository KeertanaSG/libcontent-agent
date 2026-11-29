"""Pricing check on 30 real, varied books through the real price stage (India + US). Not a ground truth: the brief's
price bar needs hand-checked prices (ground_truth/), so this checks coverage, traceability and consistency.

  uv run python eval/price_check.py

Checks per country: share priced (replacement / used), local vs converted, needs_appraisal, every priced line has a
source URL + retrieval date + condition; plausibility: used <= new; replacement within a broad band; and cross-country
agreement (India's replacement price converted to USD vs the US price).
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from claimagent.config import REPO_ROOT, get_settings  # noqa: E402
from claimagent.instrument import summarize  # noqa: E402
from claimagent.pricing import fx_rate  # noqa: E402
from claimagent.runs import Run  # noqa: E402
from claimagent.stages import price  # noqa: E402

BOOKS = [
    ("The God of Small Things", "Arundhati Roy"), ("The White Tiger", "Aravind Adiga"),
    ("Midnight's Children", "Salman Rushdie"), ("Train to Pakistan", "Khushwant Singh"),
    ("Wings of Fire", "A. P. J. Abdul Kalam"), ("The Discovery of India", "Jawaharlal Nehru"),
    ("Malgudi Days", "R. K. Narayan"), ("The Guide", "R. K. Narayan"), ("Gitanjali", "Rabindranath Tagore"),
    ("Godan", "Premchand"), ("Sapiens", "Yuval Noah Harari"), ("Atomic Habits", "James Clear"),
    ("Nineteen Eighty-Four", "George Orwell"), ("To Kill a Mockingbird", "Harper Lee"),
    ("The Alchemist", "Paulo Coelho"), ("Harry Potter and the Philosopher's Stone", "J. K. Rowling"),
    ("The Great Gatsby", "F. Scott Fitzgerald"), ("Thinking, Fast and Slow", "Daniel Kahneman"),
    ("The Lean Startup", "Eric Ries"), ("A Brief History of Time", "Stephen Hawking"),
    ("Introduction to Algorithms", "Thomas H. Cormen"), ("Concepts of Physics", "H. C. Verma"),
    ("Calculus: Early Transcendentals", "James Stewart"), ("The Bhagavad Gita", "Eknath Easwaran"),
    ("Cien años de soledad", "Gabriel García Márquez"), ("The Very Hungry Caterpillar", "Eric Carle"),
    ("The Art Book", "Phaidon"), ("Ulysses", "James Joyce"), ("The Palace of Illusions", "Chitra Banerjee Divakaruni"),
    ("Pride and Prejudice", "Jane Austen"),
]


def build_run(country: str) -> Run:
    import shutil
    from claimagent.config import RUNS_DIR
    shutil.rmtree(RUNS_DIR / f"pricecheck_{country}", ignore_errors=True)
    run = Run.create(f"pricecheck_{country}")
    run.write_json("sweep.json", {"id": run.root.name, "country": country})
    books = [{"id": f"B{i:02d}", "status": "identified", "title": t, "author": a, "spine_text": f"{t} {a}",
              "catalogue_source": "openlibrary", "readings": []} for i, (t, a) in enumerate(BOOKS)]
    run.write_stage("identify", {"books": books})
    return run


def main() -> None:
    out = {}
    lines = {}
    for cc, cur in (("IN", "INR"), ("US", "USD")):
        run = build_run(cc)
        settings = dataclasses.replace(get_settings(), country=cc)
        price.run(run, settings)
        res = run.read_stage("price")
        books = res["books"]
        lines[cc] = {b["id"]: b for b in books}
        n = len(books)
        rep = [b for b in books if b.get("replacement_cost")]
        used = [b for b in books if b.get("used_value")]
        appr = [b for b in books if b.get("status") == "needs_appraisal"]
        conv = [b for b in rep if b["replacement_cost"].get("converted")]
        trace_ok = all(p.get("url") and p.get("retrieved_at") and (p.get("source") or p.get("seller"))
                       for b in books for p in (b.get("replacement_cost"), b.get("used_value")) if p)
        used_le_new = [b["id"] for b in books if b.get("replacement_cost") and b.get("used_value")
                       and b["used_value"]["amount"] > b["replacement_cost"]["amount"] * 1.05]
        lo, hi = (80, 15000) if cc == "IN" else (2, 400)
        out_band = [(b["id"], b["replacement_cost"]["amount"]) for b in rep
                    if not lo <= b["replacement_cost"]["amount"] <= hi]
        out[cc] = {"books": n, "replacement_priced": len(rep), "used_priced": len(used), "needs_appraisal": len(appr),
                   "replacement_converted": len(conv), "every_price_traceable": trace_ok,
                   "used_above_new": used_le_new, "replacement_outside_band": out_band,
                   "cost_usd": summarize(run)["cost_usd"]}
    usd_inr, *_ = fx_rate("USD", "INR")
    ratios = []
    for bid, b in lines["IN"].items():
        u = lines["US"].get(bid, {})
        if b.get("replacement_cost") and u.get("replacement_cost"):
            ratios.append((bid, round(b["replacement_cost"]["amount"] / usd_inr / u["replacement_cost"]["amount"], 2)))
    out["india_vs_us_replacement_ratio_usd"] = {
        "pairs": len(ratios),
        "median": sorted(r for _, r in ratios)[len(ratios) // 2] if ratios else None,
        "outside_0.15_to_3x": [(BOOKS[int(b[1:])][0], r) for b, r in ratios if not 0.15 <= r <= 3]}
    out["examples"] = {BOOKS[int(bid[1:])][0]: {
        "IN": (lines["IN"][bid].get("replacement_cost") or {}).get("amount"),
        "US": (lines["US"].get(bid, {}).get("replacement_cost") or {}).get("amount"),
        "IN_status": lines["IN"][bid].get("status"), "IN_source": (lines["IN"][bid].get("replacement_cost") or {}).get("source")}
        for bid in list(lines["IN"])}
    (REPO_ROOT / "datasets" / "bench").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "datasets" / "bench" / "report_prices.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
