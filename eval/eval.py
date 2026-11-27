"""Compare a claim_packet.json against hand-collected ground truth and print the pass-bar table (Markdown).

  uv run python eval/eval.py --run <sweep_id|path> --truth ground_truth/<space>.yaml [--out results.md]

Matching and scoring choices (stated here and in the README because the brief leaves them open):
- Books are matched within the same shelf label by fuzzy title (rapidfuzz token_set_ratio >= 85), one to one.
- Title accuracy  = matched legible ground-truth books / all legible ground-truth books.
- Confidently wrong = packet lines with status "identified" whose title matches no ground-truth title on that shelf,
  divided by the number of identified lines. (Using identified lines as the denominator is the stricter choice.)
- Spine dimensions: a hand-measured spine is paired with the packet book matched by title, else by shelf + position.
  Pass = mean absolute percentage error <= 15% over height and thickness. Unmeasured spines count as 100% error.
- Prices: same pairing. Pass = mean absolute percentage error <= 25%. Missing prices count as 100% error.
- Items: greedy one-to-one match on category. Pass = found / ground-truth items >= 80%.
- Wall area truth = gross wall area = perimeter x height (openings not subtracted), the same definition as the system.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from claimagent.runs import Run  # noqa: E402

TITLE_MATCH = 85


def pct_err(measured: float | None, truth: float) -> float:
    if measured is None or not truth:
        return 1.0
    return abs(measured - truth) / truth


def match_books(gt_books: list[dict], packet_books: list[dict]) -> dict[int, dict]:
    """Return {ground-truth index: packet book} for title matches within the same shelf."""
    used: set[str] = set()
    matches: dict[int, dict] = {}
    for i, g in enumerate(gt_books):
        if not g.get("title"):
            continue
        best, best_score = None, 0
        for b in packet_books:
            if b["id"] in used or b.get("shelf") != g["shelf"] or not b.get("title"):
                continue
            score = fuzz.token_set_ratio(g["title"].lower(), b["title"].lower())
            if score > best_score:
                best, best_score = b, score
        if best is not None and best_score >= TITLE_MATCH:
            matches[i] = best
            used.add(best["id"])
    return matches


def pair_for(gt_ref: dict, gt_books: list[dict], matches: dict[int, dict], packet_books: list[dict]) -> dict | None:
    for i, g in enumerate(gt_books):
        if g["shelf"] == gt_ref["shelf"] and g["position"] == gt_ref["position"]:
            if i in matches:
                return matches[i]
            break
    return next((b for b in packet_books if b.get("shelf") == gt_ref["shelf"] and b.get("position") == gt_ref["position"]), None)


def evaluate(packet: dict, truth: dict) -> list[dict]:
    rows = []
    books, gt_books = packet["books"], truth["books"]

    true_count, sys_count = len(gt_books), packet["totals"]["book_count"]
    err = abs(sys_count - true_count) / true_count if true_count else 1.0
    rows.append({"measure": "Book count", "truth": true_count, "system": sys_count,
                 "result": f"{err:.1%} off", "bar": "within 5%", "pass": err <= 0.05})

    matches = match_books(gt_books, books)
    legible = [i for i, g in enumerate(gt_books) if g.get("legible") and g.get("title")]
    correct = sum(1 for i in legible if i in matches)
    acc = correct / len(legible) if legible else 0.0
    matched_ids = {b["id"] for b in matches.values()}
    identified = [b for b in books if b["status"] == "identified"]
    wrong = [b for b in identified if b["id"] not in matched_ids]
    wrong_rate = len(wrong) / len(identified) if identified else 0.0
    rows.append({"measure": "Title identification", "truth": f"{len(legible)} legible", "system": f"{correct} correct, {len(wrong)} confidently wrong",
                 "result": f"{acc:.1%} correct, {wrong_rate:.1%} wrong", "bar": ">=70% correct, <=3% wrong",
                 "pass": acc >= 0.70 and wrong_rate <= 0.03, "detail": [b["id"] + ": " + b["title"] for b in wrong]})

    errs = []
    for m in truth.get("spine_measurements", []):
        b = pair_for(m, gt_books, matches, books) or {}
        errs += [pct_err(b.get("spine_height_cm"), m["height_cm"]), pct_err(b.get("spine_thickness_cm"), m["thickness_cm"])]
    mape = sum(errs) / len(errs) if errs else 1.0
    rows.append({"measure": "Spine dimensions", "truth": f"{len(errs) // 2} spines", "system": "",
                 "result": f"MAPE {mape:.1%}", "bar": "within 15%", "pass": mape <= 0.15})

    errs = []
    for p in truth.get("prices", {}).get("items", []):
        b = pair_for(p, gt_books, matches, books) or {}
        if p.get("replacement"):
            errs.append(pct_err((b.get("replacement_cost") or {}).get("amount"), p["replacement"]))
        if p.get("used"):
            errs.append(pct_err((b.get("used_value") or {}).get("amount"), p["used"]))
    mape = sum(errs) / len(errs) if errs else 1.0
    rows.append({"measure": "Book prices", "truth": f"{len(errs)} prices", "system": "",
                 "result": f"MAPE {mape:.1%}", "bar": "within 25%", "pass": mape <= 0.25})

    remaining = [i.get("category", "").lower() for i in packet["items"]]
    found = 0
    for g in truth.get("items", []):
        cat = g.get("category", "").lower()
        if cat in remaining:
            remaining.remove(cat)
            found += 1
    n_items = len(truth.get("items", []))
    rate = found / n_items if n_items else 0.0
    rows.append({"measure": "Non-book items", "truth": n_items, "system": len(packet["items"]),
                 "result": f"{rate:.1%} found", "bar": ">=80% found, correct category", "pass": rate >= 0.80})

    r, gr = packet["room"], truth["room"]
    true_floor = gr.get("floor_area_m2") or gr["length_m"] * gr["width_m"]
    perimeter = sum(gr["wall_lengths_m"]) if gr.get("wall_lengths_m") else 2 * (gr["length_m"] + gr["width_m"])
    true_wall = perimeter * gr["height_m"]
    e = pct_err(r.get("floor_area_m2"), true_floor)
    rows.append({"measure": "Floor area", "truth": f"{true_floor:.2f} m²", "system": r.get("floor_area_m2"),
                 "result": f"{e:.1%} off", "bar": "within 10%", "pass": e <= 0.10})
    e = pct_err(r.get("wall_area_m2"), true_wall)
    rows.append({"measure": "Wall area", "truth": f"{true_wall:.2f} m²", "system": r.get("wall_area_m2"),
                 "result": f"{e:.1%} off", "bar": "within 15%", "pass": e <= 0.15})

    secs = packet.get("run_stats", {}).get("post_sweep_seconds")
    rows.append({"measure": "Time to packet", "truth": "", "system": f"{secs} s",
                 "result": f"{secs} s", "bar": "< 300 s", "pass": secs is not None and secs < 300})
    return rows


def to_markdown(rows: list[dict]) -> str:
    out = ["| Measure | Ground truth | System | Result | Pass bar | Pass |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['measure']} | {r['truth']} | {r['system']} | {r['result']} | {r['bar']} | {'PASS' if r['pass'] else 'FAIL'} |")
    for r in rows:
        if r.get("detail"):
            out.append(f"\n**{r['measure']}: confidently wrong lines**\n" + "\n".join(f"- {d}" for d in r["detail"]))
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    run = Run.open(args.run)
    packet = run.read_json("claim_packet.json")
    truth = yaml.safe_load(Path(args.truth).read_text())
    rows = evaluate(packet, truth)
    md = to_markdown(rows)
    print(md)
    if args.out:
        Path(args.out).write_text(md)
        Path(args.out).with_suffix(".json").write_text(json.dumps(rows, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
