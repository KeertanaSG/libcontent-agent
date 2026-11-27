"""Shelf coverage check for the live sweep: catch gaps while the user is still in the room.

Labels are bookcase letter + shelf number from the top (A1, A2, B1...). Before the room turn and before finishing,
the server reports:
  - skipped labels inside a bookcase (A1, A3 seen -> A2 missing) and skipped bookcases (A, C seen -> B missing);
  - shelves that were announced but got too few sharp frames to read;
  - shelves the agent asked to re-film that were never set again afterwards.
The live agent receives this in the tool result and asks the user to film what is missing.
"""

from __future__ import annotations

import re

LABEL = re.compile(r"^([A-Z])(\d{1,2})$")


def missing_labels(labels: list[str]) -> list[str]:
    seen: dict[str, set[int]] = {}
    for lab in labels:
        m = LABEL.match(lab.upper())
        if m:
            seen.setdefault(m.group(1), set()).add(int(m.group(2)))
    missing = []
    for letter, nums in sorted(seen.items()):
        missing += [f"{letter}{n}" for n in range(1, max(nums)) if n not in nums]
    if seen:
        letters = sorted(seen)
        missing += [f"{chr(c)} (whole bookcase)" for c in range(ord(letters[0]), ord(letters[-1])) if chr(c) not in seen]
    return missing


def coverage_report(events: list[dict], frames: list[dict], min_frames: int = 3) -> dict:
    """events: events.jsonl records; frames: frames/index.jsonl records (with the shelf active at upload time)."""
    order = [e["shelf"] for e in events if e.get("type") == "set_shelf" and e.get("shelf")]
    skipped = {e.get("shelf") for e in events if e.get("type") == "skip_shelf"}
    counts: dict[str, int] = {}
    for f in frames:
        if f.get("shelf"):
            counts[f["shelf"]] = counts.get(f["shelf"], 0) + 1
    thin = [s for s in dict.fromkeys(order) if s not in skipped and counts.get(s, 0) < min_frames]
    pending = []
    for i, e in enumerate(events):
        if e.get("type") == "recapture" and e.get("shelf"):
            later = [x for x in events[i + 1:] if x.get("type") == "set_shelf" and x.get("shelf") == e["shelf"]]
            if not later:
                pending.append(e["shelf"])
    gaps = missing_labels(order)
    problems = []
    if gaps:
        problems.append(f"not filmed: {', '.join(gaps)}")
    if thin:
        problems.append(f"too few sharp frames: {', '.join(thin)}")
    if pending:
        problems.append(f"re-capture requested but not redone: {', '.join(dict.fromkeys(pending))}")
    return {"shelves_filmed": list(dict.fromkeys(order)), "missing": gaps, "thin": thin,
            "recapture_pending": list(dict.fromkeys(pending)), "ok": not problems,
            "message": "All announced shelves covered." if not problems else
            "Coverage gaps before leaving the shelves: " + "; ".join(problems) +
            ". Ask the user to film these now (set_shelf for each), or confirm there is no such shelf."}
