"""Totals must equal the sum of the lines, and unknowns must stay out of totals and land in the review queue."""

from __future__ import annotations

import json

import pytest

from claimagent.config import Settings
from claimagent.runs import Run
from claimagent.stages import assemble


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "sweep1"
    (root / "frames").mkdir(parents=True)
    (root / "stages").mkdir()
    (root / "frames" / "f_1000.jpg").write_bytes(b"\xff\xd8\xff")
    r = Run(root)
    r.write_json("sweep.json", {"country": "IN", "device": "test", "duration_s": 120})
    r.write_stage("spines", {"books": [
        {"id": "A1-001", "shelf": "A1", "position": 1, "frame_ref": "frames/f_1000.jpg", "orientation": "upright"},
        {"id": "A1-002", "shelf": "A1", "position": 2, "frame_ref": "frames/f_1000.jpg", "orientation": "upright"},
        {"id": "A1-003", "shelf": "A1", "position": 3, "frame_ref": "frames/f_1000.jpg", "orientation": "flat"},
        {"id": "A1-004", "shelf": "A1", "position": 4, "frame_ref": "frames/missing.jpg", "orientation": "upright"},
    ]})
    r.write_stage("identify", {"books": [
        {"id": "A1-001", "status": "identified", "title": "Book One", "id_confidence": 0.95},
        {"id": "A1-002", "status": "identified", "title": "Book Two", "id_confidence": 0.9},
        {"id": "A1-003", "status": "unidentified", "spine_text": "?"},
        {"id": "A1-004", "status": "needs_appraisal", "title": "Old Book", "appraisal_reason": "published 1890"},
        {"id": "GHOST", "status": "identified", "title": "Not detected"},  # must not create a book
    ]})
    r.write_stage("measure", {"books": [
        {"id": "A1-001", "spine_height_cm": 20.0, "spine_thickness_cm": 2.5},
        {"id": "A1-002", "spine_height_cm": 24.0, "spine_thickness_cm": 3.5},
        {"id": "A1-003", "spine_height_cm": 21.0, "spine_thickness_cm": 1.0},
    ]})
    r.write_stage("price", {"books": [
        {"id": "A1-001", "replacement_cost": {"amount": 499.0, "source": "s", "url": "u"},
         "used_value": {"amount": 250.0, "converted": True, "original_currency": "USD"}},
        {"id": "A1-002", "replacement_cost": {"amount": 350.5}},  # no used price
        {"id": "A1-004", "replacement_cost": {"amount": 99999.0}},  # appraisal line: must not be totalled
    ]})
    r.write_stage("items", {"items": [
        {"id": "I1", "category": "lamp", "frame_ref": "frames/f_1000.jpg", "status": "range", "confidence": 0.9,
         "replacement_cost": {"low": 1000, "high": 3000}, "quantity": 2},
        {"id": "I2", "category": "art", "frame_ref": "frames/f_1000.jpg", "status": "needs_appraisal", "confidence": 0.9},
    ]})
    return r


def test_totals_add_up_from_lines(run):
    assemble.run(run, Settings())
    p = json.loads((run.root / "claim_packet.json").read_text())
    t = p["totals"]
    assert t["book_count"] == 4  # GHOST ignored
    assert (t["books_identified"], t["books_unidentified"], t["books_needs_appraisal"]) == (2, 1, 1)
    assert t["books_replacement_cost"] == pytest.approx(499.0 + 350.5)
    assert t["books_used_value"] == pytest.approx(250.0)
    assert t["shelf_run_m"] == pytest.approx((2.5 + 3.5) / 100)  # flat book excluded
    assert (t["items_replacement_cost_low"], t["items_replacement_cost_high"]) == (2000, 6000)  # quantity 2
    # unidentified + appraisal book + appraisal item contribute nothing
    assert t["excluded_from_totals"] == 3

    # Re-derive from the lines in the written file, independent of assemble's code path
    lines = [b for b in p["books"] if b["status"] == "identified"]
    assert t["books_replacement_cost"] == pytest.approx(sum(b["replacement_cost"]["amount"] or 0 for b in lines))


def test_review_queue_reasons(run):
    assemble.run(run, Settings())
    p = json.loads((run.root / "claim_packet.json").read_text())
    q = {e["ref_id"]: e["reason"] for e in p["review_queue"]}
    assert len(q) == len(p["review_queue"])  # one entry per line
    assert "Unidentified" in q["A1-003"]
    assert "Needs human appraisal" in q["A1-004"] and "frame_ref missing or not on disk" in q["A1-004"]
    assert "No used price found" in q["A1-002"]
    assert "Used price converted from USD" in q["A1-001"]
    assert "Needs human appraisal" in q["I2"]
    assert "Room not measured" in q["room"]
    assert p["sweep"]["currency"] == "INR"


def test_item_frames_spread_over_whole_sweep(tmp_path):
    from claimagent.runs import Run
    from claimagent.stages.items import choose_frames
    (tmp_path / "frames").mkdir()
    (tmp_path / "stages").mkdir()
    run = Run(tmp_path)
    paths = [f"frames/f_{i:03d}.jpg" for i in range(24)]
    for i, pth in enumerate(paths):
        run.append_jsonl("frames/index.jsonl", {"ms": i * 1000, "path": pth, "blur_var": 100})
    run.write_stage("keyframes", {"room_frames": paths})
    got = choose_frames(run, 10)
    assert len(got) == 10 and got[0] == paths[0] and got[-1] in paths[-3:]   # whole sweep, not the first 10
