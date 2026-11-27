from claimagent.coverage import coverage_report, missing_labels


def test_missing_labels_within_and_between_bookcases():
    assert missing_labels(["A1", "A3", "C1"]) == ["A2", "B (whole bookcase)"]
    assert missing_labels(["A1", "A2", "B1"]) == []


def test_coverage_report_thin_and_pending_recapture():
    events = [{"type": "set_shelf", "shelf": "A1"}, {"type": "set_shelf", "shelf": "A2"},
              {"type": "recapture", "shelf": "A2", "reason": "blur"}, {"type": "set_shelf", "shelf": "A3"}]
    frames = [{"shelf": "A1"}] * 5 + [{"shelf": "A2"}] * 4 + [{"shelf": "A3"}] * 1
    r = coverage_report(events, frames)
    assert r["thin"] == ["A3"] and r["recapture_pending"] == ["A2"] and not r["ok"]
    events.append({"type": "set_shelf", "shelf": "A2"})
    assert coverage_report(events, frames)["recapture_pending"] == []


def test_skipped_shelf_is_not_reported_thin():
    events = [{"type": "set_shelf", "shelf": "A1"}, {"type": "skip_shelf", "shelf": "A1"}]
    assert coverage_report(events, [])["thin"] == []
