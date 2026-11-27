"""Stage: keyframes. Group sweep frames into shelf segments and pick usable frames.

Input:  frames/index.jsonl ({"ms", "path", "blur_var", "glare_pct", "motion"?}), events.jsonl (live-agent tool calls:
        set_shelf {"shelf"}, skip_shelf {"shelf"}, room_pan {"start_ms", "end_ms"}, finish {"ms"})
Output: stages/keyframes.json
  {"segments": [{"shelf", "start_ms", "end_ms", "frames": [...], "dropped_blurry": n, "skipped": bool}],
   "room_frames": [...], "blur_threshold": x}

A shelf segment runs from its set_shelf event to the next set_shelf / room turn / finish. Frames sharper than
max(40% of the sweep's median sharpness, 60) are kept, at most one every 0.5 s (stitching needs overlap, not duplicates).
Shelves the owner asked to skip ("those are not mine") are kept in the output but marked skipped. Coverage gaps
from the last live check that the user declined to fix are passed to the review queue.
"""

from __future__ import annotations

from statistics import median

from ..config import Settings
from ..runs import Run

MIN_GAP_MS = 500


def run(run: Run, settings: Settings) -> dict:
    frames = sorted(run.read_jsonl("frames/index.jsonl"), key=lambda f: f["ms"])
    events = sorted(run.read_jsonl("events.jsonl"), key=lambda e: e.get("ms", 0))
    if not frames:
        raise ValueError("No frames in this sweep")
    thr = max(0.4 * median(f.get("blur_var", 0) for f in frames), 60.0)
    end_ms = frames[-1]["ms"] + 1
    boundaries = [e for e in events if e.get("type") in ("set_shelf", "room_pan", "finish")]
    skipped = {e["shelf"] for e in events if e.get("type") == "skip_shelf" and e.get("shelf")}

    segments = []
    for i, e in enumerate(boundaries):
        if e["type"] != "set_shelf":
            continue
        start = e["ms"]
        stop = next((b.get("ms", b.get("start_ms")) for b in boundaries[i + 1:]), end_ms)
        seg = [f for f in frames if start <= f["ms"] < stop]
        sharp = [f for f in seg if f.get("blur_var", 0) >= thr]
        picked, last = [], -10 ** 9
        for f in sharp:
            if f["ms"] - last >= MIN_GAP_MS:
                picked.append(f["path"])
                last = f["ms"]
        segments.append({"shelf": e["shelf"], "start_ms": start, "end_ms": stop, "frames": picked,
                         "dropped_blurry": len(seg) - len(sharp), "skipped": e["shelf"] in skipped})

    pan = next((e for e in reversed(events) if e.get("type") == "room_pan"), None)
    room_frames = [f["path"] for f in frames if pan and pan["start_ms"] <= f["ms"] <= pan.get("end_ms", end_ms)
                   and f.get("blur_var", 0) >= thr]
    # Gaps the user chose not to fix during the sweep (last live coverage check) go to the review queue.
    review = []
    cov = next((e for e in reversed(events) if e.get("type") == "coverage_check"), None)
    if cov and not cov.get("ok", True):
        for label in cov.get("missing", []):
            review.append({"ref_id": f"shelf {label}", "reason": "Shelf label skipped during the sweep; not filmed"})
        for label in cov.get("recapture_pending", []):
            review.append({"ref_id": label, "reason": "Re-capture was requested (blur/distance) but not redone"})
    out = {"segments": segments, "room_frames": room_frames, "blur_threshold": round(thr, 1), "review": review}
    run.write_stage("keyframes", out)
    return {"segments": len(segments), "frames": sum(len(s["frames"]) for s in segments),
            "skipped": sorted(skipped), "room_frames": len(room_frames)}
