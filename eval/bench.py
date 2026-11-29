"""Development benchmark from public, human-labelled data (NOT the submission ground truth).

The brief's ground truth must come from the policyholder's own room. This benchmark only stress-tests the reading
and counting code on unseen shelves before that, so the system is not tuned to one room.

Sources (downloaded into datasets/, git-ignored):
  reading   quist99/book-spine-ocr (Hugging Face) test split: spine crops with transcribed title/author; unreadable
            spines are labelled null. No license or provenance stated: private evaluation only. Labels contain
            transcription errors (e.g. "BESSERT" for a spine reading "BESSANT"), so matching is fuzzy.
  counting  Open Shelves (Zenodo 10885753, CC BY-NC 4.0): shelf photos with a human polygon per spine.
            Each sampled photo is also degraded in code (blur, motion blur, glare, dark, tilt, far, JPEG, occlusion).
            Degrading a photo does not change how many books it contains, so the count stays exact; occlusion hides
            books, so an undercount there is expected and reported separately.

  uv run --with pyarrow python eval/bench.py build [--count-images 10]
  uv run python eval/bench.py run reading [--limit 100] [--model claude-sonnet-5-5]
  uv run python eval/bench.py run counting [--limit 80]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from claimagent.catalogue import norm  # noqa: E402
from claimagent.config import REPO_ROOT, get_settings  # noqa: E402
from claimagent.instrument import summarize  # noqa: E402
from claimagent.runs import Run  # noqa: E402
from claimagent.vision import ClaudeSpineReader  # noqa: E402

DATA = REPO_ROOT / "datasets"
BENCH = DATA / "bench"
TITLE_OK = 85  # lenient: the dataset's own labels contain typos


# ------------------------------------------------------------------ build
def build_reading() -> int:
    import pyarrow.parquet as pq
    rows = pq.read_table(DATA / "spine_ocr" / "test.parquet").to_pylist()
    out = BENCH / "reading"
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for r in rows:
        a = json.loads(r["answer"])
        path = out / f"{r['id']}.png"
        path.write_bytes(r["image"]["bytes"])
        manifest.append({"id": r["id"], "image": str(path.relative_to(BENCH)), "gt_title": a.get("title") or "",
                         "gt_author": a.get("author") or ""})
    (BENCH / "reading.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return len(manifest)


def degrade(img: np.ndarray, case: str, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    if case == "blur":
        return cv2.GaussianBlur(img, (0, 0), 3)
    if case == "motion":
        k = np.zeros((1, 21), np.float32); k[0, :] = 1 / 21          # horizontal pan smear
        return cv2.filter2D(img, -1, k)
    if case == "glare":
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (int(w * rng.uniform(.3, .7)), int(h * .4)), (int(w * .18), int(h * .25)), 0, 0, 360, 1, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), w * .05)[..., None]
        return np.clip(img * (1 - mask) + 255 * mask, 0, 255).astype(np.uint8)
    if case == "dark":
        return np.clip(((img / 255.0) ** 2.2) * 255 * 0.8, 0, 255).astype(np.uint8)
    if case == "tilt":
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[0, 0], [w, h * .08], [w, h * .92], [0, h]])          # camera yawed ~15 degrees
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(0, 0, 0))
    if case == "far":
        return cv2.resize(img, (int(w * .35), int(h * .35)), interpolation=cv2.INTER_AREA)
    if case == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 12])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if case == "occluded":
        # A hand/arm in front of the shelf (skin-toned blob), not a rectangle that could pass for a book spine.
        cx = int(w * rng.uniform(.3, .7))
        out = img.copy()
        cv2.ellipse(out, (cx, int(h * .55)), (int(w * .09), int(h * .42)), 12, 0, 360, (120, 160, 205), -1)
        return cv2.GaussianBlur(out, (5, 5), 0)
    return img


CASES = ["original", "blur", "motion", "glare", "dark", "tilt", "far", "jpeg", "occluded"]


def build_counting(n_images: int, seed: int = 7) -> int:
    root = DATA / "open_shelves" / "extracted"
    # Held-out test split only; train/valid may contain Roboflow-augmented copies of the same photo.
    jsons = list((root / "test").glob("_annotations.coco.json"))
    if not jsons:
        print("Open Shelves not extracted yet (datasets/open_shelves/extracted/test); skipping counting")
        return 0
    entries = []
    for jf in jsons:
        coco = json.loads(jf.read_text())
        # Roboflow adds a parent class (supercategory "none") with no annotations; count only real classes.
        book_cats = {c["id"] for c in coco["categories"] if c.get("supercategory") not in (None, "none")}
        counts = defaultdict(int)
        for a in coco["annotations"]:
            if a["category_id"] in book_cats:
                counts[a["image_id"]] += 1
        for im in coco["images"]:
            if counts.get(im["id"], 0) >= 5:
                entries.append((jf.parent / im["file_name"], counts[im["id"]]))
    rng = random.Random(seed)
    rng.shuffle(entries)
    out = BENCH / "counting"
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for path, gt in entries[:n_images]:
        img = cv2.imread(str(path))
        if img is None:
            continue
        for case in CASES:
            p = out / f"{path.stem[:40]}__{case}.jpg"
            cv2.imwrite(str(p), degrade(img, case, rng), [cv2.IMWRITE_JPEG_QUALITY, 92])
            manifest.append({"id": p.stem, "image": str(p.relative_to(BENCH)), "case": case, "gt_count": gt,
                             "base": path.name})
    (BENCH / "counting.json").write_text(json.dumps(manifest, indent=1))
    return len(manifest)


# ------------------------------------------------------------------ run
def _bench_run() -> Run:
    return Run.create(f"bench_{time.strftime('%Y%m%d_%H%M%S')}")


def run_reading(limit: int, model: str) -> dict:
    items = json.loads((BENCH / "reading.json").read_text())[:limit]
    settings = dataclasses.replace(get_settings(), spine_reread_model=model)
    run = _bench_run()
    reader = ClaudeSpineReader(settings, run)

    def one(it):
        img = cv2.imread(str(BENCH / it["image"]))
        try:
            r = reader.reread_spine(img)
            return it, r.title, r.legible, None
        except Exception as e:
            return it, "", False, f"{type(e).__name__}"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one, items))
    stats = defaultdict(int)
    wrong, guessed = [], []
    for it, title, legible, err in results:
        if err:
            stats["errors"] += 1
            continue
        has_gt, said = bool(norm(it["gt_title"])), bool(norm(title))
        if has_gt:
            stats["labelled"] += 1
            if not said:
                stats["abstained"] += 1
            elif fuzz.token_sort_ratio(norm(title), norm(it["gt_title"])) >= TITLE_OK or \
                    fuzz.partial_ratio(norm(title), norm(it["gt_title"])) >= 92:
                stats["correct"] += 1
            else:
                stats["wrong"] += 1
                wrong.append({"id": it["id"], "gt": it["gt_title"], "read": title, "legible": legible})
        else:
            stats["unlabelled"] += 1
            if said:
                stats["gave_title_on_unreadable"] += 1
                guessed.append({"id": it["id"], "read": title})
    lab = max(1, stats["labelled"])
    report = {"model": model, "n": len(results), **stats,
              "accuracy_on_labelled": round(stats["correct"] / lab, 3),
              "wrong_rate_on_labelled": round(stats["wrong"] / lab, 3),
              "abstain_rate_on_labelled": round(stats["abstained"] / lab, 3),
              "title_on_unreadable_rate": round(stats["gave_title_on_unreadable"] / max(1, stats["unlabelled"]), 3),
              "cost": summarize(run), "wrong_examples": wrong[:25], "unreadable_but_titled": guessed[:25]}
    (BENCH / f"report_reading_{model}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report


def run_identify(limit: int) -> dict:
    """Spine crop -> reading -> catalogue match, scored against the dataset's title. A match whose title is not the
    labelled one counts as a confidently wrong identification (the brief penalises those hardest)."""
    from claimagent.catalogue import best_match, lookup
    items = [it for it in json.loads((BENCH / "reading.json").read_text()) if norm(it["gt_title"])][:limit]
    settings = get_settings()
    run = _bench_run()
    reader = ClaudeSpineReader(settings, run)

    def one(it):
        try:
            r = reader.reread_spine(cv2.imread(str(BENCH / it["image"])))
            if not norm(r.title):
                return it, r, None, "no title read"
            cands, _, errors = lookup(r.title, r.author)
            m, _ = best_match(r.title, r.author, r.publisher, cands, settings)
            return it, r, m, ";".join(errors)
        except Exception as e:
            return it, None, None, type(e).__name__

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, items))
    stats, rows = defaultdict(int), []
    for it, r, m, note in results:
        stats["n"] += 1
        if r is None:
            stats["errors"] += 1
            continue
        if m is None:
            stats["unidentified"] += 1
            rows.append({"id": it["id"], "gt": it["gt_title"], "read": r.title, "match": None, "note": note})
            continue
        full = (m.candidate.title + " " + m.candidate.subtitle).strip()
        ok = fuzz.token_set_ratio(norm(full), norm(it["gt_title"])) >= TITLE_OK or \
            fuzz.partial_ratio(norm(m.candidate.title), norm(it["gt_title"])) >= 90
        stats["identified_correct" if ok else "identified_wrong"] += 1
        rows.append({"id": it["id"], "gt": it["gt_title"], "read": r.title, "match": full,
                     "source": m.candidate.source, "ok": ok})
    n = max(1, stats["n"] - stats["errors"])
    report = {**stats, "correct_rate": round(stats["identified_correct"] / n, 3),
              "wrong_rate": round(stats["identified_wrong"] / n, 3),
              "unidentified_rate": round(stats["unidentified"] / n, 3),
              "cost": summarize(run), "wrong": [x for x in rows if x.get("ok") is False],
              "unidentified_examples": [x for x in rows if x["match"] is None][:20]}
    (BENCH / "report_identify.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report


def run_counting(limit: int, tile_w: int | None = None, min_w: int | None = None, tag: str = "",
                 cases: list[str] | None = None, passes: int | None = None) -> dict:
    items = json.loads((BENCH / "counting.json").read_text())
    if cases:
        items = [it for it in items if it["case"] in cases]
    items = items[:limit]
    run = _bench_run()
    settings = get_settings()
    if tile_w:
        settings = dataclasses.replace(settings, spine_tile_max_w=tile_w)
    if min_w is not None:
        settings = dataclasses.replace(settings, spine_min_w=min_w)
    if passes is not None:
        settings = dataclasses.replace(settings, spine_passes=passes)
    reader = ClaudeSpineReader(settings, run)

    def one(it):
        try:
            return it, len(reader.read_shelf(cv2.imread(str(BENCH / it["image"])))), None
        except Exception as e:
            return it, None, type(e).__name__

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, items))
    by_case = defaultdict(list)
    rows = []
    for it, n, err in results:
        err_pct = None if n is None else (n - it["gt_count"]) / it["gt_count"] * 100
        rows.append({"id": it["id"], "case": it["case"], "gt": it["gt_count"], "pred": n, "err_pct": err_pct, "error": err})
        if err_pct is not None:
            by_case[it["case"]].append(err_pct)
    summary = {c: {"n": len(v), "mean_abs_err_pct": round(float(np.mean(np.abs(v))), 1),
                   "mean_signed_err_pct": round(float(np.mean(v)), 1),
                   "within_5pct": round(float(np.mean(np.abs(v) <= 5)), 2)} for c, v in by_case.items()}
    allv = [v for vs in by_case.values() for v in vs]
    summary["ALL"] = {"n": len(allv), "mean_abs_err_pct": round(float(np.mean(np.abs(allv))), 1),
                      "mean_signed_err_pct": round(float(np.mean(allv)), 1),
                      "within_5pct": round(float(np.mean(np.abs(allv) <= 5)), 2)} if allv else {}
    report = {"settings": {"spine_tile_max_w": settings.spine_tile_max_w, "spine_min_w": settings.spine_min_w,
                           "spine_passes": settings.spine_passes},
              "errors": sum(1 for r in rows if r["error"]), "by_case": summary, "rows": rows, "cost": summarize(run)}
    (BENCH / f"report_counting{('_' + tag) if tag else ''}.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--count-images", type=int, default=10)
    r = sub.add_parser("run"); r.add_argument("part", choices=["reading", "counting", "identify"])
    r.add_argument("--limit", type=int, default=100); r.add_argument("--model", default="claude-sonnet-5-5")
    r.add_argument("--tile-w", type=int); r.add_argument("--min-w", type=int); r.add_argument("--tag", default="")
    r.add_argument("--cases", nargs="*"); r.add_argument("--passes", type=int)
    a = ap.parse_args()
    if a.cmd == "build":
        print("reading items:", build_reading())
        print("counting items:", build_counting(a.count_images))
    elif a.part == "identify":
        rep = run_identify(a.limit)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("unidentified_examples",)}, indent=1, ensure_ascii=False))
    elif a.part == "reading":
        rep = run_reading(a.limit, a.model)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("wrong_examples", "unreadable_but_titled")}, indent=1))
    else:
        rep = run_counting(a.limit, a.tile_w, a.min_w, a.tag, a.cases, a.passes)
        print(json.dumps({"errors": rep["errors"], "by_case": rep["by_case"], "cost": rep["cost"]["cost_usd"]}, indent=1))


if __name__ == "__main__":
    main()
