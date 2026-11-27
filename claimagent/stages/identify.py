"""Stage: identify. Turn spine readings into identified books, only where a catalogue record matches the visible text.

Input:  stages/spines.json
Output: stages/identify.json
  {"books": [{"id", "status": "identified|unidentified", "title", "author", "publisher", "edition", "isbn", "pub_year",
              "spine_text", "id_confidence", "catalogue_source", "catalogue_url", "catalogue_height_cm",
              "catalogue_thickness_cm", "readings": [...], "match": {...}}],
   "review": [{"ref_id", "reason"}], "rereads": n}

Flow per book:
  1. First reading (Sonnet, from the spines stage). If it has a title, look it up and apply catalogue.best_match.
  2. Re-read with Opus when the first reading has visible text but no title, or a title that no catalogue record matches.
     Spines with no readable text at all are not re-read (they stay unidentified with their dimensions).
  3. If both readers produced a title and they disagree, the book stays unidentified: two strong readers disagreeing
     is evidence the text is not clearly legible, and a wrong title is penalised harder than a blank.
  4. id_confidence (computed here, never by a model):
       0.6 * title_score + 0.4 * (author_score if an author was visible else 0.75), scores in 0..1,
       x 0.75 when no author was visible and the read title has <= 2 content words (could be a series label),
       x 0.9 when the identification relied on the second reader.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
from rapidfuzz import fuzz

from ..catalogue import Match, add_dimensions, best_match, content_words, lookup, norm
from ..config import Settings
from ..instrument import record_api_call
from ..runs import Run
from ..vision import ClaudeSpineReader


def _confidence(m: Match, used_second_reader: bool, read_title: str) -> float:
    a = (m.author_score / 100) if m.author_score is not None else 0.75
    c = 0.6 * (m.title_score / 100) + 0.4 * a
    if m.author_score is None and len(content_words(read_title)) <= 2:
        # Short generic phrases ("Literatura universal") can be a series label that happens to match some book.
        # Without an author to confirm, push below the review threshold so a person checks it.
        c *= 0.75
    return round(c * (0.9 if used_second_reader else 1.0), 3)


def _resolve(run: Run, settings: Settings, title: str, author: str, publisher: str, outages: list[str]):
    if not norm(title):
        return None, []
    cands, timings, errors = lookup(title, author)
    for api, secs in timings.items():
        if secs:  # zero means served from cache: no network call happened
            record_api_call(run, "identify", api, secs)
    outages += errors  # summarised once per run, not once per book
    return best_match(title, author, publisher, cands, settings)


def readings_conflict(a: str, b: str, settings: Settings) -> bool:
    """Two readers conflict when their titles differ and neither is a truncation of the other. "MEXICO" vs
    "EL DESPERTAR DE MEXICO" is one reader seeing more of the spine, not a disagreement."""
    wa, wb = set(content_words(a)), set(content_words(b))
    if not wa or not wb or wa <= wb or wb <= wa:
        return False
    return fuzz.token_sort_ratio(norm(a), norm(b)) < settings.title_match_min


def _result(book: dict, m: Match | None, readings: list[dict], used_second: bool, passing: list[Match]) -> dict:
    base = {"id": book["id"], "spine_text": book["spine_text"], "readings": readings,
            "title": "", "author": "", "publisher": "", "edition": "", "isbn": "", "pub_year": None,
            "id_confidence": 0.0, "catalogue_source": "", "catalogue_url": "",
            "catalogue_height_cm": None, "catalogue_thickness_cm": None, "status": "unidentified", "match": None}
    if m is None:
        return base
    c = m.candidate
    for rec in {id(x): x for x in [c] + [p.candidate for p in passing if p.publisher_match]}.values():
        add_dimensions(rec)  # catalogue height = cross-check and ruler for the measure stage
    final = readings[-1] if used_second else readings[0]
    # Edition/ISBN only from a record whose publisher matches the publisher printed on the spine.
    edition_rec = next((p.candidate for p in passing if p.publisher_match and p.candidate.isbn13), None)
    base.update({
        "status": "identified",
        "title": c.title + (f": {c.subtitle}" if c.subtitle else ""),
        "author": ", ".join(c.authors),
        "publisher": edition_rec.publisher if edition_rec else final.get("publisher", ""),
        "edition": f"{edition_rec.publisher}, {edition_rec.year}" if edition_rec else "",
        "isbn": edition_rec.isbn13 if edition_rec else "",
        "pub_year": (edition_rec or c).year,
        "id_confidence": _confidence(m, used_second, final.get("title", "")),
        "catalogue_source": f"{c.source}:{c.ref}",
        "catalogue_url": c.url,
        "catalogue_height_cm": (edition_rec or c).height_cm,
        "catalogue_thickness_cm": (edition_rec or c).thickness_cm,
        "match": {"title_score": round(m.title_score, 1),
                  "author_score": None if m.author_score is None else round(m.author_score, 1),
                  "publisher_match": m.publisher_match, "retrieved_at": c.retrieved_at},
    })
    return base


def run(run: Run, settings: Settings) -> dict:
    spines = run.read_stage("spines")
    reader = ClaudeSpineReader(settings, run)
    review: list[dict] = []
    outages: list[str] = []
    rereads = 0

    def one(book: dict) -> tuple[dict, list[dict], bool]:
        first = {"model": spines.get("reader_model", ""), "title": book["title"], "author": book["author"],
                 "publisher": book["publisher"], "spine_text": book["spine_text"], "legible": book["legible"]}
        readings = [first]
        notes: list[dict] = []
        m, passing = _resolve(run, settings, book["title"], book["author"], book["publisher"], outages)
        if m:
            return _result(book, m, readings, False, passing), notes, False

        if not norm(book["spine_text"]) and not norm(book["title"]):
            notes.append({"ref_id": book["id"], "reason": "No readable text on spine; logged with dimensions only"})
            return _result(book, None, readings, False, []), notes, False

        crop = cv2.imread(str(run.root / book["crop"]))
        second = reader.reread_spine(crop).model_dump()
        second["model"] = settings.spine_reread_model
        readings.append(second)

        if readings_conflict(book["title"], second["title"], settings):
            notes.append({"ref_id": book["id"],
                          "reason": f"Readers disagree on title: {book['title']!r} vs {second['title']!r}; left unidentified"})
            return _result(book, None, readings, True, []), notes, True

        # Use the longer of two consistent readings (the second reader often sees the full title)
        title = max((second["title"], book["title"]), key=lambda t: len(content_words(t)))
        m, passing = _resolve(run, settings, title, second["author"] or book["author"],
                              second["publisher"] or book["publisher"], outages)
        if not m:
            read = second["title"] or book["title"]
            notes.append({"ref_id": book["id"], "reason": (
                f"Title read as {read!r} but no catalogue record matched" if read
                else "Spine text partly readable but no title could be read")})
        return _result(book, m, readings, True, passing), notes, True

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one, spines["books"]))
    books = []
    for res, notes, reread in results:
        books.append(res)
        review += notes
        rereads += reread

    for source in sorted({e.split(":")[0] for e in outages}):
        example = next(e for e in outages if e.startswith(source))
        n = sum(e.startswith(source) for e in outages)
        review.append({"ref_id": "catalogue", "reason": f"{source} unavailable for {n} lookups ({example[len(source) + 2:][:90]}); "
                                                        "identification relied on the remaining catalogue"})
    out = {"books": books, "review": review, "rereads": rereads, "catalogue_outages": len(outages)}
    run.write_stage("identify", out)
    return {"books": len(books), "identified": sum(b["status"] == "identified" for b in books),
            "unidentified": sum(b["status"] == "unidentified" for b in books), "rereads": rereads}
