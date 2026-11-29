"""Resolve a spine reading to a catalogue record, or refuse to.

Sources: Google Books volumes API and Open Library search (both free, no key). The rules that decide whether a reading
"is" a book live in `score_candidate` / `best_match` and are pure functions, unit-tested in tests/test_catalogue.py.

Decision rules (settings in claimagent.config):
  1. Normalise both sides: lower-case, strip accents and punctuation, collapse spaces.
  2. Title score = max token_sort_ratio over (read title | read title before ":") x (catalogue title | title + subtitle |
     title before ":", "/", ";", "(" ...). Must be >= title_match_min (92). token_sort_ratio (not token_set) so
     "mexico" does not match "historia de mexico".
  2b. Prefix match: the read title equals the first words of the catalogue title (subtitle run on with no separator,
     e.g. "El tigre Emilio Azcarraga y su imperio Televisa"). Accepted only with a matching author or >= 3 content words.
  3. If an author is visible on the spine, the best author score must be >= author_match_min (80).
  4. One-word titles (after dropping articles) also require a matching author, because single words match too much.
  5. Edition and ISBN are filled only when a publisher is visible on the spine and matches that record's publisher.
"""

from __future__ import annotations

import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field

import httpx
from rapidfuzz import fuzz

from .config import Settings
from .http_cache import fetch_json

STOPWORDS = {"el", "la", "los", "las", "un", "una", "the", "a", "an", "de", "del", "of", "y", "and", "le", "les", "der", "die", "das"}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def content_words(text: str) -> list[str]:
    return [w for w in norm(text).split() if w not in STOPWORDS]


@dataclass
class Candidate:
    source: str                 # "googlebooks" | "openlibrary"
    ref: str                    # volume id or work key
    url: str
    title: str
    subtitle: str = ""
    authors: list[str] = field(default_factory=list)
    publisher: str = ""
    year: int | None = None
    isbn13: str = ""
    language: str = ""
    height_cm: float | None = None
    thickness_cm: float | None = None
    retrieved_at: str = ""


@dataclass
class Match:
    candidate: Candidate
    title_score: float
    author_score: float | None   # None when no author was visible on the spine
    publisher_match: bool
    via_prefix: bool = False     # matched only as the first words of a longer catalogue title


# A period starts a subtitle only after a real word ("Ensayos. Tomo II"), never inside an abbreviation ("U.S.",
# "J.R.R."): splitting "How the U.S. Government Works" at "U." matched "How The U-boats Were Defeated" (benchmark).
SUBTITLE_SPLIT = re.compile(r"[:;(/]| - |(?<=[^\W\d_]{2})\.(?=\s)")


def _main(text: str) -> str:
    """Title before the first subtitle separator (catalogues and spines both mix subtitles into the title)."""
    return norm(SUBTITLE_SPLIT.split(text or "", maxsplit=1)[0])


def title_score(read_title: str, c: Candidate) -> tuple[float, bool]:
    """(score, via_prefix). Full-title comparison first; a prefix match (read title = first words of a catalogue title
    whose subtitle is run on without a separator) is reported separately because score_candidate is stricter about it."""
    reads = {r for r in (norm(read_title), _main(read_title)) if r}
    if not reads:
        return 0.0, False
    cats = {x for x in (norm(c.title), norm(f"{c.title} {c.subtitle}"), _main(c.title)) if x}
    full = max(fuzz.token_sort_ratio(r, x) for r in reads for x in cats)
    cat_words = norm(c.title).split()
    prefix = max((fuzz.ratio(r, " ".join(cat_words[:len(r.split())])) for r in reads if len(r.split()) >= 2), default=0.0)
    return (full, False) if full >= prefix else (prefix, True)


def author_score(read_author: str, c: Candidate) -> float | None:
    r = norm(read_author)
    if not r:
        return None
    if not c.authors:
        return 0.0
    # token_set: spines often print "Jorge G. Castañeda" where catalogues have "Jorge Castañeda"
    return max(fuzz.token_set_ratio(r, norm(a)) for a in c.authors)


def score_candidate(read_title: str, read_author: str, read_publisher: str, c: Candidate, s: Settings) -> Match | None:
    t, via_prefix = title_score(read_title, c)
    if t < s.title_match_min:
        return None
    a = author_score(read_author, c)
    if a is not None and a < s.author_match_min:
        return None
    author_ok = a is not None and a >= s.author_match_min
    if len(content_words(read_title)) < 2 and not author_ok:
        return None
    if via_prefix and not author_ok and len(content_words(read_title)) < 3:
        return None  # short prefixes ("Historia de ...") match too many books without an author to confirm
    pub = bool(norm(read_publisher)) and bool(c.publisher) and fuzz.token_set_ratio(norm(read_publisher), norm(c.publisher)) >= 80
    return Match(c, t, a, pub, via_prefix)


def best_match(read_title: str, read_author: str, read_publisher: str, candidates: list[Candidate], s: Settings) -> tuple[Match | None, list[Match]]:
    """Best passing candidate plus all passing candidates (used to pick an edition when the publisher is visible)."""
    passing = [m for c in candidates if (m := score_candidate(read_title, read_author, read_publisher, c, s))]
    if not passing:
        return None, []
    # exact full-title matches beat prefix matches at the same score
    passing.sort(key=lambda m: (m.publisher_match, m.title_score, not m.via_prefix, m.author_score or 0,
                                bool(m.candidate.isbn13)), reverse=True)
    return passing[0], passing


def _cm(value: str | None) -> float | None:
    m = re.match(r"\s*([\d.]+)\s*(cm|mm|in)?", value or "")
    if not m:
        return None
    v = float(m.group(1))
    return {"mm": v / 10, "in": v * 2.54}.get(m.group(2) or "cm", v)


def search_google_books(title: str, author: str) -> tuple[list[Candidate], float]:
    q = f'intitle:"{title}"' + (f' inauthor:"{author}"' if author else "")
    if _GOOGLE_BOOKS_DISABLED.is_set():
        raise RuntimeError("skipped: Google Books quota exhausted earlier in this run")
    key = os.getenv("GOOGLE_BOOKS_API_KEY", "")
    with _GOOGLE_BOOKS_SLOTS:  # unauthenticated quota is small; 8 parallel calls got HTTP 429 in testing
        try:
            data, retrieved_at, secs = fetch_json("GET", "https://www.googleapis.com/books/v1/volumes",
                                                  params={"q": q, "maxResults": 20, "printType": "books"},
                                                  headers={"x-goog-api-key": key} if key else None, retries=2)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:  # circuit breaker: stop paying retry delays for every remaining book
                _GOOGLE_BOOKS_DISABLED.set()
            raise
    out = []
    for item in data.get("items", []) or []:
        v = item.get("volumeInfo", {})
        isbn13 = next((i["identifier"] for i in v.get("industryIdentifiers", []) if i.get("type") == "ISBN_13"), "")
        year = re.match(r"(\d{4})", v.get("publishedDate", "") or "")
        dims = v.get("dimensions", {}) or {}
        out.append(Candidate(
            source="googlebooks", ref=item.get("id", ""),
            url=v.get("canonicalVolumeLink") or f"https://books.google.com/books?id={item.get('id', '')}",
            title=v.get("title", ""), subtitle=v.get("subtitle", ""), authors=v.get("authors", []) or [],
            publisher=v.get("publisher", ""), year=int(year.group(1)) if year else None, isbn13=isbn13,
            language=v.get("language", ""), height_cm=_cm(dims.get("height")), thickness_cm=_cm(dims.get("thickness")),
            retrieved_at=retrieved_at,
        ))
    return out, secs


def search_open_library(title: str, author: str) -> tuple[list[Candidate], float]:
    params = {"title": title, "limit": 20,
              "fields": "key,title,subtitle,author_name,first_publish_year,language"}
    if author:
        params["author"] = author
    data, retrieved_at, secs = fetch_json("GET", "https://openlibrary.org/search.json", params=params)
    out = []
    for d in data.get("docs", []) or []:
        out.append(Candidate(
            source="openlibrary", ref=d.get("key", ""), url=f"https://openlibrary.org{d.get('key', '')}",
            title=d.get("title", ""), subtitle=d.get("subtitle", ""), authors=d.get("author_name", []) or [],
            # Open Library merges editions into a work: its publisher list spans editions, so it never pins an edition
            publisher="", year=d.get("first_publish_year"), isbn13="",
            language=",".join(d.get("language", []) or []), retrieved_at=retrieved_at,
        ))
    return out, secs


_GOOGLE_BOOKS_SLOTS = threading.Semaphore(2)
_GOOGLE_BOOKS_DISABLED = threading.Event()


def lookup(title: str, author: str) -> tuple[list[Candidate], dict[str, float], list[str]]:
    """Query both catalogues with the main title. With an author, also try title-only (spine author strings are often
    abbreviated).
    Returns (candidates, network seconds per source, errors). One source failing does not stop the other."""
    cands: list[Candidate] = []
    timings: dict[str, float] = {}
    errors: list[str] = []
    # Search with the main title: catalogues index "Mañana o pasado", and a full "title: subtitle" query returns nothing.
    main = SUBTITLE_SPLIT.split(title, maxsplit=1)[0].strip() or title
    queries = [(main, author)] + ([(main, "")] if author else [])
    for t, a in queries:
        found = []
        for name, search in (("googlebooks", search_google_books), ("openlibrary", search_open_library)):
            try:
                res, secs = search(t, a)
                found += res
                timings[name] = timings.get(name, 0) + secs
            except Exception as e:  # network/HTTP failure: record it, keep the other catalogue's answer
                errors.append(f"{name}: {type(e).__name__} {str(e)[:120]}")
        cands += found
        if found:
            break
    return cands, timings, errors


def add_dimensions(c: Candidate) -> float:
    """Google Books search results omit physical dimensions; the volume record often has them. Fills c.height_cm /
    c.thickness_cm in place for matched Google Books records. Returns network seconds (0 if cached or not applicable)."""
    if c.source != "googlebooks" or c.height_cm is not None or _GOOGLE_BOOKS_DISABLED.is_set():
        return 0.0
    key = os.getenv("GOOGLE_BOOKS_API_KEY", "")
    try:
        with _GOOGLE_BOOKS_SLOTS:
            data, _, secs = fetch_json("GET", f"https://www.googleapis.com/books/v1/volumes/{c.ref}",
                                       headers={"x-goog-api-key": key} if key else None, retries=2)
    except Exception:
        return 0.0  # dimensions are a cross-check, not required
    dims = (data.get("volumeInfo", {}) or {}).get("dimensions", {}) or {}
    c.height_cm, c.thickness_cm = _cm(dims.get("height")), _cm(dims.get("thickness"))
    return secs
