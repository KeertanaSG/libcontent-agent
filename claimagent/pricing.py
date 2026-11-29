"""Price retrieval and listing selection. No language model is involved anywhere in this file.

Sources
  Serper.dev Google Shopping (gl = country): new listings (replacement cost) and, in the US, used-book sellers.
  frankfurter.dev (ECB reference rates): currency conversion, dated.
  eBay Browse API: planned for used prices with per-listing condition; not wired up (no keys yet). Without it, used
  prices come from sellers whose stock is predominantly used and the condition is recorded as inferred.

Selection rules (pure functions, tested in tests/test_pricing.py)
  1. Parse the price; drop listings in a currency other than the market's.
  2. Drop non-equivalent items: ebooks, audiobooks (by title words or a digital-only seller), sets/bundles, summaries/guides, signed or first editions (those are
     appraisal items, not replacement prices), and editions labelled in another language.
  3. Title must match: token_set_ratio(book main title, listing title) >= 90 after normalisation. Short titles
     (<= 2 content words) also need the author's surname in the listing title, or (2-word titles only) a listing whose
     own main title is the same phrase (ratio >= 95).
  4. Split by seller type: known used-book sellers or "used/pre-owned" in the title -> used; eBay (mixed) -> ignored;
     everything else -> new.
  5. Drop outliers outside [0.4 x median, 2.5 x median].
  6. The cited price is the real listing closest to the median (so the URL shows the amount we report); the median and
     the number of listings are stored beside it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from statistics import median

from rapidfuzz import fuzz

from .catalogue import content_words, norm
from .http_cache import fetch_json

CURRENCY_SYMBOLS = {"₹": "INR", "rs": "INR", "inr": "INR", "$": "USD", "usd": "USD", "£": "GBP", "€": "EUR",
                    "a$": "AUD", "c$": "CAD"}
USED_SELLERS = ("thriftbooks", "better world books", "abebooks", "biblio", "alibris", "world of books",
                "half price books", "goodwill", "bookchor")
MIXED_SELLERS = ("ebay",)
# Sellers that only sell digital/audio editions; their listing titles often do not say "ebook" (seen: Audiobooks.com)
DIGITAL_SELLERS = ("audiobooks.com", "audible", "kobo", "google play", "apple books", "scribd", "everand", "libro.fm",
                   "chirp", "nook")
USED_WORDS = re.compile(r"\b(used|pre-?owned|good condition|acceptable condition|like new)\b", re.I)
EXCLUDE = re.compile(
    r"\b(e-?book|kindle|audio ?book|audio cd|audible|mp3|box ?set|boxed set|set of \d|\d+ books? set|combo|bundle|lot of|"
    r"summary of|study guide|workbook|sparknotes|cliffsnotes|poster|bookmark|signed|autographed|first edition|1st edition|"
    r"graphic novel|novela gr[aá]fica|edici[oó]n gr[aá]fica)\b", re.I)
LANG_TAG = re.compile(r"\((hindi|bhojpuri|tamil|telugu|marathi|bengali|gujarati|kannada|malayalam|urdu|punjabi|"
                      r"spanish|english|french|german|italian|portuguese)(?: edition)?\)", re.I)
TITLE_MATCH = 90
LOW, HIGH = 0.4, 2.5


@dataclass
class Listing:
    title: str
    source: str
    url: str
    amount: float
    currency: str
    retrieved_at: str
    kind: str = ""          # new | used


@dataclass
class Pick:
    listing: Listing
    median: float
    n: int


def parse_price(text: str) -> tuple[float, str] | None:
    """'₹1,299.00' -> (1299.0, 'INR'); '$12.09' -> (12.09, 'USD'). None if no amount or unknown currency."""
    t = (text or "").strip().lower()
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)", t)
    if not m:
        return None
    prefix = t[:m.start()].strip()
    cur = next((c for sym, c in sorted(CURRENCY_SYMBOLS.items(), key=lambda kv: -len(kv[0])) if sym in prefix), None)
    if cur is None:
        return None
    return float(m.group(1).replace(",", "")), cur


def edition_language_ok(listing_title: str, book_language: str) -> bool:
    tag = LANG_TAG.search(listing_title)
    if not tag:
        return True
    names = {"es": "spanish", "en": "english", "hi": "hindi", "fr": "french", "de": "german"}
    # Unknown book language: accept only English-tagged editions (the common default label on Indian/US listings).
    return names.get(book_language[:2], "english") == tag.group(1).lower()


def _main_title(text: str) -> str:
    return norm(re.split(r"[:;(/.]| - ", text, maxsplit=1)[0])


def title_matches(book_title: str, author: str, listing_title: str) -> bool:
    main = _main_title(book_title)
    if fuzz.token_set_ratio(main, norm(listing_title)) < TITLE_MATCH:
        return False
    if len(content_words(main)) <= 2:
        # Short titles are shared by many books. Accept when the author's surname is in the listing, or when the
        # listing's own main title is the same phrase (a different book with these words would have a different title).
        surnames = {norm(a).split()[-1] for a in re.split(r",| and | y ", author) if norm(a)}
        if any(s and s in norm(listing_title).split() for s in surnames):
            return True
        listing_main = re.sub(r"^(libro fisico|book|paperback|hardcover)\s+", "", _main_title(listing_title))
        return len(content_words(main)) == 2 and fuzz.ratio(main, listing_main) >= 95
    return True


def classify(listing_title: str, source: str) -> str:
    s = source.lower()
    if any(m in s for m in MIXED_SELLERS):
        return "mixed"
    if any(u in s for u in USED_SELLERS) or USED_WORDS.search(listing_title):
        return "used"
    return "new"


def select(listings: list[Listing], book_title: str, author: str, book_language: str, currency: str
           ) -> dict[str, list[Listing]]:
    """Apply rules 1-4. Returns {"new": [...], "used": [...]}."""
    out: dict[str, list[Listing]] = {"new": [], "used": []}
    for li in listings:
        if li.currency != currency or EXCLUDE.search(li.title) or not edition_language_ok(li.title, book_language):
            continue
        if any(d in li.source.lower() for d in DIGITAL_SELLERS):
            continue
        if not title_matches(book_title, author, li.title):
            continue
        kind = classify(li.title, li.source)
        if kind in out:
            li.kind = kind
            out[kind].append(li)
    return out


IMPORT_RESELLERS = ("ubuy", "desertcart", "fishpond", "wordery")   # cross-border resellers with import mark-ups


def pick(listings: list[Listing]) -> Pick | None:
    """Rules 5-6: drop outliers, cite the real listing closest to the median. Import resellers are set aside when at
    least two other sellers list the book (price check: Sapiens at 3,524 INR from ubuy vs a few hundred locally)."""
    if not listings:
        return None
    domestic = [li for li in listings if not any(r in li.source.lower() for r in IMPORT_RESELLERS)]
    if len(domestic) >= 2:
        listings = domestic
    m = median(li.amount for li in listings)
    kept = [li for li in listings if LOW * m <= li.amount <= HIGH * m]
    m = median(li.amount for li in kept)
    closest = min(kept, key=lambda li: (abs(li.amount - m), li.amount))
    return Pick(closest, round(m, 2), len(kept))


def serper_shopping(query: str, gl: str) -> tuple[list[Listing], float]:
    data, retrieved_at, secs = fetch_json(
        "POST", "https://google.serper.dev/shopping", body={"q": query, "gl": gl, "num": 40},
        headers={"X-API-KEY": os.environ.get("SERPER_API_KEY", ""), "Content-Type": "application/json"})
    out = []
    for item in data.get("shopping", []) or []:
        parsed = parse_price(item.get("price", ""))
        if parsed and item.get("link"):
            out.append(Listing(item.get("title", ""), item.get("source", ""), item["link"], parsed[0], parsed[1],
                               retrieved_at))
    return out, secs


def fx_rate(base: str, quote: str, on: date | None = None) -> tuple[float, str, str, float]:
    """(rate, source description, rate date, network seconds). ECB reference rate for the given day (latest available
    on or before it); cached per day."""
    if base == quote:
        return 1.0, "", "", 0.0
    day = (on or date.today()).isoformat()
    data, _, secs = fetch_json("GET", f"https://api.frankfurter.dev/v1/{day}", params={"from": base, "to": quote})
    return float(data["rates"][quote]), f"ECB reference rate via frankfurter.dev ({data['date']})", data["date"], secs


# ---------------------------------------------------------------- non-book items

ITEM_EXCLUDE = re.compile(
    r"\b(cover|slipcover|cushion only|replacement (part|leg|glide)|parts?|glides?|caster|sticker|decal|miniature|"
    r"dollhouse|toy|model kit|rental|for rent|repair|manual|used|refurbished|pre-?owned)\b", re.I)


def _stem(word: str) -> str:
    return re.sub(r"(es|s)$", "", word)


@dataclass
class ItemPrice:
    status: str            # priced | range
    low: float
    high: float
    cite: Listing          # listing nearest the median (the URL an adjuster opens first)
    low_listing: Listing
    high_listing: Listing
    n: int


# Product nouns and the listing words that count as the same product. The first noun found in the query decides
# (the last word is often an adjective: "chrome frame stacking chair green vinyl").
NOUN_GROUPS = [
    {"chair", "seat", "stool", "armchair"}, {"sofa", "couch", "settee"}, {"table", "desk"},
    {"bookcase", "bookshelf", "bookshelve", "shelf", "shelve", "shelving"}, {"cabinet", "cupboard", "wardrobe"},
    {"lamp", "light"}, {"rug", "carpet", "mat"}, {"painting", "print", "poster", "artwork", "portrait"},
    {"tv", "television"}, {"monitor"}, {"speaker"}, {"machine", "maker"}, {"clock"}, {"mirror"}, {"plant", "planter"},
    {"curtain", "drape"}, {"sign", "signage", "plaque"}, {"box", "bin", "organizer", "organiser"}, {"vase"},
]


def product_nouns(query: str) -> set[str]:
    words = [_stem(w) for w in norm(query).split()]
    for w in words:
        for group in NOUN_GROUPS:
            if w in group:
                return group
    return {words[-1]} if words else set()


def select_item_listings(listings: list[Listing], query: str, brand_model: str, currency: str) -> list[Listing]:
    """Currency match, no accessories/parts/used, and a word for the same product (NOUN_GROUPS) must be in the title.
    With a brand/model, every brand/model token must appear in the listing title."""
    nouns = product_nouns(query)
    brand_tokens = [t for t in norm(brand_model).split() if len(t) > 1]
    out = []
    for li in listings:
        title = norm(li.title)
        words = {_stem(w) for w in title.split()}
        if li.currency != currency or ITEM_EXCLUDE.search(li.title) or (nouns and not nouns & words):
            continue
        if brand_tokens and not all(t in title for t in brand_tokens):
            continue
        out.append(li)
    return out


def price_item(listings: list[Listing], has_brand: bool) -> ItemPrice | None:
    """Known brand/model: one figure (listing nearest the median). Unknown: the 25th-75th percentile of matching
    listings as a sourced range. Outliers outside [0.4, 2.5] x median are dropped first."""
    if not listings:
        return None
    m = median(li.amount for li in listings)
    kept = sorted((li for li in listings if LOW * m <= li.amount <= HIGH * m), key=lambda li: li.amount)
    m = median(li.amount for li in kept)
    cite = min(kept, key=lambda li: abs(li.amount - m))
    if has_brand or len(kept) < 3:
        status = "priced" if has_brand else "range"
        lo_li, hi_li = (cite, cite) if has_brand else (kept[0], kept[-1])
    else:
        lo_li = kept[int(round(0.25 * (len(kept) - 1)))]
        hi_li = kept[int(round(0.75 * (len(kept) - 1)))]
        status = "range"
    return ItemPrice(status, lo_li.amount, hi_li.amount, cite, lo_li, hi_li, len(kept))
