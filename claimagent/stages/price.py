"""Stage: price. Replacement cost (new) and used value for every identified book, in the policyholder's currency.

Input:  stages/identify.json, events.jsonl (user facts such as "first edition", "signed"), settings.country
Output: stages/price.json   (stages/price_<CC>.json when run with --country for the locale comparison)
  {"country", "currency", "fx": {...}, "books": [{"id", "replacement_cost": {...}, "used_value": {...},
   "status"?: "needs_appraisal", "appraisal_reason"?, "price_evidence": {...}}], "review": [...]}

Per book:
  1. Appraisal checks first; flagged books get no prices (the brief: do not auto-price rare/signed items):
     user said signed / first edition / rare; Google Books edition year < 1950; any matched listing median above the
     threshold (APPRAISAL_THRESHOLD_USD, converted to local currency).
  2. Replacement: new listings in the local market. None -> new listings in the fallback market (US), converted.
  3. Used: used-seller listings in the local market. None -> used-seller listings in the US, converted.
     condition_assumed says the condition is inferred from the seller type (no per-listing condition without eBay).
  4. Nothing found -> amount left empty; assemble excludes it from totals and queues it for review.
All amounts come from listings returned by the APIs; this module never invents or estimates a price.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from ..config import FALLBACK_COUNTRY, Settings, locale_for
from ..instrument import record_api_call
from ..pricing import Pick, fx_rate, pick, select, serper_shopping
from ..runs import Run

APPRAISAL_FACTS = ("signed", "autograph", "first edition", "1st edition", "rare", "antique", "antiquarian", "inscribed")
USED_CONDITION = "Used – Good (inferred from seller type: {seller}; listing does not state condition)"


def facts_for_books(run: Run, books: list[dict]) -> dict[str, list[str]]:
    """Owner facts are free text ({"about": "the red Castañeda book on B2", "fact": "first edition"}). A fact goes to
    the identified book whose title best matches "about" (token_set_ratio >= 80; same shelf preferred)."""
    from rapidfuzz import fuzz

    from ..catalogue import norm
    out: dict[str, list[str]] = {}
    for e in run.read_jsonl("events.jsonl"):
        if e.get("type") != "user_fact":
            continue
        about = norm(e.get("about", ""))
        best = max(((fuzz.token_set_ratio(about, norm(b["title"].split(":")[0])) + (5 if e.get("shelf") and
                     b["id"].startswith(e["shelf"] + "-") else 0), b["id"]) for b in books), default=(0, ""))
        if best[0] >= 80:
            out.setdefault(best[1], []).append(e.get("fact", ""))
    return out


def _price_obj(p: Pick, rate: float, fx_src: str, local_currency: str, condition: str | None = None) -> dict:
    li = p.listing
    converted = li.currency != local_currency
    obj = {
        "amount": round(li.amount * rate, 2), "source": li.source, "url": li.url, "retrieved_at": li.retrieved_at,
        "converted": converted,
        "original_amount": li.amount if converted else None, "original_currency": li.currency if converted else "",
        "fx_rate": rate if converted else None, "fx_source": fx_src if converted else "",
    }
    if condition is not None:
        obj["condition_assumed"] = condition
    return obj


def run(run: Run, settings: Settings) -> dict:
    locale = locale_for(settings.country)
    fallback = locale_for(FALLBACK_COUNTRY)
    # The sweep's own country writes price.json (used by assemble); any other country is a locale comparison.
    sweep_country = (run.read_json("sweep.json", default={}) or {}).get("country", settings.country)
    stage_name = "price" if locale.country == sweep_country.upper() else f"price_{locale.country}"
    today = date.today()
    rate_fb, fx_src, fx_date, secs = fx_rate(fallback.currency, locale.currency, today)
    if secs:
        record_api_call(run, stage_name, "frankfurter", secs)
    usd_to_local, _, _, _ = fx_rate("USD", locale.currency, today)
    threshold_local = settings.appraisal_threshold_usd * usd_to_local
    books = [b for b in run.read_stage("identify")["books"] if b["status"] == "identified"]
    facts = facts_for_books(run, books)

    def search(query: str, gl: str):
        listings, s = serper_shopping(query, gl)
        if s:
            record_api_call(run, stage_name, "serper", s)
        return listings

    def one(b: dict) -> tuple[dict, list[dict]]:
        review: list[dict] = []
        out = {"id": b["id"], "replacement_cost": {}, "used_value": {}, "price_evidence": {}}
        said = [f for f in facts.get(b["id"], []) if any(k in f.lower() for k in APPRAISAL_FACTS)]
        year = b.get("pub_year") if b.get("catalogue_source", "").startswith("googlebooks") else None
        if said or (year and year < settings.antiquarian_year_before):
            reason = f"user said: {'; '.join(said)}" if said else f"edition published {year}"
            out.update(status="needs_appraisal", appraisal_reason=reason)
            return out, review

        surname = (b["author"].split(",")[0].split() or [""])[-1]
        # Two queries, results merged: the title as printed on the spine, and the catalogue title. Neither wins alone
        # (spine "EL TIGRE" floods with other products; catalogue titles with run-on subtitles return too few).
        spine_title = next((r["title"] for r in reversed(b.get("readings", [])) if r.get("title")), "") or b["title"]
        queries = list(dict.fromkeys(f"{t.split(':')[0]} {surname} book".strip() for t in (spine_title, b["title"])))
        lang = "es" if re.search(r"[áéíóúñ¿¡]", f"{b['title']} {b['spine_text']}", re.I) else ""  # crude; "" = unknown
        def listings(gl: str):
            merged = {li.url: li for q in queries for li in search(q, gl)}  # dedupe by listing URL
            return list(merged.values())

        local = select(listings(locale.serper_gl), b["title"], b["author"], lang, locale.currency)
        if locale.country != fallback.country:
            remote = select(listings(fallback.serper_gl), b["title"], b["author"], lang, fallback.currency)
        else:
            remote = local

        new_local, new_remote = pick(local["new"]), pick(remote["new"])
        used_local, used_remote = pick(local["used"]), pick(remote["used"])
        out["price_evidence"] = {k: (None if p is None else {"median": p.median, "n": p.n, "currency": p.listing.currency})
                                 for k, p in (("new_local", new_local), ("new_fallback", new_remote),
                                              ("used_local", used_local), ("used_fallback", used_remote))}

        # Appraisal is triggered by the replacement (new) price only. A pricey used listing on its own is usually a
        # collectible or imported copy of a common book (price check: "The God of Small Things" and "The Alchemist"
        # were sent to appraisal by one rare-book listing while new paperbacks cost a few hundred rupees).
        medians_local = [p.median * (rate_fb if p.listing.currency != locale.currency else 1)
                         for p in (new_local, new_remote) if p]
        if medians_local and max(medians_local) > threshold_local:
            n_listings = sum(p.n for p in (new_local, new_remote) if p)
            out.update(status="needs_appraisal", appraisal_reason=(
                f"listing median {max(medians_local):,.0f} {locale.currency} above appraisal threshold "
                f"{threshold_local:,.0f} {locale.currency} (US${settings.appraisal_threshold_usd:.0f}); "
                f"based on {n_listings} listing{'s' if n_listings != 1 else ''}"))
            return out, review

        if new_local:
            out["replacement_cost"] = _price_obj(new_local, 1.0, "", locale.currency)
        elif new_remote:
            out["replacement_cost"] = _price_obj(new_remote, rate_fb, fx_src, locale.currency)
        if used_local:
            out["used_value"] = _price_obj(used_local, 1.0, "", locale.currency,
                                           USED_CONDITION.format(seller=used_local.listing.source))
        elif used_remote:
            out["used_value"] = _price_obj(used_remote, rate_fb, fx_src, locale.currency,
                                           USED_CONDITION.format(seller=used_remote.listing.source))
        if out["used_value"]:
            review.append({"ref_id": b["id"], "reason": "Used condition inferred from seller type, not stated on listing"})
        r, u = out["replacement_cost"].get("amount"), out["used_value"].get("amount")
        if r and u and u > r:
            # A used copy is not worth more than a new one bought today. Used listings above the new price are
            # collectible or imported copies (India: Biblio / AbeBooks UK listed in INR at 2-10x local new prices).
            capped = dict(out["replacement_cost"])
            capped.update(condition_assumed=out["used_value"].get("condition_assumed", ""),
                          capped_at_replacement=True,
                          note=f"used listings found ({u:,.0f}, {out['used_value'].get('source', '')}) were above the "
                               f"new price; used value capped at the replacement cost")
            out["used_value"] = capped
            review.append({"ref_id": b["id"], "reason": f"Used listings ({u:,.0f}) above new price ({r:,.0f}): used "
                                                        "value capped at replacement cost; check edition"})
        for label, p in (("replacement", new_local or new_remote), ("used", used_local or used_remote)):
            if p is not None and p.n == 1:
                review.append({"ref_id": b["id"], "reason": f"{label.capitalize()} price rests on a single listing"})
        return out, review

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(one, books))
    out_books = [r for r, _ in results]
    review = [x for _, rv in results for x in rv]
    out = {"country": locale.country, "currency": locale.currency,
           "fx": {"from": fallback.currency, "to": locale.currency, "rate": rate_fb, "source": fx_src, "date": fx_date},
           "appraisal_threshold_local": round(threshold_local, 2), "books": out_books, "review": review}
    run.write_stage(stage_name, out)
    return {"stage_file": f"stages/{stage_name}.json", "country": locale.country, "currency": locale.currency,
            "books": len(out_books),
            "replacement_priced": sum(bool(b["replacement_cost"]) for b in out_books),
            "replacement_converted": sum(bool(b["replacement_cost"]) and b["replacement_cost"]["converted"] for b in out_books),
            "used_priced": sum(bool(b["used_value"]) for b in out_books),
            "needs_appraisal": sum(b.get("status") == "needs_appraisal" for b in out_books)}
