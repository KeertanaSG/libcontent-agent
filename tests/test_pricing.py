"""Listing selection rules. Fixtures mirror real Serper results seen on 2026-11-27 for "Sapiens Yuval Noah Harari book"."""

from __future__ import annotations

from claimagent.pricing import Listing, classify, parse_price, pick, select, title_matches


def L(title, source, price, cur):
    return Listing(title, source, f"https://x/{source}/{price}", price, cur, "2026-11-27T00:00:00+00:00")


def test_parse_price():
    assert parse_price("₹1,299.00") == (1299.0, "INR")
    assert parse_price("$12.09") == (12.09, "USD")
    assert parse_price("Rs. 450") == (450.0, "INR")
    assert parse_price("Free") is None


def test_india_new_listings_drop_outlier_and_other_language():
    listings = [
        L("Sapiens. A Brief History of Humankind - Yuval Noah Harari", "Amazon.in", 299, "INR"),
        L("Sapiens [Paperback] Yuval Noah Harari", "Amazon.in", 493, "INR"),
        L("Sapiens by Yuval Noah Harari", "amazon.in", 3999, "INR"),                     # outlier
        L("Sapiens: A Brief History of Humankind (Bhojpuri) - By Yuval Noah Harari", "Nastik Nation", 599, "INR"),
        L("Sapiens By Yuval Noah Harari", "Ganam", 450, "INR"),
        L("Sapiens (L) by Yuval Noah Harari", "99Bookstore", 809, "INR"),
        L("Sapiens (ebook)", "Kobo", 199, "INR"),                                      # ebook
        L("Homo Deus by Yuval Noah Harari", "Amazon.in", 450, "INR"),                  # different book
    ]
    sel = select(listings, "Sapiens: A Brief History of Humankind", "Yuval Noah Harari", "en", "INR")
    assert {li.source for li in sel["new"]} == {"Amazon.in", "amazon.in", "Ganam", "99Bookstore"}
    p = pick(sel["new"])
    assert p.n == 4 and p.listing.amount == 450  # 3999 dropped (> 2.5 x median); cited listing is real


def test_used_seller_classification_and_ebay_ignored():
    assert classify("Sapiens – Yuval Noah Harari", "ThriftBooks.com") == "used"
    assert classify("Sapiens (Pre-Owned Paperback)", "Walmart") == "used"
    assert classify("Sapiens : A Brief History of Humankind", "eBay") == "mixed"
    assert classify("Sapiens", "Barnes & Noble") == "new"


def test_short_title_needs_author_surname():
    assert title_matches("La herencia", "Jorge G. Castañeda", "La herencia - Jorge Castañeda")
    assert not title_matches("La herencia", "Jorge G. Castañeda", "La herencia: novela")


def test_signed_and_sets_are_not_replacement_prices():
    listings = [L("Sapiens SIGNED first edition", "AbeBooks.com", 500, "USD"),
                L("Sapiens 3 books set Harari", "Amazon", 40, "USD"),
                L("Sapiens Yuval Noah Harari paperback", "Target", 18, "USD")]
    sel = select(listings, "Sapiens", "Yuval Noah Harari", "en", "USD")
    assert [li.source for li in sel["new"]] == ["Target"] and sel["used"] == []


def test_two_word_title_exact_listing_without_author():
    assert title_matches("La suerte de la consorte", "Sara Sefchovich", "La Suerte de La Consorte")
    assert title_matches("Cosecha de mujeres: safari en el desierto", "Diana Washington Valdez",
                         "Cosecha de Mujeres: Safari en el Desierto Mexicano")
    assert not title_matches("Política mexicana", "Gastón García Cantú", "Política mexicana contemporánea y sus retos")
    assert not title_matches("La herencia", "Jorge G. Castañeda", "La Herencia")  # one word: author required


def test_item_product_noun_and_accessory_filter():
    from claimagent.pricing import product_nouns, select_item_listings
    assert "chair" in product_nouns("chrome frame stacking chair green vinyl")
    assert "bookcase" in product_nouns("wooden library bookcase with section sign holder")
    ls = [L("Richardson Seating V-Back Chrome Chair", "Webstaurant", 9000, "INR"),
          L("Chair cover stretch spandex", "Amazon.in", 400, "INR"),
          L("Wooden Bookshelf 5 tier", "Pepperfry", 8000, "INR")]
    assert [li.source for li in select_item_listings(ls, "chrome stacking chair", "", "INR")] == ["Webstaurant"]
