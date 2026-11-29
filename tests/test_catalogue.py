"""Matching rules that decide whether a spine reading is a specific book. No network: candidates are built by hand."""

from __future__ import annotations

from claimagent.catalogue import Candidate, best_match, norm, score_candidate
from claimagent.config import Settings

S = Settings()


def cand(title, authors=(), subtitle="", publisher="", isbn13="", year=None):
    return Candidate(source="test", ref=title, url="", title=title, subtitle=subtitle, authors=list(authors),
                     publisher=publisher, isbn13=isbn13, year=year)


def test_norm_strips_accents_case_punctuation():
    assert norm("¡Atrévete!  Así NACIÓ") == "atrevete asi nacio"


def test_near_miss_title_is_rejected():
    # The Haiku failure from the spike: a famous title substituted for the printed one.
    assert score_candidate("Amores perros", "", "", cand("Amarres perros", ["Jorge G. Castañeda"]), S) is None


def test_subtitle_in_title_field_still_matches():
    c = cand("El Tigre: Emilio Azcárraga y su imperio Televisa", ["Claudia Fernández", "Andrew Paxman"])
    assert score_candidate("El tigre", "Claudia Fernández", "", c, S) is not None


def test_one_word_title_needs_author():
    c = cand("México", ["Julia Preston"])
    assert score_candidate("México", "", "", c, S) is None
    assert score_candidate("México", "Julia Preston", "", c, S) is not None


def test_generic_title_does_not_match_longer_title():
    assert score_candidate("Historia de México", "", "", cand("Breve historia de México contemporáneo"), S) is None


def test_visible_author_must_match():
    c = cand("La herencia", ["Jorge G. Castañeda"])
    assert score_candidate("La herencia", "Isabel Allende", "", c, S) is None
    assert score_candidate("La herencia", "Jorge G. Castañeda", "", c, S) is not None


def test_edition_preferred_only_when_publisher_matches():
    a = cand("La suerte de la consorte", ["Sara Sefchovich"], publisher="Océano", isbn13="9786070000001", year=2009)
    b = cand("La suerte de la consorte", ["Sara Sefchovich"], publisher="Debolsillo", isbn13="9786070000002", year=2015)
    m, passing = best_match("La suerte de la consorte", "Sara Sefchovich", "Océano", [b, a], S)
    assert m.candidate.isbn13 == "9786070000001" and m.publisher_match
    m, _ = best_match("La suerte de la consorte", "Sara Sefchovich", "", [b, a], S)
    assert not m.publisher_match  # no publisher on the spine -> no edition claim


def test_run_on_subtitle_without_separator_needs_author_for_short_prefix():
    c = cand("El tigre Emilio Azcárraga y su imperio Televisa", ["Claudia Fernández"])
    assert score_candidate("El tigre", "Claudia Fernández", "", c, S) is not None
    assert score_candidate("El tigre", "", "", c, S) is None


def test_slash_and_read_side_subtitles_split():
    c = cand("Así Nació el Diablo / and Thus the Devil Was Born", ["Emmanuel Gallardo"])
    assert score_candidate("Así nació el diablo", "", "", c, S) is not None
    c = cand("Mañana o pasado", ["Jorge G. Castañeda"])
    assert score_candidate("Mañana o pasado: El misterio de los mexicanos", "", "", c, S) is not None


def test_truncated_reading_is_not_a_conflict():
    from claimagent.stages.identify import readings_conflict
    assert not readings_conflict("MÉXICO", "EL DESPERTAR DE MÉXICO", S)
    assert readings_conflict("Amores perros", "Amarres perros", S)
    assert not readings_conflict("", "Tombuctú", S)


def test_abbreviation_is_not_a_subtitle_and_exact_beats_prefix():
    from claimagent.catalogue import Candidate, _main, best_match
    from claimagent.config import get_settings
    assert _main("How the U.S. Government Works") == "how the u s government works"
    assert _main("Ensayos. Tomo II") == "ensayos"
    wrong = Candidate("googlebooks", "a", "", "How The U-boats Were Defeated", "The Epic Struggle")
    right = Candidate("googlebooks", "b", "", "How the U.S. Government Works", authors=["Syl Sobel"])
    m, _ = best_match("How the U.S. Government Works", "", "", [wrong, right], get_settings())
    assert m.candidate.ref == "b"
