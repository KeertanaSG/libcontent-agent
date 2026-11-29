"""Settings loaded from the environment. Nothing about a specific room or catalogue lives here."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

RUNS_DIR = Path(os.getenv("RUNS_DIR", REPO_ROOT / "runs"))


@dataclass(frozen=True)
class Locale:
    country: str          # ISO 3166-1 alpha-2, e.g. "IN"
    currency: str         # ISO 4217, e.g. "INR"
    serper_gl: str        # Google country code for Serper Shopping
    ebay_marketplace: str | None  # None when eBay does not operate in the country

    @property
    def has_native_used_market(self) -> bool:
        return self.ebay_marketplace is not None


# Adding a country is one line. The pipeline never branches on a specific country.
LOCALES: dict[str, Locale] = {
    "IN": Locale("IN", "INR", "in", None),  # eBay India closed in 2021 -> used prices are converted
    "US": Locale("US", "USD", "us", "EBAY_US"),
    "GB": Locale("GB", "GBP", "uk", "EBAY_GB"),
    "AU": Locale("AU", "AUD", "au", "EBAY_AU"),
    "CA": Locale("CA", "CAD", "ca", "EBAY_CA"),
    "DE": Locale("DE", "EUR", "de", "EBAY_DE"),
}

# Market used when the policyholder's country has no native listing for a figure.
FALLBACK_COUNTRY = "US"


def locale_for(country: str) -> Locale:
    try:
        return LOCALES[country.upper()]
    except KeyError as exc:
        raise ValueError(f"Unsupported country {country!r}. Add it to claimagent.config.LOCALES.") from exc


@dataclass(frozen=True)
class Settings:
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    serper_api_key: str = field(default_factory=lambda: os.getenv("SERPER_API_KEY", ""))
    ebay_client_id: str = field(default_factory=lambda: os.getenv("EBAY_CLIENT_ID", ""))
    ebay_client_secret: str = field(default_factory=lambda: os.getenv("EBAY_CLIENT_SECRET", ""))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))

    country: str = field(default_factory=lambda: os.getenv("COUNTRY", "IN"))
    compare_country: str = field(default_factory=lambda: os.getenv("COMPARE_COUNTRY", "US"))

    live_model: str = field(default_factory=lambda: os.getenv("LIVE_MODEL", "gemini-3.8-live"))
    # Checked 2026-11-27: the Live websocket returns 404 on the default API version; v1alpha works.
    live_api_version: str = field(default_factory=lambda: os.getenv("LIVE_API_VERSION", "v1alpha"))
    fast_vision_model: str = field(default_factory=lambda: os.getenv("FAST_VISION_MODEL", "gemini-3.8-flash"))
    # No 3.x "pro" model is served to this key (checked 2026-11-27). Block 2 compares candidates; winner goes here.
    vision_model: str = field(default_factory=lambda: os.getenv("VISION_MODEL", "gemini-3.8-flash"))
    live_voice: str = field(default_factory=lambda: os.getenv("LIVE_VOICE", "Kore"))
    live_language: str = field(default_factory=lambda: os.getenv("LIVE_LANGUAGE", "en-US"))
    # Block 2 result (easy crops, 2026-11-27): Haiku 5.5 gave confident wrong titles ("Amores perros" for "Amarres perros");
    # Sonnet 5.5 and Opus 5.5 gave none. Sonnet reads every spine; Opus re-reads only uncertain/unmatched ones.
    spine_read_model: str = field(default_factory=lambda: os.getenv("SPINE_READ_MODEL", "claude-sonnet-5-5"))
    spine_reread_model: str = field(default_factory=lambda: os.getenv("SPINE_REREAD_MODEL", "claude-opus-5-5"))
    spine_tile_max_w: int = field(default_factory=lambda: int(os.getenv("SPINE_TILE_MAX_W", "800")))
    # Low-resolution shelf images are upscaled to at least this width before tiling (0 = off), so thin spines get pixels.
    spine_min_w: int = field(default_factory=lambda: int(os.getenv("SPINE_MIN_W", "1600")))
    # 2 = a second reading pass with strips shifted by half a strip, merged with the first (spines cut at a strip edge in
    # one pass sit mid-strip in the other)
    spine_passes: int = field(default_factory=lambda: int(os.getenv("SPINE_PASSES", "1")))
    # One multi-frame call to list unique non-book items across the sweep (cross-frame de-duplication needs the
    # stronger model; it is a single call per sweep, so cost is small).
    items_model: str = field(default_factory=lambda: os.getenv("ITEMS_MODEL", "claude-opus-5-5"))
    items_max_frames: int = field(default_factory=lambda: int(os.getenv("ITEMS_MAX_FRAMES", "10")))

    marker_size_cm: float = field(default_factory=lambda: float(os.getenv("MARKER_SIZE_CM", "10.0")))
    appraisal_threshold_usd: float = field(default_factory=lambda: float(os.getenv("APPRAISAL_THRESHOLD_USD", "120")))

    # Identification gates (set before tuning; see README "Thresholds"). Strings are compared after lower-casing and
    # removing accents/punctuation, so strong readers' remaining differences are real. 92 rejects near-miss titles such as
    # "amores perros" vs "amarres perros" (score 89) that a looser 85 would accept.
    title_match_min: int = 92         # rapidfuzz token_sort_ratio between read title and catalogue title (or title+subtitle)
    author_match_min: int = 80        # applied when an author is visible on the spine; required for one-word titles
    review_confidence_below: float = 0.7
    dimension_disagreement_pct: float = 15.0  # measured vs catalogue spine height
    antiquarian_year_before: int = 1950

    @property
    def locale(self) -> Locale:
        return locale_for(self.country)


def get_settings() -> Settings:
    return Settings()
