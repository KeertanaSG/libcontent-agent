"""claim_packet.json data model.

Matches the output contract in the brief field for field. Extra fields are additive and marked "(added)".
Rule from the brief: an empty field is correct when the system does not know. A filled field without evidence is a defect,
so every optional value defaults to empty / None and is only set by a stage that can point at its evidence.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Sweep(BaseModel):
    id: str
    captured_at: str = ""
    device: str = ""
    duration_s: float = 0
    country: str = ""
    currency: str = ""


class Room(BaseModel):
    length_m: float | None = None
    width_m: float | None = None
    height_m: float | None = None
    floor_area_m2: float | None = None
    wall_area_m2: float | None = None
    shelved_wall_area_m2: float | None = None
    scale_method: str = ""
    confidence: float = 0
    # (added) square-feet versions and shape handling, required by the brief's text
    floor_area_ft2: float | None = None
    wall_area_ft2: float | None = None
    shelved_wall_area_ft2: float | None = None
    shape: str = ""                     # "rectangle" | "polygon (n corners)" ...
    openings_area_m2: float | None = None
    frame_refs: list[str] = Field(default_factory=list)


class BookPrice(BaseModel):
    amount: float | None = None
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    converted: bool = False
    # (added) traceability for conversions
    original_amount: float | None = None
    original_currency: str = ""
    fx_rate: float | None = None
    fx_source: str = ""


class UsedPrice(BookPrice):
    condition_assumed: str = ""
    # (added) used listings were above the new price, so the used value is capped at the replacement cost
    capped_at_replacement: bool = False
    note: str = ""


BookStatus = Literal["identified", "unidentified", "needs_appraisal"]


class Book(BaseModel):
    id: str
    shelf: str = ""
    position: int = 0
    frame_ref: str = ""
    status: BookStatus = "unidentified"
    title: str = ""
    author: str = ""
    edition: str = ""
    isbn: str = ""
    spine_height_cm: float | None = None
    spine_thickness_cm: float | None = None
    id_confidence: float = 0
    replacement_cost: BookPrice = Field(default_factory=BookPrice)
    used_value: UsedPrice = Field(default_factory=UsedPrice)
    # (added)
    orientation: Literal["upright", "flat", ""] = ""
    spine_text: str = ""                # literal text read from the spine, even when unidentified
    publisher: str = ""
    catalogue_source: str = ""          # e.g. "openlibrary:/works/OL123W"
    catalogue_url: str = ""
    pub_year: int | None = None
    bbox_px: list[float] = Field(default_factory=list)  # [x0, y0, x1, y1] in the frame_ref image
    measure_method: str = ""
    appraisal_reason: str = ""


ItemStatus = Literal["priced", "range", "needs_appraisal"]


class Dimensions(BaseModel):
    w: float | None = None
    h: float | None = None
    d: float | None = None


class ItemPrice(BaseModel):
    low: float | None = None
    high: float | None = None
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    # (added)
    converted: bool = False
    sample_size: int = 0
    low_url: str = ""
    high_url: str = ""
    fx_rate: float | None = None
    fx_source: str = ""


class Item(BaseModel):
    id: str
    category: str = ""
    description: str = ""
    brand_model: str = ""
    frame_ref: str = ""
    dimensions_cm: Dimensions = Field(default_factory=Dimensions)
    status: ItemStatus = "range"
    replacement_cost: ItemPrice = Field(default_factory=ItemPrice)
    confidence: float = 0
    # (added)
    material: str = ""
    quantity: int = 1                   # identical items on one line; totals multiply by it
    user_fact: str = ""                 # e.g. "user says it is a print"
    question_for_user: str = ""
    bbox_px: list[float] = Field(default_factory=list)
    measure_method: str = ""


class Totals(BaseModel):
    book_count: int = 0
    books_identified: int = 0
    books_unidentified: int = 0
    shelf_run_m: float = 0
    books_replacement_cost: float = 0
    books_used_value: float = 0
    items_replacement_cost_low: float = 0
    items_replacement_cost_high: float = 0
    excluded_from_totals: int = 0
    # (added)
    books_needs_appraisal: int = 0


class ReviewEntry(BaseModel):
    ref_id: str
    reason: str


class ClaimPacket(BaseModel):
    sweep: Sweep
    room: Room = Field(default_factory=Room)
    books: list[Book] = Field(default_factory=list)
    items: list[Item] = Field(default_factory=list)
    totals: Totals = Field(default_factory=Totals)
    review_queue: list[ReviewEntry] = Field(default_factory=list)
    # (added) per-stage latency and model cost, written by claimagent.instrument
    run_stats: dict = Field(default_factory=dict)
    # (added) the same books priced for a second country, to show locale is a setting (brief, capability 3)
    locale_comparison: dict = Field(default_factory=dict)
