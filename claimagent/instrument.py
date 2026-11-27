"""Latency and cost accounting. Every stage and every model / API call records one line in stats.jsonl.

The failure log needs cost per sweep and latency per stage. They are computed from these lines, not estimated.
"""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator

from .runs import Run

# USD per 1M tokens (input, output). Update from the provider pricing page; the date is reported with the numbers.
PRICES_AS_OF = "2026-11-27"
MODEL_PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    # Anthropic list prices (platform.claude.com pricing, cached 2026-11-03)
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # Gemini: fill from https://ai.google.dev/pricing before the final run. Unknown models report cost as unknown.
}
# USD per call for paid search APIs
API_PRICES_USD_PER_CALL: dict[str, float] = {
    "serper": 0.001,   # paid tier list price; free tier queries are reported as this cost too, to stay comparable
    "ebay": 0.0,
    "openlibrary": 0.0,
    "googlebooks": 0.0,
    "frankfurter": 0.0,
}


@contextmanager
def stage_timer(run: Run, stage: str) -> Iterator[None]:
    run.append_jsonl("stats.jsonl", {"kind": "stage_start", "stage": stage})
    t0 = time.perf_counter()
    try:
        yield
    finally:
        run.append_jsonl("stats.jsonl", {"kind": "stage", "stage": stage, "seconds": round(time.perf_counter() - t0, 3)})


def record_model_call(run: Run, stage: str, model: str, input_tokens: int, output_tokens: int, seconds: float) -> None:
    price = MODEL_PRICES_USD_PER_MTOK.get(model)
    cost = None if price is None else (input_tokens * price[0] + output_tokens * price[1]) / 1e6
    run.append_jsonl("stats.jsonl", {
        "kind": "model", "stage": stage, "model": model,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "seconds": round(seconds, 3), "cost_usd": cost,
    })


def record_api_call(run: Run, stage: str, api: str, seconds: float) -> None:
    run.append_jsonl("stats.jsonl", {
        "kind": "api", "stage": stage, "api": api, "seconds": round(seconds, 3),
        "cost_usd": API_PRICES_USD_PER_CALL.get(api),
    })


def summarize(run: Run) -> dict:
    """Roll stats.jsonl up into per-stage latency and total cost for the packet and the failure log.
    Only the most recent run of each stage counts, so re-running a stage while developing does not inflate the numbers."""
    stage_seconds: dict[str, float] = defaultdict(float)
    cost = 0.0
    unknown_cost_calls = 0
    tokens = {"input": 0, "output": 0}
    calls: dict[str, int] = defaultdict(int)
    records = run.read_jsonl("stats.jsonl")
    last_start = {r["stage"]: i for i, r in enumerate(records) if r["kind"] == "stage_start"}
    for i, rec in enumerate(records):
        if rec["kind"] == "stage_start" or i < last_start.get(rec["stage"], -1):
            continue
        if rec["kind"] == "stage":
            stage_seconds[rec["stage"]] = rec["seconds"]
            continue
        calls[rec.get("model") or rec.get("api")] += 1
        if rec["kind"] == "model":
            tokens["input"] += rec["input_tokens"]
            tokens["output"] += rec["output_tokens"]
        if rec.get("cost_usd") is None:
            unknown_cost_calls += 1
        else:
            cost += rec["cost_usd"]
    return {
        "stage_seconds": {k: round(v, 2) for k, v in stage_seconds.items()},
        "post_sweep_seconds": round(sum(v for k, v in stage_seconds.items() if k != "live"), 2),
        "cost_usd": round(cost, 4),
        "calls_with_unknown_cost": unknown_cost_calls,
        "tokens": tokens,
        "calls": dict(calls),
        "prices_as_of": PRICES_AS_OF,
    }
