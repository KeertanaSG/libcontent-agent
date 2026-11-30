"""Tiny on-disk cache for GET/POST JSON calls to public APIs (catalogues, shopping, FX).

Keeps re-runs of a stage cheap and repeatable while developing. Every cached response stores the time it was first
retrieved, and that time (not the re-run time) is what ends up in `retrieved_at`, so cached prices are never presented
as fresher than they are. Delete .cache/ to force fresh retrieval (do this before a sweep whose prices you will use).
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import REPO_ROOT

CACHE_DIR = REPO_ROOT / ".cache" / "http"
USER_AGENT = "library-claim-agent/0.1 (research prototype)"
_client = httpx.Client(timeout=20, headers={"User-Agent": USER_AGENT}, follow_redirects=True)


def _key(method: str, url: str, params: dict | None, body: dict | None) -> Path:
    raw = json.dumps([method, url, params or {}, body or {}], sort_keys=True, ensure_ascii=False)
    return CACHE_DIR / f"{hashlib.sha256(raw.encode()).hexdigest()[:32]}.json"


def fetch_json(method: str, url: str, *, params: dict | None = None, body: dict | None = None,
               headers: dict | None = None, use_cache: bool = True, retries: int = 5) -> tuple[Any, str, float]:
    """Return (json, retrieved_at ISO-8601 UTC, seconds spent on the network; 0 when served from cache).
    Headers (API keys) are deliberately not part of the cache key and are never written to disk."""
    path = _key(method, url, params, body)
    if use_cache and path.exists():
        cached = json.loads(path.read_text())
        return cached["data"], cached["retrieved_at"], 0.0
    t0 = time.perf_counter()
    for attempt in range(retries):
        try:
            resp = _client.request(method, url, params=params, json=body, headers=headers)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                retry_after = resp.headers.get("Retry-After", "")
                time.sleep(min(30, float(retry_after)) if retry_after.isdigit() else 2 ** attempt)
                continue
            resp.raise_for_status()
            break
        except httpx.TransportError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    data = resp.json()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"url": url, "params": params, "retrieved_at": retrieved_at, "data": data},
                                   ensure_ascii=False))
    return data, retrieved_at, time.perf_counter() - t0
