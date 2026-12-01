"""Operational status that must be visible without exposing legal content.

* readiness/health: separates "process alive", "database ready", "Redis ready",
  "retrieval index available" and "model provider degraded" -- only the first
  three gate readiness (a degraded provider still serves cited fallback answers,
  so it must page an operator, not eject the instance from the load balancer);
* gauges for Prometheus: KB generation, index sizes, provider breaker states,
  indexing-queue depth. Every label value comes from a small closed set
  (provider names, fixed component names) so cardinality stays bounded.

Nothing here reads or emits a question, an answer or document text.
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from app.llm.resilience import breakers
from app.observability.metrics import metrics

log = structlog.get_logger(__name__)

_LLM_HEALTH_TTL_SECONDS = 30.0
_llm_health_cache: dict[str, tuple[float, bool]] = {}


async def llm_provider_healthy(provider: Any, *, now: float | None = None) -> bool:
    """`provider.health()` at most once per `_LLM_HEALTH_TTL_SECONDS`.

    A liveness probe every few seconds must not become a stream of real API
    calls that eats the provider's rate limit (the same limit the chat path is
    trying to stay under).
    """
    clock = now if now is not None else time.monotonic()
    key = str(getattr(provider, "provider_name", "provider"))
    cached = _llm_health_cache.get(key)
    if cached is not None and clock - cached[0] < _LLM_HEALTH_TTL_SECONDS:
        return cached[1]
    try:
        healthy = bool(await provider.health())
    except Exception as exc:  # noqa: BLE001 - a health probe must report, never raise
        log.warning("llm_health_probe_failed", error_type=type(exc).__name__)
        healthy = False
    _llm_health_cache[key] = (clock, healthy)
    return healthy


def reset_llm_health_cache() -> None:
    _llm_health_cache.clear()


def index_status() -> dict[str, Any]:
    """Whether the in-memory retrieval indexes are loaded (BM25 + local ANN)."""
    from app.rag.bm25_index import bm25_index
    from app.rag.local_ann_index import local_ann_index

    return {
        "bm25_loaded": bool(bm25_index.is_loaded),
        "bm25_chunks": int(bm25_index.chunk_count),
        "ann_loaded": bool(local_ann_index.is_loaded),
        "ann_chunks": int(local_ann_index.chunk_count),
    }


# Reasons that make every legal answer fall through to "no verified document" or
# general knowledge, so the service must not report itself healthy.
KNOWLEDGE_BASE_UNUSABLE_REASONS = frozenset(
    {"retrieval_index_not_loaded", "knowledge_base_chunk_store_empty"}
)


def overall_status(*, dependencies_ok: bool, reasons: list[str]) -> str:
    """`ok` only when the datastores answer AND the knowledge base is usable."""
    if not dependencies_ok or KNOWLEDGE_BASE_UNUSABLE_REASONS.intersection(reasons):
        return "degraded"
    return "ok"


def degradations(*, index: dict[str, Any], llm_ok: bool) -> list[str]:
    """Stable machine-readable reasons the service is up but impaired."""
    reasons: list[str] = []
    if not (index["bm25_loaded"] or index["ann_loaded"]):
        reasons.append("retrieval_index_not_loaded")
    elif index["bm25_chunks"] == 0:
        # Vectors are loaded (e.g. a mounted ANN file) but there is no chunk
        # text to retrieve: every legal question then falls through to "no
        # verified document" or general knowledge while the service still
        # answers 200 and reports healthy.
        reasons.append("knowledge_base_chunk_store_empty")
    elif index["ann_chunks"] and index["ann_chunks"] != index["bm25_chunks"]:
        # May be transient while an indexing job runs; persistent means the two
        # indexes were built from different corpora.
        reasons.append("retrieval_indexes_out_of_sync")
    if not llm_ok:
        reasons.append("llm_provider_unhealthy")
    for name, state in breakers.snapshot().items():
        if state["state"] != "closed":
            reasons.append(f"llm_provider_{name}_{state['state']}")
    return reasons


async def refresh_gauges() -> None:
    """Sets every runtime gauge. Called on each metrics scrape; never raises."""
    try:
        from app.cache.response_cache import response_cache

        metrics.set_gauge("kb_generation", float(await response_cache.generation()))
    except Exception as exc:  # noqa: BLE001 - observability must not break the scrape
        log.warning("gauge_kb_generation_failed", error_type=type(exc).__name__)
    try:
        index = index_status()
        metrics.set_gauge("index_bm25_chunks", float(index["bm25_chunks"]))
        metrics.set_gauge("index_ann_chunks", float(index["ann_chunks"]))
        metrics.set_gauge("index_loaded", float(index["bm25_loaded"] and index["ann_loaded"]))
    except Exception as exc:  # noqa: BLE001
        log.warning("gauge_index_failed", error_type=type(exc).__name__)
    for name, state in breakers.snapshot().items():
        value = {"closed": 0.0, "half_open": 1.0, "open": 2.0}[str(state["state"])]
        metrics.set_gauge(f"llm_breaker_state_{name}", value)  # 0 closed, 1 half-open, 2 open
    try:
        from app.services.kb_indexing_queue import kb_indexing_queue

        metrics.set_gauge("kb_indexing_queue_depth", float(kb_indexing_queue._queue.qsize()))
    except Exception as exc:  # noqa: BLE001
        log.warning("gauge_queue_failed", error_type=type(exc).__name__)
