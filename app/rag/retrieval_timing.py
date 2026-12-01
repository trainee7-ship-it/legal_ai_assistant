"""Per-request retrieval leg timings, carried out-of-band.

`MongoVectorStore.search` and `BM25Index.ensure_current_generation` run deep
inside `LegalRetriever`'s fan-out, and `VectorStore.search` has several
implementations/fakes, so threading a timings argument through every signature
would change a public contract. A ContextVar holding one mutable dict per
retriever fan-out does the job: `asyncio.gather` copies the context, but every
copy references the *same* dict, so concurrent query variants all report into
it. Only durations and counts are recorded -- never query text, chunk text or
metadata.

Semantics (all milliseconds, merged into `stage_timings_ms` by the retriever):

- ``embedding_retrieval_ms``: duration of the dense (ANN/Atlas/scan) leg --
  the slowest query variant of the fan-out (variants run concurrently, so
  summing them would overstate wall time). Excludes query embedding
  (``embedding_ms``).
- ``bm25_retrieval_ms``: duration of the lexical leg, including any wait on a
  generation refresh -- slowest variant.
- ``bm25_generation_refresh_ms``: total time spent inside
  ``BM25Index.ensure_current_generation`` (Redis check + lock wait + rebuild);
  slowest variant. 0.0 when the call was a no-op beyond the Redis check.
- ``bm25_generation_refresh_blocking_ms``: the subset of the above this request
  actually spent blocked on the index lock / a rebuild. Always <= refresh_ms.
- ``vector_search_ms``: wall time of the whole fan-out (embedding already done)
  = max over variants of max(dense leg, lexical leg) plus scheduling. It is NOT
  the vector-leg duration; it contains the BM25 leg too.
- ``retrieval_total_ms``: embed + fan-out + fusion for the hybrid search, wall
  clock. Do not add it to ``embedding_ms`` / ``vector_search_ms`` -- it contains
  them.
"""

from __future__ import annotations

from contextvars import ContextVar, Token

_sink: ContextVar[dict[str, float] | None] = ContextVar("retrieval_leg_timings", default=None)


def start() -> tuple[dict[str, float], Token[dict[str, float] | None]]:
    sink: dict[str, float] = {}
    return sink, _sink.set(sink)


def stop(token: Token[dict[str, float] | None]) -> None:
    _sink.reset(token)


def record_max(key: str, value_ms: float) -> None:
    """Keep the slowest value seen (parallel variants must not be summed)."""
    sink = _sink.get()
    if sink is not None and value_ms > sink.get(key, 0.0):
        sink[key] = value_ms
