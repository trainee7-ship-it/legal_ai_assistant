"""AUD-001 (monitoring half): a deployment with an empty chunk store reported healthy.

The Docker API container was wired to a MongoDB with no legal chunks while a
63k-vector ANN file was mounted from `storage/`. `/health` answered
`status: ok` with `degraded_reasons: []` even though BM25 held 0 chunks, so every
legal question silently fell through to "no verified document" / general
knowledge. The reason below makes that state alertable.
"""

from app.observability.runtime_status import degradations


def _index(**overrides):
    base = {"bm25_loaded": True, "bm25_chunks": 100, "ann_loaded": True, "ann_chunks": 100}
    base.update(overrides)
    return base


def test_healthy_index_has_no_reason() -> None:
    assert degradations(index=_index(), llm_ok=True) == []


def test_ann_vectors_without_a_chunk_store_is_reported() -> None:
    reasons = degradations(index=_index(bm25_loaded=False, bm25_chunks=0), llm_ok=True)
    assert "knowledge_base_chunk_store_empty" in reasons
    assert "retrieval_index_not_loaded" not in reasons  # ANN is loaded; the gap is the chunks


def test_completely_unloaded_index_keeps_its_existing_reason() -> None:
    reasons = degradations(
        index=_index(bm25_loaded=False, bm25_chunks=0, ann_loaded=False, ann_chunks=0), llm_ok=True
    )
    assert "retrieval_index_not_loaded" in reasons


def test_bm25_and_ann_disagreeing_on_corpus_size_is_reported() -> None:
    reasons = degradations(index=_index(bm25_chunks=63477, ann_chunks=50000), llm_ok=True)
    assert "retrieval_indexes_out_of_sync" in reasons
    assert degradations(index=_index(bm25_chunks=100, ann_chunks=100), llm_ok=True) == []


def test_overall_status_is_degraded_when_the_knowledge_base_is_unusable() -> None:
    from app.observability.runtime_status import overall_status

    assert overall_status(dependencies_ok=True, reasons=[]) == "ok"
    assert overall_status(dependencies_ok=False, reasons=[]) == "degraded"
    for reason in (
        "retrieval_index_not_loaded",
        "knowledge_base_chunk_store_empty",
    ):
        assert overall_status(dependencies_ok=True, reasons=[reason]) == "degraded"
    # an LLM outage or a transient index-size difference does not by itself flip the status
    assert overall_status(dependencies_ok=True, reasons=["llm_provider_unhealthy"]) == "ok"
    assert overall_status(dependencies_ok=True, reasons=["retrieval_indexes_out_of_sync"]) == "ok"
