"""Read-only metadata refresh benchmark on the existing BM25 disk snapshot.

Run from the project root: python -m scripts.benchmark_bm25_metadata
Does not access MongoDB, change the KB generation or write the index.
"""

import json
import time
from pathlib import Path

import numpy as np

from app.rag.bm25_index import BM25Index, _FrequencyBM25


def main() -> None:
    index = BM25Index()
    if not index._load_from_disk():
        raise SystemExit("Existing BM25 snapshot could not be loaded")
    original = index._bm25
    ids, texts, metadata = index._chunk_ids, index._texts, index._metadatas
    # Previous warm refresh already reused token counts, but reconstructed
    # global document frequencies and IDF on every metadata publication.
    started = time.perf_counter()
    previous = _FrequencyBM25(list(original.doc_freqs))
    previous_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    index._set_corpus(list(ids), list(texts), list(metadata))
    optimized_ms = (time.perf_counter() - started) * 1000
    equivalent = all(
        np.allclose(previous.get_scores(tokens), index._bm25.get_scores(tokens))
        for tokens in [["cheque", "notice"], ["police", "fir"], ["tenant", "rent"]]
    )
    result = {
        "corpus_size": len(ids),
        "previous_statistics_build_ms": round(previous_ms, 2),
        "optimized_metadata_publish_ms": round(optimized_ms, 2),
        "scores_equivalent": bool(equivalent),
        "statistics_reused": index._bm25 is original,
        "excludes_mongo_fetch_and_disk_persistence": True,
    }
    output = Path("output/latency/bm25-metadata-comparison.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
    if not equivalent:
        raise SystemExit("BM25 score equivalence failed")


if __name__ == "__main__":
    main()
