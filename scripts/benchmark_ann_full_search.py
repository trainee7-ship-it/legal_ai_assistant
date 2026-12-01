"""Read-only comparison of full-corpus HNSW traversal and exact backing search.

Loads the existing local index, without embeddings, database access or writes
to the index. Run from the project root with --output output/latency/ann.json.
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("storage/local_ann_index/index.faiss"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = faiss.read_index(str(args.index))
    rows = []
    for position in [0, index.ntotal // 2, index.ntotal - 1]:
        query = np.asarray(index.reconstruct(position), dtype=np.float32).reshape(1, -1)
        index.hnsw.efSearch = max(64, index.ntotal * 2)
        started = time.perf_counter()
        old_scores, old_ids = index.search(query, index.ntotal)
        old_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        new_scores, new_ids = index.storage.search(query, index.ntotal)
        new_ms = (time.perf_counter() - started) * 1000
        # Equal-score ties may be returned in a different order. Compare
        # every row's score by id, so ranking ties cannot mask missing rows.
        old_order = np.argsort(old_ids[0])
        new_order = np.argsort(new_ids[0])
        same_ids = np.array_equal(old_ids[0][old_order], new_ids[0][new_order])
        same_scores = np.allclose(old_scores[0][old_order], new_scores[0][new_order], atol=1e-6)
        row = {
            "query_vector_position": position,
            "corpus_size": index.ntotal,
            "hnsw_ms": round(old_ms, 2),
            "exact_storage_ms": round(new_ms, 2),
            "speedup": round(old_ms / new_ms, 2),
            "same_ids": bool(same_ids),
            "same_scores": bool(same_scores),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if not all(row["same_ids"] and row["same_scores"] for row in rows):
        raise SystemExit("Full-corpus search equivalence failed")


if __name__ == "__main__":
    main()
