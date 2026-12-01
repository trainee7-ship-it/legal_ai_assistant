"""The persisted retrieval-index caches must follow settings, never a
cwd-relative constant -- otherwise any second instance (or an unisolated test)
silently overwrites the production FAISS/BM25 cache files."""

from pathlib import Path

from app.core.config import Settings, settings
from app.rag.bm25_index import BM25Index
from app.rag.local_ann_index import LocalAnnIndex

REPO_STORAGE = Path(__file__).resolve().parents[1] / "storage"


def test_default_instances_use_configured_paths() -> None:
    assert LocalAnnIndex().cache_dir == settings.local_ann_cache_dir
    assert BM25Index().cache_path == settings.bm25_cache_path


def test_explicit_path_still_wins(tmp_path: Path) -> None:
    assert LocalAnnIndex(tmp_path).cache_dir == tmp_path
    assert BM25Index(tmp_path / "i.pkl").cache_path == tmp_path / "i.pkl"


def test_test_session_never_points_at_repo_storage() -> None:
    for candidate in (settings.local_ann_cache_dir, settings.bm25_cache_path):
        resolved = Path(candidate).resolve()
        assert REPO_STORAGE not in resolved.parents, resolved


def test_production_defaults_are_unchanged() -> None:
    fields = Settings.model_fields
    assert fields["local_ann_cache_dir"].default == Path("./storage/local_ann_index")
    assert fields["bm25_cache_path"].default == Path("./storage/bm25_index/index.pkl")
