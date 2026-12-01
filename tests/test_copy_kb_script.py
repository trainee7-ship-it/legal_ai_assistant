"""`scripts/copy_kb_to_mongo.py` index recreation (found while copying the real KB:
the `text_search` index, stored as `_fts/_ftsx`, could not be recreated)."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "copy_kb_to_mongo.py"
spec = importlib.util.spec_from_file_location("copy_kb_to_mongo", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class _FakeCollection:
    def __init__(self, info):
        self._info = info

    def index_information(self):
        return self._info


def test_text_index_is_rebuilt_from_its_weights() -> None:
    info = {
        "_id_": {"key": [("_id", 1)]},
        "text_search": {
            "key": [("_fts", "text"), ("_ftsx", 1)],
            "weights": {"text": 1, "metadata.act_name": 5},
            "default_language": "english",
            "language_override": "language",
            "textIndexVersion": 3,
        },
        "act_name_filter": {"key": [("metadata.act_name", 1)]},
        "uniq": {"key": [("a", 1)], "unique": True, "partialFilterExpression": {"x": 1}},
    }
    specs = {s["name"]: s for s in module._index_specs(_FakeCollection(info))}
    assert "_id_" not in specs
    text = specs["text_search"]
    assert text["keys"] == [("text", "text"), ("metadata.act_name", "text")]
    assert text["weights"] == {"text": 1, "metadata.act_name": 5}
    assert text["default_language"] == "english" and text["language_override"] == "language"
    assert specs["act_name_filter"]["keys"] == [("metadata.act_name", 1)]
    assert specs["uniq"]["unique"] is True and specs["uniq"]["partialFilterExpression"] == {"x": 1}
