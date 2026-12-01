"""Metric keys must come from route templates and request ids must be sane."""

import re

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.middleware import RequestContextMiddleware
from app.observability.metrics import metrics


def _client() -> TestClient:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/items/{item_id}")
    async def item(item_id: str) -> dict[str, str]:
        return {"id": item_id}

    return TestClient(app)


def test_unknown_urls_and_ids_do_not_create_unbounded_metric_keys() -> None:
    client = _client()
    before = set(metrics.timings)
    for i in range(50):
        client.get(f"/items/{i}")
        client.get(f"/scan/random-{i}")
    new_keys = set(metrics.timings) - before
    assert new_keys == {"http.GET./items/{item_id}", "http.GET.unmatched"}


def test_hostile_request_id_is_replaced_but_a_sane_one_is_kept() -> None:
    client = _client()
    kept = client.get("/items/1", headers={"x-request-id": "abc-123_X.y"})
    assert kept.headers["x-request-id"] == "abc-123_X.y"
    for hostile in ("a" * 500, "bad id with spaces", "x\x7f", "../../etc"):
        replaced = client.get("/items/1", headers={"x-request-id": hostile})
        assert replaced.headers["x-request-id"] != hostile
        assert re.fullmatch(r"[0-9a-f-]{36}", replaced.headers["x-request-id"])
