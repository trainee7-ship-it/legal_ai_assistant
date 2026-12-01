"""Cross-statute isolation of the answer cache (BNS vs BNSS and friends).

Root cause under test: non-section intents shared one bucket per language +
intent, so "BNS commencement date" could be answered from a cached BNSS entry
whenever the two near-identical Act names cleared the semantic threshold.
These tests use a deliberately hostile embedder (every text embeds to the SAME
vector, cosine == 1.0) so isolation can only come from the scope/validation
logic, never from embedding luck.
"""

import asyncio
from collections import defaultdict
from typing import Any

import pytest

from app.cache import response_cache as rc_module
from app.cache import source_status
from app.cache.redis_client import redis_client
from app.cache.response_cache import ANSWER_CACHE_POLICY_VERSION, ResponseCache
from app.cache.statute_context import (
    cross_statute_conflict,
    extract_schedule_form_ids,
    extract_statute_identity,
    legal_scope,
    source_statute_code,
)
from app.observability.metrics import metrics


class _FakePipeline:
    def __init__(self, redis: "FakeRedis") -> None:
        self.redis = redis
        self.ops: list[tuple[str, tuple[Any, ...]]] = []

    def __getattr__(self, name: str) -> Any:
        def queue(*args: Any, **kwargs: Any) -> None:
            self.ops.append((name, args))

        return queue

    async def execute(self) -> list[Any]:
        for name, args in self.ops:
            await getattr(self.redis, name)(*args)
        return []


class FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, bytes] = {}
        self.lists: dict[str, list[str]] = defaultdict(list)

    async def get(self, key: str) -> bytes | None:
        return self.kv.get(key)

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        self.kv[key] = value

    async def incr(self, key: str) -> int:
        self.kv[key] = str(int(self.kv.get(key, b"0")) + 1).encode()
        return int(self.kv[key])

    async def incrbyfloat(self, key: str, amount: float) -> float:
        return 0.0

    async def lpush(self, key: str, value: str) -> None:
        self.lists[key].insert(0, value)

    async def ltrim(self, key: str, start: int, stop: int) -> None:
        self.lists[key] = self.lists[key][start : stop + 1]

    async def expire(self, key: str, ttl: int) -> None:
        return None

    async def lrange(self, key: str, start: int, stop: int) -> list[str]:
        return self.lists[key][start : stop + 1]

    async def lrem(self, key: str, count: int, value: str) -> int:
        self.lists[key] = [v for v in self.lists[key] if v != value]
        return 1

    async def delete(self, key: str) -> int:
        return 1 if self.kv.pop(key, None) is not None else 0

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self)


class _SameVectorEmbedder:
    async def embed_text(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


def _source(act: str, doc: str, section: str | None = None) -> dict[str, Any]:
    return {"act_name": act, "source_document": doc, "section": section, "label": doc}


BNS_SRC = _source("Bharatiya Nyaya Sanhita, 2023", "BNS_2023_Official_Gazette.pdf")
BNSS_SRC = _source("Bharatiya Nagarik Suraksha Sanhita, 2023", "BNSS_2023_Official_Gazette.pdf")
BNSS_NOTIF = _source(
    "Bharatiya Nagarik Suraksha Sanhita, 2023", "BNSS_commencement_notification_SO_848E.pdf"
)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    fake = FakeRedis()
    monkeypatch.setattr(redis_client, "_client", fake)
    cache = ResponseCache()
    cache.embeddings = _SameVectorEmbedder()  # type: ignore[assignment]
    inactive: set[str] = set()

    async def fake_unusable(docs: Any, generation: int) -> list[str]:
        return sorted({d for d in docs if d in inactive})

    monkeypatch.setattr(rc_module, "unusable_sources", fake_unusable)
    source_status.clear_memo()
    return cache, fake, inactive


def _store(
    cache: ResponseCache,
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
    intent: str = "GENERAL",
    language: str = "english",
) -> None:
    asyncio.run(cache.store(question, language, intent, {"answer": answer, "sources": sources}))


def _lookup(
    cache: ResponseCache, question: str, intent: str = "GENERAL", language: str = "english"
) -> tuple[dict[str, Any] | None, str]:
    return asyncio.run(cache.lookup(question, language, intent))


# --------------------------------------------------------------- identity ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("BNS commencement date", {"BNS"}),
        ("bnss commencement date", {"BNSS"}),
        ("B.N.S.S. commencement", {"BNSS"}),
        ("B.N.S. commencement", {"BNS"}),
        ("Bharatiya Nagarik Suraksha Sanhita, 2023 - when in force?", {"BNSS"}),
        ("bharatiya  nyaya   sanhita 2023", {"BNS"}),
        ("BNSS-2023", {"BNSS"}),
        ("What is bail?", set()),
        ("Compare BNS and BNSS arrest rules", {"BNS", "BNSS"}),
        ("IPC 420 vs BNS 318", {"IPC", "BNS"}),
        ("बीएनएसएस कब लागू हुआ", {"BNSS"}),
        ("business and bonus", set()),  # no accidental substring matches
    ],
)
def test_statute_identity_extraction(text: str, expected: set[str]) -> None:
    assert extract_statute_identity(text) == frozenset(expected)


def test_schedule_and_form_identifiers() -> None:
    assert extract_schedule_form_ids("BNSS First Schedule court for s 103") == {"schedule:first"}
    assert extract_schedule_form_ids("schedule I classification") == {"schedule:first"}
    assert extract_schedule_form_ids("Form No. 12 under BNSS") == {"form:12"}
    assert extract_schedule_form_ids("form 7") != extract_schedule_form_ids("form 17")
    assert extract_schedule_form_ids("what is bail") == frozenset()


def test_scope_differs_for_every_conflicting_pair() -> None:
    assert legal_scope("BNS commencement date") != legal_scope("BNSS commencement date")
    assert legal_scope("commencement date") not in {
        legal_scope("BNS commencement date"),
        legal_scope("BNSS commencement date"),
    }
    assert legal_scope("BNSS form 7") != legal_scope("BNSS form 17")


def test_source_statute_code_uses_act_name_then_filename() -> None:
    assert source_statute_code(BNS_SRC) == "BNS"
    assert source_statute_code(BNSS_SRC) == "BNSS"
    assert (
        source_statute_code({"source_document": "Bharatiya_Nagarik_Suraksha_Sanhita_2023.pdf"})
        == "BNSS"
    )
    assert source_statute_code({"source_document": "judgment_2020.pdf"}) is None


def test_cross_statute_conflict_rules() -> None:
    bns = frozenset({"BNS"})
    assert cross_statute_conflict(bns, [BNS_SRC]) is None
    assert cross_statute_conflict(bns, [BNSS_SRC]) == "foreign_statute:BNSS"
    assert cross_statute_conflict(bns, [BNS_SRC, BNSS_SRC]) == "foreign_statute:BNSS"
    assert cross_statute_conflict(bns, [{"source_document": "judgment.pdf"}]) == (
        "no_source_in_requested_statute"
    )
    assert cross_statute_conflict(frozenset(), [BNSS_SRC]) is None


# ------------------------------------------------------------ cache flows ---


def test_bns_commencement_after_bnss_is_a_miss_cold_and_warm(env) -> None:
    cache, _, _ = env
    # cold cache
    assert _lookup(cache, "BNS commencement date") == (None, "miss")
    # warm with BNSS, then ask BNS (identical embeddings => cosine 1.0)
    _store(cache, "BNSS commencement date", "BNSS in force 1 July 2024", [BNSS_NOTIF])
    entry, hit = _lookup(cache, "BNS commencement date")
    assert entry is None and hit == "miss"
    # the BNSS question itself still hits (cache is useful, not disabled)
    entry, hit = _lookup(cache, "BNSS commencement date")
    assert hit == "exact" and "BNSS" in entry["response"]["answer"]


def test_bnss_after_bns_is_a_miss(env) -> None:
    cache, _, _ = env
    _store(cache, "BNS commencement date", "BNS in force 1 July 2024", [BNS_SRC])
    assert _lookup(cache, "BNSS commencement date") == (None, "miss")
    assert _lookup(cache, "BNS commencement date")[1] == "exact"


@pytest.mark.parametrize(
    "variant",
    [
        "BNS commencement date",
        "bns   commencement   date",
        "B.N.S. commencement date!",
        "Bharatiya Nyaya Sanhita commencement date",
        "BNS, commencement date?",
    ],
)
def test_abbreviation_fullname_case_and_punctuation_variants_never_see_bnss(
    env, variant: str
) -> None:
    cache, _, _ = env
    _store(cache, "BNSS commencement date", "BNSS answer", [BNSS_NOTIF])
    assert _lookup(cache, variant) == (None, "miss")


def test_semantic_paraphrase_of_same_statute_still_hits(env) -> None:
    cache, _, _ = env
    _store(cache, "BNSS commencement date", "BNSS answer", [BNSS_NOTIF])
    entry, hit = _lookup(cache, "When did the Bharatiya Nagarik Suraksha Sanhita come into force")
    # different wording, same canonical statute scope, cosine 1.0 -> semantic hit
    assert hit == "semantic" and entry["response"]["answer"] == "BNSS answer"


def test_unnamed_statute_query_is_isolated_from_named_statute_entries(env) -> None:
    cache, _, _ = env
    _store(cache, "BNSS commencement date", "BNSS answer", [BNSS_NOTIF])
    _store(cache, "BNS commencement date", "BNS answer", [BNS_SRC])
    assert _lookup(cache, "commencement date of the new criminal code") == (None, "miss")
    # and the reverse: an ambiguous cached answer is never served to a named query
    _store(cache, "criminal law commencement", "generic", [BNS_SRC])
    assert _lookup(cache, "BNSS commencement date")[0]["response"]["answer"] == "BNSS answer"


def test_section_specific_queries_do_not_cross_statutes(env) -> None:
    cache, _, _ = env
    _store(
        cache, "Explain section 36 of BNSS", "BNSS 36 arrest", [BNSS_SRC], intent="SECTION_LOOKUP"
    )
    assert _lookup(cache, "Explain section 36 of BNS", "SECTION_LOOKUP") == (None, "miss")
    assert _lookup(cache, "Explain section 36 of BNSS", "SECTION_LOOKUP")[1] == "exact"


def test_form_and_schedule_identifiers_are_part_of_the_scope(env) -> None:
    cache, _, _ = env
    _store(cache, "BNSS form 7 purpose", "form 7 answer", [BNSS_SRC])
    assert _lookup(cache, "BNSS form 17 purpose") == (None, "miss")
    _store(cache, "BNSS First Schedule court for section 103", "first schedule", [BNSS_SRC])
    assert _lookup(cache, "BNSS Second Schedule court for section 103") == (None, "miss")


def test_poisoned_entry_with_wrong_statute_source_is_rejected_even_in_right_bucket(env) -> None:
    """Defence in depth: even if an entry ends up under the right key, a BNSS
    source behind a BNS question is refused at serve time."""
    cache, _fake, _ = env
    _store(cache, "BNS commencement date", "poisoned", [BNSS_NOTIF])
    metrics.counters.pop("cross_statute_cache_rejection", None)
    assert _lookup(cache, "BNS commencement date") == (None, "miss")
    assert metrics.counters["cross_statute_cache_rejection"] >= 1


def test_entry_with_tampered_scope_is_rejected(env) -> None:
    cache, fake, _ = env
    import orjson

    _store(cache, "BNS commencement date", "BNS answer", [BNS_SRC])
    for key, raw in list(fake.kv.items()):
        if key.startswith("legal:entry:"):
            data = orjson.loads(raw)
            data["statute_scope"] = "bnss"
            fake.kv[key] = orjson.dumps(data)
    assert _lookup(cache, "BNS commencement date") == (None, "miss")


def test_superseded_source_is_rejected_then_recovers_if_reactivated(env) -> None:
    cache, _, inactive = env
    dup = _source(
        "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf",
    )
    _store(cache, "BNSS commencement date", "from duplicate", [dup])
    assert _lookup(cache, "BNSS commencement date")[1] == "exact"
    inactive.add(dup["source_document"])  # archived / superseded afterwards
    assert _lookup(cache, "BNSS commencement date") == (None, "miss")
    assert metrics.counters["response_cache_rejected_source_status"] >= 1


def test_generation_change_makes_old_entries_unreachable_and_stamp_is_checked(env) -> None:
    cache, fake, _ = env
    _store(cache, "BNSS commencement date", "gen0", [BNSS_NOTIF])
    assert _lookup(cache, "BNSS commencement date")[1] == "exact"
    asyncio.run(cache.bump_generation())
    assert _lookup(cache, "BNSS commencement date") == (None, "miss")
    # The stamp is also enforced independently of the key: replant a gen-0
    # entry under the current key and it must still be refused.
    import orjson

    _store(cache, "BNSS commencement date", "gen1", [BNSS_NOTIF])
    for key, raw in list(fake.kv.items()):
        if key.startswith("legal:entry:"):
            data = orjson.loads(raw)
            data["kb_generation"] = 0
            fake.kv[key] = orjson.dumps(data)
    assert _lookup(cache, "BNSS commencement date") == (None, "miss")


def test_legacy_entry_without_scope_or_policy_stamp_is_never_served(env) -> None:
    cache, fake, _ = env
    import orjson

    normalized = cache.normalize("BNS commencement date")
    _, entry_key = asyncio.run(cache._keys("english", "GENERAL", normalized))
    legacy = {
        "response": {"answer": "legacy BNSS", "sources": [BNSS_SRC]},
        "embedding": [1.0, 0.0, 0.0],
    }
    fake.kv[entry_key] = orjson.dumps(legacy)
    assert _lookup(cache, "BNS commencement date") == (None, "miss")


def test_old_policy_version_namespace_is_unreachable() -> None:
    assert ANSWER_CACHE_POLICY_VERSION >= "answer-policy-v18"


def test_concurrent_mixed_statute_access_never_leaks(env) -> None:
    cache, _, _ = env
    _store(cache, "BNSS commencement date", "BNSS answer", [BNSS_NOTIF])
    _store(cache, "BNS commencement date", "BNS answer", [BNS_SRC])

    async def hammer() -> list[tuple[str, str | None]]:
        questions = ["BNS commencement date", "BNSS commencement date"] * 50
        results = await asyncio.gather(*(cache.lookup(q, "english", "GENERAL") for q in questions))
        return [
            (q, (e or {}).get("response", {}).get("answer"))
            for q, (e, _) in zip(questions, results, strict=True)
        ]

    for question, answer in asyncio.run(hammer()):
        assert answer == ("BNSS answer" if "BNSS" in question else "BNS answer")


def test_concurrent_store_and_lookup_is_consistent(env) -> None:
    cache, _, _ = env

    async def run() -> list[tuple[dict[str, Any] | None, str]]:
        await asyncio.gather(
            *(
                cache.store(
                    f"BNSS section {i} commencement",
                    "english",
                    "GENERAL",
                    {"answer": f"a{i}", "sources": [BNSS_SRC]},
                )
                for i in range(20)
            )
        )
        return await asyncio.gather(
            *(
                cache.lookup(f"BNS section {i} commencement", "english", "GENERAL")
                for i in range(20)
            )
        )

    assert all(entry is None for entry, _ in asyncio.run(run()))


def test_redis_down_degrades_to_miss_without_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(redis_client, "_client", None)
    cache = ResponseCache()
    assert asyncio.run(cache.lookup("BNS commencement date", "english", "GENERAL")) == (
        None,
        "miss",
    )


def test_source_status_check_fails_closed_when_database_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Broken:
        @property
        def db(self) -> Any:
            raise RuntimeError("not connected")

    monkeypatch.setattr(source_status, "mongodb", _Broken())
    source_status.clear_memo()
    assert asyncio.run(source_status.unusable_sources(["BNSS_2023_Official_Gazette.pdf"], 3)) == [
        "BNSS_2023_Official_Gazette.pdf"
    ]


def test_source_status_memo_is_keyed_by_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _Coll:
        async def find_one(self, query: dict[str, Any], projection: Any) -> dict[str, Any] | None:
            calls.append(query["metadata.source_document"])
            return {"_id": 1}

    class _Db:
        def __getitem__(self, name: str) -> _Coll:
            return _Coll()

    class _Mongo:
        db = _Db()

    monkeypatch.setattr(source_status, "mongodb", _Mongo())
    source_status.clear_memo()
    asyncio.run(source_status.unusable_sources(["a.pdf"], 1))
    asyncio.run(source_status.unusable_sources(["a.pdf"], 1))
    assert calls == ["a.pdf"]  # memoised within a generation
    asyncio.run(source_status.unusable_sources(["a.pdf"], 2))
    assert calls == ["a.pdf", "a.pdf"]  # generation bump discards the verdict


def test_letter_spaced_official_gazette_names_are_still_identified() -> None:
    """The KB holds the BNS/BSA Gazettes under PDF-mangled names; without this a
    legitimate BNS answer citing the BNS Gazette would look 'unidentified'."""
    bns = {
        "act_name": "BHARA TIY A NY A Y A SANHITA",
        "source_document": "The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf",
    }
    bsa = {"source_document": "The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023_6.pdf"}
    bnss = {"act_name": "THE BHARA TIY A NAGARIK SURAKSHA SANHITA"}
    assert source_statute_code(bns) == "BNS"
    assert source_statute_code(bsa) == "BSA"
    assert source_statute_code(bnss) == "BNSS"
    assert cross_statute_conflict(frozenset({"BNS"}), [bns]) is None
    assert cross_statute_conflict(frozenset({"BNS"}), [bnss]) == "foreign_statute:BNSS"
    assert (
        source_statute_code({"source_document": "As_On_31_08_2021_4.pdf"}) is None
    )  # CGST: not a criminal code


def test_source_status_accepts_verified_and_machine_verified_but_nothing_weaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    class _Coll:
        async def find_one(self, query: dict[str, Any], projection: Any) -> dict[str, Any] | None:
            seen.append(query)
            return {"_id": 1}

    class _Db:
        def __getitem__(self, name: str) -> _Coll:
            return _Coll()

    class _Mongo:
        db = _Db()

    monkeypatch.setattr(source_status, "mongodb", _Mongo())
    source_status.clear_memo()
    asyncio.run(source_status.unusable_sources(["x.pdf"], 1))
    query = seen[0]
    assert query["metadata.document_status"] == "active"
    assert query["metadata.review_status"] == "approved"
    assert set(query["metadata.verification_status"]["$in"]) == {"verified", "machine_verified"}


# ------------------------------------------- retrieval-level statute binding ---

BNS_META = {
    "act_name": "BHARA TIY A NY A Y A SANHITA",
    "source_document": "The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf",
}
BNSS_META = {
    "act_name": "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
    "source_document": "BNSS_2023_Official_Gazette.pdf",
}
BSA_META = {"source_document": "The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023_6.pdf"}


def test_explicit_statute_questions_drop_the_other_criminal_codes_chunks() -> None:
    from app.cache.statute_context import foreign_statute_chunk as foreign

    bns, bnss = frozenset({"BNS"}), frozenset({"BNSS"})
    assert foreign(bns, BNSS_META) and foreign(bns, BSA_META) and not foreign(bns, BNS_META)
    assert foreign(bnss, BNS_META) and not foreign(bnss, BNSS_META)


def test_binding_does_not_apply_without_an_explicit_statute_or_with_several() -> None:
    from app.cache.statute_context import foreign_statute_chunk as foreign

    assert not foreign(frozenset(), BNSS_META)  # no statute named: ambiguity handled elsewhere
    assert not foreign(frozenset({"BNS", "BNSS"}), BNSS_META)
    assert not foreign(frozenset({"BNS", "BNSS"}), BNS_META)


def test_legacy_code_questions_may_retrieve_their_replacement_statute() -> None:
    from app.cache.statute_context import foreign_statute_chunk as foreign

    assert not foreign(frozenset({"IPC"}), BNS_META)  # "IPC 420" is meant to find BNS 318
    assert not foreign(
        frozenset({"IPC", "BNS"}), BNSS_META
    )  # mixed with a legacy code: leave alone


def test_unidentifiable_and_schedule_routed_chunks_are_kept() -> None:
    from app.cache.statute_context import foreign_statute_chunk as foreign

    assert not foreign(
        frozenset({"BNS"}),
        {"source_document": "Delhi_Police_Academy_FAQs.pdf", "act_name": "Suraksha Sanhita"},
    )
    assert not foreign(
        frozenset({"BNS"}), {**BNSS_META, "schedule_form_anchor": "x"}
    )  # BNS question about the BNSS First Schedule


def test_commencement_questions_route_to_their_own_acts_section_1() -> None:
    """The Section 1 / commencement concept route exists for BOTH criminal codes and
    never crosses: a BNS question must not be rewritten toward BNSS (or vice versa)."""
    from app.rag.query_rewriter import CONCEPT_SECTION_RULES

    def route(question: str) -> tuple[str, tuple[str, ...]] | None:
        return next(
            (
                (act, sections)
                for pattern, act, sections, _ in CONCEPT_SECTION_RULES
                if pattern.search(question)
            ),
            None,
        )

    for q in (
        "BNS commencement date",
        "Bharatiya Nyaya Sanhita commencement",
        "When did the BNS come into force?",
    ):
        assert route(q) == ("BNS", ("1",)), q
    for q in (
        "BNSS commencement date",
        "When did the BNSS come into force?",
        "Bharatiya Nagarik Suraksha Sanhita commencement",
    ):
        assert route(q) == ("BNSS", ("1",)), q
    for q in ("business commencement date", "What is bail?", "BNS section 103 punishment"):
        assert route(q) is None, q
