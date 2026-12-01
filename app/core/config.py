import json
import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import AnyHttpUrl, BaseModel, Field

if TYPE_CHECKING:
    from pydantic_settings import BaseSettings, SettingsConfigDict
else:
    # `pydantic-settings` is a declared dependency; this is a last-resort
    # runtime guard so a partially-installed host degrades to plain-BaseModel
    # settings instead of failing to import the whole app. Type checking runs
    # against the real classes above -- checking against these stand-ins would
    # verify nothing about the settings model that actually ships.
    try:
        from pydantic_settings import BaseSettings, SettingsConfigDict
    except ModuleNotFoundError:
        BaseSettings = BaseModel

        class SettingsConfigDict(dict):
            pass


_ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"

# Phase 1 security hardening: known-insecure JWT_SECRET_KEY values -- the
# code default, the .env.example placeholder, and other common placeholders
# -- that must never reach a production/staging deployment, since anyone who
# has read either file can forge tokens signed with them.
_INSECURE_JWT_SECRETS = {
    "",
    "change-this-secret-in-production",
    "secret",
    "changeme",
    "change-me",
    "your-secret-key",
    "replace_with_a_strong_random_secret_min_32_chars",
    "replace_with_a_secret_manager_value_min_32_chars",
}
_MIN_JWT_SECRET_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Legal AI Assistant"
    environment: Literal["development", "test", "staging", "production"] = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_cors_origins: list[AnyHttpUrl | str] = Field(
        default_factory=lambda: cast(
            list[AnyHttpUrl | str],
            [
                "http://localhost:8501",
                "http://localhost:3000",
                "http://localhost:5173",
                "http://127.0.0.1:3000",
                "http://127.0.0.1:5173",
            ],
        )
    )

    # Interactive API docs (/docs, /redoc, /openapi.json) enumerate every route
    # and schema. "auto" = on in development/test, OFF in staging/production.
    api_docs_mode: Literal["auto", "on", "off"] = "auto"
    # Bearer token required to scrape /internal/metrics in staging/production
    # (development/test stay open). Empty in production = the endpoint answers
    # 403 to everyone: fail closed rather than export counters unauthenticated.
    metrics_scrape_token: str = ""
    # Whether user question / document text may appear in log lines. "auto" =
    # shown in development/test, replaced by a length + short hash in
    # staging/production (legal questions can describe a person's situation).
    log_query_text_mode: Literal["auto", "on", "off"] = "auto"

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "legal_ai_assistant"
    postgresql_enabled: bool = False
    postgresql_url: str = "postgresql://legal_ai:legal_ai@localhost:5432/legal_ai"
    postgresql_pool_min_size: int = Field(default=1, ge=1, le=20)
    postgresql_pool_max_size: int = Field(default=10, ge=1, le=100)
    redis_url: str = "redis://localhost:6379/0"
    # Redis is an optional acceleration layer: a missing cache must never
    # consume a material portion of a chat request's wall-clock budget before
    # the existing MongoDB-backed fallbacks can run. Kept configurable for
    # high-latency managed Redis deployments.
    redis_socket_connect_timeout_seconds: float = Field(default=0.1, gt=0, le=30)
    redis_socket_timeout_seconds: float = Field(default=0.1, gt=0, le=30)

    jwt_secret_key: str = "change-this-secret-in-production"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 14
    # Optional server-to-server login bridge. Never share this secret with a browser.
    website_auth_secret: str = ""
    website_auth_issuer: str = "main-website"
    website_auth_audience: str = "legal-ai"
    local_auth_enabled: bool = True
    require_authentication: bool = False
    testing_frontend_mode: Literal["auto", "on", "off"] = "auto"

    llm_provider: str = "ollama"
    # Ordered, comma-separated backup providers used by
    # `LLMFactory.create_resilient()` when the primary returns an error --
    # e.g. "groq,gemini,ollama". Empty (the default) keeps single-provider
    # behaviour, with retries still applied to the primary.
    llm_fallback_providers: str = ""
    # Two bounded attempts keep one transient recovery opportunity without
    # making an interactive user wait through three full provider calls.
    llm_max_retry_attempts: int = 2
    # How long the PRIMARY provider may take on one attempt before the request moves on to the
    # next provider in `LLM_FALLBACK_PROVIDERS`. Measured 2026-10-13 against the configured Gemini
    # model: healthy calls take 2.5-6s, but an overloaded model hung 18-60s (or returned a 503
    # after 22s), and with `LLM_TIMEOUT=45` one hung call used the whole budget before any
    # fallback was tried. Only applied when a fallback exists; 0 disables the cap.
    llm_primary_attempt_timeout_seconds: float = 25.0
    llm_retry_backoff_seconds: float = 0.25
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    # Separate from `gemini_model` (the chat-completion model) on purpose --
    # Gemini's native-audio TTS models are a distinct model family, not a
    # capability of the chat model, so this stays independently configurable.
    gemini_tts_model: str = "gemini-2.5-flash-preview-tts"
    gemini_tts_voice: str = "Kore"
    # Same reasoning as `gemini_tts_model`: speech-to-text needs a model with
    # audio INPUT support, which is not guaranteed of whatever `gemini_model`
    # is configured to for text chat -- confirmed live (QA session 5,
    # BUG-016) that pointing `gemini_model` at a Gemma variant breaks
    # `/voice/chat` outright ("Audio input modality is not enabled for this
    # model"), since `gemini_speech_to_text` previously reused `gemini_model`
    # directly. Kept independently configurable so an operator can pick a
    # cheaper/faster text model without silently breaking voice input.
    gemini_stt_model: str = "gemini-3.6-flash"
    claude_api_key: str = ""
    claude_model: str = "claude-opus-5"
    claude_max_tokens: int = 4096
    deepseek_api_key: str = ""
    # Both configurable rather than hardcoded to DeepSeek's own API: a
    # "DeepSeek" model is also commonly reached through a third-party
    # OpenAI-compatible host (e.g. NVIDIA NIM's "deepseek-ai/..." catalog
    # names, served from integrate.api.nvidia.com, not api.deepseek.com) --
    # an API key issued by that host would silently 401 against DeepSeek's
    # own endpoint. Defaults preserve DeepSeek's own official API for anyone
    # who already has a native "sk-..." key and never sets these.
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    # OpenRouter: a single OpenAI-compatible endpoint that proxies many
    # providers' models by "provider/model" id. Free-tier models are marked
    # with a ":free" suffix (not "-free" -- confirmed live against
    # OpenRouter's own /models endpoint; "z-ai/glm-5.3-free" doesn't exist
    # and 400s). Defaults to the same model already configured for the
    # `gemini` provider (`gemini_model`), just reached through OpenRouter's
    # free tier instead of Google's API directly.
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "google/gemma-4-26b-a4b-it:free"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    llm_timeout: int = 120
    # --- Request budget --------------------------------------------------
    # The chat UI's HTTP timeout, and the server's own ceiling underneath it.
    # These are the two halves of one contract and are deliberately declared
    # together, because getting them out of step is exactly what produced the
    # reported "Sorry, I couldn't reach the assistant just now": the server
    # had no total budget at all, so a drafting turn could run ~450s
    # (extraction call + 3 retried generation calls at `llm_timeout` each)
    # while the client gave up at 180s. The user saw a transport error for a
    # request the backend was still working on, and lost everything they had
    # typed.
    #
    # `chat_request_budget_seconds` is bound as a deadline for the whole of
    # `POST /chat` (see `app/llm/deadline.py`); every LLM call clamps itself
    # to what remains. It MUST stay meaningfully below
    # `client_request_timeout_seconds` so there is time left to build and
    # send a real degraded response -- `Settings._validate_budgets()` enforces
    # that at startup rather than letting a bad .env recreate the bug.
    client_request_timeout_seconds: int = 180
    chat_request_budget_seconds: int = 150
    llm_max_tokens: int = 4096
    conversation_intent_llm_enabled: bool = False
    conversation_intent_llm_min_confidence: float = 0.70
    conversation_intent_llm_max_history: int = 8
    temperature: float = 0.2
    top_p: float = 0.9
    top_k: int = 40

    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "BAAI/bge-m3"
    embedding_version: str = "2026-08-03"
    embedding_device: str = ""
    embedding_dimensions: int = 1024
    vector_store_provider: str = "mongodb"
    vector_search_backend: Literal["atlas", "local"] = "atlas"
    # `MongoVectorStore._local_cosine_leg`'s fallback scan cap, used whenever
    # `vector_search_backend="local"` or Atlas `$vectorSearch` errors out.
    # `.find().limit()` with no explicit sort returns Mongo's natural/
    # insertion order, so once the corpus exceeds this cap, whichever
    # documents were indexed *last* become silently unreachable by this leg
    # -- confirmed directly at 1439 chunks with a limit of 1000. Configurable
    # so a deployment that can't run Atlas can raise it without a code
    # change; still bounded so a pathologically large corpus can't blow up
    # per-query latency.
    # QA retest 2026-09-24 (Hindi/Sanskrit/Sindhi/Telugu grounding
    # investigation): the corpus has grown to ~55,000 chunks, past this cap's
    # old value of 20,000 -- meaning roughly the newest third of the corpus
    # (whichever documents were indexed last, per this field's own docstring
    # above) was silently unreachable by every local-scan query, not just a
    # slow one. Live-reproduced: a Hindi/Hinglish security-deposit question
    # ("mera landlord mera security deposit wapas nahi de raha hai")
    # correctly expanded to the right search vocabulary and correctly passed
    # `is_relevant_chunk`'s lexical gate on a genuinely on-topic Tenancy Act
    # chunk -- when that chunk happened to fall inside the scanned window.
    # Across repeated identical calls it sometimes did and sometimes didn't
    # (`.find().limit()` with no sort has no stability guarantee), so
    # grounding for the same question was non-deterministic, not just
    # degraded -- confirmed directly against the live corpus (55,070 chunks
    # at time of fix). Raised to comfortably exceed the corpus so the local
    # fallback covers all of it deterministically, matching what Atlas
    # `$vectorSearch` already does; still bounded (not removed) so a much
    # larger future corpus can't blow up per-query latency unboundedly, and
    # still gated by `local_vector_scan_max_concurrency` (BUG-101) so this
    # heavier per-query cost can't pile up under concurrent load.
    local_vector_scan_limit: int = 60000
    # QA session 2026-09-24 ("BUG-101"): with no cap, 6 concurrent `/chat`
    # requests each independently ran a full `local_vector_scan_limit`
    # (20,000-document, full-embedding-vector) fetch+score at once, live-
    # measured at 100-197s per call under that pile-up (vs. single-digit
    # seconds uncontended) -- the requests weren't failing, they were all
    # fighting the same Mongo collection and CPU-bound scoring thread pool
    # for the same scarce resource simultaneously. Bounding how many of
    # these heavyweight scans run at once turns that pile-up into a queue:
    # later callers wait instead of all degrading together. This is a
    # mitigation for the local/non-Atlas fallback specifically (see
    # `_validate_retrieval_backend`) -- the real fix for production is Atlas
    # Vector Search, which doesn't have this problem at all (~10ms/query,
    # confirmed via `scripts/_atlas_readiness_verification_20260923.py`).
    local_vector_scan_max_concurrency: int = Field(default=2, ge=1, le=50)
    vector_schema_version: str = "v1"
    mongodb_vector_index: str = "legal_chunks_vector_index"
    # Off by default: `LegalReranker`'s heuristic bonuses (definition-query
    # source-type weighting, topic bonuses, section provenance, TOC penalty,
    # etc.) are individually hand-tuned against real benchmark queries across
    # this project's retrieval-quality test suite. A cross-encoder is a
    # genuinely stronger relevance signal in general, but blending it in
    # shifts every one of those tuned scores at once and needs its own
    # benchmark pass before it's trusted -- so it ships here as an optional
    # extra signal a deployment can opt into, never a silent behavior change.
    use_neural_reranker: bool = False
    neural_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # How much weight the cross-encoder signal gets against the existing
    # heuristic score once enabled: `final = (1 - w) * heuristic + w * neural`.
    # Additive, not a replacement, so the tuned heuristics still dominate.
    neural_reranker_weight: float = 0.25
    # Part 40 "Hybrid Legal Retrieval": Reciprocal Rank Fusion's smoothing
    # constant (default 60, per the spec) and a debug-mode toggle that adds
    # the raw per-leg rankings (query text, top BM25/embedding hits, RRF
    # ranking) to the hybrid-retrieval log line -- left off by default so
    # production logs stay minimal and don't dump full query text.
    retrieval_rrf_k: int = 60
    retrieval_debug: bool = False
    prompt_version: str = "v1"
    model_version: str = "v1"
    indexing_batch_size: int = 32
    min_ocr_quality_score: float = 0.55
    min_metadata_quality_score: float = 0.45
    ocr_enabled: bool = True
    ocr_language: str = "eng+hin"
    # Tesseract only ships trained data for `ocr_language` above (English +
    # Hindi) -- a scanned document in any other script (Tamil, Bengali,
    # Urdu, ...) still runs through that same model and produces confidently
    # wrong text with no signal that anything went wrong, since Tesseract
    # doesn't know it was given the wrong alphabet. Below `ocr_min_confidence`
    # (Tesseract's own 0-100 word-confidence scale, mean across the
    # document), `DocumentLoader._load_pdf` retries the scan through the
    # Gemini vision OCR path (`handwriting_ocr_model`), which reads any
    # script, before falling back to keeping the low-confidence Tesseract
    # text with an `ocr_degraded_reason` so the ingestion caller can flag it.
    ocr_min_confidence: float = Field(default=45.0, ge=0, le=100)
    ocr_low_confidence_gemini_fallback: bool = True
    handwriting_ocr_model: str = "gemini-3.6-flash"
    handwriting_ocr_max_pages: int = Field(default=20, ge=1, le=100)
    handwriting_ocr_timeout_seconds: int = Field(default=120, ge=10, le=300)
    handwriting_ocr_document_timeout_seconds: int = Field(default=600, ge=30, le=1800)

    max_upload_mb: int = 25
    # `POST /upload` indexes in the request; above this size use `/upload/async`.
    # (An 18 MB text file held the sync request open for ~2 minutes in the 2026-10-14 audit.)
    sync_upload_max_mb: int = Field(default=8, ge=1)
    # Phase 4 "Voice chatbot security": bounds how much audio `/voice/chat`
    # will read into memory and forward to Gemini STT -- previously
    # unbounded (only an empty-file check existed). 10 MB comfortably covers
    # a multi-minute voice question at typical mobile-recorded bitrates
    # while still capping worst-case memory/upstream-API cost per request.
    voice_max_audio_mb: int = 10
    # C9 "VAD before STT": energy-based silence detection/trimming, applied
    # to `audio/wav` uploads directly and to `audio/webm`/`audio/opus`
    # uploads via a bounded PyAV decode -- see `app/services/voice_vad.py`'s
    # module docstring. A quiet-frame threshold, not a hard mute detector --
    # real recordings have room noise/mic hiss, not literal digital silence.
    voice_vad_enabled: bool = True
    voice_vad_silence_threshold_dbfs: float = -40.0
    voice_vad_frame_ms: int = 30
    voice_vad_padding_ms: int = 150
    # Security bound for decoding a compressed (webm/opus) upload before VAD:
    # Opus compresses so well that a file well under `voice_max_audio_mb` can
    # still decode to a wildly disproportionate PCM duration/size (a
    # decompression-bomb shape), so decoding is capped by BOTH a wall-clock
    # timeout (a corrupt/adversarial stream that stalls the decoder) and a
    # maximum decoded duration (a stream that decodes fine but keeps
    # producing frames far past any plausible voice question) -- either one
    # tripping aborts the decode and fails open (`applicable=False`), the
    # same as an unparseable WAV.
    voice_vad_decode_timeout_seconds: float = 8.0
    voice_vad_max_decode_seconds: float = 180.0
    upload_storage_dir: Path = Path("./storage/uploads")
    knowledge_base_dir: Path = Path("./storage/knowledge_base")
    # Admin Knowledge Base Ingestion Pipeline: separate from
    # `upload_storage_dir` (general per-user chat uploads, owner-scoped and
    # never promoted anywhere) -- this is a temporary staging area for admin
    # documents on their way into `knowledge_base_dir`. A file lives here only
    # between upload and either a successful transfer or a failed/pending
    # indexing outcome.
    kb_staging_dir: Path = Path("./storage/kb_staging")
    # Duplicates detected during ingestion are moved here (never deleted) so
    # the original bytes + filename stay recoverable for an admin to review.
    archive_dir: Path = Path("./storage/archive")
    # Documents that cannot be indexed (corrupt/failed) or whose provenance is
    # unverified (orphaned staging files, `storage/uploads` backfill candidates)
    # are quarantined here for an admin decision -- never auto-indexed into the
    # shared Knowledge Base, and never deleted.
    kb_review_dir: Path = Path("./storage/kb_review")
    # Autonomous KB acquisition is opt-in. Production also requires a real
    # malware scanner; a missing scanner quarantines the job instead of
    # allowing unchecked official bytes into parsing/indexing.
    kb_automation_enabled: bool = False
    kb_automation_interval_minutes: int = 60
    kb_automation_manifest: Path = Path("./config/kb_sources.json")
    kb_automation_max_download_mb: int = 25
    kb_automation_max_attempts: int = 4
    kb_automation_source_refresh_hours: int = 24
    # A chat answer that comes back "out of KB" can queue the question's
    # likely Act for an automatic fetch+verify+index attempt (see
    # `app/services/kb_gap_autofetch.py`). Opt-in for the same reason as
    # `kb_automation_enabled` above: this reaches out to the internet based
    # on live, unauthenticated user input, so an operator must deliberately
    # turn it on rather than have it start firing silently after an upgrade.
    kb_gap_autofetch_enabled: bool = False
    kb_gap_autofetch_interval_minutes: int = 15
    kb_gap_autofetch_max_attempts: int = 3
    # When the strict-RAG path finds nothing `review_status=approved`, this
    # additionally looks (read-only, same query) among `needs_review` chunks
    # for a possibly-relevant excerpt and discloses it -- quoted verbatim,
    # never composed or interpreted by the LLM, with the refusal and an
    # explicit "not verified" warning kept in front of it. Never upgrades
    # anything to `approved`/`verified` and never affects the confident-answer
    # path; see `ChatService._unverified_candidate_excerpt`. Exists so a
    # large, human-review-limited backlog (many States' worth of scraped
    # sources) fails toward "here is an unverified excerpt, confirm it
    # yourself" rather than either a bare refusal or a false "verified"
    # claim -- see the corrected KB audit's Real Gap discussion.
    chat_unverified_disclosure_enabled: bool = True
    # Upper bound on the SECOND retrieval the disclosure above performs after a
    # refusal (embedding + ANN/BM25 over the `needs_review` pool). It is a
    # bonus on top of an already-decided refusal, so it must never be allowed
    # to hold the response for tens of seconds; on expiry the refusal is sent
    # without the excerpt and `refusal_disclosure_timed_out` is reported in
    # `stage_timings_ms`.
    chat_unverified_disclosure_timeout_seconds: float = 4.0
    # Controlled General Knowledge (GK) fallback (`app.core.gk_fallback`):
    # when the strict-RAG guardrail finds zero verified KB chunks, this lets
    # the LLM answer from general legal knowledge instead of the bare
    # refusal -- clearly labeled, disclaimed, never for a question asking
    # for a specific provision or the current/latest law, and discarded
    # outright if the model's answer still contains a citation-shaped
    # fragment or a self-rated LOW confidence. Opt-in and off by default for
    # the same reason `kb_gap_autofetch_enabled` is: this is new,
    # user-visible behavior on live, unauthenticated input, and an operator
    # must deliberately turn it on rather than have it change existing
    # refusal responses after an upgrade.
    general_knowledge_fallback_enabled: bool = True
    # Optional comma-separated adapter names for a controlled rollout. Empty
    # means every registered adapter; unknown names fail startup construction.
    kb_automation_adapter_allowlist: str = ""
    # Keeps the ~80-Act official-source registry (`kb_official_source_sync.
    # SOURCES`) current without an operator having to remember to re-run
    # `scripts/sync_official_kb_sources.py` -- confirmed live 2026-09-22: the
    # registry had gone stale for 4 days with nobody noticing, because nothing
    # was checking it automatically. Enabled by default, unlike
    # `kb_automation_enabled`/`kb_gap_autofetch_enabled` above: it never acts
    # on live/untrusted input, only re-checks a small, fixed, admin-reviewed
    # list of official .gov.in/.nic.in URLs, and every newly-indexed source
    # still lands `needs_review` like every other path in this file.
    official_source_sync_enabled: bool = True
    official_source_sync_interval_hours: int = 24
    # Runs `kb_machine_verification.MachinePolicy` checks (BNS/BSA/Contract
    # Act/RTI/CPC, ...) periodically. Safe to enable by default for the SAME
    # reason `official_source_sync_enabled` is: the fail-closed byte-hash +
    # identity/applicability/commencement evidence bar is what does the
    # "reviewing" here, not a person clicking a button -- see `_review_
    # reasons` in `app/rag/kb_jurisdiction.py`. It can only ever raise a
    # document to `machine_verified`, never to plain `verified` (that
    # remains exclusively a human action -- `_resolve_verification`'s Rule
    # 3), and it already skips anything already human-`verified` (see
    # `MachineVerificationService.verify`'s guard, added 2026-09-22 after
    # this scheduler's manual predecessor was found overwriting one).
    # Extending coverage to a NEW Act still requires a human to source and
    # confirm the official commencement-notification URL -- this only
    # automates RE-checking Acts a human has already set up a policy for.
    kb_machine_verification_enabled: bool = True
    kb_machine_verification_interval_hours: int = 24
    # Phase-6 release scope. Expand this list in controlled batches; readiness
    # is evaluated against these jurisdictions rather than claiming all-India
    # readiness before the nationwide corpus exists.
    kb_production_required_jurisdictions: str = "UP,DL,MH,GA,DH"
    kb_release_evaluation_max_age_hours: int = 168
    kb_release_min_evaluation_score: float = 0.95
    kb_review_sla_hours: int = 72
    kb_canary_recheck_hours: int = 24
    kb_malware_scan_command: str = "clamscan"
    # When set, uploads are scanned by a `clamd` daemon over TCP (INSTREAM)
    # instead of spawning `clamscan` per file. Required in practice for
    # production: `clamscan` takes tens of seconds per file.
    kb_clamd_host: str = ""
    kb_clamd_port: int = Field(default=3310, ge=1, le=65535)
    kb_malware_scan_timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    # Operational output (reconciliation manifests). Under `storage/`, which is
    # gitignored in full -- these manifests record real filenames and hashes.
    operations_output_dir: Path = Path("./storage/operations")
    session_ttl_seconds: int = 86_400
    rate_limit_per_minute: int = 60
    # POST /chat, /chat/stream and /summarize can each spend an LLM call, so they
    # draw on this tighter per-client budget IN ADDITION to the general one above.
    expensive_rate_limit_per_minute: int = Field(default=30, ge=1)
    # Per-account daily product quotas. Zero disables a quota. These are
    # separate from the IP/minute abuse limiter and are shared by all API
    # workers through Redis.
    chat_daily_limit_per_user: int = Field(default=10, ge=0)
    draft_daily_limit_per_user: int = Field(default=2, ge=0)
    # App-wide ceiling on model tokens per UTC day (input + output, all users,
    # all workers; see `app/llm/token_budget.py`). 0 disables metering and is
    # refused in production.
    llm_daily_token_budget: int = Field(default=0, ge=0)
    # Upload-job status polling (`GET /upload/jobs/{id}`) has its own, larger
    # budget. A client polling once a second would otherwise spend the whole
    # general allowance on progress checks and get its chat requests refused.
    job_poll_rate_limit_per_minute: int = Field(default=300, ge=1)
    # Largest accepted non-multipart request body (JSON chat / draft / search).
    # Multipart uploads are bounded by `max_upload_mb` instead.
    max_request_body_bytes: int = Field(default=4 * 1024 * 1024, ge=1024)
    # Empty by default -- `RateLimitMiddleware` then keys strictly on the TCP
    # peer address, which is correct for a directly-exposed API but collapses
    # every real client onto one bucket behind a reverse proxy/load balancer
    # (the peer is always the proxy). Set to the proxy's/LB's own IP(s) to
    # make the middleware trust *that* peer's `X-Forwarded-For` header for
    # the real client IP -- never trust it from an unlisted peer, since any
    # client can otherwise forge the header to bypass or smear rate limits.
    trusted_proxy_ips: list[str] = Field(default_factory=list)
    log_level: str = "INFO"
    sentry_dsn: str = ""
    # 0.0 = error reporting only. Raise deliberately; tracing volume costs money.
    sentry_traces_sample_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    otel_exporter_otlp_endpoint: str = ""
    secrets_encryption_key: str = ""
    background_job_poll_seconds: int = 1
    backup_dir: Path = Path("./storage/backups")
    # Persisted retrieval-index caches. Configurable (not cwd-relative
    # constants) so a second instance or test run cannot share and overwrite
    # the production cache files.
    local_ann_cache_dir: Path = Path("./storage/local_ann_index")
    # Diagnostics: sample event-loop scheduling lag (see app/observability/loop_lag.py).
    loop_lag_monitor_enabled: bool = False
    # A KB-generation bump makes one request run the blocking BM25 refresh AND
    # start the (CPU/GIL-heavy, 30-100s) ANN background rebuild. Measured: run
    # together, the BM25 refresh blocks requests 10-20s instead of ~4s. The ANN
    # rebuild therefore waits for BM25 to reach the same generation, at most
    # this long (then proceeds regardless, so a stuck BM25 can't starve ANN).
    local_ann_rebuild_wait_for_bm25_seconds: float = 90.0
    # OpenMP threads the ANN rebuild's HNSW add may use. The rebuild runs inside
    # the serving process. Dev-machine A/B (12 cores, 4 cycles per arm): capping
    # at 4 lowered per-cycle request p95 from 15.5-17.4s to 5.5-7.7s when set by
    # the harness, but only to 7.9-16.1s when applied by this code, and it makes
    # the HNSW phase ~30% slower, so it is OFF by default pending validation on
    # the target hardware. -1 = leave FAISS's default; 0 = auto (one third of
    # the cores, minimum 1); N > 0 = exactly N.
    local_ann_rebuild_threads: int = -1
    # Batch ingestion bumps `kb-generation` once PER DOCUMENT, and the rebuild
    # scheduler is single-flight but restarts as soon as the previous rebuild
    # ends, so a long burst kept a 50-100s CPU/GIL-heavy rebuild running
    # continuously. The rebuild now starts only after the generation has been
    # stable for this many seconds, but never defers longer than the max.
    # 0 disables the quiet period. BM25 refresh is NOT debounced (it stays
    # blocking and exact); the ANN index is already served stale-while-
    # rebuilding by design and new chunks are added to it incrementally.
    local_ann_rebuild_quiet_seconds: float = 10.0
    # Persistence of the ANN index (see `LocalAnnIndex._write_snapshot`).
    # Snapshots kept on disk (the published one plus fallbacks), minimum gap
    # between fire-and-forget writes, and whether to CRC-verify files on load.
    local_ann_keep_snapshots: int = 2
    # True: an ingestion/removal hook returns only after its change is durable (default,
    # the long-standing contract). False: deferred + coalesced writes (faster ingestion;
    # a crash can lose up to one write interval of incremental changes).
    local_ann_persist_wait: bool = True
    local_ann_persist_min_interval_seconds: float = 5.0
    local_ann_verify_crc_on_load: bool = True
    local_ann_rebuild_max_defer_seconds: float = 90.0
    loop_lag_warn_ms: float = 250.0
    # What a token-revocation check does when Redis cannot be reached. None =
    # decide by environment: fail CLOSED (503) in production/staging, open in
    # development/test. A revoked (logged-out/stolen) token must not be accepted
    # just because the revocation list is unreachable.
    token_revocation_fail_closed: bool | None = None
    # Per-account brute-force protection: after this many consecutive failed
    # logins for one email, further attempts get 429 until the window passes.
    login_max_failures: int = Field(default=5, ge=1, le=100)
    login_lockout_seconds: int = Field(default=900, ge=1, le=86400)
    bm25_cache_path: Path = Path("./storage/bm25_index/index.pkl")
    # Part 58 "Answer Quality Audit" issue 25: how long the two analytics
    # collections that carry user message text (`query_logs`, `intent_events`)
    # are kept. Both are unbounded by construction -- they exist to be queried
    # across sessions -- so without a retention bound a drafting-heavy
    # deployment accumulates chat transcripts indefinitely. Redaction
    # (`app/utils/pii.py`) already strips identifiers from what goes in;
    # this bounds how long even the redacted record survives.
    #
    # Defaults to 0 = "keep forever", so an existing deployment's behaviour is
    # unchanged until an operator sets a policy. Applied at startup as a
    # MongoDB TTL index (see `ensure_retention_indexes`), so expiry happens in
    # the database rather than needing a sweeper process.
    analytics_retention_days: int = 0

    # --- E-Notarization ---------------------------------------------------
    # Names a provider registered in `app/notarization/esign/registry.py`.
    # "manual" (the default) applies NO electronic signature and says so; it
    # never reports a signature that did not happen.
    esign_provider: str = "manual"
    # Minutes an e-sign session stays valid before it is treated as expired.
    esign_session_ttl_minutes: int = 60
    # Seconds a signed notary approve/reject/revoke action token stays valid.
    # Short by design: it is minted only after a fresh re-authentication.
    notary_action_token_ttl_seconds: int = 300
    # Per-IP ceilings for the two abusable notarization flows, per minute.
    # The public verification endpoint is unauthenticated and enumerable in
    # principle, so it is limited independently of the global API limit.
    verification_rate_limit_per_minute: int = 30
    signing_rate_limit_per_minute: int = 10
    # Public base URL a notarized document's QR code points at.
    verification_base_url: str = "http://localhost:8000"

    draft_output_dir: Path = Path("./storage/drafts")
    draft_max_facts_chars: int = 6000
    # Optional provider/model dedicated to legal drafting. A lightweight chat
    # model may be adequate for Q&A yet repeatedly leave Tamil/Telugu contract
    # clauses in English. Keeping this separate avoids raising the cost of
    # every ordinary chat turn. Examples: "gemini:gemini-3.6-flash", "openai".
    draft_llm_provider: str = ""
    # Wall-clock ceiling for ONE draft generation, across the first drafting
    # call and every expansion pass after it (`LegalDraftEngine
    # ._render_sections`). Nothing bounded that total before: with
    # `llm_timeout` at 120s, three sequential calls -- each retried up to
    # `llm_max_retry_attempts` times by `ResilientLLMProvider` -- could keep a
    # single `POST /chat` running for many minutes. Held below the client
    # timeout so the request returns a real (if shorter) draft instead of
    # being cut off. Expansion is what gets sacrificed -- the first, complete
    # draft is always kept.
    draft_generation_budget_seconds: int = 100
    # Per-CALL ceiling for the drafting model, separate from `llm_timeout`
    # (which is sized for chat: `.env` runs it at 8s, i.e. a ~5s Gemini read
    # timeout). A full agreement is thousands of tokens and routinely needs
    # 20-60s; at the chat timeout every draft hit ReadTimeout and fell back to
    # the bare deterministic skeleton. Still bounded by the ambient
    # `draft_generation_budget_seconds` deadline.
    draft_llm_timeout_seconds: int = 60
    # Grounds draft generation in the ACTUAL text of the Acts/sections a
    # template hints at (`applicable_acts_hint`/`applicable_sections_hint`),
    # retrieved from the same shared Knowledge Base chat retrieval already
    # uses, instead of the model drafting from the hint names alone plus its
    # own parametric knowledge -- the gap that made a hallucinated or
    # substituted section number possible in the first place (see
    # `citation_audit.py`, which only catches that failure after the fact).
    # Advisory/best-effort: retrieval failing or timing out never blocks
    # drafting, it just falls back to hints-only, exactly as before this
    # existed.
    draft_legal_context_enabled: bool = True
    draft_legal_context_top_k: int = Field(default=3, ge=1, le=10)
    draft_legal_context_max_chars: int = Field(default=2500, ge=0)
    draft_legal_context_timeout_seconds: int = Field(default=12, ge=1, le=60)
    # "CONFIDENTIAL" doesn't fit a document meant to be signed and handed to a
    # landlord/tenant/police station/court -- it reads as an internal-document
    # label, not a legal-drafting-aid marker, and looked especially out of
    # place stamped across the signature block. "DRAFT" says what's actually
    # true (this hasn't been reviewed by an advocate yet, matching the
    # disclaimer already appended to every export) and is the conventional
    # watermark word for a document pending review/signature.
    draft_watermark_text: str = "DRAFT"
    draft_watermark_image_path: str = ""
    draft_signature_image_path: str = ""
    draft_signing_certificate_path: str = ""
    draft_signing_key_path: str = ""
    draft_signing_key_passphrase: str = ""
    draft_signing_reason: str = "Legal draft approval"
    # Characters of document text handed to the model in ONE call. This is a
    # per-call budget, not a cap on how much of a document is read: a longer
    # document is split into page-aware segments of at most this size and every
    # segment is analysed (`document_analysis_pipeline`).
    document_analysis_max_chars: int = 30_000
    # Hard ceiling on segments per document, so one enormous upload cannot burn
    # unbounded model calls. Pages beyond it are NOT silently dropped: they are
    # reported as unanalysed in the response's `limitations`/`coverage`.
    document_analysis_max_segments: int = Field(default=40, ge=1, le=500)
    document_analysis_concurrency: int = Field(default=3, ge=1, le=10)
    document_analysis_segment_retries: int = Field(default=1, ge=0, le=3)
    # Per-CALL ceiling for the document-analysis/Q&A model, separate from the
    # chat-sized `llm_timeout` (see `draft_llm_timeout_seconds` for why).
    document_llm_timeout_seconds: int = Field(default=60, ge=5, le=300)
    # What to do with text in an uploaded document that looks like an
    # instruction to the model. "flag" (default) keeps the legal text intact,
    # fences it as untrusted data and discloses the page; "exclude" drops just
    # that passage and discloses the exclusion; "reject" refuses the whole
    # document (the pre-2026-10 behaviour).
    document_injection_policy: Literal["flag", "exclude", "reject"] = "flag"
    document_analysis_cache_enabled: bool = True
    document_analysis_cache_ttl_seconds: int = Field(default=7 * 24 * 3600, ge=60)
    # Retention. Uploads with no signed-in owner (anonymous/session-only) are
    # temporary and expire after `session_upload_retention_hours`. Documents
    # owned by a signed-in user are persistent by default (0 = keep until the
    # user deletes them); set `user_upload_retention_days` to impose a limit.
    document_retention_enabled: bool = True
    session_upload_retention_hours: int = Field(default=24, ge=1)
    user_upload_retention_days: int = Field(default=0, ge=0)
    document_cleanup_interval_minutes: int = Field(default=30, ge=1)
    # How long a failed/cancelled upload job (and its staged file) is kept so
    # it can be retried, before the sweeper removes both.
    upload_job_retention_hours: int = Field(default=2, ge=1)
    # Documents indexed at the same time. Indexing is CPU and memory heavy
    # (OCR, embeddings); extra jobs wait their turn as "queued".
    document_index_concurrency: int = Field(default=2, ge=1, le=8)
    # How many times one failed upload job may be retried.
    upload_job_max_attempts: int = Field(default=3, ge=1, le=10)
    # OCR reliability. Tesseract (local) runs first on scanned pages; only pages
    # whose estimated quality is below `ocr_min_confidence` go to vision OCR.
    ocr_preprocess_enabled: bool = True
    ocr_selective_vision: bool = True
    # Whether page images may be sent to the external vision provider at all.
    # Set to false for a deployment whose data-handling policy forbids it: low
    # confidence pages are then kept, flagged, and never sent out.
    ocr_external_vision_allowed: bool = True
    # Full path to the Tesseract executable when it is not on PATH.
    tesseract_cmd: str = ""
    # Pages OCR'd locally per scanned document. Only pages that come out weak go
    # to vision OCR, and those are bounded separately by `handwriting_ocr_max_pages`.
    ocr_max_pages: int = Field(default=100, ge=1, le=500)
    # Attempts per page against the vision provider (429/5xx and transport
    # errors are retried with backoff, honouring Retry-After).
    handwriting_ocr_max_attempts: int = Field(default=3, ge=1, le=6)
    ocr_vision_concurrency: int = Field(default=3, ge=1, le=8)
    # Share of a scanned PDF's pages that may fail OCR before the upload is
    # rejected outright instead of indexed partially with disclosed gaps.
    ocr_max_failed_page_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    pdf_unicode_font_path: str = ""
    # Part 57 "Drafting Lifecycle Redesign": per-script-family overrides,
    # keyed by the internal script family name used in
    # `app/drafting/export.py` (e.g. "ol_chiki", "meetei_mayek",
    # "perso_arabic") -- lets an operator drop in Noto Sans Ol Chiki/Meetei
    # Mayek or Noto Nastaliq Urdu without any code change, unlike
    # `pdf_unicode_font_path` above (a single global override). Set via a
    # JSON object env var, e.g.
    # PDF_SCRIPT_FONT_PATHS='{"ol_chiki": "/fonts/NotoSansOlChiki-Regular.ttf"}'.
    pdf_script_font_paths: dict[str, str] = Field(default_factory=dict)
    # Part 53 "PDF Hindi Rendering + Professional Layout Audit": on Windows,
    # WeasyPrint's native GTK3 dependencies (Pango/Cairo/GDK-Pixbuf/
    # fontconfig) must be discoverable via `os.add_dll_directory()`, not just
    # `PATH` -- Python 3.8+'s safer default DLL search on Windows no longer
    # searches `PATH` to resolve a loaded DLL's OWN transitive dependencies.
    # Only needed on Windows; a Linux/Docker deployment installs these as
    # regular shared libraries via the system package manager instead, where
    # the dynamic linker's normal search path already covers this. Blank by
    # default (no directory added) so a host without GTK3 installed at all
    # still gets WeasyPrint's own clear "could not import external
    # libraries" error rather than a confusing path-not-found from this
    # setting pointing nowhere.
    gtk_runtime_bin_path: str = ""

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def voice_max_audio_bytes(self) -> int:
        return self.voice_max_audio_mb * 1024 * 1024

    def llm_fallback_provider_list(self) -> list[str]:
        """`llm_fallback_providers` parsed into ordered, lowercased names.

        Blank entries and duplicates are dropped so a stray trailing comma or
        a repeated name in the env var can't produce an empty provider name or
        a pointlessly retried provider.
        """
        seen: set[str] = set()
        ordered: list[str] = []
        for raw in (self.llm_fallback_providers or "").split(","):
            name = raw.strip().lower()
            if name and name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered

    def __init__(self, **data: Any) -> None:
        """`**data: Any`, not `**data: object`: these are field VALUES forwarded
        to `BaseSettings.__init__`, whose signature declares each settings key
        with its own type. `object` made every one of them a mismatch (11 errors
        for one call) while checking nothing -- the real validation is pydantic's
        own, at runtime, against the field declarations above.
        """
        if BaseSettings is BaseModel:
            data = self._env_overrides() | data
        super().__init__(**data)
        self._validate_security()
        self._validate_budgets()
        self._validate_retrieval_backend()

    def _validate_budgets(self) -> None:
        """Keep the server deadline safely inside the caller's timeout.

        A bad deployment override must fail at startup instead of silently
        recreating the failure where Streamlit disconnects while `/chat` is
        still spending time on provider retries.
        """
        if self.chat_request_budget_seconds <= 0:
            raise RuntimeError("CHAT_REQUEST_BUDGET_SECONDS must be greater than zero.")
        if self.client_request_timeout_seconds <= 0:
            raise RuntimeError("CLIENT_REQUEST_TIMEOUT_SECONDS must be greater than zero.")
        if self.chat_request_budget_seconds > self.client_request_timeout_seconds - 5:
            raise RuntimeError(
                "CHAT_REQUEST_BUDGET_SECONDS must be at least 5 seconds below "
                "CLIENT_REQUEST_TIMEOUT_SECONDS so the API can return a graceful response."
            )

    def _validate_retrieval_backend(self) -> None:
        """QA session 2026-09-24 ("BUG-101"): live-confirmed that
        `vector_search_backend="local"` -- `MongoVectorStore._local_cosine_leg`,
        a full unindexed scan of up to `local_vector_scan_limit` (20,000)
        candidate documents including their full embedding vectors, scored in
        a worker thread -- collapses under even light concurrency (6
        simultaneous `/chat` calls measured at 100-197s each, with the BM25/
        Redis leg and long-term-memory Postgres writes timing out alongside
        it; see `CONCURRENCY_BUG_EVIDENCE_6way.log`). It exists as a
        degrade-gracefully fallback for local/community MongoDB during
        development (no Atlas Search index available), not as a production
        retrieval path -- the real fix is `vector_search_backend="atlas"`
        (`MongoVectorStore._atlas_vector_leg`, confirmed correct end-to-end
        against a genuine `$vectorSearch` engine via
        `scripts/_atlas_readiness_verification_20260923.py`: ~10ms per query
        vs. the local leg's 100,000+ms under the same load).

        Mirrors `_validate_security`'s pattern exactly: development/test stay
        unvalidated so local workflows keep working unchanged; production/
        staging refuse to start on the slow, concurrency-fragile fallback
        rather than silently shipping it.
        """
        if self.environment not in ("production", "staging"):
            return
        if self.vector_search_backend != "atlas":
            raise RuntimeError(
                f"Refusing to start with environment={self.environment!r}: "
                f"VECTOR_SEARCH_BACKEND={self.vector_search_backend!r}, not 'atlas'. "
                "The local vector-scan fallback is a development convenience, not a "
                "production retrieval path -- it collapses under light concurrent load "
                "(verified: 100+ second retrieval latency, BM25/Redis timeouts, and "
                "failed long-term-memory writes at just 6 concurrent requests). Configure "
                "a real Atlas Search vector index (see scripts/create_indexes.py and "
                "docs/PRODUCTION_DEPLOYMENT_CHECKLIST.md) and set VECTOR_SEARCH_BACKEND=atlas "
                "before starting in this environment."
            )

    def _validate_security(self) -> None:
        """Phase 1 security hardening: refuses to start a production/staging
        process with a missing, placeholder, or too-short JWT_SECRET_KEY --
        a weak secret lets anyone forge access/refresh tokens for any role.
        Development/test are left unvalidated so local workflows and the
        existing test suite keep working unchanged (backward compatible).
        """
        if self.website_auth_secret and (
            len(self.website_auth_secret) < 32 or self.website_auth_secret == self.jwt_secret_key
        ):
            raise RuntimeError(
                "WEBSITE_AUTH_SECRET must be at least 32 characters and distinct from JWT_SECRET_KEY."
            )
        if not self.local_auth_enabled and not self.website_auth_secret:
            raise RuntimeError("Disabling local login requires WEBSITE_AUTH_SECRET.")
        if self.environment not in ("production", "staging"):
            return
        if (
            self.jwt_secret_key.strip().lower() in _INSECURE_JWT_SECRETS
            or len(self.jwt_secret_key) < _MIN_JWT_SECRET_LENGTH
        ):
            raise RuntimeError(
                f"Refusing to start with environment={self.environment!r}: JWT_SECRET_KEY is missing, "
                f"a known placeholder, or shorter than {_MIN_JWT_SECRET_LENGTH} characters. Set a strong, "
                'unique JWT_SECRET_KEY (e.g. `python -c "import secrets; print(secrets.token_urlsafe(48))"`) '
                "via the environment or .env before starting in this environment."
            )
        if (
            len(self.secrets_encryption_key.strip()) < 32
            or self.secrets_encryption_key.strip().lower() in _INSECURE_JWT_SECRETS
        ):
            raise RuntimeError(
                "Refusing to start production/staging without SECRETS_ENCRYPTION_KEY of at least 32 characters. "
                "Load it from a deployment secret manager; never commit it to .env or source control."
            )
        if any("*" in str(origin) for origin in self.api_cors_origins):
            raise RuntimeError(
                "Production/staging CORS origins must be explicit; wildcards are forbidden."
            )
        if self.environment == "production":
            if not self.require_authentication:
                raise RuntimeError(
                    "Refusing to start production with REQUIRE_AUTHENTICATION=false; per-account "
                    "quotas and data isolation depend on a verified identity."
                )
            if self.llm_daily_token_budget <= 0:
                raise RuntimeError(
                    "Refusing to start production without a positive LLM_DAILY_TOKEN_BUDGET."
                )
            insecure = [
                str(origin)
                for origin in self.api_cors_origins
                if not str(origin).lower().startswith("https://")
            ]
            if insecure:
                raise RuntimeError(
                    "Refusing to start production with non-HTTPS CORS origins "
                    f"({', '.join(insecure)}); credentials are allowed cross-origin, so every "
                    "allowed origin must be an https:// origin."
                )
            if "@" not in self.mongodb_uri.split("://", 1)[-1].split("/", 1)[0]:
                raise RuntimeError(
                    "Refusing to start production with a MongoDB URI that carries no credentials "
                    "(MONGODB_URI must authenticate; an open database holds the legal KB and user data)."
                )
            if self.rate_limit_per_minute <= 0:
                raise RuntimeError("Refusing to start production with rate limiting disabled.")

    @property
    def ownerless_records_fail_closed(self) -> bool:
        """Whether a stored record with no established account owner is
        inaccessible (rather than open to whoever knows its id)."""
        return self.environment in ("production", "staging")

    @property
    def testing_frontend_enabled(self) -> bool:
        if self.testing_frontend_mode != "auto":
            return self.testing_frontend_mode == "on"
        return self.environment in {"development", "test"}

    @property
    def api_docs_enabled(self) -> bool:
        if self.api_docs_mode != "auto":
            return self.api_docs_mode == "on"
        return self.environment not in ("production", "staging")

    def _env_overrides(self) -> dict[str, object]:
        overrides: dict[str, object] = {}
        for field_name in self.model_fields:
            env_name = field_name.upper()
            if env_name not in os.environ:
                continue
            value: object = os.environ[env_name]
            if field_name == "api_cors_origins":
                value = json.loads(str(value))
            elif field_name in {
                "api_port",
                "access_token_expire_minutes",
                "refresh_token_expire_days",
                "max_upload_mb",
                "session_ttl_seconds",
                "rate_limit_per_minute",
                "indexing_batch_size",
                "job_poll_rate_limit_per_minute",
                "embedding_dimensions",
                "claude_max_tokens",
                "draft_max_facts_chars",
                "draft_generation_budget_seconds",
                "draft_llm_timeout_seconds",
                "draft_legal_context_top_k",
                "draft_legal_context_max_chars",
                "draft_legal_context_timeout_seconds",
                "document_analysis_max_chars",
                "document_analysis_max_segments",
                "document_analysis_concurrency",
                "document_analysis_segment_retries",
                "document_llm_timeout_seconds",
                "document_analysis_cache_ttl_seconds",
                "session_upload_retention_hours",
                "user_upload_retention_days",
                "document_cleanup_interval_minutes",
                "upload_job_retention_hours",
                "document_index_concurrency",
                "upload_job_max_attempts",
                "ocr_vision_concurrency",
                "ocr_max_pages",
                "handwriting_ocr_max_attempts",
                "llm_timeout",
                "llm_max_retry_attempts",
                "client_request_timeout_seconds",
                "chat_request_budget_seconds",
                "llm_max_tokens",
                "top_k",
                "retrieval_rrf_k",
                "analytics_retention_days",
                "background_job_poll_seconds",
                "chat_daily_limit_per_user",
                "draft_daily_limit_per_user",
                "llm_daily_token_budget",
            }:
                value = int(str(value))
            elif field_name in {
                "min_ocr_quality_score",
                "min_metadata_quality_score",
                "temperature",
                "top_p",
                "conversation_intent_llm_min_confidence",
                "llm_retry_backoff_seconds",
                "ocr_min_confidence",
                "ocr_max_failed_page_ratio",
            }:
                value = float(str(value))
            elif field_name in {
                "ocr_enabled",
                "retrieval_debug",
                "conversation_intent_llm_enabled",
                "ocr_low_confidence_gemini_fallback",
                "draft_legal_context_enabled",
                "document_analysis_cache_enabled",
                "document_retention_enabled",
                "ocr_preprocess_enabled",
                "ocr_selective_vision",
                "ocr_external_vision_allowed",
            }:
                value = str(value).strip().lower() in {"1", "true", "yes", "on"}
            overrides[field_name] = value
        return overrides


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
