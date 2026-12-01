# Provider rate limits, retries and degraded mode

## Behaviour

`ResilientLLMProvider` (`app/llm/resilient.py`) wraps the primary provider plus
the ordered fallbacks (`LLM_FALLBACK_PROVIDERS`). Primitives live in
`app/llm/resilience.py`.

| Condition | `error_kind` | Behaviour |
|---|---|---|
| HTTP 429 with `Retry-After` ≤ 3 s | `rate_limit` | wait at least that long (+ jitter), retry once in place |
| 429 with longer / no hint | `rate_limit` | no in-place retry; provider goes on **cooldown** (hint, else 15 s); fail over |
| Timeout, 5xx, empty/"reasoning-only" reply | `timeout` / `http_error` / `invalid_response` | up to `max_attempts` (primary) with full-jitter exponential backoff (cap 8 s); 1 try per fallback |
| 401/403/404, missing key | `auth` / `not_found` / `not_configured` | never retried; 5-minute cooldown; fail over |
| Request deadline nearly spent | `deadline_exhausted` | no new attempt, no backoff sleep (`app/llm/deadline.py`); says nothing about provider health |
| Provider on cooldown | – | skipped **without a network call**; after the cooldown exactly **one** probe request is let through (half-open) |

Three consecutive transient failures open a provider's breaker for 20 s.
`Retry-After` is clamped to 300 s. Retries are bounded by attempts *and* by the
request-wide deadline, so a request can never wait out a long hint.

When every provider is unavailable the chat layer degrades to the deterministic
**extractive answer** (`ChatService._extractive_kb_answer`): it quotes only the
retrieved, active+approved+verified chunks, keeps their citations, starts the
quote at the requested First-Schedule row / form, and never states a
conclusion. If the retrieved evidence is not strong enough
(`_has_strong_grounding`), it refuses with the standard "no verified context"
message. Degraded answers are cached ≤ 300 s.

## What users and logs see

* Users: a neutral line ("a full explanation could not be generated right now,
  so the verified source text … is shown directly"). No provider name, status
  code, URL or key is ever placed in a response.
* Logs/metrics (internal): `chat_degraded_mode mode=extractive_fallback cause=<kind>`,
  `llm_provider_skipped_cooldown`, `llm_provider_failed_over`; counters
  `llm.error.<kind>`, `llm.rate_limited`, `llm.retries`, `llm.provider_skipped_cooldown`,
  `llm.served_by_fallback_provider`, `llm.all_providers_failed`,
  `chat_extractive_fallback[_<kind>]`; gauge `llm_breaker_state_<provider>`
  (0 closed, 1 half-open, 2 open); `/health` → `provider_breakers`, `degraded_reasons`.
* All logged error text passes through `sanitize_error_text` (API keys, bearer
  tokens, `?key=` parameters) and a global structlog redaction processor.

## Credential handling

Gemini's key is sent as the `x-goog-api-key` **header**, not `?key=` — the URL
therefore never contains the secret, so it cannot leak through exception
messages, proxy/access logs or error trackers. `/health` probes the provider at
most once per 30 s so monitoring does not consume the rate limit.

## Configuration worth reviewing for production

* `LLM_TIMEOUT` — the local `.env` uses 15 s, which gives Gemini a 10 s *read*
  timeout; long First-Schedule/Act contexts exceeded it in testing and fell to
  the extractive path. Production should allow ≥ 45 s unless the latency target
  forbids it (the request deadline still bounds the total).
* `LLM_FALLBACK_PROVIDERS` — use a fallback with its **own** quota; a fallback on
  the same free tier fails together with the primary (observed: OpenRouter 429).

## Tests

`tests/test_llm_rate_limit_resilience.py` (32): 429 + Retry-After (short, long,
missing, HTTP-date), timeout, 503, empty response, exhausted retry budget (calls
bounded at 3 + 1), auth error cooldown, skip-while-cooling, recovery after the
cooldown, all-providers-cooling (zero calls), 50-way concurrent burst (1 primary
call), single half-open probe under concurrency, deadline budget, secret
non-leakage, bounded metric kinds, header-only Gemini key, `Retry-After` parsing
for Gemini and OpenAI-compatible providers.
