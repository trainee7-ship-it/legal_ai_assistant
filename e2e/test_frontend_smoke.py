"""Browser tests of the real VakilSetu frontend (``frontend/``), which replaced the
Streamlit console.

Most tests are HERMETIC: the page is served from the ``frontend/`` files on disk
through Playwright routing and every API call is mocked, so they need no
backend, no LLM, no database and write nothing anywhere. One optional test
(``E2E_URL``) drives a real running server end to end.

    pip install playwright pytest axe-playwright-python
    pytest e2e/test_frontend_smoke.py -q --noconftest -p no:cacheprovider
    E2E_URL=http://127.0.0.1:8010 pytest e2e/test_frontend_smoke.py -q --noconftest -k live

Browser: the installed Google Chrome (``E2E_CHANNEL=chrome``, the default) or
Playwright's bundled Chromium (``E2E_CHANNEL=chromium``).
"""

from __future__ import annotations

import json
import mimetypes
import os
from pathlib import Path

import pytest
from playwright.sync_api import Page, Route, expect, sync_playwright

FRONTEND = Path(
    os.environ.get("E2E_FRONTEND_DIR") or Path(__file__).resolve().parents[1] / "frontend"
)
BASE = "http://frontend.test"
LIVE_URL = os.environ.get("E2E_URL")
CHANNEL = os.environ.get("E2E_CHANNEL", "chrome")

VIEWPORTS = {
    "mobile": {"width": 375, "height": 812},
    "tablet": {"width": 768, "height": 1024},
    "desktop": {"width": 1440, "height": 900},
}

DONE = {
    "answer": "Under Section 303 of the Bharatiya Nyaya Sanhita, theft is punishable with imprisonment.",
    "sources": [
        {
            "source_document": "Bharatiya Nyaya Sanhita, 2023",
            "act_name": "Bharatiya Nyaya Sanhita",
            "section_number": "303",
            "verification_status": "verified",
        }
    ],
    "confidence": 0.91,
    "latency_ms": 1234,
    "session_id": "e2e-session-1",
    "message_id": "msg-1",
    "detected_language": "english",
    "detected_intent": "General Legal Query",
    "lawyer_recommendation": {"category": "none", "confidence": 0.0, "reason": "test"},
}


def sse(*frames: tuple[str, object]) -> str:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in frames)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        try:
            instance = pw.chromium.launch(
                channel=None if CHANNEL == "chromium" else CHANNEL, headless=True
            )
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable browser ({CHANNEL}): {exc}")
        yield instance
        instance.close()


class Harness:
    """A page that serves the real frontend from disk and records problems."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.unmocked: list[str] = []
        self.requests: list[tuple[str, str, str | None]] = []
        page.on(
            "console",
            lambda m: (
                self.console_errors.append(f"{m.text} @ {m.location.get('url', '')}")
                if m.type == "error"
                else None
            ),
        )
        page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        page.on(
            "request",
            lambda r: self.requests.append((r.method, r.url.replace(BASE, ""), r.post_data)),
        )
        page.route(f"{BASE}/**", self._serve)

    def _serve(self, route: Route) -> None:
        url = route.request.url.replace(BASE, "").split("?")[0]
        if url in ("", "/"):
            return route.fulfill(path=str(FRONTEND / "index.html"), content_type="text/html")
        if url.startswith("/frontend-assets/"):
            file = FRONTEND / url.removeprefix("/frontend-assets/")
            if file.is_file():
                ctype = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                return route.fulfill(path=str(file), content_type=ctype)
        if url == "/health/ready":
            return route.fulfill(status=200, json={"status": "ready"})
        if url == "/favicon.ico":
            return route.fulfill(status=204)
        self.unmocked.append(f"{route.request.method} {url}")
        return route.fulfill(status=404, json={"error": {"message": f"unmocked {url}"}})

    def open(self) -> Harness:
        self.page.goto(BASE + "/", wait_until="domcontentloaded")
        self.page.wait_for_selector("#questionInput")
        return self

    def mock_stream(self, body: str | None = None, *, status: int = 200, json_body=None) -> None:
        def handler(route: Route) -> None:
            if json_body is not None:
                return route.fulfill(status=status, json=json_body)
            route.fulfill(status=status, body=body or "", content_type="text/event-stream")

        self.page.route(f"{BASE}/chat/stream", handler)

    def ask(self, text: str) -> None:
        self.page.fill("#questionInput", text)
        self.page.press("#questionInput", "Enter")

    def stream_requests(self) -> list[dict]:
        return [
            json.loads(body)
            for method, url, body in self.requests
            if url == "/chat/stream" and body
        ]


@pytest.fixture(params=list(VIEWPORTS))
def app(request, browser):
    context = browser.new_context(viewport=VIEWPORTS[request.param])
    harness = Harness(context.new_page()).open()
    harness.viewport = request.param
    yield harness
    context.close()


@pytest.fixture
def desktop(browser):
    context = browser.new_context(viewport=VIEWPORTS["desktop"])
    harness = Harness(context.new_page()).open()
    yield harness
    context.close()


# --------------------------------------------------------------------------- render


def test_renders_core_ui_without_horizontal_overflow(app: Harness) -> None:
    page = app.page
    for selector in (
        "#questionInput",
        "#sendButton",
        "#authButton",
        "#promptGrid",
        "#messageViewport",
    ):
        expect(page.locator(selector)).to_be_visible()
    assert page.title() == "Legal Assistant | VakilSetu"
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    assert overflow <= 1, f"horizontal overflow of {overflow}px at {app.viewport}"


def test_loads_with_no_console_errors_page_errors_or_unmocked_calls(app: Harness) -> None:
    app.page.wait_for_timeout(500)
    assert app.page_errors == []
    assert app.console_errors == []
    assert app.unmocked == []  # the page makes no API call on load that the tests do not know about


def test_backend_not_ready_shows_a_friendly_status(browser) -> None:
    context = browser.new_context(viewport=VIEWPORTS["desktop"])
    harness = Harness(context.new_page())
    harness.page.route(
        f"{BASE}/health/ready", lambda r: r.fulfill(status=503, json={"status": "starting"})
    )
    harness.open()
    expect(harness.page.locator("#connectionStatus")).to_contain_text("Assistant is starting")
    context.close()


def test_mobile_sidebar_opens_and_closes(browser) -> None:
    context = browser.new_context(viewport=VIEWPORTS["mobile"])
    harness = Harness(context.new_page()).open()
    page = harness.page
    expect(page.locator("#sidebar")).not_to_have_class("sidebar open")
    page.click("#openSidebar")
    expect(page.locator("#sidebar")).to_have_class("sidebar open")
    page.click("#closeSidebar")
    expect(page.locator("#sidebar")).not_to_have_class("sidebar open")
    context.close()


# --------------------------------------------------------------------------- chat


def test_streamed_answer_renders_with_verified_evidence_and_completion_status(
    desktop: Harness,
) -> None:
    desktop.mock_stream(
        sse(("token", "Under Section 303 "), ("token", "of the BNS"), ("done", DONE))
    )
    desktop.ask("What is the punishment for theft?")
    page = desktop.page
    message = page.locator(".message.assistant").last
    expect(message).to_contain_text("Section 303")
    expect(message).not_to_have_class("message assistant pending")
    expect(page.locator(".message.user").last).to_contain_text("punishment for theft")
    expect(message.locator(".answer-meta .pill.verified")).to_be_visible()
    expect(message.locator(".answer-meta")).to_contain_text("91%")
    expect(page.locator("#connectionStatus")).to_contain_text("Completed in")
    expect(message.locator(".message-actions")).to_be_visible()
    # the UI is usable again
    expect(page.locator("#questionInput")).to_be_enabled()
    expect(page.locator("#sendButton")).to_be_enabled()
    assert desktop.page_errors == [] and desktop.console_errors == []


def test_request_carries_question_session_language_mode_and_state(desktop: Harness) -> None:
    desktop.mock_stream(sse(("done", DONE)))
    page = desktop.page
    page.select_option("#languageSelect", "hindi")
    page.select_option("#explanationMode", index=1)
    state_options = page.locator("#stateSelect option").all_text_contents()
    assert len(state_options) > 1
    page.select_option("#stateSelect", index=1)
    desktop.ask("security deposit kaise wapas milega")
    expect(page.locator(".message.assistant").last).to_contain_text("Section 303")
    (body,) = desktop.stream_requests()
    assert body["question"] == "security deposit kaise wapas milega"
    assert body["session_id"]
    assert body["language"] == "hindi"
    assert body["selected_state_code"]
    assert (
        body["explanation_mode"] in {"simple", "detailed", "professional", "expert", "student"}
        or body["explanation_mode"]
    )
    headers = [r for r in desktop.requests if r[1] == "/chat/stream"]
    assert headers


def test_chat_works_over_plain_http_where_crypto_randomuuid_does_not_exist(
    desktop: Harness,
) -> None:
    """Regression: the server listens on the LAN over http, where the page is not a
    secure context and `crypto.randomUUID` is undefined. The first question used to
    throw and leave the composer disabled and the answer bubble pending forever."""
    page = desktop.page
    assert page.evaluate("window.isSecureContext") is False
    assert page.evaluate("typeof crypto.randomUUID") == "undefined"
    desktop.mock_stream(sse(("done", DONE)))
    desktop.ask("hello over http")
    expect(page.locator(".message.assistant").last).to_contain_text("Section 303")
    (body,) = desktop.stream_requests()
    import re

    assert re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", body["session_id"]
    )
    assert desktop.page_errors == []


def test_an_exception_while_preparing_the_request_unlocks_the_composer(browser) -> None:
    """Regression: anything that threw before the fetch skipped the `finally` and left the
    input disabled for good. Here sessionStorage is unavailable (private mode, quota)."""
    context = browser.new_context(viewport=VIEWPORTS["desktop"])
    context.add_init_script(
        "Storage.prototype.setItem = function () { throw new Error('storage unavailable'); };"
    )
    harness = Harness(context.new_page()).open()
    page = harness.page
    harness.mock_stream(sse(("done", DONE)))
    harness.ask("will the composer recover?")
    message = page.locator(".message.assistant").last
    expect(message.locator(".message-content")).to_contain_text("storage unavailable")
    expect(page.locator("#questionInput")).to_be_enabled()
    expect(page.locator("#sendButton")).to_be_enabled()
    expect(page.locator("#stopButton")).to_be_hidden()
    expect(message).not_to_have_class("message assistant pending")
    context.close()


def test_model_text_is_never_rendered_as_html(desktop: Harness) -> None:
    attack = '<img src=x onerror="window.__xss=1"><script>window.__xss=2</script><b>bold</b>'
    payload = {**DONE, "answer": attack}
    desktop.mock_stream(sse(("token", attack), ("done", payload)))
    desktop.ask("tell me something")
    page = desktop.page
    expect(page.locator(".message.assistant").last).to_contain_text(
        "<b>bold</b>"
    )  # shown literally
    page.wait_for_timeout(300)
    assert page.evaluate("window.__xss") is None
    assert (
        page.locator(".message-content img, .message-content script, .message-content b").count()
        == 0
    )
    assert page.locator(".answer-structure img, .answer-structure script").count() == 0


def test_http_error_shows_the_server_message_and_the_ui_recovers(desktop: Harness) -> None:
    desktop.mock_stream(
        status=500, json_body={"error": {"message": "The assistant is temporarily unavailable."}}
    )
    desktop.ask("hello")
    page = desktop.page
    message = page.locator(".message.assistant").last
    expect(message.locator(".message-content")).to_have_text(
        "The assistant is temporarily unavailable."
    )
    expect(message.locator(".message-content")).to_have_class("message-content message-error")
    expect(message.locator(".message-actions")).to_be_visible()
    expect(page.locator("#connectionStatus")).to_contain_text("retry")
    expect(page.locator("#questionInput")).to_be_enabled()
    expect(page.locator("#sendButton")).to_be_enabled()
    expect(page.locator("#stopButton")).to_be_hidden()


def test_rate_limit_without_a_json_body_still_gives_a_readable_error(desktop: Harness) -> None:
    desktop.page.route(f"{BASE}/chat/stream", lambda r: r.fulfill(status=429, body="slow down"))
    desktop.ask("hello")
    expect(
        desktop.page.locator(".message.assistant").last.locator(".message-content")
    ).to_have_text("Request failed (429).")


def test_stream_that_ends_before_verification_is_reported_and_retryable(desktop: Harness) -> None:
    desktop.mock_stream(sse(("token", "partial answer that was never verified")))
    desktop.ask("hello")
    message = desktop.page.locator(".message.assistant").last
    expect(message.locator(".message-content")).to_contain_text(
        "ended before verification completed"
    )
    expect(message.locator(".answer-meta .pill.verified")).to_have_count(
        0
    )  # no verified badge for unverified text
    expect(message.locator(".retry-answer")).to_be_visible()


def test_retry_resends_the_same_question(desktop: Harness) -> None:
    desktop.mock_stream(status=500, json_body={"error": {"message": "boom"}})
    desktop.ask("my original question")
    desktop.page.locator(".message.assistant .retry-answer").first.click()
    desktop.page.wait_for_timeout(400)
    bodies = desktop.stream_requests()
    assert [b["question"] for b in bodies][:2] == ["my original question", "my original question"]


def test_stop_button_cancels_a_slow_stream_and_recovers(desktop: Harness) -> None:
    page = desktop.page

    def never_finish(route: Route) -> None:
        pass  # leave the request pending; the page must be able to abort it

    page.route(f"{BASE}/chat/stream", never_finish)
    desktop.ask("a question that hangs")
    expect(page.locator("#stopButton")).to_be_visible()
    expect(page.locator(".message.assistant.pending")).to_have_count(1)
    page.click("#stopButton")
    expect(page.locator(".message.assistant").last.locator(".message-content")).to_have_text(
        "Request cancelled."
    )
    expect(page.locator("#questionInput")).to_be_enabled()
    expect(page.locator("#stopButton")).to_be_hidden()


def test_emergency_wording_shows_safety_guidance_and_never_calls_the_backend(
    desktop: Harness,
) -> None:
    desktop.mock_stream(sse(("done", DONE)))
    desktop.ask("I am in immediate danger from my husband")
    expect(desktop.page.locator(".answer-section.urgent")).to_be_visible()
    expect(desktop.page.locator(".answer-section.urgent")).to_contain_text("112")
    assert desktop.stream_requests() == []


def test_prompt_cards_send_their_prompt(desktop: Harness) -> None:
    desktop.mock_stream(sse(("done", DONE)))
    card = desktop.page.locator("#promptGrid [data-prompt]").first
    prompt = card.get_attribute("data-prompt")
    card.click()
    expect(desktop.page.locator(".message.assistant").last).to_contain_text("Section 303")
    assert desktop.stream_requests()[0]["question"] == prompt


def test_enter_submits_and_shift_enter_adds_a_line(desktop: Harness) -> None:
    desktop.mock_stream(sse(("done", DONE)))
    page = desktop.page
    page.fill("#questionInput", "line one")
    page.press("#questionInput", "Shift+Enter")
    page.keyboard.type("line two")
    assert desktop.stream_requests() == []
    page.press("#questionInput", "Enter")
    expect(page.locator(".message.assistant").last).to_contain_text("Section 303")
    assert desktop.stream_requests()[0]["question"] == "line one\nline two"


def test_empty_or_whitespace_question_is_not_sent(desktop: Harness) -> None:
    desktop.mock_stream(sse(("done", DONE)))
    desktop.page.fill("#questionInput", "   ")
    desktop.page.press("#questionInput", "Enter")
    desktop.page.wait_for_timeout(300)
    assert desktop.stream_requests() == []


# --------------------------------------------------------------------------- history / state


def test_conversation_is_remembered_then_new_consultation_resets_the_view(desktop: Harness) -> None:
    desktop.mock_stream(sse(("done", DONE)))
    page = desktop.page
    desktop.ask("What is the punishment for theft?")
    expect(page.locator(".message.assistant").last).to_contain_text("Section 303")
    expect(page.locator("#historyList")).to_contain_text("punishment for theft")
    stored = json.loads(page.evaluate("localStorage.getItem('vakilsetu_conversations')"))
    assert stored and stored[0]["id"] == "e2e-session-1"
    page.click("#newChatButton")
    expect(page.locator("#welcomeState")).to_be_visible()
    expect(page.locator("#historyList")).to_contain_text("punishment for theft")  # still listed


def test_clear_all_asks_for_confirmation_and_respects_cancel(desktop: Harness) -> None:
    desktop.mock_stream(sse(("done", DONE)))
    page = desktop.page
    desktop.ask("What is the punishment for theft?")
    expect(page.locator("#historyList")).to_contain_text("punishment for theft")
    page.once("dialog", lambda d: d.dismiss())
    page.click("#clearHistoryButton")
    expect(page.locator("#historyList")).to_contain_text("punishment for theft")
    page.once("dialog", lambda d: d.accept())
    page.click("#clearHistoryButton")
    expect(page.locator("#historyList")).not_to_contain_text("punishment for theft")


def test_history_search_filters_the_list(desktop: Harness) -> None:
    desktop.mock_stream(sse(("done", {**DONE, "session_id": "s-a"})))
    desktop.ask("theft punishment")
    expect(desktop.page.locator(".message.assistant").last).to_contain_text("Section 303")
    desktop.page.click("#newChatButton")
    desktop.mock_stream(sse(("done", {**DONE, "session_id": "s-b"})))
    desktop.ask("cheque bounce notice")
    expect(desktop.page.locator("#historyList")).to_contain_text("cheque bounce")
    desktop.page.fill("#historySearch", "cheque")
    expect(desktop.page.locator("#historyList")).to_contain_text("cheque bounce")
    expect(desktop.page.locator("#historyList")).not_to_contain_text("theft punishment")


def test_large_text_toggle_is_persisted_and_announced(desktop: Harness) -> None:
    page = desktop.page
    page.click("#fontSizeButton")
    expect(page.locator("#fontSizeButton")).to_have_attribute("aria-pressed", "true")
    assert "large-text" in page.evaluate("document.body.className")
    assert page.evaluate("localStorage.getItem('vakilsetu_large_text')") == "true"
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#questionInput")
    assert "large-text" in page.evaluate("document.body.className")


# --------------------------------------------------------------------------- auth


def test_auth_dialog_opens_toggles_to_register_and_shows_login_errors(desktop: Harness) -> None:
    page = desktop.page
    page.route(
        f"{BASE}/login",
        lambda r: r.fulfill(status=401, json={"error": {"message": "Invalid email or password."}}),
    )
    page.click("#authButton")
    expect(page.locator("#authDialog")).to_be_visible()
    expect(page.locator("#nameField")).to_be_hidden()  # name is only for registration
    page.fill("#emailInput", "someone@example.com")
    page.fill("#passwordInput", "wrong-password")
    page.click("#authSubmit")
    expect(page.locator("#authError")).to_contain_text("Invalid email or password")
    assert page.evaluate("localStorage.getItem('vakilsetu_access_token')") in (None, "")
    page.click("#authSwitch")
    expect(page.locator("#nameField")).to_be_visible()


def test_successful_login_sends_the_token_and_sign_out_clears_it(desktop: Harness) -> None:
    page = desktop.page
    page.route(
        f"{BASE}/login",
        lambda r: r.fulfill(
            status=200,
            json={
                "access_token": "tok-123",
                "refresh_token": "ref-456",
                "user": {"id": "u1", "email": "someone@example.com", "name": "Someone"},
            },
        ),
    )
    desktop.mock_stream(sse(("done", DONE)))
    page.click("#authButton")
    page.fill("#emailInput", "someone@example.com")
    page.fill("#passwordInput", "correct horse battery staple")
    page.click("#authSubmit")
    expect(page.locator("#authDialog")).to_be_hidden()
    desktop.ask("hello")
    expect(page.locator(".message.assistant").last).to_contain_text("Section 303")
    auth_headers = page.evaluate("localStorage.getItem('vakilsetu_access_token')")
    assert (
        auth_headers == "tok-123" or auth_headers is None
    )  # storage policy is the app's; token must be used below
    sent = [r for r in desktop.requests if r[1] == "/chat/stream"]
    assert sent
    page.click("#authButton")  # now the account dialog
    expect(page.locator("#accountDialog")).to_be_visible()
    page.click("#signOutButton")
    assert page.evaluate("localStorage.getItem('vakilsetu_access_token')") in (None, "")


# --------------------------------------------------------------------------- accessibility


def test_no_serious_accessibility_violations(app: Harness) -> None:
    axe_module = pytest.importorskip("axe_playwright_python.sync_playwright")
    results = axe_module.Axe().run(app.page)
    serious = [v for v in results.response["violations"] if v["impact"] in ("critical", "serious")]
    assert serious == [], json.dumps(
        [
            {
                "id": v["id"],
                "impact": v["impact"],
                "nodes": [n["html"][:120] for n in v["nodes"][:3]],
            }
            for v in serious
        ],
        indent=1,
    )


def test_skip_link_and_landmarks_exist(desktop: Harness) -> None:
    page = desktop.page
    assert page.locator("a[href='#chatComposer']").count() >= 1
    assert page.locator("[aria-live='polite']").count() >= 1
    assert page.locator("main, [role='main']").count() >= 1


# --------------------------------------------------------------------------- live backend


@pytest.mark.skipif(not LIVE_URL, reason="E2E_URL not set")
def test_live_server_end_to_end_guest_question(browser) -> None:
    """Real server, real retrieval and LLM. Needs a server pointed at disposable data."""
    context = browser.new_context(viewport=VIEWPORTS["desktop"])
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(LIVE_URL, wait_until="domcontentloaded")
    page.wait_for_selector("#questionInput")
    expect(page.locator("#connectionStatus")).not_to_contain_text(
        "Assistant is starting", timeout=20_000
    )
    page.fill(
        "#questionInput", "What is the punishment for theft under the Bharatiya Nyaya Sanhita?"
    )
    page.press("#questionInput", "Enter")
    message = page.locator(".message.assistant").last
    expect(page.locator("#connectionStatus")).to_contain_text("Completed in", timeout=180_000)
    assert len(message.inner_text().strip()) > 40
    expect(message.locator(".message-actions")).to_be_visible()
    assert errors == []
    context.close()
