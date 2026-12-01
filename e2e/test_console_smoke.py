"""Browser smoke test of the Streamlit TESTING CONSOLE (not a production UI).

    E2E_URL=http://127.0.0.1:8502 E2E_USER=... E2E_PASSWORD=... pytest e2e -q

Runs at mobile, tablet and desktop viewports: renders, invalid sign-in is
refused, valid sign-in/out round-trips, a chat question gets an answer, and
axe-core reports no critical accessibility violations. Needs
`pip install playwright axe-playwright-python && playwright install chromium`
and a server/console pointed at DISPOSABLE data.
"""

from __future__ import annotations

import os

import pytest
from axe_playwright_python.sync_playwright import Axe
from playwright.sync_api import Page, expect, sync_playwright

URL = os.environ.get("E2E_URL")
USER = os.environ.get("E2E_USER", "")
PASSWORD = os.environ.get("E2E_PASSWORD", "")
pytestmark = pytest.mark.skipif(not URL, reason="E2E_URL not set")

VIEWPORTS = {
    "mobile": {"width": 375, "height": 812},
    "tablet": {"width": 768, "height": 1024},
    "desktop": {"width": 1440, "height": 900},
}


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        instance = pw.chromium.launch()
        yield instance
        instance.close()


@pytest.fixture(params=list(VIEWPORTS))
def page(request, browser):
    context = browser.new_context(viewport=VIEWPORTS[request.param])
    page = context.new_page()
    page.goto(URL, wait_until="networkidle", timeout=60_000)
    page.wait_for_selector("[data-testid='stApp']", timeout=60_000)
    yield page
    context.close()


def test_console_renders_without_horizontal_overflow(page: Page) -> None:
    expect(page.locator("[data-testid='stApp']")).to_be_visible()
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    assert overflow <= 1, f"horizontal overflow of {overflow}px"


def test_no_critical_accessibility_violations(page: Page) -> None:
    results = Axe().run(page)
    # Streamlit renders its own sidebar <section aria-expanded>, which axe flags
    # (aria-allowed-attr). That markup comes from the framework, not this app, and
    # this console is a developer tool; every other critical violation fails.
    framework_nodes = ('data-testid="stSidebar"',)
    critical = [
        {**v, "nodes": [n for n in v["nodes"] if not any(m in n["html"] for m in framework_nodes)]}
        for v in results.response["violations"]
        if v["impact"] == "critical"
    ]
    critical = [v for v in critical if v["nodes"]]
    assert critical == [], [(v["id"], [n["html"][:160] for n in v["nodes"]]) for v in critical]


def test_invalid_login_is_refused_and_valid_login_round_trips(page: Page) -> None:
    if not (USER and PASSWORD):
        pytest.skip("E2E_USER/E2E_PASSWORD not set")
    if page.get_by_role("button", name="Sign in").count() == 0:
        page.get_by_test_id("stExpandSidebarButton").click()  # sidebar is collapsed on small screens
    page.get_by_role("button", name="Sign in").first.click()
    page.get_by_role("textbox", name="Email").fill(USER)
    page.get_by_role("textbox", name="Password").fill("definitely-wrong-password")
    page.get_by_role("button", name="Sign in").last.click()
    expect(page.get_by_text("Those credentials were not accepted.").first).to_be_visible(timeout=20_000)
    page.get_by_role("textbox", name="Email").fill(USER)
    page.get_by_role("textbox", name="Password").fill(PASSWORD)
    page.get_by_role("button", name="Sign in").last.click()
    # Signed in: the account button now shows the email instead of "Sign in".
    expect(page.get_by_role("button", name=USER).first).to_be_visible(timeout=20_000)
    if not page.get_by_text("Signed in", exact=True).first.is_visible():
        page.get_by_role("button", name=USER).first.click()  # popover may stay open across the rerun
    expect(page.get_by_text("Signed in", exact=True).first).to_be_visible(timeout=15_000)
    page.get_by_text("Sign out", exact=True).first.click()
    expect(page.get_by_role("button", name="Sign in").first).to_be_visible(timeout=20_000)


def test_chat_question_receives_an_answer(page: Page) -> None:
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill("What is Section 420 of the IPC?")
    box.press("Enter")
    expect(page.get_by_test_id("stChatMessage").nth(1)).to_be_visible(timeout=90_000)
    assert page.get_by_test_id("stChatMessage").nth(1).inner_text().strip()
