from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
JS = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")


def test_frontend_has_accessible_chat_landmarks_and_mobile_viewport() -> None:
    assert 'name="viewport"' in HTML
    assert 'id="chatComposer"' in HTML
    assert 'aria-live="polite"' in HTML
    assert 'href="#chatComposer"' in HTML
    assert "@media (max-width: 620px)" in CSS
    assert "prefers-reduced-motion" in CSS
    assert "@media (max-height: 780px)" in CSS
    assert "font-size: clamp(27px, 3vw, 38px)" in CSS


def test_conversation_history_can_be_deleted_from_ui_and_backend() -> None:
    assert 'remove.className = "history-delete"' in JS
    assert 'method: "DELETE"' in JS
    assert "encodeURIComponent(item.id)" in JS
    assert "state.conversations.filter" in JS
    assert 'setAttribute("aria-label"' in JS


def test_frontend_uses_streaming_chat_and_authoritative_done_payload() -> None:
    assert 'fetch("/chat/stream"' in JS
    assert 'Accept: "text/event-stream"' in JS
    assert 'parsed?.event === "token"' in JS
    assert 'parsed?.event === "done"' in JS
    assert "renderResult(assistant, finalResult)" in JS


def test_frontend_does_not_render_model_text_as_html() -> None:
    assert ".innerHTML" not in JS
    assert 'message-content").textContent' in JS
    assert "cleanAnswer(result.answer" in JS


def test_frontend_hides_source_cards_and_keeps_provenance_pills() -> None:
    assert 'class="source-list"' not in HTML
    assert "source-card" not in CSS
    # Provenance is a localized pill, shown only when the answer carries
    # verified evidence; unverified answers get a visible warning instead.
    assert 'addPill(labels.verified || "' in JS
    assert "hasVerifiedEvidence(result)" in JS
    assert "General information" in JS
    assert "cleanStreamingAnswer(streamedAnswer)" in JS


def test_general_knowledge_disclaimer_is_compact_and_visually_distinct() -> None:
    assert 'class="answer-warning hidden"' in HTML
    assert "Yeh jawab general legal knowledge par based hai aur isse" in JS
    assert "General information — use karne se pehle" in JS
    assert ".answer-warning" in CSS
    assert "font-weight: 650" in CSS


def test_private_document_upload_is_available_in_composer() -> None:
    assert 'id="documentInput"' in HTML
    assert 'id="uploadButton"' in HTML
    # Background upload with progress, falling back to the single-request endpoint.
    assert '"/upload/async"' in JS
    assert 'authedFetch("/upload"' in JS
    assert "/upload/jobs/" in JS
    assert 'form.append("session_id", ensureSessionId())' in JS
    assert "25 * 1024 * 1024" in JS
    for element_id in (
        "uploadProgress",
        "uploadProgressBar",
        "uploadCancelButton",
        "uploadRetryButton",
    ):
        assert f'id="{element_id}"' in HTML


def test_uploaded_documents_are_selectable_and_deletion_never_claims_success_early() -> None:
    assert "/documents/active" in JS
    assert "aria-pressed" in JS
    assert "retentionNote" in JS
    # A failed (503) delete must be reported, not silently removed from the list.
    assert "cleanup is unfinished" in JS


def test_workspace_offers_feedback_document_management_and_safe_controls() -> None:
    for element_id in (
        "feedbackDialog",
        "documentList",
        "historySearch",
        "clearHistoryButton",
        "stateSelect",
        "stopButton",
        "fontSizeButton",
        "accountDialog",
    ):
        assert f'id="{element_id}"' in HTML
    for behavior in (
        'fetch("/feedback"',
        "refreshDocuments",
        "deleteDocument",
        "exportCurrentChat",
        "deleteMyData",
        "emergencyMessage",
        "selected_state_code",
        "AbortController",
    ):
        assert behavior in JS


def test_answer_readability_and_accessibility_controls_are_present() -> None:
    assert "renderAnswerStructure" in JS
    assert "structureLabels" in JS
    # Section labels were renamed in the 2026-10 frontend refresh (still no "Saaransh").
    assert 'next: "What to do next"' in JS
    assert "Saaransh" not in JS
    assert 'summary: "मुख्य जानकारी"' in JS
    assert "answerLanguage" in JS
    assert "answer-section" in CSS
    assert "progress-steps" in CSS
    assert "body.large-text" in CSS
    assert 'role="note"' in HTML


def test_multiple_draft_details_can_be_entered_in_one_private_form() -> None:
    assert 'id="detailsDialog"' in HTML
    assert 'id="detailsFields"' in HTML
    assert 'class="details-form-button hidden"' in HTML
    assert "extractRequestedDetails" in JS
    assert "openDetailsForm" in JS
    assert "detailsForm" in JS
    assert ".details-fields" in CSS


def test_generated_artifacts_have_a_same_origin_download_control() -> None:
    assert 'class="artifact-download-button hidden"' in HTML
    assert "configureArtifactDownload" in JS
    assert "downloadArtifact" in JS
    assert "artifact.download_path" in JS


def test_browser_tokens_are_session_scoped_not_persistent() -> None:
    assert 'sessionStorage.getItem("vakilsetu_access_token")' in JS
    assert 'sessionStorage.setItem("vakilsetu_access_token"' in JS
    assert 'localStorage.setItem("vakilsetu_access_token"' not in JS


def test_streamlit_is_not_a_runtime_dependency() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    runtime = project["project"]["dependencies"]
    development = project["project"]["optional-dependencies"]["dev"]

    assert not any(item.lower().startswith("streamlit") for item in runtime)
    assert any(item.lower().startswith("streamlit") for item in development)


def test_development_compose_no_longer_deploys_streamlit() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "streamlit:" not in compose
    assert "8501:8501" not in compose
