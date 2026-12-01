import json
from collections.abc import AsyncIterator

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import get_current_user_id
from app.core.exceptions import AppError, RateLimitError, ServiceUnavailableError
from app.llm.token_budget import track_budget
from app.memory.store import ConversationMemoryStore
from app.repositories.chat_history import ChatRepository
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatService, admit_chat_turn
from app.services.usage_quota import consume_daily_quota, release_daily_quota

log = structlog.get_logger(__name__)

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    user_id: str | None = Depends(get_current_user_id),
) -> ChatResponse:
    request = await admit_chat_turn(request, user_id)
    quota = await consume_daily_quota("chat", user_id)
    try:
        with track_budget() as budget:
            response = await ChatService().handle_turn(
                request, background_tasks, authenticated_user_id=user_id
            )
            budget.raise_if_blocked()
    except ServiceUnavailableError:
        await release_daily_quota(quota)
        raise
    if response.failure_category == "in_progress":
        # A resend while the first copy is still running was never processed.
        await release_daily_quota(quota)
    return response


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    user_id: str | None = Depends(get_current_user_id),
) -> StreamingResponse:
    """Part 28 Step 4: additive streaming endpoint alongside the unchanged
    `/chat` above -- existing callers of `/chat` are unaffected.

    Server-Sent Events: zero or more `event: token` frames as text becomes
    available, followed by exactly one `event: done` frame carrying the full
    `ChatResponse` JSON (sources, confidence, draft info, etc.) for the
    client to attach once the answer is complete.
    """
    # Both happen before the stream starts, so a refusal is a real HTTP status.
    request = await admit_chat_turn(request, user_id)
    quota = await consume_daily_quota("chat", user_id)
    service = ChatService()

    async def event_source() -> AsyncIterator[str]:
        has_sent_done = False
        try:
            with track_budget() as budget:
                async for event in service.handle_turn_stream(
                    request, background_tasks, authenticated_user_id=user_id
                ):
                    # Answers are settled before the first token is emitted, so a
                    # refused model call is known before anything is shown.
                    budget.raise_if_blocked()
                    if event.get("event") == "done":
                        has_sent_done = True
                        if event["data"].get("failure_category") == "in_progress":
                            await release_daily_quota(quota)
                    yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"
        except (RateLimitError, ServiceUnavailableError) as exc:
            if isinstance(exc, ServiceUnavailableError):
                await release_daily_quota(quota)
            if not has_sent_done:
                for frame in _error_frames(exc, request.session_id):
                    yield frame
        except Exception as exc:
            log.exception("chat_stream_event_source_error", error=str(exc))
            if not has_sent_done:
                err_msg = (
                    "Kshama karein, ek takneeki samasya aayi hai. Kripya punah prayas karein."
                    if (request.language and "hi" in str(request.language).lower())
                    else "An unexpected error occurred while processing your request. Please retry."
                )
                yield f"event: token\ndata: {json.dumps(err_msg)}\n\n"
                done_payload = {
                    "answer": err_msg,
                    "sources": [],
                    "confidence": 0.0,
                    "confidence_reason": str(exc),
                    "session_id": request.session_id,
                }
                yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")


def _error_frames(exc: AppError, session_id: str | None) -> list[str]:
    """A refusal after the stream has started: an `error` event carrying the
    same code and details as the HTTP error body, then a `done` event so a
    client that only knows `token`/`done` still shows the message."""
    error = {
        "status": exc.status_code,
        "code": exc.code,
        "message": exc.message,
        "details": exc.details,
    }
    done = {
        "answer": exc.message,
        "sources": [],
        "confidence": 0.0,
        "confidence_reason": exc.code,
        "session_id": session_id,
        "retryable": True,
        "error": error,
    }
    return [
        f"event: error\ndata: {json.dumps(error)}\n\n",
        f"event: done\ndata: {json.dumps(done)}\n\n",
    ]


@router.delete("/chat")
async def delete_chat(
    session_id: str, user_id: str | None = Depends(get_current_user_id)
) -> dict[str, str | int]:
    """Was previously a no-op that read/deleted nothing (see
    [[project_orphaned_prototype_cluster]]). Reuses `DELETE /session`'s
    ownership gate (`app/api/history.py`) but goes further -- that route
    only ever clears Redis/long-term conversation MEMORY, never the
    persisted question/answer log itself (`ChatRepository`/`CHATS`), which
    is what this endpoint's name actually promises.
    """
    await ConversationMemoryStore().check_access(session_id, user_id)
    await ConversationMemoryStore().clear(session_id)
    # Security/correctness finding C7: counts actual user+assistant messages
    # (see `ChatRepository.delete_by_session_counting_messages`'s own
    # docstring), not raw turn-document rows -- the two differ by roughly
    # 2x since each stored row holds both sides of one turn.
    deleted_messages = await ChatRepository().delete_by_session_counting_messages(session_id)
    return {"status": "deleted", "session_id": session_id, "messages_deleted": deleted_messages}
