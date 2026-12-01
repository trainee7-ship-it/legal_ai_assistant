"""Progress reporting for long document ingestion, without threading a callback
through every layer.

Indexing a large scan crosses a dozen call sites (loader, OCR threads, vision
calls, chunker, embedder, vector store). Passing a callback through each would
change signatures that tests and other callers depend on, and any call site that
forgot it would silently report nothing. A `ContextVar` is inherited by every
`asyncio` task and by `asyncio.to_thread` workers started inside the job, so the
code that knows "page 12 of 40" simply calls `report_progress` and the job layer
decides what to do with it.

Absent a reporter (every ordinary caller: scripts, KB ingestion, tests) the
calls are no-ops.

Cancellation is cooperative. A reporter can raise `UploadCancelled` from its
`report`, which unwinds the pipeline through its normal failure cleanup (staged
chunks removed) rather than killing a task in the middle of a database write.
"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

import structlog

log = structlog.get_logger(__name__)

# Stages, in the order a document passes through them.
STAGES = ("upload", "extraction", "ocr", "chunking", "embedding", "indexing", "done")


class UploadCancelled(Exception):
    """Raised at a progress checkpoint when the user cancelled the job."""


class ProgressReporter(Protocol):
    async def report(
        self, stage: str, done: int | None, total: int | None, message: str | None
    ) -> None: ...

    def report_threadsafe(
        self, stage: str, done: int | None, total: int | None, message: str | None
    ) -> None: ...


_current: ContextVar[ProgressReporter | None] = ContextVar("upload_progress", default=None)


@contextmanager
def progress_scope(reporter: ProgressReporter) -> Iterator[ProgressReporter]:
    token = _current.set(reporter)
    try:
        yield reporter
    finally:
        _current.reset(token)


def current_reporter() -> ProgressReporter | None:
    return _current.get()


async def report_progress(
    stage: str, done: int | None = None, total: int | None = None, message: str | None = None
) -> None:
    """Records progress for the running job, if any. Never raises except
    `UploadCancelled`: a failure to REPORT must not fail the work itself."""
    reporter = _current.get()
    if reporter is None:
        return
    try:
        await reporter.report(stage, done, total, message)
    except UploadCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - progress is advisory
        log.info("progress_report_failed", error_type=type(exc).__name__)


def report_progress_from_thread(
    stage: str, done: int | None = None, total: int | None = None, message: str | None = None
) -> None:
    """The same, from inside a worker thread (e.g. page-by-page Tesseract).
    Fire and forget; cancellation is observed at the next awaited checkpoint."""
    reporter = _current.get()
    if reporter is None:
        return
    try:
        reporter.report_threadsafe(stage, done, total, message)
    except Exception as exc:  # noqa: BLE001 - progress is advisory
        log.info("progress_report_failed", error_type=type(exc).__name__)


def running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None
