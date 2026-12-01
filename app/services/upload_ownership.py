"""Serialize upload submission with erasure in the supported single API worker."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from weakref import WeakValueDictionary

_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


@asynccontextmanager
async def owner_upload_lock(user_id: str | None) -> AsyncIterator[None]:
    if not user_id:
        yield
        return
    lock = _locks.setdefault(user_id, asyncio.Lock())
    async with lock:
        yield
