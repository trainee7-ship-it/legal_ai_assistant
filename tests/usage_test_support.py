"""An in-memory stand-in for the Redis scripts used by quotas and the token
budget, so the default suite can exercise their callers without a server. The
scripts themselves are verified against real Redis in
`test_usage_limits_live.py`."""

from app.llm import token_budget
from app.services import usage_quota


class ScriptRedis:
    def __init__(self) -> None:
        self.values: dict[str, int] = {}
        self.ttls: dict[str, int] = {}
        self.error: Exception | None = None

    async def eval(self, script: str, _numkeys: int, key: str, *args: str) -> int:
        if self.error is not None:
            raise self.error
        used = self.values.get(key, 0)
        if script == usage_quota._CONSUME_SCRIPT:
            if used >= int(args[0]):
                return 0
            self.values[key] = used + 1
            self.ttls[key] = int(args[1])
            return 1
        if script == usage_quota._RELEASE_SCRIPT:
            if used > 0:
                self.values[key] = used - 1
            return 1
        if script == token_budget._RESERVE_SCRIPT:
            if used + int(args[0]) > int(args[1]):
                return 0
            self.values[key] = used + int(args[0])
            self.ttls[key] = int(args[2])
            return 1
        if script == token_budget._ADJUST_SCRIPT:
            if key not in self.values:
                return 0
            self.values[key] = max(0, used + int(args[0]))
            return 1
        raise AssertionError("unknown script")

    async def exists(self, _key: str) -> int:
        return 0

    def total(self, prefix: str) -> int:
        return sum(value for key, value in self.values.items() if key.startswith(prefix))


class FakeRedisClient:
    """Replaces the module-level `redis_client` object."""

    def __init__(self) -> None:
        self.client = ScriptRedis()

    async def connect(self) -> None:
        return None


def install_fake_redis(monkeypatch) -> ScriptRedis:
    fake = FakeRedisClient()
    monkeypatch.setattr(usage_quota, "redis_client", fake)
    monkeypatch.setattr(token_budget, "redis_client", fake)
    return fake.client
