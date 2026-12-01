import pytest

from app.core.config import Settings

_SECURE = {
    "environment": "production",
    "jwt_secret_key": "j" * 48,
    "secrets_encryption_key": "e" * 48,
    "api_cors_origins": ["https://legal.example.test"],
    "vector_search_backend": "atlas",
    # Production now also requires an authenticated MongoDB URI.
    "mongodb_uri": "mongodb://svc:pw@mongo.internal:27017/legal",
    # Production also requires verified identities and a model-token budget.
    "require_authentication": True,
    "llm_daily_token_budget": 1_000_000,
}


def test_secure_production_configuration_is_accepted() -> None:
    configured = Settings(**_SECURE)
    assert configured.vector_search_backend == "atlas"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"jwt_secret_key": "short"}, "JWT_SECRET_KEY"),
        ({"secrets_encryption_key": "short"}, "SECRETS_ENCRYPTION_KEY"),
        ({"api_cors_origins": ["*"]}, "wildcards are forbidden"),
        ({"vector_search_backend": "local"}, "VECTOR_SEARCH_BACKEND"),
        ({"require_authentication": False}, "REQUIRE_AUTHENTICATION"),
        ({"llm_daily_token_budget": 0}, "LLM_DAILY_TOKEN_BUDGET"),
    ],
)
def test_insecure_production_configuration_fails_closed(
    override: dict[str, object], message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        Settings(**(_SECURE | override))
