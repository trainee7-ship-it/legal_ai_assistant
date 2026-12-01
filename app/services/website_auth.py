"""Exchange a one-use assertion signed by the website backend for user tokens."""

import hashlib
import time
from datetime import timedelta

import jwt
import structlog
from pymongo.errors import DuplicateKeyError

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.exceptions import ServiceUnavailableError, UnauthorizedError
from app.core.security import Role, create_access_token
from app.repositories.users import UserRepository
from app.schemas.auth import TokenResponse
from app.services.auth_service import AuthService

log = structlog.get_logger(__name__)


async def exchange_website_assertion(assertion: str) -> TokenResponse:
    if not settings.website_auth_secret:
        raise ServiceUnavailableError("Website login integration is not configured.")
    try:
        claims = jwt.decode(
            assertion,
            settings.website_auth_secret,
            algorithms=["HS256"],
            issuer=settings.website_auth_issuer,
            audience=settings.website_auth_audience,
            # Separate hosts can differ slightly even with automatic time sync.
            leeway=5,
            options={"require": ["iss", "aud", "sub", "iat", "exp", "jti"]},
        )
        issued, expires = int(claims["iat"]), int(claims["exp"])
        if not 0 < expires - issued <= 60 or time.time() - issued > 60:
            raise ValueError("Assertion must expire within 60 seconds.")
        subject = claims["sub"]
        jti = claims["jti"]
        if not isinstance(subject, str) or not subject or len(subject) > 256:
            raise ValueError("Invalid subject")
        if not isinstance(jti, str) or not jti or len(jti) > 256:
            raise ValueError("Invalid assertion identifier")
    except (jwt.PyJWTError, ValueError, TypeError) as exc:
        log.warning("website_assertion_rejected", error_type=type(exc).__name__)
        raise UnauthorizedError("Invalid website login assertion.") from exc

    digest = hashlib.sha256(f"{settings.website_auth_issuer}\0{jti}".encode()).hexdigest()
    try:
        consumed = await redis_client.client.set(
            f"website-assertion:{digest}", "1", nx=True, ex=120
        )
    except Exception as exc:
        raise ServiceUnavailableError("Website login is temporarily unavailable.") from exc
    if not consumed:
        raise UnauthorizedError("Website login assertion has already been used.")

    # Namespace external subjects: website IDs can never select a local admin account.
    user_id = (
        "website-"
        + hashlib.sha256(f"{settings.website_auth_issuer}\0{subject}".encode()).hexdigest()
    )
    users = UserRepository()
    user = await users.find_by_id(user_id)
    if user is None:
        try:
            await users.insert(
                {
                    "_id": user_id,
                    # Stable non-routable unique value; do not merge accounts by email.
                    "email": f"{user_id}@identity.invalid",
                    "full_name": "Website user",
                    "external_subject": subject,
                    "external_issuer": settings.website_auth_issuer,
                    "role": Role.user.value,
                    "is_active": True,
                }
            )
        except DuplicateKeyError:
            pass
        user = await users.find_by_id(user_id)
    if not user or not user.get("is_active", True):
        raise UnauthorizedError("Account is unavailable or inactive.")
    # Assertions never grant privileged roles. Administrators use local provisioning.
    response = AuthService()._tokens(user_id, Role.user)
    response.access_token = create_access_token(user_id, Role.user, timedelta(minutes=5))
    return response
