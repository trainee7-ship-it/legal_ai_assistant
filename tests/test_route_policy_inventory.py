"""Route-to-policy inventory guard.

Every route's authentication policy is derived from its resolved dependency
tree (`scripts/route_policy_inventory.py`). A NEW anonymous route fails this
test until it is added to `PUBLIC_ROUTES` on purpose, and the routes below
must never silently lose their guard.
"""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "route_policy_inventory",
    Path(__file__).resolve().parents[1] / "scripts" / "route_policy_inventory.py",
)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

ROWS = _MODULE.inventory()
POLICY = {(r["method"], r["path"]): r["policy"] for r in ROWS}

# Deliberately anonymous: health probes, auth bootstrap, public read-only legal
# reference/tooling endpoints, and the signed-token notarization callbacks.
PUBLIC_ROUTES = {
    ("GET", "/"),
    ("GET", "/api"),
    ("GET", "/document-grammars"),
    ("GET", "/document-grammars/{document_id}"),
    ("GET", "/draft-categories"),
    ("GET", "/draft-subcategories"),
    ("GET", "/draft-templates"),
    ("GET", "/draft-templates/search"),
    ("GET", "/draft-templates/{draft_id}"),
    ("GET", "/formatting-profiles"),
    ("GET", "/health"),
    ("GET", "/health/live"),
    ("GET", "/health/ready"),
    ("GET", "/internal/metrics"),
    ("GET", "/jurisdictions"),
    ("GET", "/languages"),
    ("GET", "/languages/{language_code}"),
    ("GET", "/verify/{verification_token}"),
    ("POST", "/assistant/follow-up"),
    ("POST", "/assistant/legacy-reference"),
    ("POST", "/draft/analyze-template"),
    ("POST", "/draft/back-translation-check"),
    ("POST", "/draft/recommend"),
    ("POST", "/draft/redline/risk"),
    ("POST", "/draft/resolve"),
    ("POST", "/draft/validate"),
    ("POST", "/entities"),
    ("POST", "/intent"),
    ("POST", "/language/detect"),
    ("POST", "/legal-terms"),
    ("POST", "/login"),
    # No access token yet: endpoint verifies a signed, one-use website assertion.
    ("POST", "/auth/website-token"),
    ("POST", "/logout"),
    ("POST", "/matter/workspace/analyze"),
    ("POST", "/notarization/signing/callback"),
    ("POST", "/ocr/multilingual/route"),
    ("POST", "/recommend-lawyer"),
    ("POST", "/refresh"),
    ("POST", "/register"),
    ("POST", "/search"),
    ("POST", "/workflows/cyber-fraud"),
    ("POST", "/workflows/evidence/organize"),
    ("POST", "/workflows/jurisdiction"),
    ("POST", "/workflows/timeline"),
}


def test_inventory_covers_the_whole_surface() -> None:
    assert len(ROWS) > 150


def test_no_unreviewed_anonymous_route() -> None:
    public = {key for key, policy in POLICY.items() if policy == "public"}
    assert public - PUBLIC_ROUTES == set(), (
        "new anonymous route(s): add a guard or allowlist deliberately"
    )
    assert PUBLIC_ROUTES - public == set(), (
        "allowlisted route is no longer public: trim PUBLIC_ROUTES"
    )


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (("GET", "/health/index-drift"), "admin"),
        (("POST", "/voice/speak"), "required"),
        (("GET", "/admin/phase3/metrics"), "admin"),
        (("DELETE", "/me/data"), "optional"),
    ],
)
def test_sensitive_routes_keep_their_guard(key: tuple[str, str], expected: str) -> None:
    assert POLICY[key] == expected


def test_every_admin_prefixed_route_is_role_gated() -> None:
    weak = [k for k, policy in POLICY.items() if k[1].startswith("/admin") and policy != "admin"]
    assert weak == []
