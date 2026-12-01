"""Print every HTTP route with the authentication policy FastAPI enforces on it.

    python scripts/route_policy_inventory.py            # table
    python scripts/route_policy_inventory.py --json     # machine-readable

Policy is derived from the route's resolved dependency tree, not from names or
comments: `required` (rejects anonymous callers), `optional` (works anonymously,
identity used for ownership checks), `admin` (role-gated) or `public`.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from fastapi.routing import APIRoute


def _dependency_callables(dependant: Any) -> list[Any]:
    found = []
    for sub in dependant.dependencies:
        found.append(sub.call)
        found.extend(_dependency_callables(sub))
    return found


def classify(route: Any) -> str:
    # Router-level `dependencies=[...]` live in `route.dependencies`; the
    # per-endpoint ones in the `dependant` tree. `require_roles` returns a
    # closure named `_dependency` that chains on `get_current_user_claims`.
    names = {
        getattr(call, "__name__", repr(call)) for call in _dependency_callables(route.dependant)
    }
    names |= {getattr(d.dependency, "__name__", "") for d in getattr(route, "dependencies", [])}
    if "_dependency" in names:
        return "admin"
    if "get_current_user_claims" in names:
        return "required"
    if "get_current_user_id" in names:
        from app.core.config import settings

        return "required" if settings.require_authentication else "optional"
    return "public"


def _iter_route_contexts(routes: Any) -> Any:
    for route in routes:
        if hasattr(route, "effective_route_contexts"):  # fastapi >= 0.14x included router
            yield from route.effective_route_contexts()
        elif isinstance(route, APIRoute):
            yield route


def inventory() -> list[dict[str, str]]:
    from app.main import create_app

    app = create_app()
    rows = []
    for route in _iter_route_contexts(app.routes):
        for method in sorted((route.methods or set()) - {"HEAD", "OPTIONS"}):
            rows.append({"method": method, "path": route.path, "policy": classify(route)})
    return sorted(rows, key=lambda r: (r["path"], r["method"]))


if __name__ == "__main__":
    data = inventory()
    if "--json" in sys.argv:
        print(json.dumps(data, indent=1))
    else:
        for row in data:
            print(f"{row['policy']:9} {row['method']:6} {row['path']}")
