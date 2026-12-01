"""One deterministic search-only recovery; never rewrites facts or answers."""

from app.language.typo_tolerance import normalize_for_routing
from app.rag.multilingual import legal_english_variants


def recovery_query(original: str) -> str | None:
    normalized = normalize_for_routing(original).normalized_for_routing
    variants = legal_english_variants(normalized)
    if variants:
        return f"{normalized} {' '.join(variants[:2])}"
    if normalized != original:
        return normalized
    return None
