"""Category-aware structural and register checks for generated legal drafts."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CategoryContentIssue:
    code: str
    severity: str
    detail: str


# A tuple means "at least one of these headings".  These are the smallest
# blocks without which the document no longer reads as its declared category.
MANDATORY_BLOCKS: dict[str, tuple[tuple[str, ...], ...]] = {
    "Notice": (
        ("Recipient",),
        ("Subject",),
        ("Facts of the Case",),
        ("Prayer", "Request"),
        ("Signature Block", "Signature"),
    ),
    "Complaint": (
        ("Recipient",),
        ("Subject",),
        ("Facts of the Case",),
        ("Prayer", "Request"),
        ("Verification",),
        ("Signature Block", "Signature"),
    ),
    "Affidavit": (
        ("Deponent Details",),
        ("Statements",),
        ("Verification",),
        ("Signature",),
    ),
    "Application": (("To",), ("Subject",), ("Request",), ("Signature",)),
    "Contract": (
        ("Parties",),
        ("Terms and Conditions",),
        ("Term and Termination",),
        ("Signatures",),
    ),
    "Pleading": (
        ("Court",),
        ("Cause Title",),
        ("Facts of the Case",),
        ("Prayer",),
        ("Verification",),
        ("Signature Block", "Signature"),
    ),
    "Testamentary": (
        ("Executant Details",),
        ("Operative Clauses",),
        ("Witness Attestation",),
        ("Signature",),
    ),
}


# Only unmistakable cross-category phrases belong here.  The validator does
# not attempt to decide whether a legal argument is persuasive.
WRONG_REGISTER: dict[str, tuple[tuple[str, str], ...]] = {
    "Notice": (
        (r"\bmost respectfully (?:prays?|submits?)\b", "court-petition prayer language"),
        (r"\bpass such (?:further|other|appropriate) order", "request for a court to pass orders"),
        (r"\bplaintiff\s+versus\s+defendant\b", "cause-title language"),
    ),
    "Contract": (
        (r"\byou are hereby (?:put to notice|called upon)\b", "demand-notice language"),
        (r"\bmost respectfully prays?\b", "court-petition prayer language"),
        (r"\bcomplainant\b", "complaint-party terminology"),
    ),
    "Affidavit": (
        (r"\byou are hereby (?:put to notice|called upon)\b", "demand-notice language"),
        (r"\bfailing which .* proceedings", "threat/consequence language"),
    ),
    "Application": (
        (r"\bplaintiff\s+versus\s+defendant\b", "cause-title language"),
        (r"\byou are hereby put to notice\b", "demand-notice language"),
    ),
    "Pleading": ((r"\bSir/Madam,\b", "private-letter salutation"),),
    "Testamentary": (
        (r"\bmost respectfully prays?\b", "court-petition prayer language"),
        (r"\byou are hereby called upon\b", "demand-notice language"),
    ),
}


FORBIDDEN_HEADINGS: dict[str, frozenset[str]] = {
    "Notice": frozenset({"Court", "Cause Title", "Verification"}),
    "Contract": frozenset({"Prayer", "Recipient", "Verification"}),
    "Affidavit": frozenset({"Prayer", "Request", "Consequences"}),
    "Application": frozenset({"Cause Title", "Consequences", "Prayer"}),
    "Testamentary": frozenset({"Recipient", "Prayer", "Request", "Consequences"}),
}


def audit_category_content(category: str, sections: dict[str, str]) -> list[CategoryContentIssue]:
    issues: list[CategoryContentIssue] = []
    for alternatives in MANDATORY_BLOCKS.get(category, ()):
        if not any(sections.get(heading, "").strip() for heading in alternatives):
            issues.append(
                CategoryContentIssue(
                    "mandatory_block_missing",
                    "error",
                    f"{category} requires one populated block from: {', '.join(alternatives)}",
                )
            )
    for heading in sorted(FORBIDDEN_HEADINGS.get(category, frozenset()) & sections.keys()):
        issues.append(
            CategoryContentIssue(
                "wrong_category_heading",
                "error",
                f"{heading!r} does not belong in a {category} document.",
            )
        )
    full_text = "\n".join(sections.values())
    for pattern, description in WRONG_REGISTER.get(category, ()):
        match = re.search(pattern, full_text, re.IGNORECASE | re.DOTALL)
        if match:
            excerpt = " ".join(match.group(0).split())[:100]
            issues.append(
                CategoryContentIssue(
                    "wrong_document_register",
                    "error",
                    f"{description}: {excerpt!r}",
                )
            )
    return issues
