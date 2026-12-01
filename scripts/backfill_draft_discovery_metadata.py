"""Conservatively backfill missing discovery metadata in draft-template YAML.

Existing metadata is never changed.  Run without ``--apply`` for a preview;
run with ``--apply`` to append only missing top-level keys.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "app" / "drafting" / "templates"

FAMILY_BY_CATEGORY = {
    "Notice": "notice",
    "Complaint": "complaint",
    "Affidavit": "affidavit",
    "Contract": "contract",
    "Pleading": "petition",
    "Application": "application",
    "Testamentary": "deed",
}

DOMAIN_RULES = (
    ("employment", ("employment", "job_", "resignation", "experience_certificate")),
    ("education", ("education_", "scholarship", "bonafide", "tc_application")),
    ("property", ("property", "rent_", "tenancy", "address_affidavit", "residence_certificate")),
    ("consumer", ("consumer", "ecommerce", "product_return", "service_complaint")),
    ("cyber", ("cyber", "online_fraud", "bank_fraud")),
    ("criminal", ("theft", "threat", "missing_person", "sp_complaint")),
    ("financial", ("demand_notice", "account_closure", "kyc_", "income_certificate")),
    ("corporate", ("business_proposal", "mou_", "nda_", "partnership_")),
    ("information_rights", ("rti_",)),
    ("reputation", ("defamation",)),
    ("identity", ("identity_affidavit", "name_change", "birth_certificate", "lost_document")),
)

ISSUE_OVERRIDES = {
    "affidavit": ["general_declaration"],
    "address_affidavit": ["address_declaration"],
    "bank_fraud_complaint": ["fraud", "unauthorised_transaction"],
    "bonafide_certificate_application": ["student_status_certificate"],
    "business_proposal": ["business_proposal"],
    "consumer_notice": ["defective_goods", "deficient_service"],
    "contract_breach_notice": ["contract_breach"],
    "cyber_crime_complaint": ["fraud", "cyber_offence"],
    "defamation_notice": ["defamation"],
    "demand_notice": ["payment_default", "performance_default"],
    "ecommerce_complaint": ["defective_goods", "deficient_service"],
    "identity_affidavit": ["identity_declaration"],
    "legal_notice": ["civil_dispute"],
    "lost_document_affidavit": ["lost_document"],
    "missing_person_report": ["missing_person"],
    "mobile_theft_complaint": ["theft"],
    "mou_agreement": ["commercial_understanding"],
    "name_change_affidavit": ["name_change"],
    "nda_agreement": ["confidentiality"],
    "noc_application": ["no_objection_certificate"],
    "online_fraud_complaint": ["fraud"],
    "partnership_agreement": ["business_partnership"],
    "product_return_request": ["defective_goods", "refund"],
    "property_dispute_notice": ["property_dispute"],
    "property_purchase_agreement": ["property_purchase"],
    "property_sale_agreement": ["property_sale"],
    "rent_notice": ["rent_default"],
    "rti_application": ["access_to_information"],
    "service_complaint": ["deficient_service"],
    "sp_complaint": ["police_escalation"],
    "threat_complaint": ["criminal_intimidation"],
    "vehicle_theft_complaint": ["theft"],
}

_SUFFIXES = (
    "_application",
    "_agreement",
    "_complaint",
    "_notice",
    "_request",
    "_report",
    "_letter",
    "_affidavit",
)


def infer_domain(draft_id: str) -> str:
    for domain, markers in DOMAIN_RULES:
        if any(marker in draft_id for marker in markers):
            return domain
    return "civil"


def infer_issues(draft_id: str) -> list[str]:
    if draft_id in ISSUE_OVERRIDES:
        return ISSUE_OVERRIDES[draft_id]
    issue = draft_id
    for suffix in _SUFFIXES:
        if issue.endswith(suffix):
            issue = issue[: -len(suffix)]
            break
    return [issue]


def english_aliases(raw: dict) -> list[str]:
    candidates = [str(raw["name"]).lower()]
    candidates.extend(
        phrase.strip().lower()
        for phrase in raw.get("trigger_phrases", [])
        if phrase.isascii() and 2 <= len(phrase.split()) <= 8
    )
    aliases: list[str] = []
    for value in candidates:
        value = re.sub(r"\s+", " ", value).strip()
        if value and value not in aliases:
            aliases.append(value)
    return aliases[:5]


def missing_metadata(raw: dict) -> dict:
    additions = {}
    if not raw.get("document_family"):
        additions["document_family"] = FAMILY_BY_CATEGORY.get(raw["category"], "application")
    if not raw.get("domain"):
        additions["domain"] = infer_domain(raw["draft_id"])
    if not raw.get("supported_issues"):
        additions["supported_issues"] = infer_issues(raw["draft_id"])
    if not raw.get("aliases", {}).get("english"):
        additions["aliases"] = {"english": english_aliases(raw)}
    return additions


def append_metadata(path: Path, additions: dict) -> None:
    block = yaml.safe_dump(additions, allow_unicode=True, sort_keys=False).rstrip()
    original = path.read_text(encoding="utf-8").rstrip()
    path.write_text(f"{original}\n{block}\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    changed = 0
    for path in sorted(TEMPLATES.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        additions = missing_metadata(raw)
        if not additions:
            continue
        changed += 1
        print(f"{path.name}: {', '.join(additions)}")
        if args.apply:
            append_metadata(path, additions)
    print(f"{'updated' if args.apply else 'would update'}: {changed} template(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
