"""Realistic court filing bundle generator and advocate notice formatter.

Generates:
1. Court Filing Index (Index of filings, annexures, and pleadings)
2. Chronological List of Dates and Events
3. Standard Court Cause Title with parentage, age, and party roles
4. Autonomous Supporting Affidavit with Deponent statement, verification,
   advocate identification, and Oath Commissioner / Notary attestation block.
5. Annexure numbering (Annexure P-1, Annexure P-2, etc.).
6. Advocate letterhead header and instructions register for statutory notices.
"""

from __future__ import annotations

import re
from typing import Any

from app.core import clock
from app.drafting.localized_dates import format_localized_date


def _hindi_court_filing_index(template: Any, fields: dict[str, str]) -> str:
    annexures = parse_annexure_items(fields.get("available_documents", ""), role="P")
    lines = [
        "न्यायालयीन दाखिला अनुक्रमणिका",
        "-" * 72,
        "क्र.सं.   विवरण                                      संलग्नक       पृष्ठ",
        "-" * 72,
        "1.       संक्षिप्त विवरण तथा तिथियों और घटनाओं की सूची   -            1",
        f"2.       {template.hindi_name or template.name} सत्यापन सहित              -            2-3",
        "3.       याचिका के समर्थन में शपथपत्र                    -            4",
    ]
    page_counter = 5
    for serial, (_code, description) in enumerate(annexures, start=4):
        lines.append(
            f"{serial}.       {description[:38]:<40} संलग्नक पी-{serial - 3}   {page_counter}-{page_counter + 1}"
        )
        page_counter += 2
    lines.extend(
        [
            f"{len(annexures) + 4}.       वकालतनामा तथा न्यायालय शुल्क रसीद             -            {page_counter}",
            "-" * 72,
        ]
    )
    return "\n".join(lines)


def _hindi_chronology(fields: dict[str, str]) -> str:
    date_keys = [
        ("loan_date", "ऋण दिया गया अथवा समझौता निष्पादित हुआ"),
        ("agreement_date", "पक्षकारों ने लिखित समझौता किया"),
        ("transaction_date", "पक्षकारों के बीच लेन-देन हुआ"),
        ("incident_date", "वर्णित घटना की तिथि"),
        ("cheque_date", "भुगतान हेतु चेक जारी किया गया"),
        ("dishonour_date", "चेक बैंक द्वारा अनादरित लौटाया गया"),
        ("notice_date", "विधिक मांग सूचना तामील की गई"),
        ("cause_of_action_date", "वाद-कारण उत्पन्न हुआ"),
    ]
    events = [
        (fields[key].strip(), detail) for key, detail in date_keys if fields.get(key, "").strip()
    ]
    if not events and fields.get("facts"):
        events.extend(
            (value, "तथ्यों में वर्णित प्रमुख घटना")
            for value in re.findall(r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b", fields["facts"])[:4]
        )
    events.append(
        (
            format_localized_date(clock.today(), "hindi"),
            "वर्तमान कार्यवाही परिसीमा के भीतर न्यायालय में दाखिल की गई",
        )
    )
    lines = [
        "तिथियों और घटनाओं की कालानुक्रमिक सूची",
        "-" * 72,
        "तिथि             घटना / लेन-देन का विवरण",
        "-" * 72,
    ]
    lines.extend(f"{date_text:<16} {detail}" for date_text, detail in events)
    lines.append("-" * 72)
    return "\n".join(lines)


def _hindi_cause_title(fields: dict[str, str]) -> str:
    applicant_lines = [fields.get("applicant_name", "").strip() or "याचिकाकर्ता"]
    if fields.get("applicant_father_name", "").strip():
        applicant_lines.append(f"पुत्र/पुत्री/पत्नी श्री {fields['applicant_father_name'].strip()}")
    if fields.get("applicant_age", "").strip():
        applicant_lines.append(f"आयु लगभग {fields['applicant_age'].strip()} वर्ष")
    if fields.get("applicant_address", "").strip():
        applicant_lines.append(f"निवासी {fields['applicant_address'].strip()}")
    if fields.get("applicant_mobile", "").strip():
        applicant_lines.append(f"मोबाइल: {fields['applicant_mobile'].strip()}")
    if fields.get("applicant_email", "").strip():
        applicant_lines.append(f"ईमेल: {fields['applicant_email'].strip()}")
    applicant_lines.append("... वादी / याचिकाकर्ता")
    respondent_lines = [fields.get("respondent_name", "").strip() or "प्रतिवादी"]
    if fields.get("respondent_father_name", "").strip():
        respondent_lines.append(f"पुत्र श्री {fields['respondent_father_name'].strip()}")
    if fields.get("respondent_age", "").strip():
        respondent_lines.append(f"आयु लगभग {fields['respondent_age'].strip()} वर्ष")
    if fields.get("respondent_address", "").strip():
        respondent_lines.append(f"निवासी {fields['respondent_address'].strip()}")
    respondent_lines.append("... प्रतिवादी / प्रत्यर्थी")
    return "\n".join(applicant_lines) + "\n\nबनाम\n\n" + "\n".join(respondent_lines)


def _hindi_supporting_affidavit(fields: dict[str, str]) -> str:
    name = fields.get("applicant_name", "").strip() or "याचिकाकर्ता"
    relation = fields.get("applicant_father_name", "").strip() or "______"
    age = fields.get("applicant_age", "").strip() or "___"
    address = fields.get("applicant_address", "").strip() or "______"
    place = fields.get("place", "").strip() or "लखनऊ"
    date_text = format_localized_date(clock.today(), "hindi")
    advocate = fields.get("advocate_name", "").strip() or "अधिवक्ता"
    enrolment = fields.get("advocate_enrolment", "").strip() or "____/____/____"
    annexures = parse_annexure_items(fields.get("available_documents", ""), role="P")
    annexure_text = f"संलग्नक पी-1 से पी-{len(annexures)}" if annexures else "संलग्न दस्तावेज"
    return "\n".join(
        [
            "याचिका के समर्थन में शपथपत्र",
            "-" * 72,
            f"मैं, {name}, पुत्र/पुत्री/पत्नी श्री {relation}, आयु लगभग {age} वर्ष,",
            f"निवासी {address}, सत्यनिष्ठा से शपथ लेकर निम्नलिखित कथन करता/करती हूं:",
            "",
            "1. मैं संलग्न कार्यवाही में याचिकाकर्ता हूं और मामले के तथ्यों एवं परिस्थितियों से पूर्णतः परिचित हूं तथा यह शपथपत्र देने के लिए सक्षम हूं।",
            "2. संलग्न याचिका मेरे निर्देशों पर तैयार की गई है और उसकी सामग्री मेरे ज्ञान एवं विश्वास के अनुसार सत्य और सही है।",
            f"3. {annexure_text} संबंधित मूल दस्तावेजों की सत्य प्रतियां हैं।",
            "",
            "                                                        शपथकर्ता",
            "",
            "सत्यापन:",
            f"आज {date_text} को {place} में सत्यापित किया कि उपर्युक्त अनुच्छेद 1 से 3 की सामग्री मेरे व्यक्तिगत ज्ञान एवं विश्वास के अनुसार सत्य और सही है। इसका कोई भाग असत्य नहीं है और कोई महत्वपूर्ण तथ्य छिपाया नहीं गया है।",
            "",
            "                                                        शपथकर्ता",
            "",
            "-" * 72,
            "मेरे द्वारा पहचान की गई:                    मेरे समक्ष शपथपूर्वक सत्यापित:",
            f"{advocate}, अधिवक्ता                         शपथकर्ता ने अधिवक्ता द्वारा पहचान के बाद",
            f"नामांकन संख्या: {enrolment}                  {date_text} को सत्यनिष्ठा से शपथ ली।",
            f"जिला न्यायालय, {place}",
            "",
            "                                             नोटरी पब्लिक / शपथ आयुक्त",
            f"                                             {place}",
        ]
    )


def parse_annexure_items(available_documents: str, role: str = "P") -> list[tuple[str, str]]:
    """Splits a free-text or delimited available_documents string into numbered Annexures."""
    if not available_documents or not available_documents.strip():
        return []

    raw = available_documents.strip()
    # Split by semicolon, newline, or numbered patterns (1., 2., etc.)
    parts = re.split(r";|\n|(?:\b\d+[.)]\s+)", raw)
    items: list[tuple[str, str]] = []
    idx = 1
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        cleaned = re.sub(
            r"^(?:annexure\s+[a-z0-9\-]+[:\s\-]*|copy of\s+|original\s+)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if not cleaned:
            continue
        annexure_code = f"ANNEXURE {role}-{idx}"
        items.append((annexure_code, cleaned))
        idx += 1
    return items


def build_court_filing_index(
    template: Any, fields: dict[str, str], language: str = "english"
) -> str:
    """Builds the formal Court Filing Index table for a pleading."""
    if language == "hindi":
        return _hindi_court_filing_index(template, fields)
    fields.get("court_name", "").strip() or getattr(template, "authority_label", "District Court")
    (getattr(template, "name", "") or "Civil Plaint").upper()
    role = "P"

    annexures = parse_annexure_items(fields.get("available_documents", ""), role=role)

    lines: list[str] = [
        "COURT FILING INDEX",
        "--------------------------------------------------------------------------------",
        f"{'S.NO.':<6} {'PARTICULARS':<50} {'ANNEXURE':<14} {'PAGE NO.'}",
        "--------------------------------------------------------------------------------",
        f"{'1.':<6} {'Synopsis & Chronological List of Dates & Events':<50} {'-':<14} {'1'}",
        f"{'2.':<6} {f'Plaint for {template.name} with Verification':<50} {'-':<14} {'2 - 3'}",
        f"{'3.':<6} {'Affidavit in Support of Plaint (Sworn on Oath)':<50} {'-':<14} {'4'}",
    ]

    page_counter = 5
    s_no = 4
    for code, desc in annexures:
        desc_short = (desc[:46] + "..") if len(desc) > 48 else desc
        end_page = page_counter + 1
        lines.append(
            f"{f'{s_no}.':<6} {desc_short:<50} {code:<14} {f'{page_counter} - {end_page}'}"
        )
        page_counter += 2
        s_no += 1

    lines.append(
        f"{f'{s_no}.':<6} {'Vakalatnama & Court Fee Receipt':<50} {'-':<14} {f'{page_counter}'}"
    )
    lines.append("--------------------------------------------------------------------------------")
    return "\n".join(lines)


def build_chronological_list_of_dates(fields: dict[str, str], language: str = "english") -> str:
    """Extracts date-anchored events and formats a Chronological List of Dates table."""
    if language == "hindi":
        return _hindi_chronology(fields)
    events: list[tuple[str, str]] = []

    date_keys = [
        ("loan_date", "Defendant approached Plaintiff and loan was advanced / agreement executed"),
        ("agreement_date", "Parties entered into written agreement / transaction"),
        ("transaction_date", "Transaction / transfer occurred between the parties"),
        ("incident_date", "Date of occurrence / incident as stated in facts"),
        (
            "cheque_date",
            f"Cheque No. {fields.get('cheque_number', '______')} issued towards payment/liability",
        ),
        (
            "dishonour_date",
            f"Cheque returned dishonoured by bank with remarks '{fields.get('dishonour_reason', 'Funds Insufficient')}'",
        ),
        ("notice_date", "Statutory Legal Demand Notice served on Defendant"),
        ("cause_of_action_date", "Cause of action accrued in favour of Plaintiff"),
    ]

    for key, default_desc in date_keys:
        val = fields.get(key, "").strip()
        if val:
            events.append((val, default_desc))

    # Also parse dates embedded in facts if no explicit date keys were provided
    if not events and fields.get("facts"):
        facts_text = fields["facts"]
        found = re.findall(r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b", facts_text)
        for d in found[:4]:
            events.append((d, "Key event / transaction occurred as stated in facts"))

    # Always anchor the filing date
    today_formatted = format_localized_date(clock.today(), language)
    events.append(
        (
            today_formatted,
            "Present Proceeding / Suit filed before this Hon'ble Court within limitation",
        )
    )

    lines: list[str] = [
        "CHRONOLOGICAL LIST OF DATES & EVENTS",
        "--------------------------------------------------------------------------------",
        f"{'DATE':<16} {'PARTICULARS OF EVENTS & TRANSACTIONS'}",
        "--------------------------------------------------------------------------------",
    ]
    for date_str, desc in events:
        lines.append(f"{date_str:<16} {desc}")
    lines.append("--------------------------------------------------------------------------------")
    return "\n".join(lines)


def build_court_cause_title(
    fields: dict[str, str], language: str = "english", template: Any = None
) -> str:
    """Generates the formal Cause Title with parentage, age, and designated roles."""
    if language == "hindi":
        return _hindi_cause_title(fields)
    petitioner_name = fields.get("applicant_name", "").strip() or "PLAINTIFF"
    petitioner_father = fields.get("applicant_father_name", "").strip()
    petitioner_age = fields.get("applicant_age", "").strip()
    petitioner_address = fields.get("applicant_address", "").strip()
    petitioner_mobile = fields.get("applicant_mobile", "").strip()
    petitioner_email = fields.get("applicant_email", "").strip()

    pet_lines = [petitioner_name]
    sub_clauses = []
    if petitioner_father:
        sub_clauses.append(f"S/o, D/o, W/o Shri {petitioner_father}")
    if petitioner_age:
        sub_clauses.append(f"Aged about {petitioner_age} years")
    if sub_clauses:
        pet_lines.append(", ".join(sub_clauses))
    if petitioner_address:
        pet_lines.append(f"Resident of {petitioner_address}")
    contacts = []
    if petitioner_mobile:
        contacts.append(f"Mobile: {petitioner_mobile}")
    if petitioner_email:
        contacts.append(f"Email: {petitioner_email}")
    if contacts:
        pet_lines.append(", ".join(contacts))
    pet_lines.append("... PLAINTIFF / PETITIONER")

    respondent_name = fields.get("respondent_name", "").strip() or "DEFENDANT"
    respondent_father = fields.get("respondent_father_name", "").strip()
    respondent_age = fields.get("respondent_age", "").strip()
    respondent_address = fields.get("respondent_address", "").strip()

    res_lines = [respondent_name]
    res_clauses = []
    if respondent_father:
        res_clauses.append(f"S/o Shri {respondent_father}")
    if respondent_age:
        res_clauses.append(f"Aged about {respondent_age} years")
    if res_clauses:
        res_lines.append(", ".join(res_clauses))
    if respondent_address:
        res_lines.append(f"Resident of {respondent_address}")
    res_lines.append("... DEFENDANT / RESPONDENT")

    versus = "बनाम" if language == "hindi" else "VERSUS"
    petitioner_block = "\n".join(pet_lines)
    respondent_block = "\n".join(res_lines)

    return f"{petitioner_block}\n\n{versus}\n\n{respondent_block}"


def build_supporting_affidavit(
    template: Any, fields: dict[str, str], language: str = "english"
) -> str:
    """Builds the supporting sworn affidavit required for any court filing."""
    if language == "hindi":
        return _hindi_supporting_affidavit(fields)
    petitioner_name = fields.get("applicant_name", "").strip() or "Plaintiff"
    father_name = fields.get("applicant_father_name", "").strip() or "______"
    age = fields.get("applicant_age", "").strip() or "___"
    address = fields.get("applicant_address", "").strip() or "______"
    place = fields.get("place", "").strip() or "Lucknow"
    today_str = format_localized_date(clock.today(), language)
    advocate_name = fields.get("advocate_name", "").strip() or "Advocate"
    enrolment = fields.get("advocate_enrolment", "").strip() or "UP/____/____"

    annexures = parse_annexure_items(fields.get("available_documents", ""), role="P")
    annexure_mention = f"ANNEXURE P-1 to P-{len(annexures)}" if annexures else "Annexures"

    lines = [
        "AFFIDAVIT IN SUPPORT OF THE PLAINT / PETITION",
        "--------------------------------------------------------------------------------",
        f"I, {petitioner_name}, S/o, D/o, W/o Shri {father_name}, aged about {age} years,",
        f"resident of {address}, do hereby solemnly affirm and state on oath as under:-",
        "",
        "1. That I am the Plaintiff in the accompanying proceeding and am fully acquainted with the facts and circumstances of the case, and as such competent to swear to this affidavit.",
        "2. That the accompanying Plaint has been drafted under my instructions and the contents thereof are true and correct to the best of my knowledge and belief.",
        f"3. That the documents annexed as {annexure_mention} are true and authentic copies of their respective original documents.",
        "",
        "                                                                      DEPONENT",
        "",
        "VERIFICATION:",
        f"Verified at {place} on this {today_str} that the contents of paragraphs 1 to 3 of the above affidavit are true and correct to the best of my personal knowledge and belief. No part of it is false and nothing material has been concealed therefrom.",
        "",
        "                                                                      DEPONENT",
        "",
        "--------------------------------------------------------------------------------",
        "IDENTIFIED BY ME:                                  ATTESTED & SWORN BEFORE ME:",
        f"{advocate_name}, Advocate                         Solemnly affirmed by the deponent",
        f"Enrolment No: {enrolment}                          who is identified by the advocate",
        f"District Court, {place}                             on {today_str}.",
        "",
        "                                                   NOTARY PUBLIC / OATH COMMISSIONER",
        f"                                                   {place.upper()} (INDIA)",
    ]
    return "\n".join(lines)


def format_advocate_notice_lead(fields: dict[str, str], language: str = "english") -> str:
    """Builds the Advocate Letterhead and Speed Post Notice opening."""
    advocate = fields.get("advocate_name", "Rajesh Sharma").strip()
    fields.get("advocate_enrolment", "UP/1042/2012").strip()
    chamber = fields.get("advocate_chamber", "Chamber No. 104, High Court Block").strip()
    mobile = fields.get("advocate_mobile", fields.get("applicant_mobile", "")).strip()
    email = fields.get("advocate_email", fields.get("applicant_email", "")).strip()
    today_str = format_localized_date(clock.today(), language)
    ref_no = fields.get(
        "ref_no", f"ADV/{clock.today().year}/{clock.today().strftime('%m%d')}"
    ).strip()

    client_name = fields.get("applicant_name", "Client").strip()
    client_address = fields.get("applicant_address", "").strip()

    header = (
        f"{advocate.upper()} & ASSOCIATES\n"
        f"ADVOCATES & LEGAL CONSULTANTS\n"
        f"{chamber} | Mobile: {mobile} | Email: {email}\n"
        f"Ref No: {ref_no}                               Dated: {today_str}\n"
        f"--------------------------------------------------------------------------------\n"
        f"BY REGISTERED POST A.D. / SPEED POST\n"
        f"--------------------------------------------------------------------------------\n\n"
        f"Sir/Madam,\n\n"
        f"Under instructions from and on behalf of my client, {client_name}"
        f"{', resident of ' + client_address if client_address else ''} (hereinafter referred to as 'My Client'), "
        f"I hereby serve upon you this Statutory Legal Notice as under:-"
    )
    return header
