"""Live provider drafting/edit stress test with fictional facts and isolated repositories.

No production database is read or written. Run from the repository root.
Outputs checkpoint after each case and can be resumed without repeating completed calls.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import csv
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.windows_runtime import repair_windows_host_env

repair_windows_host_env()
# This suite isolates the drafting model and lifecycle from the KB and production DB.
os.environ["DRAFT_LEGAL_CONTEXT_ENABLED"] = "false"

import pymupdf

from app.core.config import settings
from app.drafting.engine import LegalDraftEngine
from app.drafting.export import ExportOptions, profile_for_template
from app.drafting.language_quality import audit_language_quality
from app.drafting.matrix_qa import synthetic_fields
from app.drafting.quality_policy import contains_value
from app.drafting.templates import get_template
from app.schemas.drafting import DraftGenerateRequest

CASES = {
    "legal_notice": (
        "On 15 September 2026 I paid 25000 for furniture to be delivered within ten days. Delivery did not occur. My written request on 28 September received no response. I request delivery or refund, without claiming any additional damages.",
        "15 सितंबर 2026 को मैंने दस दिन में फर्नीचर की डिलीवरी के लिए 25000 रुपये दिए। डिलीवरी नहीं हुई। 28 सितंबर के लिखित अनुरोध का उत्तर नहीं मिला। मैं डिलीवरी या धनवापसी चाहता हूं; अतिरिक्त नुकसान का दावा नहीं कर रहा हूं।",
    ),
    "recovery_notice": (
        "I lent 25000 on 15 September 2026, repayable on 30 September. Payment has not been received. I requested repayment on 2 October. I seek only the unpaid principal, without interest or costs.",
        "मैंने 15 सितंबर 2026 को 25000 रुपये उधार दिए थे, जिन्हें 30 सितंबर को लौटाना था। भुगतान नहीं हुआ। मैंने 2 अक्टूबर को भुगतान मांगा। मैं केवल बकाया मूलधन मांग रहा हूं; ब्याज या खर्च नहीं।",
    ),
    "cheque_bounce_notice": (
        "Cheque 123456 dated 15 September 2026 for repayment of a 25000 loan was returned for insufficient funds on 18 September 2026. The bank memo was received that day. No notice has previously been issued. I request payment of the cheque amount.",
        "25000 रुपये के ऋण भुगतान के लिए 15 सितंबर 2026 का चेक 123456 दिया गया। 18 सितंबर को अपर्याप्त धन के कारण लौटा और उसी दिन बैंक का मेमो मिला। पहले कोई नोटिस नहीं भेजा गया। मैं चेक की राशि का भुगतान चाहता हूं।",
    ),
    "rent_notice": (
        "I vacated the rented flat on 15 September 2026 and returned the keys. The security deposit of 25000 remains unpaid. No deductions have been explained. I request an account of deductions and refund of the balance.",
        "मैंने 15 सितंबर 2026 को किराए का फ्लैट खाली कर चाबियां लौटा दीं। 25000 रुपये की जमानत राशि नहीं मिली। किसी कटौती का विवरण नहीं दिया गया। मैं कटौती का हिसाब और शेष राशि की वापसी चाहता हूं।",
    ),
    "police_complaint": (
        "On 15 September 2026 at 6 pm an unknown person took my bag near the market. It contained identity documents. I did not see the person's face and cannot identify them. No witness has been identified. I request recording and investigation of my complaint.",
        "15 सितंबर 2026 को शाम छह बजे बाजार के पास एक अज्ञात व्यक्ति मेरा बैग ले गया। उसमें पहचान के दस्तावेज थे। मैंने चेहरा नहीं देखा और पहचान नहीं कर सकता। कोई गवाह चिन्हित नहीं है। मैं शिकायत दर्ज कर जांच का अनुरोध करता हूं।",
    ),
    "cyber_crime_complaint": (
        "On 15 September 2026 I transferred 25000 after receiving a purported bank verification call. Transaction reference QA2026001 is in my statement. I reported the transaction to my bank on 16 September. I do not know the caller's identity. I request investigation and assistance tracing the payment.",
        "15 सितंबर 2026 को बैंक सत्यापन बताने वाले फोन के बाद मैंने 25000 रुपये भेजे। मेरे विवरण में लेनदेन संख्या QA2026001 है। 16 सितंबर को बैंक को सूचना दी। फोन करने वाले की पहचान नहीं जानता। जांच और भुगतान का पता लगाने में सहायता चाहता हूं।",
    ),
    "consumer_complaint": (
        "I bought a refrigerator for 25000 on 15 September 2026. It did not cool from the first day. I emailed the seller on 18 September and received an acknowledgement but no repair. I request repair or replacement, alternatively refund. No additional loss is claimed.",
        "मैंने 15 सितंबर 2026 को 25000 रुपये में फ्रिज खरीदा। पहले दिन से ठंडा नहीं करता। 18 सितंबर को विक्रेता को ईमेल भेजा; पावती मिली लेकिन मरम्मत नहीं हुई। मैं मरम्मत या बदलाव, अन्यथा धनवापसी चाहता हूं। अतिरिक्त हानि का दावा नहीं है।",
    ),
    "domestic_violence_complaint": (
        "My spouse shouted at me and struck my arm at our shared home on 15 September 2026. I stayed with a relative afterwards. I have not obtained a medical report and do not claim a diagnosed injury. I seek protection and safe access to my belongings, not a divorce in this application.",
        "15 सितंबर 2026 को साझा घर में मेरे जीवनसाथी ने चिल्लाकर मेरी बांह पर मारा। बाद में मैं रिश्तेदार के यहां रहा/रही। कोई चिकित्सकीय रिपोर्ट नहीं है और निदान की गई चोट का दावा नहीं है। मैं सुरक्षा और सामान तक सुरक्षित पहुंच चाहता/चाहती हूं; इस आवेदन में तलाक नहीं।",
    ),
    "divorce_petition": (
        "We married on 15 February 2021 in Lucknow under the Hindu Marriage Act. We have lived separately since 1 January 2025. Both freely agree to divorce and cannot live together. We have no children. Maintenance and property settlement have not yet been decided; no agreement or waiver is asserted.",
        "हमारा विवाह 15 फरवरी 2021 को लखनऊ में हिंदू विवाह अधिनियम के अंतर्गत हुआ। 1 जनवरी 2025 से अलग रह रहे हैं। दोनों स्वतंत्र रूप से तलाक चाहते हैं और साथ नहीं रह सकते। कोई संतान नहीं है। भरण-पोषण और संपत्ति समझौता अभी तय नहीं; किसी समझौते या अधिकार त्याग का दावा नहीं है।",
    ),
    "child_custody_petition": (
        "Our child, age six, lives with the other parent in Lucknow. I request a regular visitation schedule considering school timings. There is no existing custody order. I do not allege abuse or claim sole custody. I seek alternate Sunday visits and reasonable telephone contact.",
        "हमारा छह वर्ष का बच्चा दूसरे अभिभावक के साथ लखनऊ में रहता है। स्कूल समय को ध्यान में रखकर नियमित मुलाकात का समय चाहता/चाहती हूं। कोई मौजूदा अभिरक्षा आदेश नहीं है। दुर्व्यवहार का आरोप या अकेली अभिरक्षा का दावा नहीं है। एक रविवार छोड़कर मुलाकात और उचित फोन संपर्क चाहता/चाहती हूं।",
    ),
    "bail_application": (
        "I was arrested on 15 September 2026 in FIR QA2026001. The specific alleged sections must be confirmed from the FIR. I have a fixed address and undertake to attend proceedings. I do not assert completion of investigation, no criminal history, or any medical ground without records. I request consideration of bail.",
        "एफआईआर QA2026001 में 15 सितंबर 2026 को मेरी गिरफ्तारी हुई। आरोपित धाराओं की पुष्टि एफआईआर से करनी है। मेरा निश्चित पता है और कार्यवाही में उपस्थित रहने का वचन देता/देती हूं। अभिलेख के बिना जांच पूर्ण, आपराधिक इतिहास न होना या बीमारी का दावा नहीं है। जमानत पर विचार का अनुरोध है।",
    ),
    "civil_plaint": (
        "The defendant agreed in writing to repay 25000 by 30 September 2026 for a loan made on 15 September. No payment has been received. I seek the unpaid principal. Court jurisdiction and fees need review. No interest or other damages are claimed.",
        "प्रतिवादी ने 15 सितंबर 2026 को दिए गए 25000 रुपये के ऋण को 30 सितंबर तक लौटाने का लिखित वादा किया। भुगतान नहीं मिला। मैं बकाया मूलधन चाहता/चाहती हूं। न्यायालय के क्षेत्राधिकार और शुल्क की समीक्षा जरूरी है। ब्याज या अतिरिक्त नुकसान का दावा नहीं है।",
    ),
    "rti_application": (
        "Please provide a copy of the approved road repair estimate for Ward 12 for 2025-26, the work order, payment dates and amounts, and the completion report, if held by your office. I seek records rather than explanations or personal information.",
        "वार्ड 12 के 2025-26 सड़क मरम्मत का स्वीकृत अनुमान, कार्य आदेश, भुगतान की तारीख और राशि तथा आपके कार्यालय में उपलब्ध पूर्णता रिपोर्ट की प्रतियां दें। मैं अभिलेख मांग रहा/रही हूं, स्पष्टीकरण या निजी सूचना नहीं।",
    ),
    "resignation_letter": (
        "I resign from my position as accounts assistant. I propose my last working day as 30 November 2026, subject to confirmation of contractual notice requirements. Please acknowledge the resignation and confirm handover arrangements. I do not assert that all dues have been settled.",
        "मैं लेखा सहायक पद से इस्तीफा देता/देती हूं। अनुबंध की नोटिस शर्त की पुष्टि के अधीन अंतिम कार्य दिवस 30 नवंबर 2026 प्रस्तावित है। इस्तीफे की पावती और कार्यभार हस्तांतरण की व्यवस्था बताएं। सभी बकाया निपटने का दावा नहीं है।",
    ),
    "job_application": (
        "I apply for the advertised accounts assistant position. I have a commerce degree and one year of bookkeeping experience. I am available for an interview. Please consider my application; no additional qualification or reference is claimed.",
        "मैं विज्ञापित लेखा सहायक पद के लिए आवेदन करता/करती हूं। मेरे पास वाणिज्य की डिग्री और बहीखाता का एक वर्ष का अनुभव है। साक्षात्कार के लिए उपलब्ध हूं। कोई अतिरिक्त योग्यता या संदर्भ का दावा नहीं है।",
    ),
    "lost_document_affidavit": (
        "My college identity card QA2026001 was lost near the Lucknow market on 15 September 2026. I searched my bag and retraced my route but did not find it. No police report has yet been lodged. I seek a duplicate identity card, without asserting that the original was cancelled.",
        "मेरा कॉलेज पहचान पत्र QA2026001 15 सितंबर 2026 को लखनऊ बाजार के पास खो गया। बैग देखा और रास्ते पर खोजा लेकिन नहीं मिला। अभी पुलिस रिपोर्ट नहीं दी। मैं दूसरा पहचान पत्र चाहता/चाहती हूं; मूल रद्द होने का दावा नहीं है।",
    ),
    "name_change_affidavit": (
        "I wish to change my name from Arun Verma to Arun Kumar Verma for personal reasons. Both names refer to me. Gazette publication and changes to identity records have not yet occurred. I request a declaration for initiating the name-change process.",
        "निजी कारणों से अपना नाम अरुण वर्मा से अरुण कुमार वर्मा करना चाहता हूं। दोनों नाम मेरे हैं। अभी राजपत्र प्रकाशन या पहचान अभिलेखों में बदलाव नहीं हुआ। नाम बदलने की प्रक्रिया शुरू करने के लिए घोषणा चाहता हूं।",
    ),
    "rent_agreement": (
        "The landlord agrees to let the flat at 12 Model Road, Lucknow for residential use from 1 November 2026 for eleven months. Monthly rent is 10000 and refundable security deposit is 25000. Rent is payable by the fifth day. Utilities are paid by the tenant. Termination requires thirty days' written notice. Ownership documents and applicable stamp duty remain to be checked.",
        "मकान मालिक 12 मॉडल रोड, लखनऊ का फ्लैट 1 नवंबर 2026 से ग्यारह महीने के लिए आवासीय उपयोग हेतु किराए पर देता है। मासिक किराया 10000 और वापसी योग्य जमानत 25000 रुपये है। किराया पांच तारीख तक देय है। सुविधाओं का भुगतान किराएदार करेगा। समाप्ति हेतु तीस दिन का लिखित नोटिस है। स्वामित्व और स्टांप शुल्क की जांच बाकी है।",
    ),
    "nda_agreement": (
        "Both parties will exchange pricing and product design information only to evaluate a potential supply arrangement. Confidentiality lasts two years from disclosure. Publicly available information and independently developed information are excluded. Legally compelled disclosure requires notice where permitted. No supply contract or intellectual-property transfer is created.",
        "दोनों पक्ष संभावित आपूर्ति व्यवस्था का मूल्यांकन करने के लिए मूल्य और उत्पाद डिजाइन की सूचना साझा करेंगे। गोपनीयता खुलासे से दो वर्ष रहेगी। सार्वजनिक और स्वतंत्र रूप से विकसित सूचना बाहर है। कानूनन खुलासे पर अनुमत होने पर सूचना दी जाएगी। कोई आपूर्ति अनुबंध या बौद्धिक संपदा हस्तांतरण नहीं बनता।",
    ),
    "last_will_and_testament": (
        "I am sixty years old. I wish to leave my personal savings to my daughter and name my brother as executor. Assets and ownership documents must be identified and checked before execution. I have not signed this will or obtained witness attestations. No completed attestation or medical certification may be asserted.",
        "मैं साठ वर्ष का हूं। अपनी निजी बचत बेटी को देना और भाई को निष्पादक बनाना चाहता हूं। हस्ताक्षर से पहले संपत्ति और स्वामित्व अभिलेखों की पहचान और जांच जरूरी है। अभी वसीयत पर हस्ताक्षर या गवाहों का सत्यापन नहीं हुआ। पूर्ण सत्यापन या चिकित्सकीय प्रमाण का दावा न किया जाए।",
    ),
}


class MemoryDrafts:
    def __init__(self):
        self.rows = {}

    async def insert(self, row):
        self.rows[row["_id"]] = copy.deepcopy(row)
        return row["_id"]

    async def find_by_id(self, identifier):
        return copy.deepcopy(self.rows.get(identifier))

    async def update_by_id(self, identifier, values):
        self.rows[identifier].update(copy.deepcopy(values))
        return True

    async def compare_and_swap(self, identifier, expected, values):
        row = self.rows[identifier]
        if row.get("version", 1) != expected:
            return False
        row.update(copy.deepcopy(values))
        row["version"] = expected + 1
        return True


class MemoryVersions:
    def __init__(self):
        self.rows = []

    async def latest_for_draft(self, identifier):
        return next(
            (copy.deepcopy(row) for row in reversed(self.rows) if row["draft_id"] == identifier),
            None,
        )

    async def insert(self, row):
        row = copy.deepcopy(row)
        row["_id"] = str(len(self.rows) + 1)
        self.rows.append(row)
        return row["_id"]

    async def update_by_id(self, identifier, values):
        next(row for row in self.rows if row["_id"] == identifier).update(values)
        return True


class TrackedProvider:
    """Record metadata from real calls; never replace provider responses."""

    spacing = 0.0
    gate = asyncio.Lock()
    last_call = 0.0

    def __init__(self, provider):
        self.provider = provider
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.provider, name)

    async def chat(self, messages, **kwargs):
        if self.spacing:
            async with self.gate:
                delay = self.spacing - (time.monotonic() - type(self).last_call)
                if delay > 0:
                    await asyncio.sleep(delay)
                type(self).last_call = time.monotonic()
                response = await self.provider.chat(messages, **kwargs)
        else:
            response = await self.provider.chat(messages, **kwargs)
        self.calls.append(
            {
                "provider": response.provider,
                "model": response.model,
                "error_kind": response.error_kind,
            }
        )
        return response


def fixture(template_id, language):
    template = get_template(template_id)
    hi = language == "hindi"
    values = synthetic_fields(template, language)
    person = "अरुण वर्मा" if hi else "Arun Verma"
    other = "किरण शर्मा" if hi else "Kiran Sharma"
    address = (
        "12 मॉडल रोड, लखनऊ, उत्तर प्रदेश - 226001"
        if hi
        else "12 Model Road, Lucknow, Uttar Pradesh - 226001"
    )
    other_address = (
        "24 पार्क रोड, लखनऊ, उत्तर प्रदेश - 226002"
        if hi
        else "24 Park Road, Lucknow, Uttar Pradesh - 226002"
    )
    narrative = CASES[template_id][int(hi)]
    known = {
        "applicant_name": person,
        "applicant_address": address,
        "applicant_mobile": "9000000101",
        "respondent_name": other,
        "respondent_address": other_address,
        "party_a_name": person,
        "party_a_address": address,
        "party_b_name": other,
        "party_b_address": other_address,
        "facts": narrative,
        "terms": narrative,
        "information_sought": narrative,
        "expected_relief": "उपरोक्त तथ्यों के अनुसार उचित राहत प्रदान करें।"
        if hi
        else "Grant the relief requested in the supplied facts.",
        "place": "लखनऊ" if hi else "Lucknow",
        "city": "लखनऊ" if hi else "Lucknow",
        "police_station": "परीक्षण थाना, लखनऊ" if hi else "QA Police Station, Lucknow",
        "incident_location": "लखनऊ बाजार" if hi else "Lucknow market",
        "bank_name": "परीक्षण बैंक" if hi else "QA Bank",
        "cheque_number": "123456",
        "cheque_date": "2026-09-15",
        "dishonour_date": "2026-09-18",
        "dishonour_reason": "अपर्याप्त धन" if hi else "Insufficient funds",
        "transaction_id": "QA2026001",
        "fir_number": "QA2026001",
        "product_or_service": "फ्रिज" if hi else "Refrigerator",
        "purchase_date": "2026-09-15",
        "amount_paid": "25000",
        "defect_or_deficiency": "पहले दिन से ठंडा नहीं करता"
        if hi
        else "Does not cool from the first day",
        "prior_correspondence": "18 सितंबर को ईमेल; केवल पावती मिली"
        if hi
        else "Email of 18 September; acknowledgement only",
        "cause_of_action_place": "लखनऊ" if hi else "Lucknow",
        "accused_details": other + ", " + other_address,
        "marriage_date": "2021-02-15",
        "marriage_place": "लखनऊ" if hi else "Lucknow",
        "child_details": "छह वर्ष का बच्चा; दूसरे अभिभावक के साथ लखनऊ में रहता है"
        if hi
        else "Child aged six; lives with the other parent in Lucknow",
        "public_authority_name": "लोक सूचना अधिकारी, परीक्षण नगर कार्यालय"
        if hi
        else "Public Information Officer, QA Municipal Office",
        "designation": "लेखा सहायक" if hi else "Accounts Assistant",
        "lost_document_name": "कॉलेज पहचान पत्र" if hi else "College identity card",
        "document_identifier": "QA2026001",
        "loss_date": "2026-09-15",
        "loss_place": "लखनऊ बाजार" if hi else "Lucknow market",
        "affidavit_purpose": "ऊपर बताए गए उद्देश्य हेतु घोषणा"
        if hi
        else "Declaration for the purpose stated above",
        "former_name": person,
        "rented_premises_address": address,
        "monthly_rent_amount": "10000",
        "contract_purpose": "संभावित आपूर्ति का मूल्यांकन"
        if hi
        else "Evaluation of a potential supply arrangement",
        "deponent_age": "60",
        "witness1_name": "मीना गुप्ता" if hi else "Meena Gupta",
        "witness1_address": address,
        "witness2_name": "रवि सिंह" if hi else "Ravi Singh",
        "witness2_address": other_address,
        "execution_date": "not decided",
        "representation_mode": "self",
    }
    if template_id == "name_change_affidavit":
        known["applicant_name"] = "अरुण कुमार वर्मा" if hi else "Arun Kumar Verma"
    for key in template.field_keys():
        if key in known:
            values[key] = known[key]
        elif key.endswith("_amount") and key in values:
            values[key] = "25000"
    if template_id == "divorce_petition":
        values.update(
            divorce_consent="both agree",
            marriage_law="हिंदू विवाह अधिनियम, 1955" if hi else "Hindu Marriage Act, 1955",
            separation_date="2025-01-01",
            children_details="कोई नहीं" if hi else "none",
            maintenance_settlement="not decided",
            property_settlement="not decided",
            pending_proceedings="कोई नहीं" if hi else "none",
            settlement_agreement="not decided",
            jurisdiction_basis="अंतिम साझा निवास लखनऊ था"
            if hi
            else "Last shared residence was in Lucknow",
            court_name="not confirmed",
            court_fee_details="not confirmed",
        )
    return values


def check_response(response, stage, previous, changed):
    issues = []
    if response.status != "complete":
        issues.append("incomplete:" + ",".join(response.missing_fields))
    if not response.generated_by_llm:
        issues.append("provider_fallback")
    for finding in audit_language_quality(response.full_text, response.language):
        issues.append("language:" + finding.code)
    if "\ufffd" in response.full_text:
        issues.append("replacement_character")
    for key, value in changed.items():
        if response.fields.get(key) != value:
            issues.append("field_not_saved:" + key)
        scalar = key.endswith(("_name", "_address", "_amount", "_date", "_number"))
        if (
            scalar
            and key not in {"execution_date", "court_name", "court_fee_details"}
            and not contains_value(response.full_text, value)
        ):
            issues.append("edited_value_missing:" + key)
        old = previous.get(key, "")
        still_supplied = any(
            contains_value(other, old)
            for field, other in response.fields.items()
            if field != key and other and old
        )
        if (
            scalar
            and old
            and old != value
            and not still_supplied
            and contains_value(response.full_text, old)
        ):
            issues.append("old_value_retained:" + key)
    if (
        any("QA2026EDIT" in value for value in changed.values())
        and "QA2026EDIT" not in response.full_text
    ):
        issues.append("edit_reference_missing")
    if stage and response.version != stage + 1:
        issues.append("version_counter")
    return sorted(set(issues))


def export(response, directory, engine, template, final):
    directory.mkdir(parents=True, exist_ok=True)
    options = ExportOptions(
        template_id=template.draft_id,
        review_pending=True,
        layout_profile=profile_for_template(template),
        review_label="मसौदा - समीक्षा लंबित"
        if response.language == "hindi"
        else "Draft - review pending",
    )
    artifacts = []
    for fmt in ["txt", "pdf", "docx"] if final else ["txt", "pdf"]:
        path = directory / f"draft.{fmt}"
        try:
            engine.exporters[fmt].export(
                response.template_name, response.sections, path, response.language, options
            )
            item = {"format": fmt, "path": str(path.resolve()), "issues": []}
            if fmt == "pdf":
                document = pymupdf.open(path)
                text = "\n".join(page.get_text() for page in document)
                item["pages"] = len(document)
                item["issues"] = [
                    "pdf_language:" + finding.code
                    for finding in audit_language_quality(text, response.language)
                ]
                item["missing_identifiers"] = [
                    key
                    for key, value in response.fields.items()
                    if key.endswith(("_name", "_amount", "_number"))
                    and value
                    and contains_value(response.full_text, value)
                    and not contains_value(text, value)
                ]
                if item["missing_identifiers"]:
                    item["issues"].append("pdf_identifier_loss")
                for i, page in enumerate(document):
                    page.get_pixmap(matrix=pymupdf.Matrix(0.9, 0.9)).save(
                        directory / f"page-{i + 1}.png"
                    )
                document.close()
            artifacts.append(item)
        except Exception as exc:  # noqa: BLE001 - report each export failure and continue the matrix
            artifacts.append({"format": fmt, "issues": ["export_error:" + type(exc).__name__]})
    return artifacts


def save_report(output):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(output.glob("*/result.json"))]
    modes = Counter(
        stage.get("generation_mode", "error") for row in rows for stage in row["stages"]
    )
    issues = Counter(issue for row in rows for stage in row["stages"] for issue in stage["issues"])
    completed_sequences = sum(
        len(row["stages"]) == 3
        and all(stage.get("generation_mode") in {"llm", "deterministic"} for stage in row["stages"])
        for row in rows
    )
    report = {
        "provider": settings.llm_provider,
        "scope": "Live drafting provider; isolated in-memory persistence; RAG and browser/chat routing not exercised",
        "cases_completed": len(rows),
        "cases_attempted": len(rows),
        "complete_three_version_sequences": completed_sequences,
        "generation_modes": dict(modes),
        "issue_counts": dict(issues),
        "cases": rows,
    }
    (output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 20 draft types: Hindi/English live generation and edit QA",
        "",
        report["scope"],
        "",
        "All facts are fictional. Review flags are advisory, not legal correctness certification.",
        "",
        f"Cases attempted: {len(rows)}/40; complete three-version sequences: {completed_sequences}/40; stages assessed: {sum(len(r['stages']) for r in rows)}",
        "",
        "| Type | Language | Initial | Identity edit | Content edit | Issues |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        stages = row["stages"]
        mode = [stage.get("generation_mode", "error") for stage in stages] + ["not run"] * 3
        found = sorted({issue for stage in stages for issue in stage["issues"]})
        lines.append(
            f"| {row['template_id']} | {row['language']} | {mode[0]} | {mode[1]} | {mode[2]} | {', '.join(found) or 'No automated failure'} |"
        )
    lines += ["", "## Findings", ""]
    for issue, count in issues.most_common():
        lines.append(f"- `{issue}`: {count} stage(s)")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "template",
                "language",
                "stage",
                "mode",
                "words",
                "seconds",
                "issues",
                "review_findings",
            ]
        )
        for row in rows:
            for stage in row["stages"]:
                writer.writerow(
                    [
                        row["template_id"],
                        row["language"],
                        stage["stage"],
                        stage.get("generation_mode"),
                        stage.get("words"),
                        stage.get("seconds"),
                        ";".join(stage["issues"]),
                        stage.get("review_count", 0),
                    ]
                )
    return report


async def run_case(template_id, language, output, retry_incomplete=False):
    case_dir = output / (template_id + "_" + language)
    if (case_dir / "result.json").exists():
        previous = json.loads((case_dir / "result.json").read_text(encoding="utf-8"))
        if not retry_incomplete or len(previous["stages"]) == 3:
            return
        archive = case_dir / f"prior-attempt-{time.time_ns()}.json"
        (case_dir / "result.json").rename(archive)
    case_dir.mkdir(parents=True, exist_ok=True)
    engine = LegalDraftEngine()
    engine.llm = TrackedProvider(engine.llm)
    engine.drafts = MemoryDrafts()
    engine.versions = MemoryVersions()
    template = get_template(template_id)
    fields = fixture(template_id, language)
    result = {"template_id": template_id, "language": language, "stages": []}
    print(f"START {template_id} {language}", flush=True)
    response = None
    for stage in range(3):
        previous = dict(response.fields) if response else {}
        changes = {}
        if stage == 1:
            key = "party_a_name" if "party_a_name" in fields else "applicant_name"
            changes[key] = "विवेक मेहरा" if language == "hindi" else "Vivek Mehra"
            address_key = "party_a_address" if "party_a_address" in fields else "applicant_address"
            if address_key in fields:
                changes[address_key] = (
                    "56 नया मार्ग, लखनऊ - 226003"
                    if language == "hindi"
                    else "56 New Road, Lucknow - 226003"
                )
        elif stage == 2:
            amount_key = next((key for key in fields if key.endswith("_amount")), None)
            if amount_key:
                changes[amount_key] = "32000" if fields[amount_key] != "32000" else "35000"
                # Keep narrative source facts consistent with the edited amount.
                for key in ("facts", "terms", "information_sought", "expected_relief"):
                    if key in fields:
                        amended = re.sub(
                            r"(?<!\d)" + re.escape(fields[amount_key]) + r"(?!\d)",
                            changes[amount_key],
                            fields[key],
                        )
                        if amended != fields[key]:
                            changes[key] = amended
            else:
                key = next(
                    (
                        key
                        for key in ("expected_relief", "information_sought", "terms", "facts")
                        if key in fields
                    ),
                    None,
                )
                if key:
                    changes[key] = fields[key] + (
                        "\nइस दस्तावेज का संदर्भ QA2026EDIT है।"
                        if language == "hindi"
                        else "\nThe reference for this document is QA2026EDIT."
                    )
        start = time.perf_counter()
        directory = case_dir / f"v{stage + 1}"
        directory.mkdir(exist_ok=True)
        row: dict[str, Any] = {"stage": stage, "requested_changes": changes, "issues": []}
        calls_before = len(engine.llm.calls)
        try:
            async with asyncio.timeout(150):
                if stage == 0:
                    response = await engine.generate(
                        DraftGenerateRequest(
                            draft_id=template_id,
                            language=language,
                            fields=fields,
                            session_id="qa-20-isolated",
                        )
                    )
                else:
                    response = await engine.regenerate(
                        response.draft_id, changes, expected_version=response.version
                    )
            row.update(
                generation_mode=response.generation_mode,
                words=response.word_count,
                version=response.version,
                review_count=len(response.audit_findings),
                generation_error=response.generation_error,
            )
            row["issues"] = check_response(response, stage, previous, changes)
            (directory / "response.json").write_text(
                response.model_dump_json(indent=2), encoding="utf-8"
            )
            fields = dict(response.fields)
            if response.status == "complete" and stage in {0, 2}:
                row["exports"] = export(response, directory, engine, template, final=stage == 2)
                row["issues"] += [issue for item in row["exports"] for issue in item["issues"]]
            if response.status != "complete":
                break
        except Exception as exc:  # noqa: BLE001 - preserve failures without stopping remaining cases
            row["issues"] = ["stage_error:" + type(exc).__name__]
            row["error"] = type(exc).__name__
            result["stages"].append(row)
            break
        finally:
            row["seconds"] = round(time.perf_counter() - start, 2)
            row["provider_calls"] = engine.llm.calls[calls_before:]
        result["stages"].append(row)
        print(
            f"STAGE {template_id} {language} v{stage + 1} {row.get('generation_mode', 'error')} issues={','.join(row['issues']) or 'none'}",
            flush=True,
        )
    (case_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_report(output)
    print(f"DONE {template_id} {language}", flush=True)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("output/qa-20-draft-edits-20261012"))
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--call-spacing", type=float, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings.draft_legal_context_enabled = False
    TrackedProvider.spacing = args.call_spacing
    logging.getLogger("httpx").setLevel(logging.WARNING)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def bounded(template_id, language):
        async with semaphore:
            await run_case(template_id, language, args.output, args.retry_incomplete)

    selected = [(template, language) for template in CASES for language in ("english", "hindi")][
        : args.limit
    ]
    if args.only:
        selected = [
            (template, language)
            for template, language in selected
            if template + "_" + language in args.only
        ]
    await asyncio.gather(*(bounded(template, language) for template, language in selected))
    report = save_report(args.output)
    print(
        json.dumps(
            {
                "cases": report["cases_completed"],
                "modes": report["generation_modes"],
                "issues": report["issue_counts"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
