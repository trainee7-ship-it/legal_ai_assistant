"""Deterministic completeness rules for high-risk fallback drafts.

The rules are deliberately fact-neutral: they improve the structure produced
when every LLM provider is unavailable without inventing commercial terms.
User-supplied terms always remain first and unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_COMMON_CONTRACT_CLAUSES: tuple[str, ...] = (
    "Each party shall perform its obligations in good faith and shall promptly provide the information and cooperation reasonably required for performance of this agreement.",
    "Either party may terminate this agreement for an uncured material breach after written notice and a reasonable cure period, or on any other ground expressly recorded in the agreed terms.",
    "Neither party may transfer its rights or obligations under this agreement without the prior written consent of the other party, except where applicable law permits otherwise.",
    "A failure or delay in enforcing any provision shall not operate as a waiver. Any waiver must be specific and recorded in writing by the party granting it.",
    "If any provision is held invalid or unenforceable, it shall be read down to the minimum extent necessary and the remaining provisions shall continue in effect.",
    "This document, together with its schedules and written amendments, records the entire understanding between the parties concerning its subject matter. Any amendment must be in writing and signed by both parties.",
    "Notices under this agreement shall be in writing and delivered to the addresses stated above, or to a replacement address notified in writing, by a mode that provides proof of delivery.",
    "Each party shall comply with the laws applicable to its own performance and shall bear the taxes, duties and statutory charges allocated to it by law or expressly under this agreement.",
    "Disputes shall first be addressed through good-faith discussions. If unresolved, either party may pursue the remedies available before the court or forum having lawful jurisdiction.",
)

_SPECIAL_CONTRACT_CLAUSES: dict[str, tuple[str, ...]] = {
    "rent_agreement": (
        "The premises shall be used only for the purpose recorded in the agreed terms. No subletting, transfer of occupation or change of use is permitted except with prior written consent and subject to applicable law.",
        "Rent, security deposit and every other monetary charge shall be paid only in the amount, manner and time expressly recorded in this agreement, against a traceable payment record where reasonably available.",
        "Electricity, water, society charges and other utilities shall be borne in the allocation expressly agreed by the parties. Meter readings, bills and payment records shall be retained for final reconciliation.",
        "The parties shall perform their respective repair and maintenance responsibilities as recorded in the agreed terms and shall promptly notify the other of material damage, unsafe conditions or repairs that cannot reasonably be deferred.",
        "The security deposit shall be accounted for and refunded in accordance with the agreed timeline after handover, subject only to documented lawful deductions and a written reconciliation supplied to the tenant.",
        "The landlord or an authorised representative may inspect the premises on reasonable prior notice at a reasonable time, except where immediate access is reasonably required to address an emergency or prevent material damage.",
        "No structural alteration, permanent installation or material change to the premises shall be made without the prior written consent required by the agreed terms and any approval required by applicable law.",
        "On expiry or lawful termination, the tenant shall hand over peaceful possession with the keys, access devices and supplied fixtures, subject to reasonable wear and tear and the parties' documented condition record.",
        "Any inventory, fixture list, meter reading, photograph or condition report signed or acknowledged by the parties shall form part of the handover record and shall be read with this agreement.",
        "Stamp duty, registration, notarisation and related execution formalities shall be completed where applicable, with costs borne in the allocation agreed by the parties and verified for the place of execution.",
        "A party alleging breach shall give written particulars and the cure opportunity, if any, stated in the agreed terms before termination, without limiting urgent remedies that applicable law does not permit the parties to exclude.",
        "At final handover the parties should record possession, keys, meter readings, outstanding utilities, the condition of fixtures and the deposit reconciliation in a dated written memorandum signed or acknowledged by both sides.",
    ),
    "appointment_letter": (
        "Employment is subject to the employee performing the stated duties, observing lawful workplace policies, maintaining confidentiality and complying with reasonable directions connected with the role.",
        "Salary, benefits, working hours, leave, probation and notice shall be governed by the accepted employment terms, applicable policy and mandatory employment law; no term shall reduce a non-waivable statutory right.",
        "On separation, the employee shall return employer property and confidential records, and the employer shall process lawful dues and employment records within the applicable period.",
    ),
    "offer_letter": (
        "This offer remains subject to acceptance within the stated period and to completion of any lawful identity, qualification, reference or background verification disclosed to the candidate.",
        "The employment relationship shall commence only on the agreed joining date and shall be governed by the final appointment terms, workplace policies and applicable employment law.",
        "Any condition affecting compensation, probation, place of work or notice must be recorded in the accepted employment documents and cannot be altered by an informal oral assurance.",
    ),
    "consultancy_agreement": (
        "The consultant shall perform the agreed services with reasonable skill and care, meet agreed milestones and promptly disclose any circumstance likely to cause delay.",
        "Fees become payable against the agreed deliverables and valid invoices, subject to applicable withholding taxes. Approved out-of-pocket expenses require supporting records.",
        "Unless expressly agreed otherwise, pre-existing intellectual property remains with its owner; ownership or licence of project deliverables shall follow the written commercial terms.",
    ),
    "service_agreement": (
        "The service provider shall perform the agreed scope with reasonable skill and care, follow documented service levels and correct a material deficiency within a reasonable notified period.",
        "Charges are payable against valid invoices in accordance with the agreed schedule, subject to applicable taxes and withholding. A disputed amount shall be identified with reasons without delaying undisputed payment.",
        "Confidential information shall be used only for performing the services and protected with reasonable safeguards; legally compelled disclosure shall, where lawful, be notified in advance.",
    ),
    "vendor_agreement": (
        "The vendor shall supply conforming goods or services within the agreed schedule and shall promptly replace or correct any item rejected for a documented material defect.",
        "Prices, taxes, delivery, inspection and payment shall follow the accepted purchase terms. Payment does not by itself waive a latent defect or a written warranty.",
        "The vendor shall maintain records reasonably necessary to verify performance and shall protect confidential business, customer and security information received for the engagement.",
    ),
    "nda_agreement": (
        "Confidential Information means non-public information disclosed for the stated purpose in oral, written, electronic or other form, including business, technical, customer and financial information.",
        "Confidential Information excludes information that the recipient can document was already lawfully known, independently developed, publicly available without breach, or lawfully received from a third party.",
        "The recipient shall use Confidential Information only for the stated purpose, disclose it only to persons with a need to know and equivalent duties, and apply reasonable safeguards against unauthorised use or disclosure.",
        "On written request or termination, the recipient shall return or securely destroy Confidential Information, subject to legal retention requirements and routine protected backups.",
    ),
    "loan_agreement": (
        "The lender shall disburse the loan in the agreed manner, and the borrower shall repay principal, interest and lawful charges according to the written repayment schedule.",
        "A payment default or material breach must be notified to the borrower, who shall receive any cure period required by the agreement or applicable law before acceleration or enforcement.",
        "Any security, guarantee, prepayment right, interest variation or recovery charge is effective only to the extent clearly recorded and permitted by applicable law.",
    ),
    "lease_deed": (
        "The lessee shall use the premises only for the agreed lawful purpose, keep the premises reasonably maintained and avoid nuisance or unauthorised structural alteration.",
        "Rent, deposit, utilities, maintenance, taxes and permitted deductions shall be dealt with according to the written financial terms and supported by receipts or accounts where appropriate.",
        "Entry for inspection or repair shall be on reasonable prior notice except in an emergency. On termination, possession and refundable security shall be handled after lawful adjustment of documented dues.",
    ),
    "leave_and_licence_agreement": (
        "The permission granted is personal, limited to the agreed purpose and period, and does not create any interest in the premises beyond what applicable law recognises.",
        "Licence fee, deposit, utilities, maintenance and lawful deductions shall follow the written financial terms, with receipts or supporting accounts where appropriate.",
        "On expiry or lawful termination, the licensee shall vacate and return access devices, and the licensor shall account for the refundable deposit after documented adjustments.",
    ),
    "gift_deed": (
        "The donor declares that the transfer is voluntary and without monetary consideration, subject to the title and encumbrance particulars expressly disclosed in this deed.",
        "The donee accepts the gift during the donor's lifetime. Delivery of possession and documents shall occur in the manner stated in the deed and recognised by applicable law.",
        "Stamp duty, registration, mutation and incidental charges shall be borne as stated by the parties and completed where applicable law requires them.",
    ),
    "partition_deed": (
        "The parties confirm that the allocation recorded in this deed is intended as a full and final partition of the described joint property, subject to disclosed encumbrances and third-party rights.",
        "Possession, original documents, common facilities, easements, liabilities and future taxes shall be divided or shared in the manner recorded in the schedules.",
        "Each party shall execute documents reasonably required for mutation or registration and shall not interfere with another party's lawful enjoyment of the allotted share.",
    ),
    "relinquishment_deed": (
        "The releasor voluntarily relinquishes only the right, title and interest described in this deed in favour of the releasee, subject to disclosed encumbrances and applicable law.",
        "The releasee accepts the relinquishment. Possession and title documents shall be dealt with as recorded, without implying a warranty not expressly given.",
        "The parties shall cooperate with registration and mutation requirements and bear stamp duty and incidental charges in the manner stated in the deed or required by law.",
    ),
    "partnership_agreement": (
        "Capital contributions, profit and loss sharing, drawings and partner remuneration shall follow the written financial terms and be reflected in proper books of account open to each partner.",
        "Ordinary matters may be decided as agreed, but admission of a partner, change of business, transfer of an interest or disposal of a material asset requires the consent specified in this agreement.",
        "Retirement, death, incapacity, expulsion or dissolution shall trigger preparation of accounts, valuation and settlement of the outgoing partner's interest in accordance with the agreement and applicable law.",
    ),
    "indemnity_agreement": (
        "The indemnifying party shall protect the indemnified party only against the losses, claims, liabilities and reasonable costs falling within the expressly stated scope of indemnity.",
        "The indemnified party shall give prompt notice of a covered third-party claim, provide reasonable cooperation and avoid admitting liability or settling the claim without required consent.",
        "The indemnified party shall take reasonable steps to mitigate loss. No amount may be recovered twice for the same loss, and exclusions or limits remain subject to applicable law.",
    ),
    "settlement_agreement": (
        "The settlement obligations and payment, if any, shall be performed by the stated dates and against any documents or steps expressly made conditions of performance.",
        "Upon complete performance, the parties release only the claims identified in this agreement; unknown claims and non-waivable statutory rights are affected only to the extent clearly stated and legally permitted.",
        "No party admits liability merely by entering this settlement. A material default preserves the non-defaulting party's rights under the settlement and applicable law.",
    ),
    "mou_agreement": (
        "The parties shall nominate contact persons, cooperate on the stated objectives and document any approved work plan, responsibility, milestone or budget before committing resources.",
        "Except for provisions expressly stated to be binding, this memorandum records present intentions and does not compel either party to enter a later transaction.",
        "Each party bears its own costs unless a signed work order states otherwise, and neither party may represent that it can bind the other.",
    ),
    "business_proposal": (
        "The proposed scope, assumptions, deliverables, timetable and responsibilities are subject to confirmation in a signed definitive agreement or accepted work order.",
        "Quoted prices, taxes, expenses and payment milestones remain valid only for the stated validity period and may change if the agreed scope or assumptions change.",
        "Neither party is bound to proceed until authorised representatives accept the final terms in writing; confidential proposal material may be used only for evaluating the proposed engagement.",
    ),
}

_TESTAMENTARY_CLAUSES: dict[str, tuple[str, ...]] = {
    "last_will_and_testament": (
        "I declare that I am making this Will voluntarily, while of sound disposing mind, and without coercion or undue influence.",
        "I revoke all earlier wills and codicils made by me, subject to any limitation that applicable law may impose.",
        "My executor shall first discharge my lawful debts, funeral expenses and administration expenses from my estate.",
        "The executor may collect, protect, manage and realise estate assets and take steps reasonably necessary to administer the estate according to this Will and applicable law.",
        "Any asset not specifically disposed of shall form part of my residuary estate and shall pass in the manner stated in this Will; any unresolved beneficiary detail must be completed before execution.",
        "If a named beneficiary does not survive me, the relevant gift shall be dealt with according to the substitute or residuary direction recorded in this Will and applicable succession law.",
    ),
    "general_power_of_attorney": (
        "The attorney may act only for the purposes and within the authority expressly stated in this instrument and shall not delegate that authority unless delegation is expressly permitted.",
        "The attorney shall act honestly, keep reasonable records of material transactions and, on request, account to the principal or a person lawfully entitled to seek such account.",
        "Any power concerning immovable property, banking, litigation, tax, registration or execution of documents is limited by the description and conditions recorded in this instrument and by applicable law.",
        "The attorney shall avoid an undisclosed conflict of interest and shall not use the authority for personal benefit except as expressly authorised.",
        "This authority may be revoked by written notice, subject to rights already lawfully created and any rule making the authority irrevocable for a stated interest.",
        "The authority ends on an event that terminates it under this instrument or applicable law, and the attorney shall then return the principal's documents and property.",
    ),
}

_HINDI_COMMON_CONTRACT_CLAUSES: tuple[str, ...] = (
    "प्रत्येक पक्ष अपने दायित्व सद्भावपूर्वक पूरा करेगा और इस समझौते के पालन के लिए यथोचित आवश्यक सूचना तथा सहयोग समय पर देगा।",
    "किसी महत्वपूर्ण उल्लंघन की लिखित सूचना और उसे सुधारने के उचित अवसर के बाद दूसरा पक्ष इस समझौते को समाप्त कर सकता है। अन्य समाप्ति अधिकार लिखित शर्तों और लागू विधि के अधीन होंगे।",
    "कोई पक्ष दूसरे पक्ष की पूर्व लिखित सहमति के बिना अपने अधिकार या दायित्व हस्तांतरित नहीं करेगा, सिवाय उस स्थिति के जहां लागू विधि इसकी अनुमति देती हो।",
    "किसी प्रावधान को लागू करने में विलंब या चूक उस प्रावधान का त्याग नहीं मानी जाएगी। किसी भी त्याग को विशिष्ट रूप से लिखित में दर्ज करना आवश्यक होगा।",
    "यदि कोई प्रावधान अवैध या अप्रवर्तनीय पाया जाता है, तो उसे आवश्यक न्यूनतम सीमा तक संशोधित रूप में पढ़ा जाएगा और शेष प्रावधान प्रभावी बने रहेंगे।",
    "यह दस्तावेज और इसकी अनुसूचियां विषय-वस्तु संबंधी पक्षकारों की पूर्ण सहमति अभिलिखित करते हैं। कोई संशोधन तभी प्रभावी होगा जब वह लिखित हो और दोनों पक्षों द्वारा हस्ताक्षरित हो।",
    "इस समझौते के अंतर्गत प्रत्येक सूचना लिखित रूप में ऊपर दिए पते अथवा लिखित रूप से सूचित नए पते पर ऐसे माध्यम से भेजी जाएगी जिससे प्रेषण या वितरण का प्रमाण उपलब्ध हो।",
    "प्रत्येक पक्ष अपने कार्य-निष्पादन पर लागू विधियों का पालन करेगा और विधि या लिखित शर्तों के अनुसार उस पर लगाए गए कर, शुल्क तथा वैधानिक देयताओं का वहन करेगा।",
    "विवाद होने पर पक्षकार पहले सद्भावपूर्वक बातचीत द्वारा समाधान का प्रयास करेंगे। समाधान न होने पर कोई भी पक्ष विधिसम्मत क्षेत्राधिकार वाले न्यायालय या मंच के समक्ष उपलब्ध उपचार प्राप्त कर सकेगा।",
)

_HINDI_TESTAMENTARY_CLAUSES: dict[str, tuple[str, ...]] = {
    "last_will_and_testament": (
        "मैं घोषित करता/करती हूं कि यह वसीयत अपनी स्वतंत्र इच्छा से, स्वस्थ चित्त अवस्था में तथा किसी दबाव या अनुचित प्रभाव के बिना बना रहा/रही हूं।",
        "मैं अपने द्वारा पूर्व में बनाई गई सभी वसीयतों और परिशिष्टों को लागू विधि की सीमाओं के अधीन निरस्त करता/करती हूं।",
        "मेरा निष्पादक सर्वप्रथम मेरी विधिसम्मत देनदारियों, अंतिम संस्कार व्यय और संपदा प्रशासन के उचित व्यय का भुगतान करेगा।",
        "निष्पादक संपदा की संपत्तियों को एकत्र, सुरक्षित, प्रबंधित और आवश्यकतानुसार विक्रय कर सकेगा तथा इस वसीयत के प्रशासन हेतु विधिसम्मत कदम उठा सकेगा।",
        "जिस संपत्ति का विशेष निपटान नहीं किया गया है वह अवशिष्ट संपदा का भाग होगी और इस वसीयत में दर्ज निर्देश तथा लागू उत्तराधिकार विधि के अनुसार वितरित होगी।",
    ),
    "general_power_of_attorney": (
        "अभिकर्ता केवल इस लिखत में स्पष्ट रूप से दिए गए उद्देश्य और अधिकार की सीमा के भीतर कार्य करेगा तथा स्पष्ट अनुमति के बिना अधिकार आगे प्रत्यायोजित नहीं करेगा।",
        "अभिकर्ता ईमानदारी से कार्य करेगा, महत्वपूर्ण लेन-देन का उचित अभिलेख रखेगा और मांग किए जाने पर प्रधान को पूरा हिसाब देगा।",
        "अचल संपत्ति, बैंक, वाद, कर, पंजीकरण अथवा दस्तावेज निष्पादन संबंधी प्रत्येक शक्ति इस लिखत में दर्ज विवरण, शर्तों और लागू विधि से सीमित होगी।",
        "अभिकर्ता अघोषित हित-संघर्ष से बचेगा और स्पष्ट अनुमति के अतिरिक्त इस अधिकार का अपने निजी लाभ के लिए उपयोग नहीं करेगा।",
        "यह अधिकार लिखित सूचना द्वारा निरस्त किया जा सकता है, किंतु पहले से विधिसम्मत रूप से सृजित अधिकार और लागू विधि के नियम सुरक्षित रहेंगे।",
    ),
}


def expanded_contract_clauses(template_id: str, supplied: Iterable[str]) -> list[str]:
    """Return supplied clauses followed by safe completeness clauses."""
    clauses = [item.strip() for item in supplied if item.strip()]
    existing = " ".join(clauses).casefold()
    additions = (*_SPECIAL_CONTRACT_CLAUSES.get(template_id, ()), *_COMMON_CONTRACT_CLAUSES)
    for clause in additions:
        signature = " ".join(clause.casefold().split()[:6])
        if signature not in existing:
            clauses.append(clause)
    return clauses


def contract_fallback_clauses(template_id: str) -> tuple[str, ...]:
    """Fixed, fact-neutral clauses safe to localize without user data."""
    return (*_SPECIAL_CONTRACT_CLAUSES.get(template_id, ()), *_COMMON_CONTRACT_CLAUSES)


def expanded_localized_contract_clauses(
    template_id: str, supplied: Iterable[str], language: str
) -> list[str]:
    """Append cached native versions of the same safe fallback clauses."""
    from app.drafting.public_localization import localized_public

    clauses = [item.strip() for item in supplied if item.strip()]
    existing = " ".join(clauses).casefold()
    for original in contract_fallback_clauses(template_id):
        clause = localized_public("source:" + original, language, original).strip()
        signature = " ".join(clause.casefold().split()[:6])
        if signature and signature not in existing:
            clauses.append(clause)
            existing += " " + clause.casefold()
    return clauses


def expanded_testamentary_clauses(template_id: str, supplied: Iterable[str]) -> list[str]:
    clauses = [item.strip() for item in supplied if item.strip()]
    clauses.extend(_TESTAMENTARY_CLAUSES.get(template_id, ()))
    return clauses


def expanded_hindi_contract_clauses(supplied: Iterable[str]) -> list[str]:
    clauses = [item.strip() for item in supplied if item.strip()]
    clauses.extend(_HINDI_COMMON_CONTRACT_CLAUSES)
    return clauses


def expanded_hindi_testamentary_clauses(template_id: str, supplied: Iterable[str]) -> list[str]:
    clauses = [item.strip() for item in supplied if item.strip()]
    clauses.extend(_HINDI_TESTAMENTARY_CLAUSES.get(template_id, ()))
    return clauses


def required_clause_labels(template_id: str) -> tuple[str, ...]:
    """Stable checklist exposed to audits and future UI validation."""
    if template_id in _TESTAMENTARY_CLAUSES:
        return ("authority/disposition", "safeguards", "ending/revocation", "witness execution")
    if template_id in _SPECIAL_CONTRACT_CLAUSES:
        return (
            "subject-specific obligations",
            "term and termination",
            "notices",
            "assignment and waiver",
            "severability and amendments",
            "compliance and dispute resolution",
            "signatures",
        )
    return ()


_COVERAGE_PATTERNS: dict[str, tuple[str, ...]] = {
    "subject-specific obligations": (
        r"reasonable skill|scope|deliverables|employment|vendor|loan|rent|licen[cs]e|gift|partition|relinquish|settlement|memorandum|confidential information|capital contributions|indemnif",
    ),
    "term and termination": (r"terminat|expiry|separation|revok",),
    "notices": (r"notices? under this agreement|proof of delivery",),
    "assignment and waiver": (r"transfer its rights|assignment", r"waiver"),
    "severability and amendments": (r"invalid or unenforceable|severab", r"amendment"),
    "compliance and dispute resolution": (r"applicable law", r"disputes?|lawful jurisdiction"),
    "signatures": (r"signature",),
    "authority/disposition": (r"attorney may|executor shall|estate|authority expressly stated",),
    "safeguards": (r"records|account|debts|expenses|conflict of interest",),
    "ending/revocation": (r"revok|authority ends|residuary estate",),
    "witness execution": (r"witness", r"signed and executed|attestation"),
}


def missing_required_clause_labels(template_id: str, text: str) -> tuple[str, ...]:
    """Return checklist items not evidenced in rendered draft text."""
    normalized = " ".join(text.casefold().split())
    missing: list[str] = []
    for label in required_clause_labels(template_id):
        patterns = _COVERAGE_PATTERNS[label]
        if not all(re.search(pattern, normalized) for pattern in patterns):
            missing.append(label)
    return tuple(missing)
