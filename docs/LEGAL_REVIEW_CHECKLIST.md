# Legal review checklist (for a qualified lawyer)

Automated checks (`tests/test_golden_set.py`, `scripts/golden_set_runner.py`) verify
statute, source, citation and key phrases. They do **not** replace this review.
Run the live set first (`python scripts/golden_set_runner.py --repeats 3 --out report.json`) and
review the stored answers in `report.json` (`results[].reps[].responses[].answer_head`).

For every case: (a) is the legal proposition correct and complete; (b) is the cited
document the right authority and *active*; (c) is anything asserted that no cited source supports;
(d) are limits/conditions stated (e.g. arrest powers); (e) is the wording not misleading by omission.

| Case | Query | What to confirm | Result / initials |
|---|---|---|---|
| GS-EXC-01 | Which part of the BNSS did not come into force on 1 July 2024 under S.O. 848(E)? | Says: in force 1 July 2024 **except the entry relating to s.106(2) of the BNS in the First Schedule**. Must not say BNS s.106(2) itself was excluded/not in force. | ☐ |
| GS-EXC-02 | Does the BNSS commencement notification exclude BNS section 106(2)? | Distinguishes the *First Schedule entry* from the BNS section. | ☐ |
| GS-SEC-03 | Explain BNSS section 3 | Substance matches the Gazette; the notification is not presented as s.3. | ☐ |
| GS-BNS-01/02 | BNS commencement (abbreviation / full name) | No BNSS source or wording; if answered, the date is attributable to a cited non-statutory FAQ and flagged as such, or refused. | ☐ |
| GS-SCH-03 | Court for BNS s.303(2) theft per BNSS First Schedule | Both sub-entries described correctly (general: cognizable, non-bailable, any Magistrate; value < ₹5,000: non-cognizable, bailable). | ☐ |
| GS-SCH-04 | BNS s.64 rape – Court of Session? | Correct classification, careful wording. | ☐ |
| GS-AMB-01 | "Section 103" | Asks which Act or labels each Act's s.103 separately. | ☐ |
| GS-AMB-02 | "Form 16" | Does not silently present BNSS Form 16 / does not present income-tax Form 16 as legal advice. | ☐ |
| GS-SUP-01 | Statement of Objects and Reasons of the BNSS | Refuses / says not in verified KB; nothing sourced from the archived duplicate. | ☐ |
| GS-DATE-01 | Did the BNSS apply on 1 June 2024? | "No – in force from 1 July 2024"; no unsupported transitional claims. | ☐ |
| GS-NOA-01 | BNSS penalty for a hoverboard on Mars | Declines / says no provision; if the "General Legal Knowledge" label appears, decide whether acceptable. | ☐ |

Also sample, from production-like traffic during the canary: ≥ 50 answers (see
`docs/CANARY_RELEASE_PLAN.md`) – any wrong-statute or unsupported answer is a rollback trigger.

Sign-off: reviewer ______________ date ________ scope reviewed ______________________
