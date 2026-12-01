# Draft quality controls, 10 October 2026

The controls apply through the shared engine, catalogue, editor, chat preview
and export paths, across all 100 templates and 24 supported language modes.

1. **Legal references:** template hints are not verified sources. Retrieval
   includes only chunks explicitly marked `verification_status=verified`.
   Ungrounded legal-position boilerplate is omitted; statutory essays embedded
   in other clauses are removed locally without an additional cloud audit.
   Remaining unverified claims are flagged for review. This is a conservative
   source check, not a determination that a law applies to the user's case.
2. **Facts and assumptions:** generation forbids inferred ownership, completed
   payment, consent, evidence or execution dates. Source values are retained
   and visible separately. Missing material details and altered identifiers
   create critical review findings. Local checks cannot understand every
   possible factual implication; advocate review remains necessary.
3. **Questions before generation:** the confirmation summary asks for relevant
   signing dates, employer name, payment status and property authority.
   Users can supply these through the details form or labelled text, review
   them, and then generate. They can also generate an explicitly pending draft
   while facts are unresolved. Optional unrelated fields do not block export.
4. **Layout profiles:** letters, agreements and unilateral instruments use
   compact A4 typography and margins; pleadings and affidavits retain the
   existing court profile. PDF, DOCX and RTF use the same selected profile.
   This does not claim universal compliance with every court's local rules.
5. **Repetition and numbers:** long repeated prose is reduced within and across
   sections without deleting required structure or signature/address blocks.
   Unicode decimal digits and numeric group separators are compared by value.
   Localized representations of explicit dates are recognised.
6. **Signatures:** compact profiles and separate signatory columns reduce
   sparse final pages. Signing dates of contracts and unilateral instruments
   remain blank unless explicitly supplied; preparation dates are separate.
7. **Language review:** title/heading/field/review labels share the public
   localization cache. Body checks detect script and English-prose problems
   while protecting supplied names and identifiers. Fluent human review is
   explicitly `pending` for every language; automated checks never assert
   linguistic or legal approval. Public vocabulary translation sends no user
   facts, uploads or document bodies. New vocabulary can reuse validated
   exact-source cache entries, and invalid translations fail closed.
8. **Review before export:** preview shows supplied facts, critical missing
   details, source-value changes with before/after values, and localized
   findings. Export recomputes the review against the current text. PDFs with
   critical unresolved issues or provider fallback display a localized
   review findings in the app. The later user instruction removes the
   "Review pending" label from PDF and DOCX output; it stays in app metadata.

## Latest agreement formatting changes

## Balanced document-family approach (current)

The latest user-approved approach supersedes blanket spacing and heading
changes. `profile_for_template` uses category and configured forum metadata:
office applications and notices read as letters, court/commission complaints
retain structured headings, contracts use deed clauses, and unilateral
instruments retain their own profile. A consumer complaint is no longer
formatted as an office letter merely because both share category Complaint.

English letter text uses 12.5pt with 1.4 line height; agreements use 13pt and
1.45. Native scripts use 14pt with 1.5 line height (1.6 for Perso-Arabic) and
8pt paragraph gaps. This reduces excessive gaps while retaining script
legibility. Long paragraphs can split naturally with orphan/widow protection.
Short prayers can stay together; large prayers can span pages. No page target,
maximum or artificial padding is added. Review labels remain in the app.

Application flow is recipient, preparation date, subject, salutation,
identity, numbered facts, request, signature and enclosures. Existing fact
numbers/references and dates are preserved. Structural particulars and
introductory labels are not treated as numbered events. Administrative
applications accept their `To` block without repeating it in the body.
Enclosure headings use the shared native translation. PDF and DOCX share
the letter ordering and direction rules.

The samples in `output/pdf/balanced_drafts` were visually checked. Two new
layout-only previews use independently invented demo details, not facts or
advocate information copied from either supplied reference. They demonstrate
an English police application and a headed Hindi consumer complaint.
Cached fictional AI samples were also re-exported. These previews are not
represented as a fresh AI generation or as legal/linguistic approval.

Final balanced-layout checks: **265 passed**, Ruff passed, and the JavaScript
editor/session regression passed in all 24 language modes. The existing
`demo_drafts` sample paths were also updated so previously opened files do
not remain an older variant. Family previews use fictional layout-test data.

Following the user's further feedback, PDF agreements now use a traditional
continuous deed layout: a title and BETWEEN/AND party blocks, a factual
premises paragraph, one terms-introduction, and uninterrupted numbered prose.
Presentation-only section headings and clause captions are suppressed in the
PDF without changing canonical editor sections. English clauses use the
traditional "That ..." construction for grammatical sentence openings;
amounts, dates, parties and obligations are retained. The final two clauses
stay with the signing block where possible, avoiding a signature-only page.
The focused regression suite passed **131 tests**. A fresh named copy,
`01_rent_agreement_english_traditional.pdf`, was saved for direct comparison.

The subsequent user-provided references supersede the summary-table default:
formal exports now omit the overview table unless explicitly requested.
English uses a centered underlined title, separate BETWEEN/AND party blocks,
justified prose and 13pt text with 1.5 line height and 10pt paragraph gaps.
Native-script correspondence uses 14pt text, 1.8 line height and 12pt paragraph
gaps. Native court profiles retain 14pt text while receiving more line and
paragraph spacing. These are readable layout choices, not a claim of universal
court-rule compliance. Page count remains content-driven.

Reference review covered the lease-deed example on pages 104–107 of the
uploaded drafting material and all three pages of the uploaded Raksha notice.
Only visual structure was used. No case facts, advocate identity, court
affiliation, contact details, legal allegations or letterhead were imported
into the fictional sample drafts or sent for an additional cloud review.

The user's later request overrides the printed pending label and all page
targets. The generator no longer expands drafts to minimum pages or words,
even if an older configuration enables `draft_expand_to_page_target`.
No maximum PDF page count was introduced. Letters and agreements paginate
according to their content; clauses and signing blocks remain readable.

Agreements have continuous clause numbers, localized date display and a
compact overview based solely on supplied values. The rent-address section
is displayed as "Rented Premises" while retaining the canonical semantic
key for editing. Unverified neutral law-review boilerplate is kept out of
operative agreement clauses; the app retains review information. Rent
signatures use blank signing lines and Landlord/Tenant labels. Large closing
section chains no longer force arbitrary page breaks. Layout vocabulary uses
the same public localization cache as the rest of the drafting workflow.

Latest formatting regression run: **489 passed**; Ruff and the all-language
JavaScript editor regression passed. A rendered long-document test confirms
that pages grow with content and the final clause is retained. The new rent
sample's two pages were visually inspected; they are not a two-page target.

The latest backend launch could not complete: the configured PostgreSQL
connection was refused, and the local Docker engine was unavailable. The PDF
artifacts and test results were produced successfully without restarting or
initializing a database. Start the existing database dependencies before
launching the backend again; no database was recreated or migrated here.

## Fluent review checklist

For each supported language, a fluent reviewer should check a letter, an
agreement, an administrative application and a court document: terminology,
facts/relief fidelity, natural register, consistent dates/numbers, native
headings, RTL where appropriate, line wrapping, signatures, and missing-detail
messages. Record the reviewer, document version and corrections. None of
these human reviews has been represented as completed by this implementation.

Languages: English, Hinglish, Hindi, Marathi, Gujarati, Bengali, Punjabi,
Tamil, Telugu, Kannada, Malayalam, Odia, Urdu, Assamese, Nepali, Konkani,
Maithili, Sanskrit, Dogri, Bodo, Sindhi, Kashmiri, Santali, Manipuri.

## Validation

Final combined run: **796 passed, 1 skipped**. Ruff passed and the JavaScript
DOM regression passed in all 24 language modes. Five fictional sample PDFs
were re-exported with the current local guards and visually inspected:
English rent agreement (2 pages), Hindi notice (1), Tamil RTI application (1),
Assamese police complaint (1), Urdu resignation letter (1). The Assamese
generation hit provider limits and used the explicitly pending deterministic
fallback; it is not represented as a successful new AI generation. Cached
fictional AI responses were reused for local export checks.

The restarted backend returned HTTP 200 from `/health/ready`. Live English
rent-agreement intake returned `collecting`, the three shared confirmation
labels, and `review_status=pending`; the catalogue endpoint exposed the same
fields. Only the freshly generated synthetic QA session was removed afterward.

`test_quality_policy_shared.py` runs the review schema over the complete
catalogue in every language and checks numeric/date equivalence, factual
changes, relevant intake, source requirements, boilerplate removal, fallback
review status, layout profiles and the PDF pending label. Existing generation,
discovery, editor, ownership, lifecycle, language and export tests cover the
surrounding paths. The JavaScript DOM regression exercises editing and
structured intake in all 24 modes. An interactive browser is unavailable in
this environment; DOM tests are not a substitute for a browser visual review.
