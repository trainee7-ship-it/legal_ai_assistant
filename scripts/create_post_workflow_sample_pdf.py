from pathlib import Path

from weasyprint import HTML


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "post_implementation_draft_sample.pdf"


HTML_TEXT = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  @page {
    size: A4;
    margin: 19mm 19mm 20mm 23mm;
    @bottom-left { content: "AI-assisted draft - Advocate review recommended"; font: 8pt Arial; color: #6b7280; }
    @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 8pt Arial; color: #6b7280; }
  }
  * { box-sizing: border-box; }
  body { font-family: "Times New Roman", serif; color: #151515; font-size: 11.2pt; line-height: 1.52; margin: 0; }
  .workflow-banner { font-family: Arial, sans-serif; border: 1px solid #b9c9d8; background: #f4f8fb; padding: 9px 12px; margin-bottom: 18px; color: #24435d; font-size: 8.5pt; }
  .workflow-banner strong { color: #15324a; }
  h1 { text-align: center; font-size: 15pt; letter-spacing: 1.2px; margin: 3px 0 4px; text-decoration: underline; }
  .meta { text-align: center; font: 8.5pt Arial, sans-serif; color: #555; margin-bottom: 22px; }
  .address { margin-bottom: 16px; }
  .subject { margin: 18px 0 15px; font-weight: bold; text-align: justify; }
  p { margin: 0 0 10px; text-align: justify; }
  .numbered { display: grid; grid-template-columns: 22px 1fr; gap: 0; margin-bottom: 10px; }
  .numbered .n { font-weight: bold; }
  .section-title { font-weight: bold; text-transform: uppercase; font-size: 10.5pt; letter-spacing: .35px; border-bottom: 1px solid #444; padding-bottom: 2px; margin: 18px 0 11px; break-after: avoid; page-break-after: avoid; }
  .demand { border-left: 3px solid #2f536f; background: #f8fafb; padding: 10px 13px; margin: 12px 0 15px; }
  .signature { margin-top: 28px; width: 48%; margin-left: auto; }
  .signature-line { margin-top: 38px; border-top: 1px solid #333; padding-top: 4px; }
  .annexure-item { display: grid; grid-template-columns: 22px 1fr; margin: 0 0 6px 4px; }
  .review-card { break-inside: avoid; margin-top: 25px; border: 1px solid #aeb9c2; font-family: Arial, sans-serif; font-size: 8.5pt; }
  .review-head { background: #243f55; color: white; padding: 7px 10px; font-weight: bold; }
  .review-grid { display: grid; grid-template-columns: 1fr 1fr; }
  .review-item { padding: 7px 10px; border-top: 1px solid #d9dfe4; }
  .review-item:nth-child(odd) { border-right: 1px solid #d9dfe4; }
  .ok { color: #17633a; font-weight: bold; }
  .note { margin-top: 7px; font: 7.7pt Arial, sans-serif; color: #68717a; }
</style>
</head>
<body>
  <div class="workflow-banner"><strong>POST-IMPLEMENTATION PREVIEW</strong> &nbsp; Facts confirmed &nbsp;|&nbsp; Automated checks passed &nbsp;|&nbsp; Version 1 &nbsp;|&nbsp; Fictional demonstration data</div>

  <h1>LEGAL NOTICE</h1>
  <div class="meta">FOR PAYMENT OF OUTSTANDING RENT AND VACATION OF PREMISES</div>

  <div class="address">
    <strong>By Registered Post / E-mail</strong><br><br>
    <strong>To,</strong><br>
    Mr. Amit Sharma<br>
    B-21, Sector 62<br>
    Noida, Gautam Buddha Nagar<br>
    Uttar Pradesh - 201309
  </div>

  <div class="subject">Subject: Notice calling upon you to pay outstanding rent of INR 60,000 and hand over vacant possession of the rented premises.</div>

  <p>Sir,</p>
  <p>Under instructions from and on behalf of my client, Mr. Rajesh Kumar, resident of A-14, Sector 50, Noida, Uttar Pradesh, I hereby serve upon you the following legal notice:</p>

  <div class="section-title">Statement of Facts</div>

  <div class="numbered"><div class="n">1.</div><div>That my client is the landlord of the residential premises bearing No. B-21, Sector 62, Noida, Gautam Buddha Nagar, Uttar Pradesh (hereinafter referred to as the "rented premises").</div></div>
  <div class="numbered"><div class="n">2.</div><div>That you were inducted as a tenant in the rented premises under a written rent agreement dated 01 January 2026 at a monthly rent of INR 20,000, exclusive of electricity and other consumption-based charges.</div></div>
  <div class="numbered"><div class="n">3.</div><div>That, according to the records and facts supplied by my client, rent for the months of July 2026, August 2026 and September 2026 remains unpaid. The total outstanding rent claimed as on the date of this notice is therefore INR 60,000.</div></div>
  <div class="numbered"><div class="n">4.</div><div>That my client states that reminders requesting payment of the outstanding rent were sent to you through messages dated 10 August 2026 and 05 September 2026. Copies of the available messages are identified in the annexure list below.</div></div>
  <div class="numbered"><div class="n">5.</div><div>That despite the aforesaid reminders, the claimed outstanding amount has not been received by my client. This statement records my client's assertion and is subject to verification against the payment records of both parties.</div></div>

  <div class="section-title">Demand</div>
  <div class="demand">You are hereby called upon to pay the outstanding rent of <strong>INR 60,000 (Indian Rupees Sixty Thousand only)</strong> and hand over peaceful and vacant possession of the rented premises within <strong>15 days from receipt of this notice</strong>, being the relief and compliance period expressly confirmed by my client.</div>

  <div class="numbered"><div class="n">6.</div><div>In the event of non-compliance within the stated period, my client reserves the right to seek such remedies as may be available under the applicable law, at your risk as to costs and consequences, after obtaining appropriate legal advice.</div></div>

  <div class="section-title">Annexures</div>
  <div class="annexure-item"><div>1.</div><div>Copy of rent agreement dated 01 January 2026.</div></div>
  <div class="annexure-item"><div>2.</div><div>Copies of messages dated 10 August 2026 and 05 September 2026.</div></div>
  <div class="annexure-item"><div>3.</div><div>Statement identifying rent payments received up to June 2026.</div></div>

  <p style="margin-top:18px">A copy of this notice has been retained in the office for record and further action.</p>

  <div class="signature">
    <div><strong>Place:</strong> Noida</div>
    <div><strong>Date:</strong> 02 November 2026</div>
    <div class="signature-line"><strong>Advocate</strong><br>For Mr. Rajesh Kumar</div>
  </div>

  <div class="review-card">
    <div class="review-head">AUTOMATED DRAFT REVIEW - DEMONSTRATION</div>
    <div class="review-grid">
      <div class="review-item"><span class="ok">PASSED</span> Confirmed facts preserved</div>
      <div class="review-item"><span class="ok">PASSED</span> Names, dates and amounts consistent</div>
      <div class="review-item"><span class="ok">PASSED</span> No unsupported statutory citation</div>
      <div class="review-item"><span class="ok">PASSED</span> Requested relief retained</div>
      <div class="review-item"><span class="ok">PASSED</span> Document structure complete</div>
      <div class="review-item"><span class="ok">PASSED</span> Export eligible after approval</div>
    </div>
  </div>
  <div class="note">This sample demonstrates the intended workflow and visual format. All names, addresses, dates and facts are fictional. It is not legal advice and must not be issued or filed.</div>
</body>
</html>
"""


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=HTML_TEXT, base_url=str(ROOT)).write_pdf(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
