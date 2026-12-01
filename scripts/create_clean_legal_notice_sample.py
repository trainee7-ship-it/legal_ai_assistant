from pathlib import Path

from weasyprint import HTML


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "post_implementation_clean_legal_notice.pdf"


DOCUMENT = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  @page {
    size: A4;
    margin: 22mm 20mm 22mm 27mm;
    @bottom-left {
      content: "AI-assisted draft - Advocate review recommended";
      font: 8pt Arial, sans-serif;
      color: #666;
    }
    @bottom-right {
      content: "Page " counter(page) " of " counter(pages);
      font: 8pt Arial, sans-serif;
      color: #666;
    }
  }

  body {
    margin: 0;
    color: #111;
    font-family: "Times New Roman", serif;
    font-size: 11.5pt;
    line-height: 1.48;
  }

  h1 {
    margin: 0 0 20px;
    text-align: center;
    font-size: 15pt;
    letter-spacing: 1.25px;
    text-decoration: underline;
  }

  p {
    margin: 0 0 10px;
    text-align: justify;
    widows: 2;
    orphans: 2;
  }

  .delivery { font-weight: bold; margin-bottom: 17px; }
  .recipient { margin-bottom: 17px; line-height: 1.45; }
  .subject { font-weight: bold; margin: 15px 0; }
  .salutation { margin-bottom: 12px; }

  .para {
    display: grid;
    grid-template-columns: 25px 1fr;
    column-gap: 0;
    margin: 0 0 10px;
    break-inside: avoid;
    page-break-inside: avoid;
  }

  .para-number { font-weight: bold; }
  .para-text { text-align: justify; widows: 2; orphans: 2; }

  .closing-copy { margin-top: 17px; }

  .signature {
    width: 48%;
    margin: 28px 0 0 auto;
    break-inside: avoid;
  }

  .signature-space {
    height: 34px;
    border-bottom: 1px solid #333;
    margin-bottom: 5px;
  }

  .enclosures {
    margin-top: 24px;
    break-inside: avoid;
    font-size: 10.5pt;
  }

  .enclosure-row {
    display: grid;
    grid-template-columns: 24px 1fr;
    margin-top: 4px;
  }
</style>
</head>
<body>
  <h1>LEGAL NOTICE</h1>

  <div class="delivery">BY REGISTERED POST A.D. / E-MAIL</div>

  <div class="recipient">
    <strong>To,</strong><br>
    Mr. Amit Sharma<br>
    B-21, Sector 62<br>
    Noida, Gautam Buddha Nagar<br>
    Uttar Pradesh - 201309
  </div>

  <p class="subject">Subject: Legal notice for payment of outstanding rent of INR 60,000 and delivery of vacant possession of the rented premises.</p>

  <p class="salutation">Sir,</p>

  <p>Under instructions from and on behalf of my client, Mr. Rajesh Kumar, resident of A-14, Sector 50, Noida, Gautam Buddha Nagar, Uttar Pradesh, I hereby serve upon you the following legal notice:</p>

  <div class="para"><div class="para-number">1.</div><div class="para-text">That my client is the landlord of the residential premises bearing No. B-21, Sector 62, Noida, Gautam Buddha Nagar, Uttar Pradesh, hereinafter referred to as the "rented premises".</div></div>

  <div class="para"><div class="para-number">2.</div><div class="para-text">That you were inducted as a tenant in the rented premises under a written rent agreement dated 01 January 2026 at a monthly rent of INR 20,000, exclusive of electricity and other consumption-based charges.</div></div>

  <div class="para"><div class="para-number">3.</div><div class="para-text">That, according to the facts and payment records supplied by my client, rent for July 2026, August 2026 and September 2026 remains unpaid. The total outstanding rent claimed as on the date of this notice is INR 60,000 (Indian Rupees Sixty Thousand only).</div></div>

  <div class="para"><div class="para-number">4.</div><div class="para-text">That my client states that reminders requesting payment of the outstanding rent were sent to you through messages dated 10 August 2026 and 05 September 2026. Copies of the available messages have been retained for record.</div></div>

  <div class="para"><div class="para-number">5.</div><div class="para-text">That despite the aforesaid reminders, the claimed outstanding amount has not been received by my client. This statement records my client's assertion and remains subject to verification against the payment records maintained by the parties.</div></div>

  <div class="para"><div class="para-number">6.</div><div class="para-text">That my client has instructed me to call upon you to clear the aforesaid outstanding rent and to hand over peaceful and vacant possession of the rented premises. No amount other than the confirmed outstanding rent stated above is claimed in this notice.</div></div>

  <div class="para"><div class="para-number">7.</div><div class="para-text">You are, therefore, hereby called upon to pay to my client the outstanding sum of INR 60,000 (Indian Rupees Sixty Thousand only) and to hand over peaceful and vacant possession of the rented premises within 15 days from the date of receipt of this notice.</div></div>

  <div class="para"><div class="para-number">8.</div><div class="para-text">In the event of your failure to comply with this notice within the aforesaid period, my client shall be at liberty to pursue such remedies as may be available under the applicable law, after obtaining appropriate legal advice, at your risk as to costs and consequences.</div></div>

  <p class="closing-copy">A copy of this notice has been retained in my office for record and further action.</p>

  <div class="signature">
    <div><strong>Place:</strong> Noida</div>
    <div><strong>Date:</strong> 02 November 2026</div>
    <div class="signature-space"></div>
    <div><strong>Advocate</strong></div>
    <div>For Mr. Rajesh Kumar</div>
  </div>

  <div class="enclosures">
    <strong>Enclosures:</strong>
    <div class="enclosure-row"><div>1.</div><div>Copy of the rent agreement dated 01 January 2026.</div></div>
    <div class="enclosure-row"><div>2.</div><div>Copies of messages dated 10 August 2026 and 05 September 2026.</div></div>
  </div>
</body>
</html>
"""


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=DOCUMENT, base_url=str(ROOT)).write_pdf(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
