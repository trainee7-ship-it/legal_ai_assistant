from pathlib import Path

from weasyprint import HTML


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "post_implementation_samples"


BASE_CSS = r"""
@font-face {
  font-family: "Nirmala";
  src: url("file:///C:/Windows/Fonts/Nirmala.ttc");
}
@page {
  size: A4;
  margin: 22mm 20mm 22mm 27mm;
  @bottom-left { content: "AI-assisted draft - Advocate review recommended"; font: 7.8pt Arial, sans-serif; color: #666; }
  @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 7.8pt Arial, sans-serif; color: #666; }
}
body { margin: 0; color: #111; font-family: "Times New Roman", serif; font-size: 11.4pt; line-height: 1.46; }
body.hi { font-family: "Nirmala", sans-serif; font-size: 11.2pt; line-height: 1.55; }
h1 { margin: 0 0 18px; text-align: center; font-size: 15pt; font-weight: 700; text-decoration: none; border: 0; }
h2 { margin: 16px 0 8px; font-size: 11.7pt; font-weight: 700; text-decoration: none; border: 0; break-after: avoid; page-break-after: avoid; }
p { margin: 0 0 9px; text-align: justify; widows: 2; orphans: 2; }
.center { text-align: center; }
.right { text-align: right; }
.bold { font-weight: 700; }
.delivery { font-weight: 700; margin-bottom: 16px; }
.recipient { margin-bottom: 15px; line-height: 1.45; }
.subject { font-weight: 700; margin: 14px 0; }
.para { display: grid; grid-template-columns: 25px 1fr; margin-bottom: 9px; break-inside: avoid; page-break-inside: avoid; }
.num { font-weight: 700; }
.text { text-align: justify; }
.signature { width: 48%; margin: 16px 0 0 auto; break-inside: avoid; }
.sigspace { height: 24px; border-bottom: 1px solid #333; margin-bottom: 5px; }
.cause { width: 100%; margin: 5px 0 16px; border-collapse: collapse; }
.cause td { vertical-align: top; padding: 2px 0; }
.cause .versus { width: 65px; text-align: center; vertical-align: middle; font-weight: 700; }
.section { break-inside: auto; }
.prayer-item { display: grid; grid-template-columns: 27px 1fr; margin-bottom: 7px; break-inside: avoid; }
.verification, .attestation { break-inside: avoid; }
.meta { text-align: center; margin-bottom: 14px; }
.enclosures { margin-top: 18px; font-size: 10.5pt; break-inside: avoid; }
.enc { display: grid; grid-template-columns: 24px 1fr; margin-top: 4px; }
"""


ENGLISH_NOTICE = r"""
<h1>LEGAL NOTICE</h1>
<div class="delivery">BY REGISTERED POST A.D. / E-MAIL</div>
<div class="recipient"><b>To,</b><br>Mr. Amit Sharma<br>B-21, Sector 62<br>Noida, Gautam Buddha Nagar<br>Uttar Pradesh - 201309</div>
<p class="subject">Subject: Legal notice for payment of outstanding rent of INR 60,000 and delivery of vacant possession of the rented premises.</p>
<p>Sir,</p>
<p>Under instructions from and on behalf of my client, Mr. Rajesh Kumar, resident of A-14, Sector 50, Noida, I hereby serve upon you the following legal notice:</p>
<div class="para"><div class="num">1.</div><div class="text">That my client is the landlord of the residential premises bearing No. B-21, Sector 62, Noida, hereinafter referred to as the "rented premises".</div></div>
<div class="para"><div class="num">2.</div><div class="text">That you were inducted as a tenant under a written rent agreement dated 01 January 2026 at a monthly rent of INR 20,000, exclusive of electricity and consumption-based charges.</div></div>
<div class="para"><div class="num">3.</div><div class="text">That, according to the payment record supplied by my client, rent for July, August and September 2026 remains unpaid. The outstanding rent claimed as on the date of this notice is INR 60,000 (Indian Rupees Sixty Thousand only).</div></div>
<div class="para"><div class="num">4.</div><div class="text">That payment reminders were sent through messages dated 10 August 2026 and 05 September 2026, copies of which have been retained.</div></div>
<div class="para"><div class="num">5.</div><div class="text">That despite the aforesaid reminders, the claimed outstanding amount has not been received by my client, according to the payment record supplied for this notice.</div></div>
<div class="para"><div class="num">6.</div><div class="text">You are therefore called upon to pay INR 60,000 and hand over peaceful and vacant possession of the rented premises within 15 days from receipt of this notice, being the relief and period expressly confirmed by my client.</div></div>
<div class="para"><div class="num">7.</div><div class="text">In the event of non-compliance, my client shall be at liberty to pursue the remedies available under applicable law, after obtaining appropriate legal advice.</div></div>
<p style="margin-top:16px">A copy of this notice has been retained in my office for record and further action.</p>
<div class="signature"><div><b>Place:</b> Noida</div><div><b>Date:</b> 02 November 2026</div><div class="sigspace"></div><div><b>Advocate</b></div><div>For Mr. Rajesh Kumar</div></div>
"""


ENGLISH_PETITION = r"""
<h1>IN THE COURT OF THE CIVIL JUDGE (SENIOR DIVISION) AT NOIDA</h1>
<div class="meta"><b>Civil Suit No. ____ of 2026</b></div>
<table class="cause"><tr><td><b>Ms. Neha Verma</b><br>D-12, Sector 45, Noida<br><span class="right">...Plaintiff</span></td><td class="versus">VERSUS</td><td><b>Mr. Rohan Mehta</b><br>C-8, Sector 39, Noida<br><span class="right">...Defendant</span></td></tr></table>
<h1>SUIT FOR RECOVERY OF MONEY</h1>
<p>The plaintiff respectfully submits as follows:</p>
<h2>Parties</h2>
<div class="para"><div class="num">1.</div><div class="text">The plaintiff is an adult resident of the address stated in the cause title and is competent to institute the present suit.</div></div>
<div class="para"><div class="num">2.</div><div class="text">The defendant is an adult resident of the address stated in the cause title and, according to the facts supplied by the plaintiff, received the amount described below.</div></div>
<h2>Facts of the Case</h2>
<div class="para"><div class="num">3.</div><div class="text">On 15 February 2026, the plaintiff transferred INR 2,00,000 to the defendant through bank transfer. The transaction reference supplied by the plaintiff is TXN-15022026-47.</div></div>
<div class="para"><div class="num">4.</div><div class="text">The plaintiff states that the amount was advanced as a repayable personal loan and that the defendant agreed in writing to return it on or before 30 April 2026.</div></div>
<div class="para"><div class="num">5.</div><div class="text">The plaintiff further states that reminders dated 05 May 2026 and 20 May 2026 were sent to the defendant, but the principal amount remains unpaid.</div></div>
<h2>Cause of Action</h2>
<div class="para"><div class="num">6.</div><div class="text">The cause of action is stated to have arisen on 30 April 2026 when the repayment period expired, and thereafter when the plaintiff's written reminders did not result in payment.</div></div>
<h2>Jurisdiction</h2>
<div class="para"><div class="num">7.</div><div class="text">The plaintiff states that the transaction was made at Noida and both parties reside within Gautam Buddha Nagar. The final jurisdictional basis and court competence remain subject to verification before filing.</div></div>
<h2>Valuation and Court Fee</h2>
<div class="para"><div class="num">8.</div><div class="text">For the purposes of jurisdiction and court fee, the suit is provisionally valued at INR 2,00,000. The applicable court fee must be calculated and confirmed before filing.</div></div>
<h2>Limitation</h2>
<div class="para"><div class="num">9.</div><div class="text">The stated repayment date was 30 April 2026 and the present draft is prepared in November 2026. On those supplied dates, the claim appears to be within limitation, subject to counsel's verification before filing.</div></div>
<h2>Documents Relied Upon</h2>
<div class="para"><div class="num">10.</div><div class="text">The plaintiff proposes to rely upon the bank transfer record, the written repayment communication and copies of the reminders dated 05 May 2026 and 20 May 2026, subject to admissibility and proof.</div></div>
<h2>Prayer</h2>
<p>In view of the facts stated above, the plaintiff respectfully prays that this Court may be pleased to:</p>
<div class="prayer-item"><div>(a)</div><div>pass a decree for recovery of INR 2,00,000 in favour of the plaintiff and against the defendant;</div></div>
<div class="prayer-item"><div>(b)</div><div>award such lawful interest, if claimed and found payable after verification, as this Court considers appropriate; and</div></div>
<div class="prayer-item"><div>(c)</div><div>grant any other relief that this Court considers just on the verified record.</div></div>
<div class="signature"><div><b>Place:</b> Noida</div><div><b>Date:</b> 02 November 2026</div><div class="sigspace"></div><div><b>Plaintiff</b></div></div>
<div class="verification"><h2>Verification</h2><p>I, Neha Verma, verify that paragraphs 1 to 6 are based on facts stated by me, paragraphs 7 and 8 require legal verification, and the prayer records the relief sought. Verified at Noida on 02 November 2026.</p></div>
"""


HINDI_NOTICE = r"""
<h1>विधिक नोटिस</h1>
<div class="delivery">पंजीकृत डाक ए.डी. / ई-मेल द्वारा</div>
<div class="recipient"><b>सेवा में,</b><br>श्री अमित शर्मा<br>बी-21, सेक्टर 62<br>नोएडा, गौतम बुद्ध नगर<br>उत्तर प्रदेश - 201309</div>
<p class="subject">विषय: 60,000 रुपये के बकाया किराये के भुगतान तथा किराये के परिसर का खाली कब्जा सौंपने के संबंध में विधिक नोटिस।</p>
<p>महोदय,</p>
<p>मेरे पक्षकार श्री राजेश कुमार, निवासी ए-14, सेक्टर 50, नोएडा, के निर्देशानुसार और उनकी ओर से आपको निम्नलिखित विधिक नोटिस दिया जाता है:</p>
<div class="para"><div class="num">1.</div><div class="text">यह कि मेरे पक्षकार आवासीय परिसर संख्या बी-21, सेक्टर 62, नोएडा के मकान मालिक हैं, जिसे आगे "किराये का परिसर" कहा गया है।</div></div>
<div class="para"><div class="num">2.</div><div class="text">यह कि आपको 01 जनवरी 2026 के लिखित किरायानामा के आधार पर 20,000 रुपये प्रतिमाह के किराये पर उक्त परिसर दिया गया था। बिजली तथा उपभोग पर आधारित अन्य शुल्क किराये से अलग थे।</div></div>
<div class="para"><div class="num">3.</div><div class="text">यह कि मेरे पक्षकार द्वारा उपलब्ध कराए गए भुगतान विवरण के अनुसार जुलाई, अगस्त और सितंबर 2026 का किराया बकाया है। इस नोटिस की तारीख तक दावा की गई कुल बकाया राशि 60,000 रुपये है।</div></div>
<div class="para"><div class="num">4.</div><div class="text">यह कि भुगतान के लिए 10 अगस्त 2026 तथा 05 सितंबर 2026 को संदेशों के माध्यम से स्मरण कराया गया था। उपलब्ध संदेशों की प्रतियां अभिलेख के लिए सुरक्षित रखी गई हैं।</div></div>
<div class="para"><div class="num">5.</div><div class="text">यह कि उक्त स्मरण के बावजूद, इस नोटिस के लिए उपलब्ध कराए गए भुगतान विवरण के अनुसार मेरे पक्षकार को दावा की गई बकाया राशि प्राप्त नहीं हुई है।</div></div>
<div class="para"><div class="num">6.</div><div class="text">अतः आपको इस नोटिस की प्राप्ति से 15 दिनों के भीतर 60,000 रुपये का भुगतान करने तथा किराये के परिसर का शांतिपूर्ण और खाली कब्जा सौंपने के लिए कहा जाता है। यह मांग और अवधि मेरे पक्षकार द्वारा स्पष्ट रूप से पुष्ट की गई है।</div></div>
<div class="para"><div class="num">7.</div><div class="text">निर्धारित अवधि में अनुपालन न होने पर मेरे पक्षकार उचित विधिक परामर्श प्राप्त करने के बाद लागू विधि के अंतर्गत उपलब्ध उपचार अपनाने के लिए स्वतंत्र होंगे।</div></div>
<p style="margin-top:16px">इस नोटिस की एक प्रति अभिलेख और आवश्यक कार्रवाई के लिए मेरे कार्यालय में सुरक्षित रखी गई है।</p>
<div class="signature"><div><b>स्थान:</b> नोएडा</div><div><b>दिनांक:</b> 02 नवंबर 2026</div><div class="sigspace"></div><div><b>अधिवक्ता</b></div><div>श्री राजेश कुमार की ओर से</div></div>
"""


HINDI_AFFIDAVIT = r"""
<h1>शपथपत्र</h1>
<p class="center"><b>निवास प्रमाण के संबंध में</b></p>
<p>मैं, सुश्री कविता सिंह, आयु 32 वर्ष, पुत्री श्री मोहन सिंह, निवासी मकान संख्या 18, शांति विहार, लखनऊ, उत्तर प्रदेश, सत्यनिष्ठा से शपथ लेकर निम्नलिखित कथन करती हूं:</p>
<h2>शपथकर्ता के कथन</h2>
<div class="para"><div class="num">1.</div><div class="text">यह कि मैं उपर्युक्त पते की निवासी हूं और इस शपथपत्र को अपने निवास के संबंध में उपलब्ध अभिलेख के समर्थन में प्रस्तुत कर रही हूं।</div></div>
<div class="para"><div class="num">2.</div><div class="text">यह कि मेरे द्वारा उपलब्ध कराए गए विवरण के अनुसार मैं 01 जून 2024 से उक्त पते पर निवास कर रही हूं।</div></div>
<div class="para"><div class="num">3.</div><div class="text">यह कि पते के समर्थन में बिजली बिल दिनांक 15 अक्टूबर 2026 तथा पहचान पत्र की प्रति उपलब्ध कराई गई है।</div></div>
<div class="para"><div class="num">4.</div><div class="text">यह कि इस शपथपत्र में उल्लिखित नाम, पता और तारीखें मेरे द्वारा उपलब्ध कराए गए विवरण के अनुसार लिखी गई हैं।</div></div>
<div class="para"><div class="num">5.</div><div class="text">यह कि यह शपथपत्र निवास प्रमाण प्रस्तुत करने के सीमित उद्देश्य से निष्पादित किया जा रहा है।</div></div>
<div class="verification"><h2>सत्यापन</h2><p>मैं, उपर्युक्त शपथकर्ता, सत्यापित करती हूं कि इस शपथपत्र के अनुच्छेद 1 से 5 तक की सामग्री मेरे द्वारा उपलब्ध कराए गए विवरण के अनुसार सत्य और सही है तथा इसमें कोई महत्वपूर्ण तथ्य जानबूझकर नहीं छिपाया गया है।</p><p><b>सत्यापित स्थान:</b> लखनऊ<br><b>दिनांक:</b> 02 नवंबर 2026</p></div>
<div class="signature"><div class="sigspace"></div><div><b>शपथकर्ता</b></div><div>कविता सिंह</div></div>
<div class="attestation"><h2>अभिप्रमाणन</h2><p>मेरे समक्ष आज दिनांक 02 नवंबर 2026 को शपथ ली गई। निष्पादन से पहले शपथकर्ता की पहचान और लागू अभिप्रमाणन आवश्यकताओं की पुष्टि की जानी है।</p><div class="signature"><div class="sigspace"></div><div><b>नोटरी / शपथ आयुक्त</b></div></div></div>
"""


SAMPLES = {
    "01_english_legal_notice.pdf": ("", ENGLISH_NOTICE),
    "02_english_money_recovery_petition.pdf": ("", ENGLISH_PETITION),
    "03_hindi_legal_notice.pdf": ("hi", HINDI_NOTICE),
    "04_hindi_residence_affidavit.pdf": ("hi", HINDI_AFFIDAVIT),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, (body_class, content) in SAMPLES.items():
        html = f"<!doctype html><html><head><meta charset='utf-8'><style>{BASE_CSS}</style></head><body class='{body_class}'>{content}</body></html>"
        target = OUT / filename
        HTML(string=html, base_url=str(ROOT)).write_pdf(target)
        print(target)


if __name__ == "__main__":
    main()
