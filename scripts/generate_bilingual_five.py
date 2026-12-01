"""Generate fresh fictional samples in Hindi and English; retain engine diagnostics."""
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate_five_demo_drafts import SAMPLES, LegalDraftEngine, DraftPreviewRequest


async def main():
    output = ROOT / 'output' / ('bilingual_five_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True)
    engine = LegalDraftEngine()
    samples = [SAMPLES[0], SAMPLES[1],
        ('rti_application', '', dict(applicant_name='Aarav Sharma', applicant_address='12 Sample Road, Jaipur, Rajasthan', applicant_mobile='9000000002', public_authority_name='Public Information Officer, Jaipur Municipal Corporation', information_sought='Certified copies of road repair sanction orders, contractor agreements, amounts paid and completion reports for Sample Road between 1 April 2026 and 30 September 2026. Existing records only.', place='Jaipur')),
        ('police_complaint', '', dict(applicant_name='Aarav Sharma', applicant_address='12 Sample Road, Jaipur, Rajasthan', applicant_mobile='9000000003', police_station='Sample Police Station, Jaipur', incident_location='Sample Market bus stop, Jaipur', facts='On 8 October 2026 at 6 PM an unknown person took my Sample Phone X from my bag at the bus stop. IMEI 123456789012345. Purchase receipt is available. I cannot identify any suspect.', expected_relief='Receive the complaint, investigate according to law, take steps to recover the phone and provide written acknowledgement.', place='Jaipur')),
        ('resignation_letter', '', dict(applicant_name='Aarav Sharma', designation='Accounts Assistant', applicant_mobile='9000000004', information_sought='I resign for personal reasons. My contractual notice period is 30 days. I request 30 November 2026 as my last working day and will complete handover by that date. Please acknowledge receipt and confirm the last working day in writing.', employment_end_date='2026-11-30', place='Jaipur'))]
    results = []
    for index, (template, _, fields) in enumerate(samples, 1):
        for language in ('hindi', 'english'):
            stem = f'{index:02}_{template}_{language}'
            print('START ' + stem, flush=True)
            request = DraftPreviewRequest(draft_id=template, language=language, fields=fields)
            (output / (stem + '_input.json')).write_text(request.model_dump_json(indent=2), encoding='utf-8')
            try:
                response = await engine.preview(request)
                (output / (stem + '.json')).write_text(response.model_dump_json(indent=2), encoding='utf-8')
                (output / (stem + '.txt')).write_text(response.full_text, encoding='utf-8')
                row = dict(file=stem+'.txt', status=response.status, mode=response.generation_mode, words=response.word_count, content_status=response.content_status, missing=response.missing_fields, audit_findings=response.audit_findings, error=response.generation_error)
            except Exception as exc:
                row = dict(file=stem, error=str(exc))
            results.append(row)
            (output / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps(row, ensure_ascii=False), flush=True)
    print('OUTPUT ' + str(output), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
