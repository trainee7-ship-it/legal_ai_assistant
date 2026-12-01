"""Bounded live acceptance journeys; stores responses, never auth credentials."""
import json
import os
import secrets
import time
from pathlib import Path

import fitz
import httpx

BASE = os.getenv('QA_BASE_URL', 'http://127.0.0.1:8020')
OUT = Path(os.getenv('QA_OUT_DIR', 'reports/user_journeys_20261016'))
OUT.mkdir(parents=True, exist_ok=True)
records = json.loads((OUT/'responses.json').read_text(encoding='utf-8')) if os.getenv('QA_RESUME') else []
client = httpx.Client(base_url=BASE, timeout=150)
run_id = secrets.token_hex(5)

def save(label, request, response, elapsed):
    try:
        body = response.json()
    except Exception:
        body = response.text[:3000]
    rec = dict(label=label, base_url=BASE, request=request, status=response.status_code,
               seconds=round(elapsed, 2), response=body)
    records.append(rec)
    (OUT / 'responses.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print(label, response.status_code, round(elapsed, 1),
          json.dumps(body, ensure_ascii=True)[:650], flush=True)
    return body

def post(label, path, payload):
    started = time.monotonic()
    try:
        r = client.post(path, json=payload)
        return save(label, payload, r, time.monotonic()-started)
    except Exception as exc:
        records.append(dict(label=label, request=payload, error=str(exc)))
        (OUT/'responses.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
        print(label, str(exc), flush=True)
        return {}

def chat(label, question, session, **extra):
    return post(label, '/chat', dict(question=question, session_id=session, **extra))

if __name__ == '__main__':
    r = client.post('/register', json=dict(email=f'journey.{run_id}@example.com',
                    password=secrets.token_urlsafe(24), full_name='Synthetic Journey QA'))
    if r.status_code != 200:
        print('Registration failed', r.status_code, r.text[:500]); raise SystemExit(1)
    client.headers['Authorization'] = 'Bearer ' + r.json()['access_token']
    health = client.get('/health')
    save('initial_health', {}, health, 0)
    s = 'qa-legal-'+run_id
    if not os.getenv('QA_RESUME'):
        chat('legal_bns303', 'Explain Section 303 of the Bharatiya Nyaya Sanhita in simple English.', s)
        chat('followup_second_conviction', 'What is the punishment on second conviction?', s)
        chat('followup_hinglish', 'Ab isi ko simple Hinglish mein samjhao.', s)
        chat('act_switch', 'Now explain anticipatory bail under BNSS Section 482.', s)
        chat('switch_followup', 'Which court can grant it?', s)
        chat('typo', 'chating under bharatiya nyay sanhita 318 ki punishment kya hai?', 'qa-typo-'+run_id)
        chat('ambiguity', 'sec 2', 'qa-amb-'+run_id)
        chat('fictional_act', 'Explain section 12 of the Moonlight Property Protection Act 2099.', 'qa-fiction-'+run_id)
        chat('rti_routing', 'Explain what Section 6 of the RTI Act requires. I only want information, not a draft.', 'qa-rti-'+run_id)

    text = ('SYNTHETIC TEST RENT AGREEMENT - NOT A REAL CONTRACT\n\n'
            'Clause 1. Landlord: Asha Test. Tenant: Ravi Sample. Property: Flat 7, Demo House, Pune.\n\n'
            'Clause 2. Monthly rent is INR 15000. Security deposit is INR 45000.\n\n'
            'Clause 3. The tenancy starts on 1 November 2026 and lasts 11 months.\n\n'
            'Clause 4. Either party must give 60 days written notice to terminate.\n\n'
            'Clause 5. The security deposit must be refunded within 14 days after handover, '
            'after deducting documented damage charges.\n\n'
            'Clause 6. Electricity charges are paid by the tenant.\n\n'
            'This agreement contains no PAN number and no arbitration clause.')
    pdf = fitz.open(); page = pdf.new_page(); page.insert_textbox(fitz.Rect(45,45,550,790), text, fontsize=12)
    pdf.save(OUT/'dummy_rent.pdf'); pix = page.get_pixmap(matrix=fitz.Matrix(1.5,1.5)); pix.save(OUT/'dummy_rent_preview.png')
    scan = fitz.open(); sp = scan.new_page(); sp.insert_image(sp.rect, pixmap=pix); scan.save(OUT/'dummy_rent_scanned.pdf')
    for kind in ['text', 'scanned']:
        sid = 'qa-pdf-'+kind+'-'+run_id
        file = OUT/('dummy_rent.pdf' if kind == 'text' else 'dummy_rent_scanned.pdf')
        started = time.monotonic()
        with file.open('rb') as f:
            r = client.post('/upload', data={'session_id':sid}, files={'file':(file.name,f,'application/pdf')})
        body = save('upload_'+kind, {'session_id':sid,'filename':file.name}, r, time.monotonic()-started)
        if r.status_code != 200: continue
        chat('pdf_'+kind+'_deposit', 'According to my uploaded agreement, what is the security deposit and which clause states it?', sid)
        chat('pdf_'+kind+'_followup', 'When must it be refunded?', sid)
        if kind == 'text':
            chat('pdf_summary', 'Summarize my uploaded agreement.', sid)
            chat('pdf_missing_fact', 'What is the landlord PAN number in this document?', sid)
            chat('pdf_missing_clause', 'Does this agreement include arbitration?', sid)
    chat('fresh_session_isolation', 'What security deposit is specified in my uploaded agreement?', 'qa-fresh-'+run_id)
    ds = 'qa-draft-'+run_id
    chat('draft_start', 'Rent agreement banana hai. Please ask me for the required details.', ds)
    draft = chat('draft_details', 'Create a residential rent agreement in English. Landlord: Asha Test; tenant: Ravi Sample; property address: Flat 7, Demo House, Pune, Maharashtra 411001; monthly rent: INR 15000; security deposit: INR 45000; start date: 01 November 2026; duration: 11 months; notice period: 30 days; rent payment due: 5th of each month; purpose: residential; electricity paid by tenant. All details are fictional for testing.', ds)
    draft = chat('draft_edit', 'Change the monthly rent to INR 18000 and the notice period to 60 days. Keep the security deposit INR 45000.', ds)
    chat('draft_show', 'Show me the complete updated draft.', ds)
    chat('draft_export_chat', 'Export the final draft as PDF.', ds)
    save('final_health', {}, client.get('/health'), 0)
    print('FINISHED', OUT, flush=True)
