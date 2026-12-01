"""Finish the live draft journey including confirmation and binary export."""
import os
os.environ['QA_RESUME'] = '1'
import manual_journey_qa as q

r = q.client.post('/register', json=dict(email=f'draft.{q.run_id}@example.com',
    password=q.secrets.token_urlsafe(24), full_name='Synthetic Draft QA'))
r.raise_for_status()
q.client.headers['Authorization'] = 'Bearer '+r.json()['access_token']
sid='qa-complete-draft-'+q.run_id
b=q.chat('complete_draft_start', 'Create a residential rent agreement in English.', sid)
details = ('Landlord Name: Asha Test\nLandlord Address: 10 Demo Road, Pune, Maharashtra 411001\n'
 'Tenant Name: Ravi Sample\nTenant Address: 20 Example Road, Pune, Maharashtra 411001\n'
 'Rented Premises Address: Flat 7, Demo House, Pune, Maharashtra 411001\n'
 'Monthly Rent (Rs.): 15000\nSecurity Deposit (Rs.): 45000\nPlace: Pune\n'
 'Terms and Conditions (in your own words): Residential use only. Rent due on the 5th of each month. '
 'Tenant pays electricity. Either party may terminate with 30 days written notice. '
 'Deposit refunded within 14 days after handover after documented damage deductions.\n'
 'Tenancy Start Date: 01 November 2026\nDuration of Agreement: 11 months\n'
 'Governing State/Jurisdiction: Maharashtra')
b=q.chat('complete_draft_details',details,sid)
for i in range(5):
    d=b.get('draft') or {}
    if d.get('draft_id'): break
    stage=d.get('stage')
    if stage=='confirm_summary': msg='Yes, confirm these details and generate the draft.'
    elif d.get('missing_fields'): msg=details
    else: msg='Yes, proceed with the Rent Agreement and generate the draft using my supplied details.'
    b=q.chat(f'complete_draft_continue_{i}',msg,sid)
d=b.get('draft') or {}
if d.get('draft_id'):
    b=q.chat('complete_draft_edit','Change monthly rent to INR 18000 and change the notice period from 30 days to 60 days. Keep the security deposit INR 45000.',sid)
    d=b.get('draft') or d
    if d.get('stage')=='confirm_summary':
        b=q.chat('complete_draft_edit_confirm','Yes, confirm and regenerate the updated draft.',sid)
        d=b.get('draft') or d
    q.chat('complete_draft_download_request','Export this draft as PDF.',sid)
    payload=dict(draft_id=d['draft_id'],session_id=sid,format='pdf')
    start=q.time.monotonic(); r=q.client.post('/draft/export',json=payload)
    if r.status_code==200 and r.content.startswith(b'%PDF'):
        p=q.OUT/'exported_rent_draft.pdf';p.write_bytes(r.content)
        doc=q.fitz.open(p)
        text='\n'.join(page.get_text() for page in doc)
        (q.OUT/'exported_rent_draft.txt').write_text(text,encoding='utf-8')
        for i,page in enumerate(doc): page.get_pixmap(matrix=q.fitz.Matrix(1,1)).save(q.OUT/f'draft_page_{i+1}.png')
        q.records.append(dict(label='complete_draft_export',status=200,request=payload,
            bytes=len(r.content),pages=len(doc),text=text,seconds=round(q.time.monotonic()-start,2)))
        (q.OUT/'responses.json').write_text(q.json.dumps(q.records,ensure_ascii=False,indent=2),encoding='utf-8')
        print('EXPORTED',len(doc),'pages',len(r.content),'bytes',flush=True)
    else:q.save('complete_draft_export',payload,r,q.time.monotonic()-start)
else:
    print('NO GENERATED DRAFT',d.get('stage'),d.get('missing_fields'),flush=True)
