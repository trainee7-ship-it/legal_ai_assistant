import asyncio, json, sys
from pathlib import Path
repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from scripts.generate_five_demo_drafts import SAMPLES, LegalDraftEngine, DraftPreviewRequest

async def main():
    out = repo / 'output' / 'draft_engine_test_20261028'
    out.mkdir(parents=True, exist_ok=True)
    engine = LegalDraftEngine()
    results = []
    for i, (template, language, fields) in enumerate(SAMPLES, 1):
        print(f'START {i} {template} {language}', flush=True)
        request = DraftPreviewRequest(draft_id=template, language=language, fields=fields)
        (out / f'{i:02}_input.json').write_text(request.model_dump_json(indent=2), encoding='utf-8')
        try:
            response = await engine.preview(request)
            stem = f'{i:02}_{template}_{language}'
            (out / f'{stem}.json').write_text(response.model_dump_json(indent=2), encoding='utf-8')
            (out / f'{stem}.txt').write_text(response.full_text, encoding='utf-8')
            row = dict(template=template, language=language, status=response.status, mode=response.generation_mode, words=response.word_count, content_status=response.content_status, missing=response.missing_fields, audit_findings=response.audit_findings, error=response.generation_error, file=f'{stem}.txt')
        except Exception as exc:
            row = dict(template=template, language=language, error=str(exc))
        results.append(row)
        (out / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(row, ensure_ascii=False), flush=True)

asyncio.run(main())
