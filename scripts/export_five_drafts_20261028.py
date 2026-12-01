import sys, json
from pathlib import Path
repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo))
from app.core.windows_runtime import repair_windows_host_env
repair_windows_host_env()
from app.drafting.engine import LegalDraftEngine
from app.drafting.export import ExportOptions, profile_for_template
from app.drafting.templates import get_template
from app.schemas.drafting import DraftGenerateResponse
import pymupdf
source=repo/'output/draft_engine_test_20261028'
out=repo/'output/pdf/draft_engine_test_20261028'
scratch=repo/'tmp/pdfs/draft_engine_test_20261028'
out.mkdir(parents=True,exist_ok=True)
scratch.mkdir(parents=True,exist_ok=True)
engine=LegalDraftEngine()
for file in sorted(source.glob('0*.json')):
    if file.stem.endswith('_input'): continue
    response=DraftGenerateResponse.model_validate_json(file.read_text(encoding='utf-8'))
    template=get_template(response.template_id)
    options=ExportOptions(template_id=response.template_id,layout_profile=profile_for_template(template),flowing_letter=template.category=='Notice' or response.template_id=='resignation_letter',review_pending=True,review_label=response.ui_text['review_pending'])
    target=out/(file.stem+'.pdf')
    engine.exporters['pdf'].export(response.template_name,response.sections,target,response.language,options)
    with pymupdf.open(target) as doc:
        for i,page in enumerate(doc):
            page.get_pixmap(matrix=pymupdf.Matrix(0.85,0.85)).save(scratch/f'{file.stem}_{i+1}.png')
        print(json.dumps({'file':str(target),'pages':len(doc),'bytes':target.stat().st_size}),flush=True)
