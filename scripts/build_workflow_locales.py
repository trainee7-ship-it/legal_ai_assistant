"""Build static, public UI vocabulary; never reads uploads, .env or user data."""
import ast
import json
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
strings = {}
for filename in ("conversation.py", "engine.py", "validation.py"):
    tree = ast.parse((repo / "app/drafting" / filename).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_body_phrase" and len(node.args) >= 4:
                key, default = node.args[0], node.args[3]
                keys = [key.body, key.orelse] if isinstance(key, ast.IfExp) else [key]
                for candidate in keys:
                    if isinstance(candidate, ast.Constant) and isinstance(candidate.value, str) and isinstance(default, ast.Constant) and isinstance(default.value, str):
                        strings.setdefault("phrase:" + candidate.value, default.value)
            continue
        if node.func.id not in {"msg", "phrase"} or len(node.args) < 3:
            continue
        key, default = node.args[0], node.args[2]
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and isinstance(default, ast.Constant) and isinstance(default.value, str):
            prefix = "wrapper" if node.func.id == "msg" else "phrase"
            strings.setdefault(f"{prefix}:{key.value}", default.value)
phrase_tree = ast.parse((repo / "app/drafting/fallback_phrases.py").read_text(encoding="utf-8"))
for statement in phrase_tree.body:
    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and statement.target.id == "_PHRASES":
        for key, translations in ast.literal_eval(statement.value).items():
            if translations.get("english"):
                strings["phrase:" + key] = translations["english"]
strings["phrase:no_consequence_stated"] = "No additional loss or harm is asserted beyond the supplied facts."
strings.update({"phrase:police_station_label": "Police Station", "phrase:incident_location_label": "Place of incident", "phrase:incident_date_label": "Date of incident", "phrase:accused_details_label": "Accused or opposite party details", "phrase:witnesses_label": "Witnesses"})
quality_tree = ast.parse((repo / "app/drafting/quality_policy.py").read_text(encoding="utf-8"))
for statement in quality_tree.body:
    if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "PUBLIC_LABELS" for target in statement.targets):
        strings.update({"wrapper:" + key: value for key, value in ast.literal_eval(statement.value).items()})
layout_tree = ast.parse((repo / "app/drafting/agreement_layout.py").read_text(encoding="utf-8"))
for statement in layout_tree.body:
    if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "PUBLIC_LAYOUT_LABELS" for target in statement.targets):
        strings.update({"wrapper:" + key: value for key, value in ast.literal_eval(statement.value).items()})
content_tree = ast.parse((repo / "app/drafting/content_completeness.py").read_text(encoding="utf-8"))
for statement in content_tree.body:
    if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "PUBLIC_CONTENT_LABELS" for target in statement.targets):
        strings.update({"wrapper:" + key: value for key, value in ast.literal_eval(statement.value).items()})
(repo / "app/drafting/workflow_public_strings.json").write_text(
    json.dumps(strings, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(f"Built {len(strings)} public interface phrases.")
