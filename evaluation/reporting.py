"""Machine-readable + human-readable reports, failure records, run comparison."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evaluation.checks import CaseResult
from evaluation.metrics import mean_defined, percentile, rate, wilson_interval
from evaluation.schema import EvalCase, Observation


def _git_rev(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def dataset_fingerprint(cases: list[EvalCase]) -> str:
    payload = json.dumps([asdict(c) for c in cases], sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _pass_stats(results: list[CaseResult]) -> dict[str, Any]:
    passed = sum(1 for r in results if r.passed)
    return {
        "n": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else None,
        "pass_rate_ci95": wilson_interval(passed, len(results)),
    }


def summarise(results: list[CaseResult]) -> dict[str, Any]:
    grounded = [r for r in results if r.behavior == "grounded_answer"]
    metric_names = sorted(
        {
            m
            for r in grounded
            for m in r.metrics
            if m.startswith(("recall", "precision", "ndcg", "mrr"))
        }
    )
    latencies = [r.latency_s for r in results if r.http_status]
    stages = Counter(r.stage for r in results if not r.passed and r.stage)
    codes = Counter(f.code for r in results for f in r.findings if f.blocking)
    by_group: dict[str, dict[str, dict[str, Any]]] = {"behavior": {}, "severity": {}, "tag": {}}
    buckets: dict[str, dict[str, list[CaseResult]]] = {
        "behavior": defaultdict(list),
        "severity": defaultdict(list),
        "tag": defaultdict(list),
    }
    for r in results:
        buckets["behavior"][r.behavior].append(r)
        buckets["severity"][r.severity].append(r)
        for tag in r.tags:
            buckets["tag"][tag].append(r)
    for group, mapping in buckets.items():
        by_group[group] = {k: _pass_stats(v) for k, v in sorted(mapping.items())}
    return {
        "overall": _pass_stats(results),
        "retrieval": {
            "evaluated": sum(1 for r in grounded if r.retrieval_pass is not None),
            "retrieval_pass_rate": rate([r.retrieval_pass for r in grounded]),
            **{
                f"mean_{m}": mean_defined([r.metrics.get(m) for r in grounded])
                for m in metric_names
            },
        },
        "answer": {"answer_pass_rate": rate([r.answer_pass for r in results])},
        "fabricated_section_cases": sum(1 for r in results if r.metrics.get("fabricated_sections")),
        "general_knowledge_answers": sum(
            1 for r in results if r.flags.get("general_knowledge_used")
        ),
        "failed_known_gap": sum(1 for r in results if not r.passed and r.known_gap),
        "failed_llm_provider": sum(
            1 for r in results if any(f.code == "GENERATION_DEGRADED" for f in r.findings)
        ),
        "failures_by_stage": dict(stages.most_common()),
        "failures_by_code": dict(codes.most_common()),
        "latency_s": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies, default=0.0),
        },
        "http_5xx_or_transport_errors": sum(
            1 for r in results if r.http_status == 0 or r.http_status >= 500
        ),
        "by": by_group,
    }


def repro_curl(base_url: str, case: EvalCase) -> str:
    payload = json.dumps({"question": case.query}, ensure_ascii=False)
    note = (
        " # replay these earlier turns in the same session first: "
        + json.dumps(list(case.context), ensure_ascii=False)
        if case.context
        else ""
    )
    return f"curl -s -X POST {base_url.rstrip('/')}/chat -H 'Content-Type: application/json' -d '{payload}'{note}"


def write_reports(
    out_dir: str | Path,
    *,
    cases: list[EvalCase],
    results: list[CaseResult],
    observations: list[Observation],
    label: str,
    base_url: str,
    mode: str,
    repo_root: str | Path = ".",
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = summarise(results)
    meta = {
        "label": label,
        "mode": mode,
        "base_url": base_url,
        "git_rev": _git_rev(Path(repo_root)),
        "dataset_fingerprint": dataset_fingerprint(cases),
        "cases": len(cases),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "Scores are deterministic heuristics; read failures.jsonl and the sampled answers before trusting any number.",
    }
    by_id = {c.id: c for c in cases}
    paths = {
        "results": out / "results.json",
        "observations": out / "observations.jsonl",
        "failures": out / "failures.jsonl",
        "summary": out / "summary.md",
    }
    paths["results"].write_text(
        json.dumps(
            {"meta": meta, "summary": summary, "results": [r.to_dict() for r in results]},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    with paths["observations"].open("w", encoding="utf-8") as fh:
        for obs in observations:
            fh.write(
                json.dumps(
                    {
                        "case_id": obs.case_id,
                        "http_status": obs.http_status,
                        "latency_s": obs.latency_s,
                        "error": obs.error,
                        "turns": obs.turns,
                        "body": obs.body,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    with paths["failures"].open("w", encoding="utf-8") as fh:
        for r in results:
            if r.passed:
                continue
            case = by_id[r.case_id]
            record = r.to_dict()
            record["repro"] = repro_curl(base_url, case)
            record["case"] = asdict(case)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    paths["summary"].write_text(render_markdown(meta, summary, results), encoding="utf-8")
    return paths


def render_markdown(
    meta: dict[str, Any], summary: dict[str, Any], results: list[CaseResult]
) -> str:
    o = summary["overall"]
    lines = [
        f"# Evaluation summary - {meta['label']}",
        "",
        f"- mode: `{meta['mode']}`  target: `{meta['base_url']}`  git: `{meta['git_rev']}`  dataset: `{meta['dataset_fingerprint']}`",
        f"- cases: **{o['n']}**  passed: **{o['passed']}**  pass rate: **{o['pass_rate']}** (95% CI {o['pass_rate_ci95']})",
        (
            f"- general-knowledge (unverified) answers: {summary['general_knowledge_answers']}   "
            f"cases with unsupported section numbers: {summary['fabricated_section_cases']}   "
            f"5xx/transport errors: {summary['http_5xx_or_transport_errors']}   "
            f"failed because the LLM provider failed: {summary['failed_llm_provider']}   "
            f"failed on a documented KB gap: {summary['failed_known_gap']}"
        ),
        (
            f"- latency p50/p95/p99/max (s): {summary['latency_s']['p50']} / "
            f"{summary['latency_s']['p95']} / {summary['latency_s']['p99']} / "
            f"{summary['latency_s']['max']}"
        ),
        "",
        "## Retrieval (grounded-answer cases only)",
    ]
    for key, value in summary["retrieval"].items():
        lines.append(f"- {key}: {value}")
    lines += ["", "## Failures by pipeline stage"]
    lines += [f"- {k}: {v}" for k, v in summary["failures_by_stage"].items()] or ["- none"]
    lines += ["", "## Failures by check"]
    lines += [f"- {k}: {v}" for k, v in summary["failures_by_code"].items()] or ["- none"]
    for group in ("behavior", "severity", "tag"):
        lines += [
            "",
            f"## Pass rate by {group}",
            "",
            "| group | n | passed | rate | 95% CI |",
            "|---|---|---|---|---|",
        ]
        for name, stats in summary["by"][group].items():
            lines.append(
                f"| {name} | {stats['n']} | {stats['passed']} | {stats['pass_rate']} | {stats['pass_rate_ci95']} |"
            )
    failed = [r for r in results if not r.passed]
    lines += ["", f"## Failed cases ({len(failed)})", ""]
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    for r in sorted(failed, key=lambda x: (order.get(x.severity, 9), x.case_id)):
        codes = ", ".join(f"{f.code}" for f in r.findings if f.blocking)
        gap = f" (KNOWN GAP: {r.known_gap})" if r.known_gap else ""
        lines.append(
            f"- **{r.case_id}** [{r.severity}] stage=`{r.stage}` {codes} - {r.query[:90]!r}{gap}"
        )
    return "\n".join(lines) + "\n"


def compare_runs(baseline_path: str | Path, candidate_path: str | Path) -> dict[str, Any]:
    """Case-level diff between two `results.json` files (code or prompt versions)."""
    base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    cand = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
    b = {r["case_id"]: r for r in base["results"]}
    c = {r["case_id"]: r for r in cand["results"]}
    common = sorted(set(b) & set(c))
    regressions = [i for i in common if b[i]["passed"] and not c[i]["passed"]]
    fixes = [i for i in common if not b[i]["passed"] and c[i]["passed"]]

    def metric(run: dict[str, Any], path: tuple[str, ...]) -> Any:
        node: Any = run["summary"]
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        return node

    watched = {
        "pass_rate": ("overall", "pass_rate"),
        "retrieval_pass_rate": ("retrieval", "retrieval_pass_rate"),
        "answer_pass_rate": ("answer", "answer_pass_rate"),
        "mean_mrr": ("retrieval", "mean_mrr"),
        "latency_p95_s": ("latency_s", "p95"),
    }
    return {
        "baseline": base["meta"],
        "candidate": cand["meta"],
        "cases_compared": len(common),
        "regressions": regressions,
        "fixes": fixes,
        "only_in_baseline": sorted(set(b) - set(c)),
        "only_in_candidate": sorted(set(c) - set(b)),
        "metric_deltas": {
            name: {"baseline": metric(base, p), "candidate": metric(cand, p)}
            for name, p in watched.items()
        },
    }


def pass_map(results: list[CaseResult]) -> dict[str, bool]:
    """Compact `{case_id: passed}` snapshot, small enough to commit as a baseline."""
    return {r.case_id: r.passed for r in sorted(results, key=lambda r: r.case_id)}


def regressions_vs_map(
    results: list[CaseResult], baseline: dict[str, bool], *, ignore_llm_degraded: bool = True
) -> list[str]:
    """Case ids that passed in `baseline` but fail now.

    A case that failed only because the LLM provider was unavailable
    (`GENERATION_DEGRADED`) is not a regression of the code under test and is
    ignored by default; it is still listed in the report."""
    regressed = []
    for r in results:
        if r.passed or not baseline.get(r.case_id):
            continue
        blocking = [f for f in r.findings if f.blocking]
        if (
            ignore_llm_degraded
            and blocking
            and all(f.code == "GENERATION_DEGRADED" for f in blocking)
        ):
            continue
        regressed.append(r.case_id)
    return sorted(regressed)


_BASELINE_BLOCKING_CODES = {"GENERATION_DEGRADED", "RATE_LIMITED", "TRANSPORT_ERROR", "HTTP_5XX"}


def baseline_blockers(results: list[CaseResult]) -> list[str]:
    """Why this run must NOT become a regression baseline (empty = usable).

    A baseline records which cases are expected to pass. If any case failed
    only because the LLM provider was out of quota, was rate limited, or the
    transport failed, the run says nothing about the product for that case, and
    freezing it would either hide a real pass or bless an environmental failure."""
    blockers = []
    for result in results:
        codes = {f.code for f in result.findings if f.blocking} & _BASELINE_BLOCKING_CODES
        if codes:
            blockers.append(f"{result.case_id}: {', '.join(sorted(codes))}")
    return blockers
