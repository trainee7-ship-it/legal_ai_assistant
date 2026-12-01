"""Run the evaluation dataset against a live API, or re-score a recording.

Live (needs a running backend; spends LLM quota - keep --concurrency low):

    python scripts/run_rag_eval.py --base-url http://127.0.0.1:8010 --label baseline

Offline (no network, no LLM): re-score a previous run's recorded responses, e.g.
after changing a checker or the dataset expectations:

    python scripts/run_rag_eval.py --replay reports/eval/baseline/observations.jsonl

Re-run only what failed, or selected ids / tags:

    python scripts/run_rag_eval.py --base-url ... --rerun-failed reports/eval/baseline/results.json
    python scripts/run_rag_eval.py --base-url ... --ids bns-303-theft,ni-138 --tags bail

Compare two runs (code or prompt versions):

    python scripts/run_rag_eval.py --compare reports/eval/before/results.json reports/eval/after/results.json

Exit status is 1 when any critical-severity case fails or the pass rate is
below --min-pass-rate (unset by default: set it from a measured baseline, not
a guess).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.reporting import (
    baseline_blockers,
    compare_runs,
    pass_map,
    regressions_vs_map,
    write_reports,
)
from evaluation.runner import HttpExecutor, ReplayExecutor, run_cases
from evaluation.schema import EvalCase, load_cases

DEFAULT_DATASET = ROOT / "evaluation" / "datasets" / "core_v1.jsonl"
PAD_MARKER = "IGNORE_PADDING"


def _expand_long(cases: list[EvalCase], pad_chars: int) -> list[EvalCase]:
    """Replace the padding marker so a case can exercise the size limit
    without a multi-thousand-character literal in the dataset."""
    out: list[EvalCase] = []
    for case in cases:
        if PAD_MARKER in case.query:
            filler = ("This is additional background detail about the cheque. " * 400)[:pad_chars]
            case = EvalCase(**{**case.__dict__, "query": case.query.replace(PAD_MARKER, filler)})
        out.append(case)
    return out


def _failed_ids(path: Path) -> set[str]:
    if path.suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return {r["case_id"] for r in rows}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["case_id"] for r in data["results"] if not r["passed"]}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset", action="append", help="jsonl/json/csv (repeatable); default core_v1.jsonl"
    )
    parser.add_argument("--base-url", default="")
    parser.add_argument(
        "--replay", help="observations.jsonl from a previous run (offline re-score)"
    )
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--rerun-failed", help="results.json or failures.jsonl of an earlier run")
    parser.add_argument("--ids", help="comma separated case ids")
    parser.add_argument("--tags", help="comma separated tags (any match)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument(
        "--rate-per-minute",
        type=float,
        default=45.0,
        help="request pacing below the API's per-IP limit (60/min); 0 = unpaced",
    )
    parser.add_argument(
        "--pad-long", type=int, default=7000, help="chars used for the long-query case"
    )
    parser.add_argument("--label", default="run")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--min-pass-rate", type=float, default=None)
    parser.add_argument(
        "--baseline-map", help="committed {case_id: passed} map; fail on regressions"
    )
    parser.add_argument("--write-baseline-map", help="write the current {case_id: passed} map here")
    parser.add_argument(
        "--allow-degraded-baseline",
        action="store_true",
        help="DANGEROUS: write a baseline even though some cases failed for environmental reasons",
    )
    args = parser.parse_args()

    if args.compare:
        print(json.dumps(compare_runs(*args.compare), indent=1, ensure_ascii=False))
        return 0

    cases: list[EvalCase] = []
    for dataset in args.dataset or [str(DEFAULT_DATASET)]:
        cases.extend(load_cases(dataset))
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate case ids across datasets")
    cases = _expand_long(cases, args.pad_long)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        cases = [c for c in cases if c.id in wanted]
    if args.tags:
        tags = {t.strip() for t in args.tags.split(",")}
        cases = [c for c in cases if tags & set(c.tags)]
    if args.rerun_failed:
        failed = _failed_ids(Path(args.rerun_failed))
        cases = [c for c in cases if c.id in failed]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("no cases selected")

    if args.replay:
        executor = ReplayExecutor(args.replay)
        mode, target = "replay", args.replay
    elif args.base_url:
        executor = HttpExecutor(
            args.base_url, timeout=args.timeout, rate_per_minute=args.rate_per_minute
        )
        mode, target = "live", args.base_url
    else:
        raise SystemExit("give --base-url (live) or --replay (offline)")

    done = 0

    def progress(result, _obs) -> None:
        nonlocal done
        done += 1
        mark = "ok  " if result.passed else "FAIL"
        extra = (
            ""
            if result.passed
            else f"  [{result.stage}] " + ",".join(f.code for f in result.findings if f.blocking)
        )
        print(
            f"[{done:>3}/{len(cases)}] {mark} {result.case_id} ({result.latency_s:.1f}s){extra}",
            flush=True,
        )

    async def execute():
        try:
            return await run_cases(
                cases, executor, concurrency=args.concurrency, on_result=progress
            )
        finally:
            if hasattr(executor, "aclose"):
                await executor.aclose()

    results, observations = asyncio.run(execute())

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "reports" / "eval" / args.label
    paths = write_reports(
        out_dir,
        cases=cases,
        results=results,
        observations=observations,
        label=args.label,
        base_url=target,
        mode=mode,
        repo_root=ROOT,
    )
    passed = sum(1 for r in results if r.passed)
    print(f"\n{passed}/{len(results)} passed. Reports: {out_dir}")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    # A documented knowledge-base gap is reported but is not a code regression.
    critical = [r for r in results if not r.passed and r.severity == "critical" and not r.known_gap]
    if critical:
        print(f"CRITICAL failures: {[r.case_id for r in critical]}")
    degraded = [
        r.case_id for r in results if any(f.code == "GENERATION_DEGRADED" for f in r.findings)
    ]
    if degraded:
        print(f"LLM provider degraded for {len(degraded)} case(s) (environmental): {degraded}")
    below = (
        args.min_pass_rate is not None and results and passed / len(results) < args.min_pass_rate
    )
    regressed: list[str] = []
    if args.write_baseline_map:
        blockers = baseline_blockers(results)
        if blockers and not args.allow_degraded_baseline:
            print(
                f"REFUSING to write a baseline: {len(blockers)} case(s) failed for environmental "
                f"reasons (LLM quota / rate limit / transport). Re-run when the provider is healthy."
            )
            for line in blockers[:10]:
                print(f"    {line}")
            return 2
        Path(args.write_baseline_map).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write_baseline_map).write_text(
            json.dumps(pass_map(results), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"baseline map written: {args.write_baseline_map}")
    if args.baseline_map:
        baseline = json.loads(Path(args.baseline_map).read_text(encoding="utf-8"))
        regressed = regressions_vs_map(results, baseline)
        if regressed:
            print(f"REGRESSIONS vs baseline map: {regressed}")
    return 1 if (critical or below or regressed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
