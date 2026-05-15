"""Audit pipeline runner — executes preflight → parallel → dependents stages."""

from __future__ import annotations

import json
import time
from pathlib import Path

from analysis_v2.pipeline import PipelineResult, StageResult, StageStatus, run_stage

from ._builder import AuditOptions, AuditStageBuilder

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUT_JSON_DEFAULT = REPO_ROOT / "data_cache" / "temp" / "cli_audit_results.json"


def run_audit_pipeline(
    opts: AuditOptions, output_path: Path | None = None
) -> PipelineResult:
    """Run the full 3-stage audit pipeline and write JSON report."""
    builder = AuditStageBuilder(opts)
    preflight, parallel, dependents = builder.build()
    all_stage_results: list[StageResult] = []
    t0 = time.perf_counter()

    # Stage 1 — preflight (sequential)
    print("Stage 1/3: preflight (sequential)...", flush=True)
    pre_results, pre_elapsed, pre_status = run_stage(preflight)
    all_stage_results.append(
        StageResult(
            stage=preflight, status=pre_status, results=pre_results, elapsed=pre_elapsed
        )
    )
    if pre_status == StageStatus.FAILED:
        print("Preflight failed — stopping.", flush=True)
        total_elapsed = time.perf_counter() - t0
        failed = sum(1 for sr in all_stage_results for r in sr.results if not r.ok)
        succeeded = sum(1 for sr in all_stage_results for r in sr.results if r.ok)
        return PipelineResult(
            pipeline_name="audit",
            stages=all_stage_results,
            total_elapsed=total_elapsed,
            failed_count=failed,
            succeeded_count=succeeded,
        )

    # Stage 2 — parallel
    print(
        f"Stage 2/3: parallel ({opts.max_workers} workers), "
        f"{len(parallel.tasks)} jobs...",
        flush=True,
    )
    par_results, par_elapsed, par_status = run_stage(parallel)
    all_stage_results.append(
        StageResult(
            stage=parallel, status=par_status, results=par_results, elapsed=par_elapsed
        )
    )

    # Stage 3 — dependents (sequential)
    print("Stage 3/3: dependents (sequential)...", flush=True)
    dep_results, dep_elapsed, dep_status = run_stage(dependents)
    all_stage_results.append(
        StageResult(
            stage=dependents,
            status=dep_status,
            results=dep_results,
            elapsed=dep_elapsed,
        )
    )

    total_elapsed = time.perf_counter() - t0
    failed = sum(1 for sr in all_stage_results for r in sr.results if not r.ok)
    succeeded = sum(1 for sr in all_stage_results for r in sr.results if r.ok)

    result = PipelineResult(
        pipeline_name="audit",
        stages=all_stage_results,
        total_elapsed=total_elapsed,
        failed_count=failed,
        succeeded_count=succeeded,
        meta={
            "repo": str(REPO_ROOT),
            "workers_parallel_phase": opts.max_workers,
            "cmd_timeout_seconds": opts.cmd_timeout,
            "include_heavy": opts.include_heavy,
            "include_slow": opts.include_slow,
            "data_fetch_test": opts.include_data_fetch_test,
            "full_compare": opts.include_full_compare,
            "generated_at_unix": time.time(),
        },
    )

    # write JSON report
    out = output_path or OUT_JSON_DEFAULT
    out.parent.mkdir(parents=True, exist_ok=True)
    report = _build_report(result)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)

    ok = result.succeeded_count
    ng = result.failed_count
    print(f"Done. ok={ok} failed={ng}", flush=True)
    return result


def _build_report(result: PipelineResult) -> dict[str, object]:
    """Convert PipelineResult to the flat JSON structure expected by original audit.py."""
    all_results = []
    for sr in result.stages:
        for r in sr.results:
            all_results.append(
                {
                    "id": r.task_id,
                    "argv": r.argv,
                    "exit_code": r.exit_code,
                    "seconds": round(r.elapsed_seconds, 3),
                    "output": r.output,
                }
            )
    from typing import cast

    return {
        "meta": result.meta,
        "results": sorted(all_results, key=lambda r: cast("str", r["id"])),
    }
