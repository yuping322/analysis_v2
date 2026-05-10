#!/usr/bin/env python3
"""并发执行 analysis-v2 CLI 代表性命令（默认 10 线程），输出 docs/cli_audit_results.json。

环境变量:
  CLI_AUDIT_CMD_TIMEOUT   单命令超时秒数，默认 600
  CLI_AUDIT_INCLUDE_HEAVY 设为 1 时增加 GA/全管道/因子池等重任务
  CLI_AUDIT_INCLUDE_SLOW   设为 1 时增加 spot-check / stability / timing scan / ensemble 等长耗时
  CLI_AUDIT_DATA_FETCH_TEST 设为 1 时执行 data fetch --test（可能极慢）
  CLI_AUDIT_FULL_COMPARE    设为 1 时增加 factor eval full
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = REPO_ROOT / "docs" / "cli_audit_results.json"
MAX_OUT = 12000
WORKERS = 10
# 单命令超时（秒）；避免网络/GA 等任务拖死整批并发
_CMD_TIMEOUT = int(os.environ.get("CLI_AUDIT_CMD_TIMEOUT", "600"))


def _run_one(item: tuple[str, list[str]]) -> dict:
    cmd_id, argv = item
    env = os.environ.copy()
    # 稳定 UTF-8 日志
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
            timeout=_CMD_TIMEOUT,
        )
        exit_code = proc.returncode
        stderr = proc.stderr or ""
        stdout = proc.stdout or ""
    except subprocess.TimeoutExpired as e:
        exit_code = 124

        def _txt(x: object | None) -> str:
            if x is None:
                return ""
            if isinstance(x, bytes):
                return x.decode(errors="replace")
            return str(x)

        stdout = _txt(getattr(e, "stdout", None))
        stderr = _txt(getattr(e, "stderr", None)) + f"\n[timeout after {_CMD_TIMEOUT}s]"
    elapsed = time.perf_counter() - t0
    out = stdout + (("\n--- stderr ---\n" + stderr) if stderr else "")
    if len(out) > MAX_OUT:
        out = out[: MAX_OUT - 20] + "\n... [truncated]"
    return {
        "id": cmd_id,
        "argv": argv,
        "exit_code": exit_code,
        "seconds": round(elapsed, 3),
        "output": out,
    }


def _bash_cmd(cmd_id: str, shell: str) -> tuple[str, list[str]]:
    return (cmd_id, ["bash", "-lc", f"cd {REPO_ROOT} && {shell}"])


def build_commands() -> tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]], list[tuple[str, list[str]]]]:
    py = [sys.executable, "-m", "analysis_v2.cli"]
    bt_ret = "data_cache/temp/backtest/rsi_14_returns.csv"
    bt_json = "data_cache/temp/backtest/rsi_14_result.json"

    phase0: list[tuple[str, list[str]]] = [
        (
            "00_preflight_backtest",
            py
            + [
                "backtest",
                "run",
                "--factor",
                "rsi_14",
                "--symbols",
                "600000.SH",
                "--start",
                "2025-01-01",
                "--end",
                "2025-03-01",
                "--output-dir",
                "data_cache/temp/backtest",
            ],
        ),
    ]

    parallel: list[tuple[str, list[str]]] = [
        ("data_meta_list_sources", py + ["data", "meta", "list-sources"]),
        ("data_meta_list_providers", py + ["data", "meta", "list-providers"]),
        (
            "data_fetch_daily",
            py
            + [
                "data",
                "fetch",
                "--type",
                "daily",
                "--symbols",
                "600000.SH",
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-20",
            ],
        ),
        ("data_qa_quality", py + ["data", "qa", "quality", "--samples", "2"]),
        ("data_qa_validate", py + ["data", "qa", "validate", "--mode", "daily"]),
        (
            "data_qa_compare",
            py
            + [
                "data",
                "qa",
                "compare",
                "--symbol",
                "600000.SH",
                "--count",
                "5",
            ],
        ),
        ("data_qa_scan", py + ["data", "qa", "scan", "--latest-only"]),
        ("factor_list_categories", py + ["factor", "list", "--categories"]),
        ("factor_list_status", py + ["factor", "list", "--status"]),
        ("factor_compute_expr_functions", py + ["factor", "compute", "expr", "functions"]),
        (
            "factor_compute_expr_compile",
            py + ["factor", "compute", "expr", "compile", "MA(CLOSE,5) / MA(CLOSE,10) - 1"],
        ),
        (
            "factor_compute_api",
            py
            + [
                "factor",
                "compute",
                "api",
                "--symbols",
                "600000.SH",
                "--factors",
                "rsi_14",
                "--start",
                "2025-01-01",
                "--end",
                "2025-01-28",
            ],
        ),
        (
            "factor_compute_series",
            py
            + [
                "factor",
                "compute",
                "series",
                "--name",
                "rsi_14",
                "--symbol",
                "600000.SH",
                "--end",
                "2025-05-05",
                "--count",
                "5",
            ],
        ),
        (
            "factor_eval_ic",
            py
            + [
                "factor",
                "eval",
                "ic",
                "--factors",
                "rsi_14",
                "--start",
                "2025-05-01",
                "--end",
                "2025-05-10",
                "--quick",
            ],
        ),
        (
            "factor_eval_validate",
            py
            + [
                "factor",
                "eval",
                "validate",
                "--check-type",
                "mapping",
                "--mode",
                "mock",
                "--date",
                "2024-01-15",
            ],
        ),
        (
            "factor_eval_diff",
            py + ["factor", "eval", "diff", "--all"],
        ),
        (
            "factor_compute_backfill_dryrun",
            py
            + [
                "factor",
                "compute",
                "backfill",
                "--mode",
                "raw",
                "--dry-run",
                "--start",
                "2025-01-01",
                "--end",
                "2025-01-10",
            ],
        ),
        ("signal_list", py + ["signal", "list", "--json"]),
        (
            "signal_detect",
            py
            + [
                "signal",
                "detect",
                "--name",
                "rsi_signal",
                "--symbol",
                "600000.SH",
                "--end",
                "2025-05-05",
            ],
        ),
        (
            "signal_scan",
            py
            + [
                "signal",
                "scan",
                "--symbol",
                "600000.SH",
                "--name",
                "rsi_signal",
                "--end",
                "2025-05-05",
            ],
        ),
        (
            "backtest_batch",
            py
            + [
                "backtest",
                "batch",
                "--factors",
                "rsi_14,ma_5",
                "--symbols",
                "600000.SH",
                "--start",
                "2025-01-01",
                "--end",
                "2025-03-01",
            ],
        ),
        (
            "backtest_compare",
            py
            + [
                "backtest",
                "compare",
                "--factor1",
                "rsi_14",
                "--factor2",
                "ma_5",
                "--symbols",
                "600000.SH",
                "--start",
                "2025-01-01",
                "--end",
                "2025-03-01",
            ],
        ),
        (
            "backtest_walk_forward",
            py
            + [
                "backtest",
                "walk-forward",
                "--factor",
                "rsi_14",
                "--symbols",
                "600000.SH",
                "--train",
                "30",
                "--test",
                "10",
                "--start",
                "2025-01-01",
                "--end",
                "2025-03-01",
            ],
        ),
        ("backtest_strategy_list", py + ["backtest", "strategy", "--list"]),
        (
            "timing_calibrate_quick",
            py
            + [
                "timing",
                "calibrate",
                "--symbol",
                "600000.SH",
                "--quick",
                "--output",
                "data_cache/temp/calibration",
            ],
        ),
        (
            "timing_replay",
            py + ["timing", "replay", "--symbol", "600000.SH", "--date", "2025-01-02", "--max-ticks", "50"],
        ),
        ("research_champions", py + ["research", "champions", "--top", "5"]),
        ("research_dedup", py + ["research", "dedup", "--threshold", "0.8", "--date", "2025-01-15"]),
        (
            "research_explore_dryrun",
            py + ["research", "explore", "--dry-run"],
        ),
        ("research_champions_sync", py + ["research", "champions-sync"]),
        (
            "research_tear_sheet",
            py
            + [
                "research",
                "tear-sheet",
                "--factor",
                "rsi_14",
                "--start",
                "2025-01-01",
                "--end",
                "2025-03-01",
                "--output",
                "data_cache/temp/cli_audit_tearsheet.md",
            ],
        ),
    ]

    if os.environ.get("CLI_AUDIT_DATA_FETCH_TEST") == "1":
        parallel.append(("data_fetch_test", py + ["data", "fetch", "--test"]))

    heavy_parallel: list[tuple[str, list[str]]] = [
        (
            "heavy_factor_eval_compare",
            py
            + [
                "factor",
                "eval",
                "compare",
                "2025-01-15",
                "--batch-size",
                "50",
                "--workers",
                "2",
                "--no-save",
                "--no-compare",
            ],
        ),
        (
            "heavy_factor_compute_run",
            py
            + [
                "factor",
                "compute",
                "run",
                "--date",
                "2025-01-15",
                "--symbols",
                "600000.SH",
                "--fast",
            ],
        ),
        (
            "heavy_factor_compute_pool",
            py
            + [
                "factor",
                "compute",
                "pool",
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-10",
                "--min-dates",
                "3",
                "--min-stocks",
                "20",
            ],
        ),
        (
            "heavy_factor_compute_recompute",
            py
            + [
                "factor",
                "compute",
                "recompute",
                "--start-date",
                "2025-01-10",
                "--end-date",
                "2025-01-12",
                "--max-symbols",
                "3",
                "--limit-dates",
                "2",
            ],
        ),
        (
            "heavy_factor_compute_composite",
            py
            + [
                "factor",
                "compute",
                "composite",
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-08",
                "--max-factors",
                "8",
            ],
        ),
        (
            "heavy_research_mine",
            py
            + [
                "research",
                "mine",
                "--population",
                "8",
                "--generations",
                "1",
                "--top",
                "2",
                "--start",
                "2025-01-01",
                "--end",
                "2025-02-01",
            ],
        ),
        (
            "heavy_research_champion_mine",
            py
            + [
                "research",
                "champion-mine",
                "--symbols",
                "30",
                "--population",
                "8",
                "--generations",
                "1",
                "--top-k",
                "2",
                "--start",
                "2025-01-01",
                "--end",
                "2025-02-01",
                "--output",
                "/tmp/champion_mine_audit",
            ],
        ),
        (
            "heavy_research_weekly",
            py
            + [
                "research",
                "weekly",
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-15",
            ],
        ),
        (
            "heavy_research_ml",
            py
            + [
                "research",
                "ml",
                "--train-end",
                "2024-06-30",
                "--test-end",
                "2024-08-30",
                "--n-estimators",
                "20",
                "--max-depth",
                "3",
            ],
        ),
        (
            "heavy_research_full_run",
            py
            + [
                "research",
                "full-run",
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-12",
                "--train-end",
                "2025-01-08",
                "--test-end",
                "2025-01-12",
                "--ignore-errors",
            ],
        ),
        ("heavy_research_validate", py + ["research", "validate"]),
    ]
    if os.environ.get("CLI_AUDIT_INCLUDE_HEAVY") == "1":
        parallel.extend(heavy_parallel)

    slow_parallel: list[tuple[str, list[str]]] = [
        ("data_qa_spot_check", py + ["data", "qa", "spot-check", "--mode", "quick", "--samples", "2"]),
        ("factor_eval_stability", py + ["factor", "eval", "stability"]),
        (
            "timing_scan",
            py
            + [
                "timing",
                "scan",
                "--symbol",
                "600000.SH",
                "--scan-type",
                "pre_market",
                "--date",
                "2025-01-02",
            ],
        ),
        ("research_ensemble", py + ["research", "ensemble"]),
    ]
    if os.environ.get("CLI_AUDIT_INCLUDE_SLOW") == "1":
        parallel.extend(slow_parallel)

    phase2: list[tuple[str, list[str]]] = [
        (
            "backtest_risk_drawdown",
            py + ["backtest", "risk", "drawdown", "--returns", bt_ret],
        ),
        (
            "backtest_risk_volatility",
            py + ["backtest", "risk", "volatility", "--returns", bt_ret],
        ),
        (
            "backtest_optimize",
            py + ["backtest", "optimize", "--method", "risk_parity", "--returns", bt_ret],
        ),
        (
            "viz_equity_curve",
            py
            + [
                "viz",
                "chart",
                "equity-curve",
                "--input",
                bt_json,
                "--output",
                "data_cache/temp/cli_audit_equity.png",
                "--factor",
                "rsi_14",
            ],
        ),
        (
            "research_report",
            py
            + [
                "research",
                "report",
                "--input",
                bt_json,
                "--output",
                "data_cache/temp/cli_audit_backtest_report.md",
                "--overview",
            ],
        ),
        (
            "timing_golden",
            py
            + [
                "timing",
                "golden",
                "--input",
                "data_cache/temp/calibration/pipeline_result.json",
                "--output",
                "data_cache/temp/cli_audit_golden_config.json",
            ],
        ),
        # 依赖 holdings；仓库内不一定有样例，用 shell 生成最小持仓后调用
        _bash_cmd(
            "backtest_analyze_holdings",
            f"HOLD={REPO_ROOT / 'data_cache/temp/holdings_cli_audit.csv'}; "
            f'mkdir -p "$(dirname "$HOLD")" && echo "symbol,weight\\n600000.SH,1.0" > "$HOLD" && '
            f'{sys.executable} -m analysis_v2.cli backtest analyze --holdings "$HOLD"',
        ),
    ]

    # 可选：全量因子对比（较重，单独开关）
    if os.environ.get("CLI_AUDIT_FULL_COMPARE") == "1":
        parallel.append(
            (
                "factor_eval_full",
                py + ["factor", "eval", "full", "--date", "2025-01-15", "--tolerance", "0.02"],
            ),
        )

    return phase0, parallel, phase2


def main() -> int:
    phase0, parallel, phase2 = build_commands()
    all_results: list[dict] = []

    print("Phase 0: preflight (sequential)...", flush=True)
    for item in phase0:
        all_results.append(_run_one(item))

    print(f"Phase 1: parallel ({WORKERS} workers), {len(parallel)} jobs...", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_run_one, it): it[0] for it in parallel}
        for fut in as_completed(futs):
            all_results.append(fut.result())

    print("Phase 2: dependents (sequential)...", flush=True)
    for item in phase2:
        all_results.append(_run_one(item))

    meta = {
        "repo": str(REPO_ROOT),
        "workers_parallel_phase": WORKERS,
        "cmd_timeout_seconds": _CMD_TIMEOUT,
        "include_heavy": os.environ.get("CLI_AUDIT_INCLUDE_HEAVY") == "1",
        "include_slow": os.environ.get("CLI_AUDIT_INCLUDE_SLOW") == "1",
        "data_fetch_test": os.environ.get("CLI_AUDIT_DATA_FETCH_TEST") == "1",
        "full_compare": os.environ.get("CLI_AUDIT_FULL_COMPARE") == "1",
        "generated_at_unix": time.time(),
    }
    payload = {"meta": meta, "results": sorted(all_results, key=lambda r: r["id"])}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}", flush=True)

    failed = [r for r in all_results if r["exit_code"] != 0]
    print(f"Done. ok={len(all_results) - len(failed)} failed={len(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
