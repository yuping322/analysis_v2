"""CLI test stage builder — assembles preflight / parallel / dependents stages."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from analysis_v2.cli_commands.pipeline import Stage, Step
from analysis_v2.core.config import (
    TEMP_AUDIT_DIR,
    TEMP_BACKTEST_DIR,
    TEMP_CALIBRATION_DIR,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
DEFAULT_WORKERS = 10


@dataclass
class CliTestOptions:
    include_heavy: bool = False
    include_slow: bool = False
    include_data_fetch_test: bool = False
    include_full_compare: bool = False
    max_workers: int = DEFAULT_WORKERS
    cmd_timeout: int = 600


def _py() -> list[str]:
    return [sys.executable, "-m", "analysis_v2.cli"]


def _step(step_id: str, argv: list[str], timeout: int = 600) -> Step:
    return Step(id=step_id, argv=argv, timeout=timeout)


def _step_with_opts(step_id: str, argv: list[str], opts: CliTestOptions) -> Step:
    return Step(id=step_id, argv=argv, timeout=opts.cmd_timeout)


# ─── command definitions ─────────────────────────────────────


def _preflight_tasks(
    opts: CliTestOptions,
) -> list[Step]:
    return [
        _step(
            "00_preflight_backtest",
            _py()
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
                str(TEMP_BACKTEST_DIR),
            ],
        ),
    ]


def _parallel_tasks(
    opts: CliTestOptions,
) -> list[Step]:
    py = _py()
    tasks: list[Step] = [
        _step("data_meta_list_sources", py + ["data", "meta", "list-sources"]),
        _step("data_meta_list_providers", py + ["data", "meta", "list-providers"]),
        _step(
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
        _step("data_qa_quality", py + ["data", "qa", "quality", "--samples", "2"]),
        _step("data_qa_validate", py + ["data", "qa", "validate", "--mode", "daily"]),
        _step(
            "data_qa_compare",
            py + ["data", "qa", "compare", "--symbol", "600000.SH", "--count", "5"],
        ),
        _step("data_qa_scan", py + ["data", "qa", "scan", "--latest-only"]),
        _step("factor_list_categories", py + ["factor", "list", "--categories"]),
        _step("factor_list_status", py + ["factor", "list", "--status"]),
        _step(
            "factor_expr_functions",
            py + ["factor", "compute", "expr", "functions"],
        ),
        _step(
            "factor_expr_compile",
            py
            + [
                "factor",
                "compute",
                "expr",
                "compile",
                "MA(CLOSE,5) / MA(CLOSE,10) - 1",
            ],
        ),
        _step(
            "factor_api",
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
        _step(
            "factor_series",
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
        _step(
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
        _step(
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
        _step("factor_eval_diff", py + ["factor", "eval", "diff", "--all"]),
        _step(
            "factor_backfill_dryrun",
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
        _step("signal_list", py + ["signal", "list", "--json"]),
        _step(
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
        _step(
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
        _step(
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
        _step(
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
        _step(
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
        _step("backtest_strategy_list", py + ["backtest", "strategy", "--list"]),
        _step(
            "timing_calibrate_quick",
            py
            + [
                "timing",
                "calibrate",
                "--symbol",
                "600000.SH",
                "--quick",
                "--output",
                str(TEMP_CALIBRATION_DIR),
            ],
        ),
        _step(
            "timing_replay",
            py
            + [
                "timing",
                "replay",
                "--symbol",
                "600000.SH",
                "--date",
                "2025-01-02",
                "--max-ticks",
                "50",
            ],
        ),
        _step("research_champions", py + ["research", "champions", "--top", "5"]),
        _step(
            "research_dedup",
            py + ["research", "dedup", "--threshold", "0.8", "--date", "2025-01-15"],
        ),
        _step("research_explore_dryrun", py + ["research", "explore", "--dry-run"]),
        _step("research_champions_sync", py + ["research", "champions-sync"]),
        _step(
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
                str(TEMP_AUDIT_DIR / "cli_audit_tearsheet.md"),
            ],
        ),
    ]

    if opts.include_data_fetch_test:
        tasks.append(_step("data_fetch_test", py + ["data", "fetch", "--test"]))

    if opts.include_heavy:
        tasks.extend(
            [
                _step(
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
                _step(
                    "heavy_factor_run",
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
                _step(
                    "heavy_factor_pool",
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
                _step(
                    "heavy_factor_recompute",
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
                _step(
                    "heavy_factor_composite",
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
                _step(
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
                _step(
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
                _step(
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
                _step(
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
                _step(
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
                _step("heavy_research_validate", py + ["research", "validate"]),
            ]
        )

    if opts.include_slow:
        tasks.extend(
            [
                _step(
                    "data_qa_spot_check",
                    py
                    + ["data", "qa", "spot-check", "--mode", "quick", "--samples", "2"],
                ),
                _step("factor_eval_stability", py + ["factor", "eval", "stability"]),
                _step(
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
                _step("research_ensemble", py + ["research", "ensemble"]),
            ]
        )

    if opts.include_full_compare:
        tasks.append(
            _step(
                "factor_eval_full",
                py
                + [
                    "factor",
                    "eval",
                    "full",
                    "--date",
                    "2025-01-15",
                    "--tolerance",
                    "0.02",
                ],
            ),
        )

    return tasks


def _dependents_tasks(
    opts: CliTestOptions,
) -> list[Step]:
    py = _py()
    bt_ret = TEMP_BACKTEST_DIR / "rsi_14_returns.csv"
    bt_json = TEMP_BACKTEST_DIR / "rsi_14_result.json"
    return [
        _step(
            "backtest_risk_drawdown",
            py + ["backtest", "risk", "drawdown", "--returns", str(bt_ret)],
        ),
        _step(
            "backtest_risk_volatility",
            py + ["backtest", "risk", "volatility", "--returns", str(bt_ret)],
        ),
        _step(
            "backtest_optimize",
            py
            + [
                "backtest",
                "optimize",
                "--method",
                "risk_parity",
                "--returns",
                str(bt_ret),
            ],
        ),
        _step(
            "viz_equity_curve",
            py
            + [
                "viz",
                "chart",
                "equity-curve",
                "--input",
                str(bt_json),
                "--output",
                str(TEMP_AUDIT_DIR / "cli_audit_equity.png"),
                "--factor",
                "rsi_14",
            ],
        ),
        _step(
            "research_report",
            py
            + [
                "research",
                "report",
                "--input",
                str(bt_json),
                "--output",
                str(TEMP_AUDIT_DIR / "cli_audit_backtest_report.md"),
                "--overview",
            ],
        ),
        _step(
            "timing_golden",
            py
            + [
                "timing",
                "golden",
                "--input",
                str(TEMP_CALIBRATION_DIR / "pipeline_result.json"),
                "--output",
                str(TEMP_AUDIT_DIR / "cli_audit_golden_config.json"),
            ],
        ),
        Step(
            id="backtest_analyze_holdings",
            argv=[
                "bash",
                "-lc",
                f"cd {REPO_ROOT} && "
                f"HOLD={TEMP_AUDIT_DIR / 'holdings_cli_audit.csv'}; "
                f'mkdir -p "$(dirname "$HOLD")" && '
                f'echo "symbol,weight\\n600000.SH,1.0" > "$HOLD" && '
                f'{sys.executable} -m analysis_v2.cli backtest analyze --holdings "$HOLD"',
            ],
        ),
    ]


# ─── builder ─────────────────────────────────────────────────


class CliTestStageBuilder:
    """Builds the 3-stage CLI test pipeline from CliTestOptions."""

    def __init__(self, opts: CliTestOptions | None = None) -> None:
        self.opts = opts or CliTestOptions()

    def build(self) -> tuple[Stage, Stage, Stage]:
        return (
            Stage(
                name="preflight",
                tasks=_preflight_tasks(self.opts),
                runner="sequential",
                on_failure="stop",
            ),
            Stage(
                name="parallel",
                tasks=_parallel_tasks(self.opts),
                runner="parallel",
                max_workers=self.opts.max_workers,
                on_failure="continue",
            ),
            Stage(
                name="dependents",
                tasks=_dependents_tasks(self.opts),
                runner="sequential",
                on_failure="stop",
            ),
        )
