"""qsearch parity check — verify ``execute_weights`` matches qsearch-reported
numbers for a given strategy configuration.

Used by ``analysis-v2 strategy parity`` CLI and ad-hoc CLI runs.

Configuration YAML shape:

    strategy_name: qsearch_prod_p1
    period: {start: 2020-01-01, end: 2025-12-31}
    weights_source:
      type: parquet
      path: data_cache/temp/parity/fixtures/qsearch_prod_p1_weights.parquet
      symbol_filter: null      # list of symbols to retain; null = all
    close_source:
      type: parquet
      path: data_cache/temp/parity/fixtures/close_panel.parquet
    costs:
      commission: 0.0003
      slippage: 0.0005
      stamp_tax: 0.0005
    expected_results:
      sharpe: 1.302
      annual_return: 0.2821
      max_drawdown: -0.3857
      turnover_daily: 0.18
    parity_tolerance:
      sharpe_abs: 0.05
      annual_return_abs: 0.005
      max_drawdown_abs: 0.01
      turnover_abs: 0.05

Exit codes:
    0 = all metrics within tolerance (PASS)
    1 = tolerance violation (FAIL)
    2 = I/O or configuration error
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# Repo-relative imports — this script lives under scripts/parity/.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from analysis_v2.backtesting.cost_model import TradingCosts
from analysis_v2.backtesting.strategy_runner import execute_weights

logger = logging.getLogger(__name__)


@dataclass
class ParityConfig:
    strategy_name: str
    period: dict[str, str]
    weights_source: dict[str, Any]
    close_source: dict[str, Any]
    costs: TradingCosts
    expected_results: dict[str, float]
    parity_tolerance: dict[str, float]


@dataclass
class ParityResult:
    strategy_name: str
    passed: bool
    actual: dict[str, float]
    expected: dict[str, float]
    diffs: dict[str, float]
    violations: list[str] = field(default_factory=list)


def _trading_days_per_year() -> int:
    return 252


def _annualized_sharpe(returns: pd.Series) -> float:
    if len(returns) < 2:
        return float("nan")
    mu = float(returns.mean())
    sd = float(returns.std(ddof=1))
    if sd == 0:
        return float("nan")
    return mu / sd * math.sqrt(_trading_days_per_year())


def _annualized_return(returns: pd.Series) -> float:
    if len(returns) < 2:
        return float("nan")
    n = len(returns)
    cumulative = float((1.0 + returns).prod())
    if cumulative <= 0:
        return -1.0
    return cumulative ** (_trading_days_per_year() / n) - 1.0


def _max_drawdown(returns: pd.Series) -> float:
    if len(returns) == 0:
        return float("nan")
    equity = (1.0 + returns).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def _avg_daily_turnover(turnover: pd.Series) -> float:
    if len(turnover) == 0:
        return float("nan")
    return float(turnover.mean())


# ─── Configuration I/O ──────────────────────────────────────────────────


def load_config(path: Path) -> ParityConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    costs_payload = payload.get("costs", {})
    costs = TradingCosts(
        commission=float(costs_payload.get("commission", 0.0003)),
        slippage=float(costs_payload.get("slippage", 0.0005)),
        stamp_tax=float(costs_payload.get("stamp_tax", 0.0005)),
    )
    return ParityConfig(
        strategy_name=str(payload["strategy_name"]),
        period=dict(payload.get("period", {})),
        weights_source=dict(payload.get("weights_source", {})),
        close_source=dict(payload.get("close_source", {})),
        costs=costs,
        expected_results=dict(payload.get("expected_results", {})),
        parity_tolerance=dict(payload.get("parity_tolerance", {})),
    )


# ─── Data loading ──────────────────────────────────────────────────────


def _load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"parquet file missing: {path}")
    return pd.read_parquet(path)


def _apply_period(df: pd.DataFrame, period: dict[str, str]) -> pd.DataFrame:
    if "start" in period:
        df = df[df.index >= pd.Timestamp(period["start"])]
    if "end" in period:
        df = df[df.index <= pd.Timestamp(period["end"])]
    return df


def load_weights(cfg: ParityConfig) -> pd.DataFrame:
    src = cfg.weights_source
    if src.get("type", "parquet") != "parquet":
        raise ValueError(f"Unsupported weights_source.type: {src.get('type')!r}")
    df = _load_parquet(Path(src["path"]))
    df = _apply_period(df, cfg.period)
    filter_syms = src.get("symbol_filter")
    if filter_syms:
        df = df[list(filter_syms)]
    if df.shape[0] == 0:
        msg = "no rows in weights matrix after period/symbol filter"
        raise ValueError(msg)
    return df


def load_close(cfg: ParityConfig) -> pd.DataFrame:
    src = cfg.close_source
    if src.get("type", "parquet") != "parquet":
        raise ValueError(f"Unsupported close_source.type: {src.get('type')!r}")
    df = _load_parquet(Path(src["path"]))
    if isinstance(df.columns, pd.MultiIndex):
        # shape (date, field); drop everything except close.
        df = df.xs("close", axis=1, level=-1, drop_level=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    df = _apply_period(df, cfg.period)
    if df.shape[0] == 0:
        msg = "no rows in close panel after period filter"
        raise ValueError(msg)
    return df


# ─── Parity verification ────────────────────────────────────────────────


def compute_actual_metrics(
    weights: pd.DataFrame,
    close: pd.DataFrame,
    costs: TradingCosts,
) -> dict[str, float]:
    """Run ``execute_weights`` and compute top-line metrics."""
    returns = close.pct_change(fill_method=None)
    exec_result = execute_weights(weights, returns, costs=costs, execution_lag=1)
    net = exec_result.net_returns.dropna()
    return {
        "sharpe": _annualized_sharpe(net),
        "annual_return": _annualized_return(net),
        "max_drawdown": _max_drawdown(net),
        "turnover_daily": _avg_daily_turnover(exec_result.turnover),
    }


def evaluate_parity(cfg: ParityConfig) -> ParityResult:
    weights = load_weights(cfg)
    close = load_close(cfg)
    actual = compute_actual_metrics(weights, close, cfg.costs)
    expected = dict(cfg.expected_results)

    diffs: dict[str, float] = {}
    violations: list[str] = []
    for metric, exp_value in expected.items():
        act = actual.get(metric, float("nan"))
        diffs[metric] = float(act) - float(exp_value)
        tolerance = float(
            cfg.parity_tolerance.get(
                f"{metric}_abs",
                cfg.parity_tolerance.get("default_abs", 1e-6),
            )
        )
        if not math.isfinite(act):
            violations.append(
                f"{metric}: actual={act} is non-finite (expected {exp_value})"
            )
            continue
        if abs(diffs[metric]) > tolerance:
            violations.append(
                f"{metric}: actual={act:.4f} expected={exp_value:.4f} "
                f"diff={diffs[metric]:+.4f} tolerance=±{tolerance}"
            )

    return ParityResult(
        strategy_name=cfg.strategy_name,
        passed=not violations,
        actual=actual,
        expected={k: float(expected[k]) for k in expected},
        diffs={k: float(v) for k, v in diffs.items()},
        violations=violations,
    )


# ─── CLI ────────────────────────────────────────────────────────────────


def _format_report(result: ParityResult) -> str:
    lines = [
        f"=== Parity check: {result.strategy_name} ===",
        f"Status: {'PASS' if result.passed else 'FAIL'}",
        "",
        f"{'Metric':<18} {'Actual':>10} {'Expected':>10} {'Diff':>10}",
    ]
    for metric in result.expected:
        lines.append(
            f"{metric:<18} {result.actual.get(metric, float('nan')):>10.4f} "
            f"{result.expected[metric]:>10.4f} {result.diffs[metric]:>+10.4f}"
        )
    if result.violations:
        lines.append("")
        lines.append("Violations:")
        for v in result.violations:
            lines.append(f"  - {v}")
    return "\n".join(lines) + "\n"


def run_check(config_path: Path, json_out: bool = False) -> int:
    try:
        cfg = load_config(config_path)
        result = evaluate_parity(cfg)
    except Exception as exc:
        sys.stderr.write(f"[parity] ERROR: {exc!r}\n")
        return 2

    if json_out:
        sys.stdout.write(
            json.dumps(
                {
                    "strategy_name": result.strategy_name,
                    "passed": result.passed,
                    "actual": result.actual,
                    "expected": result.expected,
                    "diffs": result.diffs,
                    "violations": result.violations,
                },
                indent=2,
                default=float,
            )
            + "\n"
        )
    else:
        sys.stdout.write(_format_report(result))
    return 0 if result.passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="qsearch parity check")
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to YAML config describing the strategy",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON to stdout instead of report.md text",
    )
    args = parser.parse_args()
    return run_check(args.config, args.json)


if __name__ == "__main__":
    raise SystemExit(main())
