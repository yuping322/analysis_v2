"""Quant Lab pipeline — runs 5 strategies end-to-end."""

from __future__ import annotations

import json
import logging

from analysis_v2.backtesting.unified_bt import run_backtest
from analysis_v2.ml.platform.data.ohlcv_loader import load_ohlcv_panel
from analysis_v2.signals.quant_lab import (
    S1EnsEqualPvSignal,
    S2RegimeConditionalSignal,
    S3WeakComboSignal,
    S4FscoreLongrevSignal,
    S5DynamicWeightsSignal,
)

logger = logging.getLogger(__name__)

SIGNAL_MAP = {
    "S1_EnsEqualPv": S1EnsEqualPvSignal,
    "S2_RegimeConditional": S2RegimeConditionalSignal,
    "S3_WeakCombo": S3WeakComboSignal,
    "S4_FscoreLongrev": S4FscoreLongrevSignal,
    "S5_DynamicWeights": S5DynamicWeightsSignal,
}


def run_quant_lab(
    start="2021-01-01",
    end="2025-12-31",
    pool=None,
    strategies=None,
    output_dir=None,
    top_k=5,
    bottom_k=None,
    hold_days=5,
    cost_bp=0.8,
    execution_lag_days=1,
):
    panels = load_ohlcv_panel(start=start, end=end, pool=pool, include_turnover=True)
    names = strategies or list(SIGNAL_MAP.keys())
    results = {}
    for name in names:
        cls = SIGNAL_MAP.get(name)
        if cls is None:
            continue
        sig = cls()
        kwargs = {
            k: v
            for k, v in panels.items()
            if k
            in ("close", "open", "high", "low", "volume", "amount", "turnover_rate")
        }
        kwargs["turnover"] = kwargs.pop("turnover_rate", None)
        kwargs["start"] = start
        kwargs["end"] = end
        score = sig.compute_panel(**kwargs)
        r = run_backtest(
            mode="topk",
            close=panels["close"].loc[start:end],
            factor=score,
            top_k=top_k,
            bottom_k=bottom_k,
            hold_days=hold_days,
            cost_bp=cost_bp,
            execution_lag_days=execution_lag_days,
        )
        results[name] = r
    if output_dir:
        _write_outputs(output_dir, results, start, end, pool, names)
    return results


def _write_outputs(out, results, start, end, pool, names):
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Quant Lab Pipeline Report",
        f"Range: {start} to {end}",
        f"Pool: {pool}",
        "",
    ]
    lines.append("| Strategy | Return | Sharpe | MaxDD | Calmar |")
    lines.append("|---|---:|---:|---:|---:|")
    for n, r in results.items():
        lines.append(
            f"| {n} | {r.total_return:.4f} | {r.sharpe:.4f} | {r.max_drawdown:.4f} | {r.calmar:.4f} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        n: {
            "total_return": r.total_return,
            "sharpe": r.sharpe,
            "max_drawdown": r.max_drawdown,
        }
        for n, r in results.items()
    }
    (out / "result.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _ = names  # reserved for future filter/iteration use


__all__ = ["SIGNAL_MAP", "run_quant_lab"]
