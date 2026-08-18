"""Backtest dim_quality ± gs_rolling_volatility vs EW benchmark.

Strategies tested:
  1. EW top-30 (benchmark)
  2. dim_quality top-30 (long highest quality)
  3. gs_rolling_volatility bottom-30 (short highest vol = long lowest vol)
  4. dim_quality + gs_rolling_vol (equal-weight rank composite)

Usage:
    uv run python3 scripts/backtest_dim_quality_dual.py
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("bt_dim_quality")

from analysis_v2.core import FactorCache

OUT_DIR = Path("data_cache") / "temp" / "research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START, END = "2018-01-01", "2026-06-30"


@dataclass
class BTResult:
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    n_days: int = 0


def run_bt(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    top_k: int = 30,
    rb_days: int = 20,
    cost_bp: float = 0.0,
) -> BTResult:
    common_syms = sorted(set(close.columns) & set(factor.columns))
    common_dates = sorted(set(close.index) & set(factor.index))
    close = close.loc[common_dates, common_syms].sort_index()
    factor = factor.loc[common_dates, common_syms].sort_index()
    if len(close) < 5 or len(close.columns) < top_k:
        return BTResult()
    n = len(close)
    daily_ret = close.pct_change().fillna(0)
    positions = np.zeros((n, len(common_syms)), dtype=float)
    held = np.zeros(len(common_syms), dtype=bool)
    for i in range(n):
        if i % rb_days == 0:
            vals = factor.iloc[i].values
            top_idx = np.argsort(vals)[-top_k:]
            positions[i] = 0
            positions[i, top_idx] = 1.0 / top_k
            held[:] = False
            held[top_idx] = True
        else:
            positions[i] = positions[i - 1]
            if cost_bp > 0 and i % rb_days == 0 and i > 0:
                turnover = (np.abs(positions[i] - positions[i - 1])).sum() / 2
                positions[i] *= 1 - cost_bp * turnover
    port_ret = (positions * daily_ret.values).sum(axis=1)
    eq = np.cumprod(1 + port_ret)
    running_max = np.maximum.accumulate(eq)
    dd = (running_max - eq) / running_max
    total_ret = eq[-1] - 1
    years = n / 252
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
    sharpe = (
        port_ret.mean() / port_ret.std() * np.sqrt(252) if port_ret.std() > 0 else 0
    )
    max_dd = dd.max()
    calmar = ann_ret / max_dd if max_dd > 0 else 0
    win_rate = (port_ret > 0).mean()
    return BTResult(
        total_return=total_ret,
        annual_return=ann_ret,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        calmar_ratio=calmar,
        win_rate=win_rate,
        n_days=n,
    )


def main():
    t0 = time.time()
    cache = FactorCache()

    dim_q = cache.get("dim_quality", START, END)
    gs_vol = cache.get("gs_rolling_volatility", START, END)
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    logger.info(
        "dim_quality: %s, gs_rolling_vol: %s, close: %s",
        dim_q.shape,
        gs_vol.shape,
        close.shape,
    )

    best_ic_only = dim_q.rank(axis=1, pct=True).clip(0.01, 0.99)
    low_vol_only = 1 - gs_vol.rank(axis=1, pct=True).clip(0.01, 0.99)
    dual = best_ic_only.add(low_vol_only, fill_value=0) / 2
    dual_norm = dual.rank(axis=1, pct=True).clip(0.01, 0.99)

    labels = ["EW_基准", "dim_quality_only", "gs_vol_only_low", "dual_equal_weight"]
    scores = {
        "EW_基准": pd.DataFrame(0.5, index=close.index, columns=close.columns),
        "dim_quality_only": best_ic_only,
        "gs_vol_only_low": low_vol_only,
        "dual_equal_weight": dual_norm,
    }

    results = {}
    for label in labels:
        bt = run_bt(close, scores[label], top_k=30, rb_days=20, cost_bp=0.0)
        results[label] = bt

    rp = OUT_DIR / "dim_quality_dual_backtest.md"
    lines = [
        "# dim_quality ± gs_rolling_volatility — Backtest (2018-2026, top-30, 20d rebalance)",
        f"\nGenerated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n",
        "| Strategy | Ann.Ret | Sharpe | MaxDD | Calmar | WinRate | Days |",
        "|----------|:------:|:-----:|:----:|:-----:|:------:|:---:|",
    ]
    for label in labels:
        bt = results[label]
        lines.append(
            f"| {label} | {bt.annual_return * 100:+.2f}% | {bt.sharpe_ratio:+.2f} | {bt.max_drawdown * 100:.2f}% | {bt.calmar_ratio:+.2f} | {bt.win_rate:.3f} | {bt.n_days} |"
        )

    lines.append("\n### Note\n")
    lines.append(
        f"- `gs_rolling_volatility` has {gs_vol.shape[0]} dates of data (limited coverage)"
    )
    lines.append(f"- `dim_quality` has {dim_q.shape[0]} dates of data")
    lines.append(
        "- Dual factor uses equal-weight rank composite (handles NaN by falling through)"
    )
    lines.append("- No transaction costs")

    rp.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report: %s", rp)
    logger.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
