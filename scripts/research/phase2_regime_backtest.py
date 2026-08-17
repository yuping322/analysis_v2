#!/usr/bin/env python3
"""Regime Phase 2 回测 — 状态依赖的因子选股策略。

三层架构 (per strategy_roadmap.md):
  Layer 3 (风控): CSI300 状态检测 → 仓位控制
  Layer 2 (因子): 按状态选择因子 → Top 20% 选股
  Layer 1 (执行): 定期调仓 → 扣交易成本 → 净值监控

对比基线:
  1. static: 全部因子等权组合
  2. dynamic: 滚动 IC 动态权重 (AlphaForge B)
  3. regime: 状态依赖因子选择 + 动态权重

输出: data_cache/temp/backtest/<run_id>/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)
from analysis_v2.backtesting.factor_timing import combine_with_timing
from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.indicators.regime import Regime, RegimeConfig, classify_regime

OUTPUT_BASE = PROJECT / "data_cache" / "temp" / "backtest"
FACTOR_DIR = PROJECT / "data_cache" / "factors"
STOCK_DIR = PROJECT / "data_cache" / "market_data" / "daily" / "stock_daily"
INDEX_DIR = PROJECT / "data_cache" / "market_data" / "daily" / "index_daily"


def run_id() -> str:
    return f"regime_phase2_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"


# ── Factors per regime (from strategy_roadmap Phase 1a) ───────
REGIME_FACTOR_MAP: dict[str, list[str]] = {
    "QUIET": ["ROA1", "F_SCORE", "ocfp", "sue", "net_asset_growth_rate"],
    "HIGH_VOL": ["market_leverage", "altman_z", "fix_ratio"],
    "TRENDING_UP": ["yoy_orps", "yoy_eps", "F_SCORE", "net_asset_growth_rate"],
    "TRENDING_DOWN": [],  # 全仓现金
}

ALL_FACTORS = sorted({f for fs in REGIME_FACTOR_MAP.values() for f in fs})


# ── Data loading ──────────────────────────────────────────────
def load_data(start: str, end: str):
    """Load all required data. Returns (factor_panels, returns_panel, csi300_returns)."""
    con = duckdb.connect()

    # Market returns from stock_daily
    ret_raw = con.execute(f"""
        SELECT date, symbol, change_pct/100.0 as ret
        FROM read_parquet('{STOCK_DIR}/date=*/data.parquet', union_by_name=True)
        WHERE date >= '{start}' AND date <= '{end}'
    """).df()
    ret_raw["date"] = pd.to_datetime(ret_raw["date"], format="mixed")
    returns = ret_raw.pivot_table(
        index="date", columns="symbol", values="ret", aggfunc="first"
    ).fillna(0.0)

    # Financial factors
    factor_names = ", ".join(ALL_FACTORS)
    fact_raw = con.execute(f"""
        SELECT date, symbol, {factor_names}
        FROM read_parquet('{FACTOR_DIR}/*/*/factors_financial.parquet', union_by_name=True)
        WHERE date >= '{start}' AND date <= '{end}'
    """).df()
    fact_raw["date"] = pd.to_datetime(fact_raw["date"], format="mixed")

    # Normalize symbols: 000001.SZ → 000001.sz
    if "symbol" in fact_raw.columns:
        fact_raw["symbol"] = fact_raw["symbol"].str.lower()

    # Build factor panels
    panels: dict[str, pd.DataFrame] = {}
    for col in ALL_FACTORS:
        if col not in fact_raw.columns:
            continue
        piv = fact_raw.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first"
        )
        panels[col] = piv

    # CSI300 for regime
    idx = con.execute(f"""
        SELECT date, close
        FROM read_parquet('{INDEX_DIR}/date=*/data.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date >= '{start}' AND date <= '{end}'
        ORDER BY date
    """).df()
    con.close()

    idx["date"] = pd.to_datetime(idx["date"], format="mixed")
    idx["ret"] = idx["close"].pct_change()
    csi300 = idx.set_index("date")["ret"].dropna()

    return panels, returns, csi300


def detect_regimes(csi300: pd.Series) -> pd.Series:
    """Detect 4 market regimes from CSI300 returns."""
    config = RegimeConfig(
        bull_annual_return=0.20,
        bear_annual_return=-0.15,
        high_vol_percentile=0.80,
        lookback_days=60,
    )
    raw = classify_regime(csi300, config)
    mapping = {
        Regime.BULL: "QUIET",
        Regime.BEAR: "TRENDING_DOWN",
        Regime.SIDEWAYS: "QUIET",
        Regime.HIGH_VOL: "HIGH_VOL",
    }
    return raw.map(lambda r: mapping.get(r, "QUIET"))


def build_zscore_panels(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Cross-sectional rank-normalize each factor to z-score."""
    zs: dict[str, pd.DataFrame] = {}
    for name, panel in panels.items():
        rank = panel.rank(axis=1, pct=True)
        zs[name] = (rank - 0.5) * 2  # maps to [-1, 1]
    return zs


def combine_zscore(
    panels: dict[str, pd.DataFrame], weights: dict[str, float]
) -> pd.DataFrame:
    """Weighted sum of z-score panels (symbol union, NaN for uncovered stocks)."""
    common_dates = sorted(set.intersection(*[set(p.index) for p in panels.values()]))
    all_symbols = sorted(set.union(*[set(p.columns) for p in panels.values()]))
    combined = pd.DataFrame(0.0, index=common_dates, columns=all_symbols)
    coverage = pd.DataFrame(0, index=common_dates, columns=all_symbols)
    total_w = sum(abs(w) for w in weights.values())
    if total_w < 1e-10:
        return combined
    for name, w in weights.items():
        if name not in panels:
            continue
        p = panels[name].reindex(index=common_dates, columns=all_symbols)
        combined += w * p.fillna(0.0) / total_w
        coverage += (~p.isna()).astype(int)
    return combined.where(coverage > 0, np.nan)


def regime_backtest(
    factors_z: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    regimes: pd.Series,
    cfg: FactorStrategyConfig,
) -> dict[str, Any]:
    """Regime-conditional factor backtest.

    Each date: check regime → use that regime's factor set (equal weights within regime)
    → FactorStrategyBacktest.
    """
    # Use union of all factor dates, then intersect with returns/regimes
    all_factor_dates = set.union(*[set(p.index) for p in factors_z.values()])
    common_dates = sorted(
        all_factor_dates.intersection(returns.index).intersection(regimes.index)
    )
    if len(common_dates) < 60:
        return {"error": f"too few dates ({len(common_dates)})", "sharpe_ratio": 0.0}

    # Build combined regime score per date
    all_symbols = returns.columns
    scores = pd.DataFrame(np.nan, index=common_dates, columns=all_symbols)

    for date in common_dates:
        regime = regimes.get(date, "QUIET")
        factor_names = REGIME_FACTOR_MAP.get(regime, [])
        if not factor_names:
            continue
        weights = {n: 1.0 for n in factor_names if n in factors_z}
        if not weights:
            continue
        combo = combine_zscore(factors_z, weights)
        if date in combo.index:
            scores.loc[date] = combo.loc[date]

    scores = scores.clip(-5, 5)

    # Build close prices from returns
    close = (1 + returns).cumprod().reindex(common_dates).ffill().fillna(1)

    bt = run_factor_strategy_backtest(close, scores, config=cfg)
    return {
        "total_return": bt.result.total_return,
        "annual_return": bt.result.annual_return,
        "sharpe_ratio": bt.result.sharpe_ratio,
        "max_drawdown": bt.result.max_drawdown,
        "win_rate": bt.result.win_rate,
        "calmar_ratio": bt.result.calmar_ratio,
        "volatility": bt.result.volatility,
        "n_days": len(common_dates),
        "avg_turnover": bt.diagnostics.get("avg_turnover", 0),
    }


def static_backtest(
    factors_z: dict[str, pd.DataFrame], returns: pd.DataFrame, cfg: FactorStrategyConfig
) -> dict[str, Any]:
    """Equal-weighted all-factor backtest baseline."""
    combo = combine_zscore(factors_z, dict.fromkeys(factors_z, 1.0))
    common_dates = sorted(combo.index.intersection(returns.index))
    close = (1 + returns).cumprod().reindex(common_dates).ffill().fillna(1)
    bt = run_factor_strategy_backtest(close, combo.reindex(common_dates), config=cfg)
    return {
        "total_return": bt.result.total_return,
        "annual_return": bt.result.annual_return,
        "sharpe_ratio": bt.result.sharpe_ratio,
        "max_drawdown": bt.result.max_drawdown,
        "win_rate": bt.result.win_rate,
        "n_days": len(common_dates),
    }


def dynamic_backtest(
    factors_z: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    cfg: FactorStrategyConfig,
    window: int = 60,
) -> dict[str, Any]:
    """Dynamic IC-weighted factor combination using combine_with_timing."""
    rr = returns.index
    # Forward-fill factor z-scores to all trading days for IC estimation.
    # This gives us more data points for the rolling window.
    zs_daily = {}
    for name, panel in factors_z.items():
        zs_daily[name] = panel.reindex(rr).ffill().fillna(0.0)

    # Trade only on actual factor dates that are also trading days
    factor_dates = sorted(
        set.intersection(*[set(p.index) for p in factors_z.values()], set(rr))
    )
    if len(factor_dates) < 20:
        return {
            "error": f"too few factor dates ({len(factor_dates)})",
            "sharpe_ratio": 0.0,
        }

    try:
        # Use forward-filled daily data for IC computation
        combined = combine_with_timing(
            zs_daily, returns, method="rolling_ic", window=window
        )
        # Reindex to only the dates where we actually have new factor data
        scores = combined.reindex(factor_dates)
    except Exception as exc:
        # Fallback: equal-weight via combine_zscore
        import traceback

        traceback.print_exc()
        print(f"  combine_with_timing failed: {exc}, using equal-weight fallback")
        scores = combine_zscore(factors_z, dict.fromkeys(factors_z, 1.0))

    scores = scores.clip(-5, 5)
    close = (1 + returns).cumprod().reindex(factor_dates).ffill().fillna(1)
    bt = run_factor_strategy_backtest(close, scores, config=cfg)
    return {
        "total_return": bt.result.total_return,
        "annual_return": bt.result.annual_return,
        "sharpe_ratio": bt.result.sharpe_ratio,
        "max_drawdown": bt.result.max_drawdown,
        "win_rate": bt.result.win_rate,
        "n_days": len(factor_dates),
    }


def compute_regime_ic(
    factors_z: dict[str, pd.DataFrame], returns: pd.DataFrame, regimes: pd.Series
) -> dict[str, dict[str, float]]:
    """Compute per-regime IC for each factor."""
    results: dict[str, dict[str, float]] = {}
    common_dates = sorted(
        set.intersection(
            *[set(p.index) for p in factors_z.values()],
            set(returns.index),
            set(regimes.index),
        )
    )

    for name, panel in factors_z.items():
        regime_ics: dict[str, float] = {}
        for regime_label in ["QUIET", "HIGH_VOL", "TRENDING_UP", "TRENDING_DOWN"]:
            mask = regimes.reindex(common_dates) == regime_label
            r_dates = [d for d in common_dates if mask.get(d, False)]
            if len(r_dates) < 10:
                continue
            ic = cross_sectional_ic(panel.loc[r_dates], returns.loc[r_dates]).dropna()
            regime_ics[regime_label] = round(float(ic.mean()), 5)
        results[name] = regime_ics

    return results


def main():
    parser = argparse.ArgumentParser(description="Regime Phase 2 回测")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-07-01")
    parser.add_argument("--top-k", type=int, default=200, help="Top K stocks to hold")
    parser.add_argument(
        "--rebalance", default="weekly", choices=["daily", "weekly", "monthly"]
    )
    args = parser.parse_args()

    rid = run_id()
    out_dir = OUTPUT_BASE / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cfg = FactorStrategyConfig(
        top_k=args.top_k,
        rebalance=args.rebalance,
        direction="long",
        initial_capital=1_000_000.0,
        commission=0.0003,
        slippage=0.0005,
        stamp_tax=0.001,
        min_names=50,
    )

    print(f"Run: {rid}\nOutput: {out_dir}")

    # 1. Data
    print("\n[1/5] Loading data...")
    panels, returns, csi300 = load_data(args.start, args.end)
    print(f"  Factors: {len(panels)}, Stocks: {returns.shape[1]}, Days: {len(returns)}")

    # 2. Z-score
    print("[2/5] Computing z-scores...")
    zs = build_zscore_panels(panels)

    # 3. Regimes
    print("[3/5] Detecting regimes...")
    regimes = detect_regimes(csi300)
    rc = regimes.value_counts()
    for r, c in rc.items():
        print(f"  {r}: {c} days ({c / len(regimes) * 100:.1f}%)")

    # 4. Regime-conditional IC
    print("[4/5] Regime-conditional IC analysis...")
    ic_by_regime = compute_regime_ic(zs, returns, regimes)
    for factor, ic_dict in sorted(ic_by_regime.items()):
        parts = [f"{k}={v:.4f}" for k, v in sorted(ic_dict.items())]
        print(f"  {factor}: {', '.join(parts)}")

    # 5. Backtests
    print("\n[5/5] Running backtests...")

    results: dict[str, Any] = {}

    # Static
    print("  Static (equal weight)...")
    static_bt = static_backtest(zs, returns, cfg)
    results["static"] = static_bt
    print(
        f"    Sharpe={static_bt.get('sharpe_ratio', 0):.2f}, "
        f"Ret={static_bt.get('annual_return', 0) * 100:.1f}%, "
        f"DD={static_bt.get('max_drawdown', 0) * 100:.1f}%"
    )

    # Dynamic
    print("  Dynamic (rolling IC weight)...")
    dyn_bt = dynamic_backtest(zs, returns, cfg)
    results["dynamic"] = dyn_bt
    print(
        f"    Sharpe={dyn_bt.get('sharpe_ratio', 0):.2f}, "
        f"Ret={dyn_bt.get('annual_return', 0) * 100:.1f}%, "
        f"DD={dyn_bt.get('max_drawdown', 0) * 100:.1f}%"
    )

    # Regime
    print("  Regime-conditional...")
    reg_bt = regime_backtest(zs, returns, regimes, cfg)
    results["regime"] = reg_bt
    print(
        f"    Sharpe={reg_bt.get('sharpe_ratio', 0):.2f}, "
        f"Ret={reg_bt.get('annual_return', 0) * 100:.1f}%, "
        f"DD={reg_bt.get('max_drawdown', 0) * 100:.1f}%"
    )

    # IC improvement
    static_ic = static_bt.get("sharpe_ratio", 0)
    dynamic_ic = dyn_bt.get("sharpe_ratio", 0)
    regime_ic = reg_bt.get("sharpe_ratio", 0)
    results["_summary"] = {
        "best_sharpe": max(
            v.get("sharpe_ratio", 0)
            for v in results.values()
            if isinstance(v, dict) and "sharpe_ratio" in v
        ),
        "improvement_dynamic_vs_static": dynamic_ic - static_ic,
        "improvement_regime_vs_static": regime_ic - static_ic,
    }

    # Output
    elapsed = time.time() - t0
    summary = {
        "run_id": rid,
        "timestamp": datetime.now().isoformat(),
        "elapsed_s": round(elapsed, 1),
        "config": vars(args),
        "data": {
            "n_factors": len(panels),
            "n_stocks": returns.shape[1],
            "n_dates": len(returns),
        },
        "regime_distribution": {str(k): int(v) for k, v in rc.items()},
        "ic_by_regime": ic_by_regime,
        "backtests": results,
    }
    (out_dir / "result.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    )

    # Report
    report = [
        "# Regime Phase 2 回测报告",
        f"**Run**: {rid}",
        f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**耗时**: {elapsed:.0f}s",
        "",
        "## 配置",
        "| 参数 | 值 |",
        "|------|-----|",
        f"| 时间 | {args.start} → {args.end} |",
        f"| Top K | {args.top_k} |",
        f"| 调仓 | {args.rebalance} |",
        "| 方向 | long-only |",
        "| 交易成本 | 3bp comm + 5bp slippage + 10bp tax |",
        f"| 因子数 | {len(panels)} |",
        f"| 股票池 | {returns.shape[1]} |",
        f"| 交易日 | {len(returns)} |",
        "",
        "## 市场状态分布",
    ]
    for r, c in rc.items():
        report.append(f"- **{r}**: {c} 天 ({c / len(regimes) * 100:.1f}%)")

    report.extend(["", "## 因子 × 状态 IC"])
    for factor, ic_dict in sorted(ic_by_regime.items()):
        parts = [f"{k}={v:.4f}" for k, v in sorted(ic_dict.items())]
        report.append(f"- **{factor}**: {', '.join(parts)}")

    report.extend(["", "## 回测对比"])
    head = "| 策略 | Sharpe | 年化收益 | 最大回撤 | 胜率 |"
    sep = "|------|--------|----------|----------|------|"
    report.extend([head, sep])
    for name in ["static", "dynamic", "regime"]:
        bt = results.get(name, {})
        report.append(
            f"| {name} | {bt.get('sharpe_ratio', 0):.2f} | "
            f"{bt.get('annual_return', 0) * 100:.1f}% | "
            f"{bt.get('max_drawdown', 0) * 100:.1f}% | "
            f"{bt.get('win_rate', 0):.1%} |"
        )

    improvement = results.get("_summary", {})
    report.extend(
        [
            "",
            "## 改善总结",
            f"- 动态 vs 静态: **{improvement.get('improvement_dynamic_vs_static', 0):+.2f}** Sharpe",
            f"- Regime vs 静态: **{improvement.get('improvement_regime_vs_static', 0):+.2f}** Sharpe",
            f"- 最佳策略: **{improvement.get('best_sharpe', 0):.2f}** Sharpe",
        ]
    )

    (out_dir / "report.md").write_text("\n".join(report))
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": rid,
                "command": "python3 scripts/research/phase2_regime_backtest.py",
                "exit_code": 0,
                "timestamp": datetime.now().isoformat(),
                "args": vars(args),
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )

    print(f"\n{'=' * 60}")
    print(f"  ✅ 完成 ({elapsed:.0f}s)")
    print(f"  输出: {out_dir}/")
    print(f"{'=' * 60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
