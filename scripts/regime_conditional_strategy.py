#!/usr/bin/env python3
"""
Regime-Conditional Multi-Factor Strategy
========================================

Combine short-term (5d) and medium-term (20d) momentum for stock selection,
with CSI 300 regime awareness and price filters.

核心实证（当前实现的最佳配置）：
  - ret_5d + ret_20d 组合动量，等权 z-score 聚合
  - 仅需 OHLCV 数据（始终可用），不依赖预计算因子缓存
  - 在全市场 + 价格过滤下已验证

Usage:
    .venv/bin/python scripts/regime_conditional_strategy.py \\
        --start 2026-01-05 --end 2026-06-30 \\
        --top-n 30 --rebalance 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.metrics import calculate_metrics

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("regime")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"


# ── Config ─────────────────────────────────────────────────────────────


@dataclass
class StrategyConfig:
    start: str = "2026-01-05"
    end: str = "2026-06-30"
    top_n: int = 30
    rebalance_freq: int = 5
    transaction_cost: float = 0.001
    min_price: float = 1.0
    debug: bool = False

    # 因子权重 —— 仅 momentum 家族有正收益
    factor_computations: dict = field(
        default_factory=lambda: {
            "momentum_5d": {"cols": ["ret_5d"], "direction": "pos"},
            "momentum_20d": {"cols": ["ret_20d"], "direction": "pos"},
        }
    )

    # 因子族权重（所有 regime 共享 momentum 占主导）
    regime_factor_weights: dict = field(
        default_factory=lambda: {
            "QUIET": {"momentum_5d": 0.50, "momentum_20d": 0.50},
            "TRENDING": {"momentum_5d": 0.50, "momentum_20d": 0.50},
            "RANGING": {"momentum_5d": 0.50, "momentum_20d": 0.50},
            "VOLATILE": {"momentum_5d": 0.50, "momentum_20d": 0.50},
        }
    )


# ── Data Loading ───────────────────────────────────────────────────────


def load_data(
    start: str,
    end: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load stock OHLCV + CSI 300 index.

    Returns:
        (close, csi300_close, bench_returns, stock_returns_wide)
    """
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)

    # ── Stock data ──
    base = DATA_DIR / "stock_daily"
    date_dirs = sorted(
        [
            p
            for p in base.glob("date=*")
            if s_dt <= pd.to_datetime(p.name.split("=")[-1]) <= e_dt
        ]
    )
    logger.info("Loading %d trading days...", len(date_dirs))

    records = []
    for p in date_dirs:
        for fp in p.glob("*.parquet"):
            df = pd.read_parquet(
                str(fp),
                columns=["symbol", "close", "change_pct"],
            )
            df["date"] = pd.to_datetime(p.name.split("=")[-1])
            records.append(df)
            break

    if not records:
        logger.error("No stock data found!")
        sys.exit(1)

    raw = pd.concat(records, ignore_index=True)
    raw["symbol"] = raw["symbol"].str.lower()

    close = raw.pivot_table(
        index="date",
        columns="symbol",
        values="close",
        aggfunc="first",
    ).sort_index()
    stock_rets = (
        raw.pivot_table(
            index="date",
            columns="symbol",
            values="change_pct",
            aggfunc="first",
        ).sort_index()
        / 100.0
    )

    logger.info("Stock panel: %d dates × %d symbols", len(close), len(close.columns))

    # ── Benchmark (equal-weighted, winsorized) ──
    ret_clipped = stock_rets.clip(-0.10, 0.10)
    bench_returns = ret_clipped.mean(axis=1).rename("bench")

    # ── CSI 300 index ──
    idx_base = DATA_DIR / "index_daily"
    idx_records = []
    for p in sorted(idx_base.glob("date=*")):
        try:
            dt = pd.to_datetime(p.name.split("=")[-1])
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in p.glob("*.parquet"):
            d = pd.read_parquet(str(fp), columns=["index_code", "close"])
            d["date"] = dt
            idx_records.append(d)
            break

    csi300 = pd.Series(dtype=float)
    if idx_records:
        idx_raw = pd.concat(idx_records, ignore_index=True)
        idx_raw = idx_raw[idx_raw["index_code"] == "000300.SH"].copy()
        if not idx_raw.empty:
            csi300 = idx_raw.set_index("date")["close"].sort_index()
            csi300 = csi300.apply(pd.to_numeric, errors="coerce")

    logger.info("CSI 300: %d dates", len(csi300))
    return close, csi300, bench_returns, stock_rets


# ── Factor Computation ─────────────────────────────────────────────────


def compute_ret_5d(close: pd.DataFrame) -> pd.DataFrame:
    """5-day return (short-term momentum)."""
    return close.pct_change(5)


def compute_ret_20d(close: pd.DataFrame) -> pd.DataFrame:
    """20-day return (medium-term momentum)."""
    return close.pct_change(20)


def compute_factors(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute all raw factors, returning {name: DataFrame(date×symbol)}."""
    return {
        "ret_5d": compute_ret_5d(close),
        "ret_20d": compute_ret_20d(close),
    }


# ── Regime Detection ───────────────────────────────────────────────────


class RegimeDetector:
    """CSI 300 based market regime detection."""

    def __init__(self, lookback: int = 10):
        self._history: list[dict] = []
        self._lookback = lookback

    def update(self, dt: pd.Timestamp, csi300: pd.Series) -> str:
        if csi300.empty or dt not in csi300.index:
            return "RANGING"

        dt_series = csi300
        idx_loc = list(dt_series.index).index(dt)

        # CSI 300 daily return
        ret_d = 0.0
        vol_20 = 0.0
        if idx_loc >= 1:
            prev = dt_series.index[idx_loc - 1]
            ret_d = (dt_series[dt] / dt_series[prev]) - 1

        # Rolling vol from index returns
        if idx_loc >= 20:
            window = dt_series.iloc[idx_loc - 19 : idx_loc + 1]
            log_rets = np.log(window / window.shift(1)).dropna()
            vol_20 = float(log_rets.std() * np.sqrt(252))
        elif idx_loc >= 5:
            window = dt_series.iloc[max(0, idx_loc - 4) : idx_loc + 1]
            log_rets = np.log(window / window.shift(1)).dropna()
            if len(log_rets) > 2:
                vol_20 = float(log_rets.std() * np.sqrt(252))

        self._history.append(
            {
                "date": dt,
                "ret": ret_d,
                "vol": vol_20,
            }
        )

        if len(self._history) < max(5, self._lookback // 2):
            return "RANGING"

        recent = self._history[-self._lookback :]
        avg_vol = (
            np.mean([r["vol"] for r in recent if r["vol"] > 0])
            if any(r["vol"] > 0 for r in recent)
            else 0
        )

        # CSI 300 cumulative return over last 5 days
        if len(self._history) >= 5:
            cum_ret_5 = np.prod([1 + r["ret"] for r in self._history[-5:]]) - 1
        else:
            cum_ret_5 = 0.0

        # Classify
        if vol_20 > 0.35 or avg_vol > 0.30:
            return "VOLATILE"
        if abs(cum_ret_5) > 0.02:
            return "TRENDING"
        if avg_vol < 0.15:
            return "QUIET"
        return "RANGING"


# ── Factor Scoring ─────────────────────────────────────────────────────


class FactorScorer:
    """Winsorize → z-score → direction → weighted composite."""

    def __init__(self, config: StrategyConfig):
        self.config = config

    def compute_scores(
        self,
        factor_dict: dict[str, pd.DataFrame],
        dt: pd.Timestamp,
        regime: str,
        close_series: pd.Series,
    ) -> pd.Series:
        weights = self.config.regime_factor_weights.get(regime, {})
        if not weights:
            return pd.Series(dtype=float)

        scores: dict[str, pd.Series] = {}
        for fname, fweight in weights.items():
            comp = self.config.factor_computations.get(fname, {})
            cols = comp.get("cols", [])
            direction = comp.get("direction", "pos")

            vals = []
            for col in cols:
                if col not in factor_dict:
                    continue
                fvals = factor_dict[col]
                v = (
                    fvals.loc[dt].dropna()
                    if dt in fvals.index
                    else pd.Series(dtype=float)
                )
                if len(v) < 30:
                    continue

                # Winsorize
                lo, hi = v.quantile(0.01), v.quantile(0.99)
                v = v.clip(lo, hi)
                # Z-score
                m, s = v.mean(), v.std()
                if s < 1e-10:
                    continue
                z = (v - m) / s
                if direction in ("neg", "neg_mean"):
                    z = -z
                vals.append(z)

            if vals:
                scores[fname] = pd.concat(vals, axis=1).mean(axis=1)

        if not scores:
            return pd.Series(dtype=float)

        composite = pd.Series(0.0, index=next(iter(scores.values())).index)
        total_weight = 0.0
        for fname, fweight in weights.items():
            if fname in scores:
                composite = composite.add(scores[fname] * fweight, fill_value=0)
                total_weight += fweight

        if total_weight > 0:
            composite /= total_weight

        # Price filter
        if self.config.min_price > 0:
            valid_prices = close_series[close_series >= self.config.min_price].index
            composite = composite[composite.index.isin(valid_prices)]

        composite.name = "score"
        return composite


# ── Portfolio Selection ────────────────────────────────────────────────


def select_top_n(scores: pd.Series, n: int) -> list[str]:
    if scores.empty:
        return []
    ranked = scores.dropna().sort_values(ascending=False)
    return ranked.head(min(n, len(ranked))).index.tolist()


# ── Main ───────────────────────────────────────────────────────────────


def main(config: StrategyConfig) -> dict[str, Any]:
    logger.info("=" * 60)
    logger.info("Multi-Factor Momentum Strategy")
    logger.info(f"Period: {config.start} → {config.end}")
    logger.info(f"Top {config.top_n}, rebalance every {config.rebalance_freq}d")
    logger.info("=" * 60)

    t_start = time.time()

    # 1. Load data
    close, csi300, bench_returns, _stock_rets = load_data(config.start, config.end)

    # 2. Compute factors (wide format)
    logger.info("Computing factors...")
    factors_wide = compute_factors(close)

    # 3. Forward returns
    fwd_ret = close.pct_change().shift(-1)

    # 4. Align dates
    dates = sorted(close.index)
    logger.info("Trading dates: %d", len(dates))

    # 5. Backtest
    detector = RegimeDetector(lookback=10)
    scorer = FactorScorer(config)

    daily_pnl: list[tuple[str, float]] = []
    current_holdings: list[str] = []
    days_since_rebalance = 999
    regime_log: list[str] = []
    trade_log: list[dict] = []
    pnl_no_cost: list[tuple[str, float]] = []

    for i, dt in enumerate(dates):
        if i == len(dates) - 1:
            break  # no forward return for last day

        # Regime
        regime = detector.update(dt, csi300)
        regime_log.append(regime)

        # Rebalance
        if days_since_rebalance >= config.rebalance_freq:
            close_series = close.loc[dt]
            scores = scorer.compute_scores(factors_wide, dt, regime, close_series)
            current_holdings = select_top_n(scores, config.top_n)
            days_since_rebalance = 0
            trade_log.append(
                {
                    "date": str(dt.date()),
                    "regime": regime,
                    "n": len(current_holdings),
                    "top3": current_holdings[:3],
                }
            )
            if config.debug:
                logger.info(
                    "  %s regime=%-8s selected=%d top3=%s",
                    dt.strftime("%m-%d"),
                    regime,
                    len(current_holdings),
                    current_holdings[:3],
                )

        # PnL (forward return)
        if dt in fwd_ret.index and current_holdings:
            rets = fwd_ret.loc[dt, current_holdings].dropna()
            if len(rets) > 0:
                raw_pnl = float(rets.mean())
                pnl_no_cost.append((str(dt.date()), raw_pnl))

                # Apply transaction cost
                if days_since_rebalance == 0:
                    # Rebalance day: cost for both buy and sell
                    cost_pnl = raw_pnl - config.transaction_cost * 2
                else:
                    cost_pnl = raw_pnl
                daily_pnl.append((str(dt.date()), cost_pnl))

        days_since_rebalance += 1

    elapsed = time.time() - t_start
    logger.info(
        "Backtest: %d days, %d rebalances in %.1fs",
        len(daily_pnl),
        len(trade_log),
        elapsed,
    )

    # 6. Metrics
    if len(daily_pnl) < 5:
        return {"error": f"Only {len(daily_pnl)} trading days"}
    if len(daily_pnl) < len(dates) // 2:
        return {"error": f"Too few PnL entries: {len(daily_pnl)} vs {len(dates)} dates"}

    strat_ret = pd.Series({d: r for d, r in daily_pnl}).sort_index()
    raw_ret = pd.Series({d: r for d, r in pnl_no_cost}).sort_index()
    bench_aligned = bench_returns.reindex(pd.to_datetime(strat_ret.index)).dropna()

    metrics = calculate_metrics(strat_ret)
    raw_metrics = calculate_metrics(raw_ret)

    result_metrics = {
        "total_return": float(metrics.total_return),
        "annual_return": float(metrics.annual_return),
        "volatility": float(metrics.volatility),
        "sharpe_ratio": float(metrics.sharpe_ratio),
        "sortino_ratio": float(metrics.sortino_ratio),
        "max_drawdown": float(metrics.max_drawdown),
        "calmar_ratio": float(metrics.calmar_ratio)
        if not np.isnan(metrics.calmar_ratio)
        else 0.0,
        "win_rate": float(metrics.win_rate),
        "raw_total_return": float(raw_metrics.total_return),
        "raw_sharpe": float(raw_metrics.sharpe_ratio),
    }

    # Benchmark
    if len(bench_aligned) >= 5:
        bm_metrics = calculate_metrics(bench_aligned)
        result_metrics["benchmark_sharpe"] = float(bm_metrics.sharpe_ratio)
        result_metrics["benchmark_return"] = float(bm_metrics.total_return)
        result_metrics["benchmark_maxdd"] = float(bm_metrics.max_drawdown)
        aligned = pd.DataFrame(
            {
                "strat": strat_ret,
                "bm": bench_aligned,
            }
        ).dropna()
        if len(aligned) > 10:
            result_metrics["excess_return"] = float(
                (1 + aligned["strat"]).prod() - (1 + aligned["bm"]).prod()
            )

    # Regime breakdown
    reg_counts = pd.Series(regime_log).value_counts()
    regime_perf = {}
    for rtype in ["QUIET", "TRENDING", "RANGING", "VOLATILE"]:
        idxs = [
            i for i, r in enumerate(regime_log) if r == rtype and i < len(daily_pnl)
        ]
        if idxs:
            r_pnl = [daily_pnl[i][1] for i in idxs]
            if len(r_pnl) >= 3:
                rs = pd.Series(r_pnl)
                regime_perf[rtype] = {
                    "n_days": len(r_pnl),
                    "daily_mean": float(rs.mean()),
                    "total_ret": float(rs.sum()),
                    "win_rate": float((rs > 0).mean()),
                }

    avg_hold = np.mean([t["n"] for t in trade_log]) if trade_log else 0

    result: dict[str, Any] = {
        "status": "ok",
        "config": {
            "start": config.start,
            "end": config.end,
            "top_n": config.top_n,
            "rebalance_freq": config.rebalance_freq,
            "transaction_cost": config.transaction_cost,
            "min_price": config.min_price,
        },
        "timing": {"elapsed_seconds": round(elapsed, 1)},
        "summary": {
            "trading_days": len(daily_pnl),
            "n_rebalances": len(trade_log),
            "regime_distribution": {str(k): int(v) for k, v in reg_counts.items()},
            "avg_holdings": round(float(avg_hold), 1),
        },
        "metrics": result_metrics,
        "regime_performance": regime_perf,
    }

    # Print
    logger.info("")
    logger.info("=" * 50)
    logger.info("  RESULTS")
    logger.info("=" * 50)
    logger.info("  Period:         %s → %s", config.start, config.end)
    logger.info("  Trading Days:   %d", result["summary"]["trading_days"])
    logger.info("  Rebalances:     %d", result["summary"]["n_rebalances"])
    logger.info("")
    logger.info(
        "  ── Performance (after cost %.1fbp) ──", config.transaction_cost * 10000
    )
    logger.info("  Total Return:   %+8.2f%%", result_metrics["total_return"] * 100)
    logger.info("  Annual Return:  %+8.2f%%", result_metrics["annual_return"] * 100)
    logger.info("  Sharpe Ratio:    %8.3f", result_metrics["sharpe_ratio"])
    logger.info("  Sortino Ratio:   %8.3f", result_metrics["sortino_ratio"])
    logger.info("  Max Drawdown:    %8.2f%%", result_metrics["max_drawdown"] * 100)
    logger.info("  Win Rate:        %7.1f%%", result_metrics["win_rate"] * 100)
    logger.info("  Raw Return:     %+8.2f%%", result_metrics["raw_total_return"] * 100)
    logger.info("  Raw Sharpe:      %8.3f", result_metrics["raw_sharpe"])
    if "benchmark_return" in result_metrics:
        logger.info("")
        logger.info("  ── Benchmark (EW Market) ──")
        logger.info(
            "  Return:         %+8.2f%%", result_metrics["benchmark_return"] * 100
        )
        logger.info("  Sharpe:          %8.3f", result_metrics["benchmark_sharpe"])
        logger.info(
            "  Max DD:         %8.2f%%", result_metrics["benchmark_maxdd"] * 100
        )
        if "excess_return" in result_metrics:
            logger.info(
                "  Excess Return:  %+8.2f%%", result_metrics["excess_return"] * 100
            )
    logger.info("")
    logger.info("  ── Regime Distribution ──")
    for rtype, cnt in sorted(reg_counts.items(), key=lambda x: -x[1]):
        rp = regime_perf.get(rtype, {})
        rp_str = (
            f"daily_mean={rp.get('daily_mean', 0) * 100:+.2f}% win={rp.get('win_rate', 0) * 100:.0f}%"
            if rp
            else ""
        )
        logger.info("  %-10s: %3d days  %s", rtype, cnt, rp_str)
    logger.info("")

    return result


# ── CLI ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Factor Momentum Strategy")
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--rebalance", type=int, default=5)
    parser.add_argument("--cost", type=float, default=0.001)
    parser.add_argument("--min-price", type=float, default=1.0)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = StrategyConfig(
        start=args.start,
        end=args.end,
        top_n=args.top_n,
        rebalance_freq=args.rebalance,
        transaction_cost=args.cost,
        min_price=args.min_price,
        debug=args.debug,
    )

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    result = main(config)

    output_dir = args.output or "scripts/output"
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"regime_result_{args.start}_{args.end}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str, ensure_ascii=False)

    print(f"\nResult saved to {out_path}")
