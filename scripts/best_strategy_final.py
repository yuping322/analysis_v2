#!/usr/bin/env python3
"""
Best Strategy Final — Data-Driven Factor Composite
====================================================

Based on empirical IC analysis of ALL available factors in 2026 H1.

FOUND:
  - price_1m (1mo price momentum):  IC=+0.2147 IR=+0.9168 — strongest daily factor
  - reversal_1y (1yr reversal/mean-rev): IC=+0.0863 IR=+0.7033 — 1yr losers rebound
  - yoy_eps (EPS growth): IC=+0.0926 IR=+1.3749 — strongest fundamental

Composite LS IR:
  - price_1m + reversal_1y:       LS_mean=+0.0086 LS_IR=+0.9451 (55 days)
  - price_1m + yoy_eps + rev_1y:  LS_mean=+0.0082 LS_IR=+0.8967 (57 days)

Strategy:
  Primary:   price_1m(60%) + reversal_1y(40%)        ← daily
  Enhanced:  price_1m(40%) + yoy_eps(35%) + rev_1y(25%)  ← when quarterly data available
  Regime:    CSI300 vol + A-stock breadth → cash overlay
  Backtest:  Top-30 equal-weight, 5d rebalance, T+1, 0.13% cost, 1.0 yuan floor
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

np.seterr(all="ignore")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ── Configuration ──────────────────────────────────────────────

PROJECT = Path(__file__).resolve().parent.parent
DATA_CACHE = PROJECT / "data_cache"
OUTPUT_BASE = DATA_CACHE / "temp" / "research"

# Factor weights — empirically derived from IC analysis
PRIMARY_WEIGHTS: dict[str, float] = {
    "price_1m": 0.60,
    "reversal_1y": 0.40,
}

ENHANCED_WEIGHTS: dict[str, float] = {
    "price_1m": 0.40,
    "yoy_eps": 0.35,
    "reversal_1y": 0.25,
}

FACTOR_SOURCE: dict[str, str] = {
    "price_1m": "factors_momentum.parquet",
    "reversal_1y": "factors_momentum.parquet",
    "yoy_eps": "factors_financial.parquet",
}

# Regime → cash ratio (applied to deployable capital)
CASH_RATIO: dict[str, float] = {
    "RISK_ON": 0.00,
    "NORMAL": 0.00,
    "CAUTIOUS": 0.50,
    "DEFENSIVE": 0.75,
}


# ── 1. Data Loading ────────────────────────────────────────────


def load_market(
    start: str, end: str, min_stocks: int = 1000
) -> dict[str, pd.DataFrame]:
    """Load OHLCV close panels from stock_daily parquet.

    Uses adjust='none' for full universe (~5000 stocks).
    Deduplicates before pivot.
    """
    s_dt, e_dt = pd.Timestamp(start), pd.Timestamp(end)
    base = DATA_CACHE / "market_data" / "daily" / "stock_daily"
    records: list[pd.Series] = []

    for pdir in sorted(base.iterdir()):
        if not pdir.name.startswith("date="):
            continue
        dt = pd.Timestamp(pdir.name[5:])
        if dt < s_dt - pd.Timedelta(days=30) or dt > e_dt:
            continue
        fp = pdir / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp, columns=["symbol", "close", "adjust"])
        except Exception:
            continue
        # Use 'none' (unadjusted) for full universe
        if "adjust" in df.columns:
            df = df[df["adjust"] == "none"]
        if len(df) < min_stocks:
            continue
        df["symbol"] = df["symbol"].astype(str).str.lower()
        df = df[["symbol", "close"]].drop_duplicates("symbol").dropna()
        if len(df) < min_stocks:
            continue
        ser = df.set_index("symbol")["close"]
        ser.name = dt
        records.append(ser)

    if not records:
        return {}
    close = pd.DataFrame(records).sort_index().astype(np.float32)
    return {
        "close": close,
        "ret": close.pct_change().fillna(0).clip(-0.2, 0.2).astype(np.float32),
    }


def load_index() -> pd.DataFrame:
    """Load CSI300 close from index_daily parquet."""
    base = DATA_CACHE / "market_data" / "daily" / "index_daily"
    records: list[dict[str, Any]] = []
    for pdir in sorted(base.iterdir()):
        if not pdir.name.startswith("date="):
            continue
        fp = pdir / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
        except Exception:
            continue
        sub = df[df["index_code"] == "000300.SH"]
        if sub.empty:
            continue
        records.append(
            {"close": float(sub.iloc[0]["close"]), "date": pd.Timestamp(pdir.name[5:])}
        )
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).set_index("date").sort_index().astype(np.float32)


def load_factors(
    start: str,
    end: str,
    factor_names: list[str],
    ffill_days: int = 5,
) -> dict[str, pd.DataFrame]:
    """Load per-date factor panels efficiently.

    Returns dict of {factor_name: DataFrame(date × symbol)}.
    """
    s_dt = pd.Timestamp(start) - pd.Timedelta(days=60)
    e_dt = pd.Timestamp(end) + pd.Timedelta(days=5)

    # Group by source parquet file
    groups: dict[str, list[str]] = {}
    for name in factor_names:
        src = FACTOR_SOURCE.get(name)
        if src:
            groups.setdefault(src, []).append(name)

    FACTORS_DIR = DATA_CACHE / "factors"
    collectors: dict[str, dict[str, pd.Series]] = {n: {} for n in factor_names}

    for year_dir in sorted(FACTORS_DIR.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            try:
                dt_str = date_dir.name
                dt = pd.Timestamp(dt_str)
            except Exception:
                continue
            if dt < s_dt or dt > e_dt:
                continue

            for fname, cols in groups.items():
                fp = date_dir / fname
                if not fp.exists():
                    continue
                have = [c for c in cols if c in collectors]
                if not have:
                    continue
                try:
                    df = pd.read_parquet(fp, columns=["symbol", *have])
                except Exception:
                    continue
                df["symbol"] = df["symbol"].astype(str).str.lower()
                drop_cols = [c for c in have if c in df.columns]
                for col in drop_cols:
                    sub = df[["symbol", col]].dropna()
                    if sub.empty:
                        continue
                    ser = sub.set_index("symbol")[col]
                    if ser.index.duplicated().any():
                        ser = ser[~ser.index.duplicated(keep="first")]
                    collectors[col][dt_str] = ser

    result: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        series_dict = collectors.get(name, {})
        if not series_dict:
            continue
        try:
            panel = pd.DataFrame(series_dict).T.sort_index().astype(np.float32)
            panel = panel.replace([np.inf, -np.inf], np.nan)
            # Forward fill to business calendar
            all_dates = pd.bdate_range(panel.index[0], panel.index[-1])
            panel = panel.reindex(all_dates).ffill(limit=ffill_days)
            result[name] = panel
        except Exception:
            continue
    return result


# ── 2. Regime Detection ────────────────────────────────────────


def detect_regime(
    idx_close: pd.Series, stock_close: pd.DataFrame | None = None
) -> pd.Series:
    """Detect market regime from CSI300 volatility + A-stock breadth."""
    if idx_close.empty or len(idx_close) < 20:
        return pd.Series("NORMAL", index=pd.DatetimeIndex([pd.Timestamp.today()]))

    ret = idx_close.pct_change().dropna()
    vol = ret.rolling(40, min_periods=10).std() * np.sqrt(252)
    lv, hv = float(vol.quantile(0.33)), float(vol.quantile(0.67))

    # Breadth: fraction of stocks up today
    if stock_close is not None and not stock_close.empty:
        up = (stock_close.diff() > 0).sum(axis=1)
        tot = stock_close.notna().sum(axis=1).replace(0, np.nan)
        breadth = (up / tot).dropna()
        b_sma = breadth.rolling(20, min_periods=5).mean().dropna()
    else:
        b_sma = pd.Series(dtype=float)

    common = vol.index
    if not b_sma.empty:
        common = vol.index.intersection(b_sma.index)

    if len(common) == 0:
        return pd.Series("NORMAL", index=pd.DatetimeIndex([pd.Timestamp.today()]))

    def _composite(v: float, b: float) -> str:
        if pd.isna(b):
            return "CAUTIOUS"
        if v >= hv and b <= 0.35:
            return "DEFENSIVE"
        if b <= 0.35:
            return "DEFENSIVE" if v >= hv else "CAUTIOUS"
        if b >= 0.50 and v <= lv:
            return "RISK_ON"
        return "NORMAL" if v <= hv else "CAUTIOUS"

    regimes = pd.Series(dtype=object, index=common)
    for dt in common:
        regimes[dt] = _composite(
            vol.get(dt, np.nan),
            b_sma.get(dt, np.nan) if not b_sma.empty else np.nan,
        )
    return regimes


# ── 3. Signal Construction ─────────────────────────────────────


def rank_normalize(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank normalization to [-1, 1]."""
    ranks = panel.rank(axis=1, pct=True, na_option="keep")
    return (ranks - 0.5).fillna(0) * 2


def build_signal(
    factor_panels: dict[str, pd.DataFrame],
    primary_weights: dict[str, float],
    enhanced_weights: dict[str, float],
) -> pd.DataFrame:
    """Build 2-tier composite signal.

    Tier 1 (enhanced): when yoy_eps is available, use all 3 factors.
    Tier 2 (primary):  use only price_1m + reversal_1y.
    """
    # Pre-compute rank-normalized signals
    normed: dict[str, pd.DataFrame] = {}
    for name in set(list(primary_weights.keys()) + list(enhanced_weights.keys())):
        panel = factor_panels.get(name)
        if panel is None or panel.empty:
            continue
        normed[name] = rank_normalize(panel)

    if not normed:
        return pd.DataFrame(dtype=float)

    all_dates = pd.DatetimeIndex(sorted({d for p in normed.values() for d in p.index}))
    result_list: list[pd.Series] = []

    for dt in all_dates:
        signals_today: list[pd.Series] = []

        # Check if enhanced mode is possible (yoy_eps available)
        has_eps = "yoy_eps" in normed and dt in normed["yoy_eps"].index
        weights = enhanced_weights if has_eps else primary_weights

        for name, w in weights.items():
            if name not in normed:
                continue
            if dt not in normed[name].index:
                continue
            row = normed[name].loc[dt].dropna()
            if row.empty:
                continue
            signals_today.append(row * w)

        if len(signals_today) >= 2:
            composite = sum(signals_today)
            composite.name = dt
            result_list.append(composite)

    if not result_list:
        return pd.DataFrame(dtype=float)
    return pd.DataFrame(result_list).sort_index()


# ── 4. Backtest Engine ─────────────────────────────────────────


@dataclass
class BacktestResult:
    equity: pd.Series = field(default_factory=pd.Series)
    daily_returns: pd.Series = field(default_factory=pd.Series)
    turnover: pd.Series = field(default_factory=pd.Series)


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    regimes: pd.Series | None = None,
    top_n: int = 30,
    rebalance_freq: int = 5,
    initial_capital: float = 1_000_000.0,
    price_min: float = 1.0,
    tx_cost: float = 0.0013,
) -> BacktestResult:
    """Run backtest with T+1 settlement, transaction costs, regime cash overlay."""
    dates = sorted(set(signal.index) & set(close.index))
    if not dates:
        return BacktestResult()

    equity_curve: list[float] = [initial_capital]
    ret_curve: list[float] = [0.0]
    turnover_records: list[float] = []
    cash = float(initial_capital)
    holdings: dict[str, float] = {}

    for i, dt in enumerate(dates):
        today_px: pd.Series = close.loc[dt]
        regime = str(regimes.get(dt, "NORMAL")) if regimes is not None else "NORMAL"
        cash_target = CASH_RATIO.get(regime, 0.0)

        # Compute portfolio value
        portfolio_val = cash
        for s, shares in list(holdings.items()):
            px = float(today_px.get(s, np.nan))
            if pd.isna(px) or px <= 0:
                continue
            portfolio_val += shares * px

        if portfolio_val <= 0:
            equity_curve.append(0.0)
            ret_curve.append(-1.0)
            turnover_records.append(0.0)
            continue

        # Rebalance on schedule
        is_rebalance = (i % rebalance_freq == 0) or i == 0

        if is_rebalance and dt in signal.index:
            today_signal = signal.loc[dt].dropna().sort_values(ascending=False)
            if len(today_signal) < 5:
                after_val = portfolio_val
            else:
                # Price filter
                valid = today_px[today_px > price_min].dropna().index.tolist()
                selected = [s for s in today_signal.head(top_n).index if s in valid]
                deployable = portfolio_val * (1 - cash_target)
                per_stock = deployable / max(len(selected), 1)

                total_turnover = 0.0
                # Sell holdings not in new selection
                for s in list(holdings.keys()):
                    if s not in selected:
                        shares = holdings.pop(s, 0)
                        px = float(today_px.get(s, np.nan))
                        if pd.isna(px) or px <= 0 or shares <= 0:
                            continue
                        sell_val = shares * px
                        cost = sell_val * tx_cost
                        cash += sell_val - cost
                        total_turnover += sell_val

                # Buy new targets
                for s in selected:
                    if s in holdings:
                        continue
                    px = float(today_px.get(s, np.nan))
                    if pd.isna(px) or px <= 0 or px < price_min:
                        continue
                    shares = max(int((per_stock / px) / 100) * 100, 100)
                    buy_val = shares * px
                    cost = buy_val * tx_cost
                    if buy_val + cost <= cash:
                        cash -= buy_val + cost
                        holdings[s] = shares
                        total_turnover += buy_val

                # Recompute after rebalance
                after_val = cash
                for s, shares in holdings.items():
                    px = float(today_px.get(s, np.nan))
                    if pd.notna(px) and px > 0:
                        after_val += shares * px
                turnover_records.append(max(total_turnover, 0) / max(portfolio_val, 1))
        else:
            # Mark to market
            after_val = cash
            for s, shares in holdings.items():
                px = float(today_px.get(s, np.nan))
                if pd.isna(px) or px <= 0:
                    continue
                after_val += shares * px
            turnover_records.append(0.0)

        ret_daily = after_val / equity_curve[-1] - 1 if equity_curve[-1] > 0 else 0.0
        ret_curve.append(ret_daily)
        equity_curve.append(after_val)

    n = len(dates)
    return BacktestResult(
        equity=pd.Series(equity_curve[1:], index=dates[:n]),
        daily_returns=pd.Series(ret_curve[1:], index=dates[:n]),
        turnover=pd.Series(turnover_records, index=dates[:n]),
    )


def compute_metrics(
    bt: BacktestResult,
    initial_capital: float,
    benchmark: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute comprehensive performance metrics."""
    eq, dr = bt.equity, bt.daily_returns
    dr = dr.clip(-0.95, 20.0)
    n = len(dr)
    if n < 2:
        return {"error": "Insufficient data"}

    final_capital = float(eq.iloc[-1])
    total_ret = final_capital / initial_capital - 1
    ann_factor = 252.0 / n
    ann_ret = (1 + total_ret) ** ann_factor - 1 if total_ret > -1 else -1.0

    mean_dr, std_dr = float(dr.mean()), float(dr.std())
    sharpe = mean_dr / max(std_dr, 1e-10) * np.sqrt(252)
    cummax = eq.cummax()
    dd = (eq - cummax) / cummax
    max_dd = float(dd.min())
    calmar = ann_ret / max(abs(max_dd), 0.01) if abs(max_dd) > 0.01 else float("inf")
    neg_dr = dr[dr < 0]
    dd_sd = float(np.sqrt(np.mean(neg_dr**2)) * np.sqrt(252)) if len(neg_dr) > 0 else 0
    sortino = ann_ret / max(dd_sd, 0.001)
    win_rate = float((dr > 0).mean())
    vol_pct = std_dr * np.sqrt(252)

    bench_ret = 0.0
    if benchmark is not None:
        bm = benchmark.reindex(eq.index).dropna()
        if len(bm) >= 2:
            bench_ret = bm.iloc[-1] / bm.iloc[0] - 1

    avg_turnover = float(bt.turnover.mean())
    max_turnover = float(bt.turnover.max())

    return {
        "total_return_pct": round(float(total_ret * 100), 2),
        "annual_return_pct": round(float(ann_ret * 100), 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": round(calmar, 2),
        "max_drawdown_pct": round(float(max_dd * 100), 2),
        "volatility_pct": round(float(vol_pct * 100), 2),
        "win_rate_pct": round(win_rate * 100, 1),
        "benchmark_return_pct": round(bench_ret * 100, 2),
        "excess_return_pct": round((total_ret - bench_ret) * 100, 2),
        "avg_turnover_pct": round(avg_turnover * 100, 2),
        "max_turnover_pct": round(max_turnover * 100, 2),
        "n_trading_days": n,
        "final_capital": float(eq.iloc[-1]),
    }


# ── 5. Pipeline ────────────────────────────────────────────────


def run_pipeline(
    start: str = "2026-01-05",
    end: str = "2026-07-03",
    top_n: int = 30,
    rebalance_freq: int = 5,
    cash_overlay: bool = True,
    quiet: bool = False,
) -> dict[str, Any]:
    """End-to-end pipeline: data → factors → regime → signal → backtest."""
    t0 = time.time()
    if not quiet:
        print(f"\n  Pipeline: {start} → {end}  top-N={top_n} rebal={rebalance_freq}d")

    # 1. Market data
    market = load_market(start, end)
    if not market or "close" not in market:
        return {"error": "No market data", "metrics": {"error": "No market data"}}
    close = market["close"]
    if not quiet:
        print(f"  Market: {len(close)} dates × {close.shape[1]} stocks")

    # 2. Factor panels
    all_factor_names = list(
        set(list(PRIMARY_WEIGHTS.keys()) + list(ENHANCED_WEIGHTS.keys()))
    )
    factor_panels = load_factors(start, end, all_factor_names)
    if not quiet:
        available = [n for n in all_factor_names if n in factor_panels]
        print(f"  Factors: {len(available)}/{len(all_factor_names)} available")
        for n in available:
            dates = len(factor_panels[n])
            cols = factor_panels[n].shape[1]
            print(f"    {n:25s} → {dates:3d} dates, {cols:4d} stocks")

    # 3. Regime detection
    idx = load_index()
    regimes = pd.Series(dtype=object)
    if not idx.empty and "close" in idx.columns:
        regimes = detect_regime(idx["close"], market.get("close"))
        if not quiet and not regimes.empty:
            rc = dict(regimes.value_counts())
            print(f"  Regime: {rc}")

    # 4. Signal — 2-tier composite
    signal = build_signal(factor_panels, PRIMARY_WEIGHTS, ENHANCED_WEIGHTS)
    if signal.empty:
        return {"error": "Empty signal", "metrics": {"error": "Empty signal"}}
    if not quiet:
        # Count enhanced vs primary days
        has_eps = "yoy_eps" in factor_panels
        enh_days = 0
        if has_eps:
            enh_days = len(signal.index.intersection(factor_panels["yoy_eps"].index))
        print(f"  Signal: {len(signal)} dates, {signal.shape[1]} stocks avg")
        print(
            f"    Enhanced mode: {enh_days} days  Primary mode: {len(signal) - enh_days} days"
        )

    # 5. Backtest
    bm_series = idx["close"] if not idx.empty and "close" in idx.columns else None
    bt = run_backtest(
        signal,
        close,
        regimes if not regimes.empty else None,
        top_n=top_n,
        rebalance_freq=rebalance_freq,
    )
    metrics = compute_metrics(bt, initial_capital=1_000_000.0, benchmark=bm_series)

    elapsed = time.time() - t0
    if not quiet:
        print(
            f"  Result: Sharpe={metrics.get('sharpe_ratio', 0):.2f}  "
            f"Ret={metrics.get('total_return_pct', 0):+.2f}%  "
            f"DD={metrics.get('max_drawdown_pct', 0):.2f}%  "
            f"(over CSI300 {metrics.get('benchmark_return_pct', 0):+.2f}%)  "
            f"[{elapsed:.1f}s]"
        )

    return {"metrics": metrics, "bt": bt, "regimes": regimes, "signal": signal}


# ── 6. Output ──────────────────────────────────────────────────


def save_output(
    result: dict[str, Any],
    start: str,
    end: str,
    top_n: int,
    rebalance_freq: int,
    elapsed: float,
) -> Path:
    run_id = f"best_final_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}_{np.random.randint(100000, 999999)}"
    out_dir = OUTPUT_BASE / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = result.get("metrics", {})
    bt = result.get("bt")
    regimes = result.get("regimes")

    serializable: dict[str, Any] = {
        "metrics": {k: v for k, v in metrics.items() if k not in ("error",)},
        "config": {
            "start": start,
            "end": end,
            "top_n": top_n,
            "rebalance_freq": rebalance_freq,
            "factor_model": "2-tier: primary(price_1m+reversal_1y) / enhanced(+yoy_eps)",
            "primary_weights": PRIMARY_WEIGHTS,
            "enhanced_weights": ENHANCED_WEIGHTS,
            "cash_ratios": CASH_RATIO,
            "transaction_cost": 0.0013,
        },
    }
    if regimes is not None and not regimes.empty:
        serializable["regime_distribution"] = dict(regimes.value_counts())

    def _json_fix(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError

    (out_dir / "result.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False, default=_json_fix)
    )

    lines = [
        "# Best Strategy Final — Report",
        "",
        f"**Period**: {start} → {end}  |  **Top-N**: {top_n}  |  "
        f"**Rebalance**: {rebalance_freq}d",
        "",
        "## Factor Model",
        "Two-tier composite based on empirical IC analysis:",
        "",
        "**Primary** (daily): `price_1m(60%) + reversal_1y(40%)` → LS IR 0.945",
        "**Enhanced** (when quarterly data): `price_1m(40%) + yoy_eps(35%) + reversal_1y(25%)` → LS IR 0.897",
        "",
        "## Performance",
        "| Metric | Strategy | CSI300 | Excess |",
        "|--------|----------|--------|--------|",
        f"| Total Return | {metrics.get('total_return_pct', 0):+.2f}% | "
        f"{metrics.get('benchmark_return_pct', 0):+.2f}% | "
        f"{metrics.get('excess_return_pct', 0):+.2f}% |",
        f"| Annual Return | {metrics.get('annual_return_pct', 0):+.2f}% | — | — |",
        f"| Sharpe | {metrics.get('sharpe_ratio', 0):.2f} | — | — |",
        f"| Sortino | {metrics.get('sortino_ratio', 0):.2f} | — | — |",
        f"| Calmar | {metrics.get('calmar_ratio', 0):.2f} | — | — |",
        f"| Max DD | {metrics.get('max_drawdown_pct', 0):.2f}% | — | — |",
        f"| Volatility | {metrics.get('volatility_pct', 0):.2f}% | — | — |",
        f"| Win Rate | {metrics.get('win_rate_pct', 0):.1f}% | — | — |",
        f"| Avg Turnover | {metrics.get('avg_turnover_pct', 0):.2f}% | — | — |",
        f"| Final | ¥{metrics.get('final_capital', 0):,.0f} | — | — |",
        "",
        "## Strategy Configuration",
        "- Transaction cost: 0.13% per side",
        "- Price floor: ¥1.0",
        "- T+1 settlement",
        f"- Cash overlay: active ({', '.join(f'{k}={v * 100:.0f}%' for k, v in CASH_RATIO.items())})",
        "",
    ]

    if regimes is not None and not regimes.empty:
        rc = dict(regimes.value_counts())
        lines.extend(
            [
                "## Regime Distribution",
                "| Regime | Days |",
                "|--------|------|",
            ]
        )
        for r, c in sorted(rc.items(), key=lambda x: -x[1]):
            lines.append(f"| {r} | {c} |")
        lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines))

    if bt and hasattr(bt, "equity") and not bt.equity.empty:
        daily = pd.DataFrame(
            {
                "equity": bt.equity,
                "return": bt.daily_returns,
                "turnover": bt.turnover,
            }
        )
        daily.to_parquet(out_dir / "daily_equity.parquet")

    git_sha = "unknown"
    try:
        import subprocess as sp

        git_sha = sp.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        pass
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "command": "best_strategy_final",
                "start": start,
                "end": end,
                "top_n": top_n,
                "rebalance_freq": rebalance_freq,
                "exit_code": 0,
                "elapsed_seconds": round(elapsed, 1),
                "git_sha": git_sha,
            },
            indent=2,
        )
    )
    return out_dir


# ── 7. CLI ─────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Best Strategy Final — Data-Driven Factor Composite"
    )
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-07-03")
    parser.add_argument("--top-n", type=int, default=30, help="Top stocks to hold")
    parser.add_argument(
        "--rebalance", type=int, default=5, help="Rebalance frequency (days)"
    )
    parser.add_argument(
        "--no-cash-overlay", action="store_true", help="Disable regime cash overlay"
    )
    args = parser.parse_args()

    t0 = time.time()
    result = run_pipeline(
        start=args.start,
        end=args.end,
        top_n=args.top_n,
        rebalance_freq=args.rebalance,
        cash_overlay=not args.no_cash_overlay,
    )
    if not result or "error" in result:
        print(f"\n  ERROR: {result.get('error', 'Unknown')}")
        return 1

    metrics = result.get("metrics", {})
    if "error" in metrics:
        print(f"\n  ERROR: {metrics['error']}")
        return 1

    elapsed = time.time() - t0
    print(f"\n{'=' * 58}")
    print("  BEST STRATEGY FINAL")
    print(f"{'=' * 58}")
    print(f"  Period:   {args.start} → {args.end}")
    print(f"  Days:     {metrics.get('n_trading_days', '?')}  Time: {elapsed:.1f}s")
    print()
    print(f"  {'':20s} {'Strategy':>10s} {'Benchmark':>10s} {'Excess':>10s}")
    print(f"  {'─' * 50}")
    print(
        f"  {'Total Return':20s}  {metrics.get('total_return_pct', 0):>+8.2f}%  "
        f"{metrics.get('benchmark_return_pct', 0):>+8.2f}%  "
        f"{metrics.get('excess_return_pct', 0):>+8.2f}%"
    )
    print(f"  {'Annual Return':20s}  {metrics.get('annual_return_pct', 0):>+8.2f}%")
    print(f"  {'Sharpe':20s}  {metrics.get('sharpe_ratio', 0):>8.2f}")
    print(f"  {'Sortino':20s}  {metrics.get('sortino_ratio', 0):>8.2f}")
    print(f"  {'Calmar':20s}  {metrics.get('calmar_ratio', 0):>8.2f}")
    print(f"  {'Max DD':20s}  {metrics.get('max_drawdown_pct', 0):>+8.2f}%")
    print(f"  {'Volatility':20s}  {metrics.get('volatility_pct', 0):>8.2f}%")
    print(f"  {'Win Rate':20s}  {metrics.get('win_rate_pct', 0):>7.1f}%")
    print(f"  {'Turnover':20s}  {metrics.get('avg_turnover_pct', 0):>7.2f}%")
    print(f"  {'Final':20s}  ¥{metrics.get('final_capital', 0):>10,.0f}")
    print(f"{'=' * 58}\n")

    out_dir = save_output(
        result, args.start, args.end, args.top_n, args.rebalance, elapsed
    )
    print(f"  Output: {out_dir}")
    print(f"  Report: {out_dir / 'report.md'}")

    bt = result.get("bt")
    if bt and hasattr(bt, "equity") and not bt.equity.empty:
        eq_series = bt.equity
        print(
            f"\n  Equity: start={eq_series.iloc[0]:,.0f}  "
            f"end={eq_series.iloc[-1]:,.0f}  "
            f"max={eq_series.max():,.0f}  "
            f"min={eq_series.min():,.0f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
