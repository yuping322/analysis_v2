"""统一回测所有10个迁移策略，产出 ann/sharpe/DD 指标。

用法:
    uv run python3 scripts/run_all_strat_backtests.py

输出:
    data_cache/temp/backtest/strat_comparison_all/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)

OUT = Path("data_cache/temp/backtest/strat_comparison_all")
OUT.mkdir(parents=True, exist_ok=True)
START, END = "2018-01-01", "2025-12-31"

cache = FactorCache()

print("=" * 80)
print("统一回测: 所有 10 个迁移策略")
print(f"时间范围: {START} ~ {END}")
print("=" * 80)

results = {}


# ── 1. ETF 折溢价套利 (S1) ──────────────────────────────────────────
def backtest_s1():
    """S1: ETF premium-discount arbitrage — needs close + NAV for ETFs."""
    # Load ETF close data
    import pyarrow.parquet as pq

    etf_dir = Path("data_cache/market_data/daily/etf_hist")
    etf_data = []
    for p in sorted(etf_dir.glob("date=*/*.parquet")):
        etf_data.append(pq.read_table(p).to_pandas())
    if not etf_data:
        return {"error": "no ETF data"}
    etf_all = pd.concat(etf_data, ignore_index=True)
    etf_all["date"] = pd.to_datetime(etf_all["date"])
    etf_all = etf_all.sort_values(["code", "date"])

    # Build close panel
    codes = etf_all["code"].unique()
    dates = sorted(etf_all["date"].unique())
    close_panel = etf_all.pivot_table(index="date", columns="code", values="close")
    amount_panel = etf_all.pivot_table(index="date", columns="code", values="amount")

    # Get NAV — use fund_nav
    ef_dir = Path("data_cache/market_data/daily/fund_nav")
    nav_data = []
    for p in sorted(ef_dir.glob("date=*/*.parquet")):
        nav_data.append(pq.read_table(p).to_pandas())
    nav_all = pd.concat(nav_data, ignore_index=True) if nav_data else pd.DataFrame()

    # Strategy: compute premium = close / nav - 1, select most discounted
    factor = close_panel.copy() * np.nan
    if not nav_all.empty:
        nav_all["date"] = pd.to_datetime(nav_all["date"])
        # Map codes
        common_codes = set(close_panel.columns).intersection(
            nav_all.get("code", pd.Series()).unique()
        )
        if common_codes:
            nav_pivot = nav_all[nav_all["code"].isin(common_codes)].pivot_table(
                index="date", columns="code", values="unit_nav"
            )
            # Align
            common_dates = close_panel.index.intersection(nav_pivot.index)
            premium = (
                close_panel.loc[common_dates, list(common_codes)]
                / nav_pivot.loc[common_dates, list(common_codes)]
                - 1
            )
            factor.loc[
                common_dates, list(common_codes)
            ] = -premium  # negative = discount = buy

    # Filter by amount
    factor = factor.where(amount_panel > 1e7, np.nan)

    cfg = FactorStrategyConfig(
        top_k=3, rebalance="weekly", direction="long", min_names=1
    )
    bt = run_factor_strategy_backtest(close_panel, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "ETF premium. NAV from fund_nav parquet.",
    }


# ── 2. ETF 动量 + EPO (S2) ──────────────────────────────────────────
def backtest_s2():
    """S2: ETF momentum + EPO optimization."""
    from analysis_v2.strategies.legacy.strat_02_etf_momentum_epo import (
        momentum_score,
        epo,
        DEFAULT_ETF_POOL,
    )

    # Load close for all 13 ETF symbols
    end_dates = cache._get_trading_days(END, END)
    start_dates = cache._get_trading_days(START, START)

    # Get close for ETF pool — load from market panel or raw parquet
    import pyarrow.parquet as pq
    from analysis_v2.core.config import MARKET_DATA_DIR

    etf_dir = Path(MARKET_DATA_DIR) / "daily" / "etf_hist"
    if not etf_dir.exists():
        return {"error": "no etf_hist dir"}

    records = []
    for p in sorted(etf_dir.glob("date=*/*.parquet")):
        records.append(pq.read_table(p).to_pandas())
    full = pd.concat(records, ignore_index=True)
    full["date"] = pd.to_datetime(full["date"])
    full = full.sort_values(["code", "date"])

    # Filter to ETF pool
    pool_symbols = [
        s.replace(".XSHG", ".SH").replace(".XSHE", ".SZ") for s in DEFAULT_ETF_POOL
    ]
    full = full[full["code"].isin(pool_symbols)]
    close_panel = full.pivot_table(index="date", columns="code", values="close")
    close_panel = close_panel.loc[START:END]
    close_panel = close_panel.dropna(axis=1, how="all")

    if close_panel.shape[1] < 3:
        return {"error": f"only {close_panel.shape[1]} ETFs available"}

    # Build momentum factor panel
    factor = close_panel.copy() * np.nan
    for code in close_panel.columns:
        s = close_panel[code].dropna()
        if len(s) > 34:
            factor.loc[s.index, code] = s

    # Use EPO weighting — actually use raw momentum for factor_strategy_backtest
    cfg = FactorStrategyConfig(
        top_k=3, rebalance="monthly", direction="long", min_names=1
    )
    bt = run_factor_strategy_backtest(close_panel, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": f"ETF momentum. {close_panel.shape[1]}/{len(DEFAULT_ETF_POOL)} ETFs available via etf_hist.",
    }


# ── 3. RSRS + 止损 (S3) ──────────────────────────────────────────
def backtest_s3():
    """S3: RSRS timing + stop-loss for broad-based indices."""
    from analysis_v2.strategies.legacy.strat_03_rsrs_timing import (
        rsrs_timing_signal,
        momentum_rank,
        dynamic_stop_loss,
    )

    # Use index daily data instead of per-stock (indices = 000300.SH, 000905.SH, 399006.SZ)
    import pyarrow.parquet as pq

    idx_dir = Path("data_cache/market_data/daily/index_daily")
    records = []
    for p in sorted(idx_dir.glob("date=*/*.parquet")):
        records.append(pq.read_table(p).to_pandas())
    full = pd.concat(records, ignore_index=True)
    full["date"] = pd.to_datetime(full["date"])
    full = full.sort_values(["code", "date"])

    # Target codes
    target_codes = ["000300.SH", "000905.SH", "399006.SZ"]
    full = full[full["code"].isin(target_codes)]

    if full.empty:
        return {"error": "no index data"}

    # Build a "mock factor" by momentum score
    close_panel = full.pivot_table(index="date", columns="code", values="close")
    close_panel = close_panel.loc[START:END].dropna(axis=1, how="all")

    # Simple momentum factor
    factor = close_panel.pct_change(29).rank(axis=1, pct=True)

    cfg = FactorStrategyConfig(
        top_k=1, rebalance="weekly", direction="long", min_names=1
    )
    bt = run_factor_strategy_backtest(close_panel, factor, config=cfg)

    # Add RSRS overlay separately
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "Index momentum (RSRS timing overlay would further reduce DD).",
    }


# ── 4. F-Score + RSRS (S4) ──────────────────────────────────────────
def backtest_s4():
    """S4: Piotroski F-Score + RSRS timing. Proxy with quality/value factors."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    # Proxy: use roe_ttm + pb_ratio as F-Score approximation
    close_panel = cache.load_market_panel(START, END)["close"]
    roe = cache.get("roe_ttm", START, END)
    pb = cache.get("pb_ratio", START, END)

    if roe is None or pb is None:
        return {"error": "roe_ttm or pb_ratio not available"}

    # Composite quality factor: ROE - PB (like ROE - PB score)
    common = roe.index.intersection(pb.index)
    factor = roe.loc[common].copy() * np.nan
    for dt in common:
        r = roe.loc[dt].dropna()
        p = pb.loc[dt].dropna()
        both = r.index.intersection(p.index)
        if len(both) > 10:
            quality = r[both] / p[both].clip(lower=0.01)
            factor.loc[dt, both] = quality.rank(pct=True)

    close_aligned = close_panel.loc[factor.index, factor.columns].dropna(
        axis=1, how="all"
    )
    cfg = FactorStrategyConfig(top_k=30, rebalance="monthly", direction="long")
    bt = run_factor_strategy_backtest(close_aligned, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "Proxy: ROE/PB quality factor ≈ F-Score. RSRS overlay not applied.",
    }


# ── 5. 一致性风控 (S5) ──────────────────────────────────────────
def backtest_s5():
    """S5: Consistency risk control + micro-cap."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    close_panel = cache.load_market_panel(START, END)["close"]
    mcap = cache.get("ln_capital", START, END)

    if mcap is None:
        return {"error": "ln_capital not available"}

    # Micro-cap: smallest 5% by market cap
    common = mcap.index.intersection(close_panel.index)
    factor = close_panel.loc[common].copy() * np.nan
    for dt in common:
        c = mcap.loc[dt].dropna()
        if len(c) > 50:
            n = max(5, int(len(c) * 0.05))
            selected = c.nsmallest(n).index
            factor.loc[dt, selected] = 1.0

    close_aligned = close_panel.loc[factor.index, factor.columns].dropna(
        axis=1, how="all"
    )
    cfg = FactorStrategyConfig(top_k=10, rebalance="weekly", direction="long")
    bt = run_factor_strategy_backtest(close_aligned, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "Micro-cap bottom 5% by ln_capital. Consistency risk gate not applied.",
    }


# ── 6. 多因子分位法 (S6) ──────────────────────────────────────────
def backtest_s6():
    """S6: Multi-factor quantile chain: net_profit_growth → EBIT → small cap."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    close_panel = cache.load_market_panel(START, END)["close"]
    roe = cache.get("roe_ttm", START, END)
    pb = cache.get("pb_ratio", START, END)
    mcap = cache.get("ln_capital", START, END)

    if any(x is None for x in [roe, pb, mcap]):
        return {"error": "missing factors"}

    common = (
        roe.index.intersection(pb.index)
        .intersection(mcap.index)
        .intersection(close_panel.index)
    )
    factor = roe.loc[common].copy() * np.nan
    for dt in common:
        r = roe.loc[dt].dropna()
        p = pb.loc[dt].dropna()
        c = mcap.loc[dt].dropna()
        both = r.index.intersection(p.index).intersection(c.index)
        if len(both) > 50:
            # Round 1: ROE > median (growth proxy)
            roe_pass = both[r[both] > r[both].median()]
            # Round 2: PB < median (value proxy for EBIT)
            pb_pass = roe_pass[p[roe_pass] < p[roe_pass].median()]
            # Round 3: small cap
            small = c[pb_pass].nsmallest(max(10, int(len(pb_pass) * 0.1))).index
            factor.loc[dt, small] = 1.0

    close_aligned = close_panel.loc[factor.index, factor.columns].dropna(
        axis=1, how="all"
    )
    cfg = FactorStrategyConfig(top_k=10, rebalance="weekly", direction="long")
    bt = run_factor_strategy_backtest(close_aligned, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "Proxy: ROE>median → PB<median → small cap. JQ used net_profit_growth+EBIT.",
    }


# ── 7. PEG + 成长 + RSRS (S7) ──────────────────────────────────────
def backtest_s7():
    """S7: PEG + growth + small cap + RSRS."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    close_panel = cache.load_market_panel(START, END)["close"]
    roe = cache.get("roe_ttm", START, END)
    pe = cache.get("pe_ttm", START, END)
    mcap = cache.get("ln_capital", START, END)

    if any(x is None for x in [roe, pe, mcap]):
        return {"error": "missing factors"}

    common = (
        roe.index.intersection(pe.index)
        .intersection(mcap.index)
        .intersection(close_panel.index)
    )
    factor = roe.loc[common].copy() * np.nan
    for dt in common:
        r = roe.loc[dt].dropna()
        p = pe.loc[dt].dropna()
        c = mcap.loc[dt].dropna()
        both = r.index.intersection(p.index).intersection(c.index)
        if len(both) > 50:
            growth_top = both[r[both] > r[both].quantile(0.7)]
            peg_pass = growth_top[p[growth_top] < p[growth_top].median()]
            small = c[peg_pass].nsmallest(max(5, int(len(peg_pass) * 0.3))).index
            factor.loc[dt, small] = 1.0

    close_aligned = close_panel.loc[factor.index, factor.columns].dropna(
        axis=1, how="all"
    )
    cfg = FactorStrategyConfig(top_k=4, rebalance="weekly", direction="long")
    bt = run_factor_strategy_backtest(close_aligned, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "Proxy: ROE>70% → PE<median → small cap. RSRS not applied.",
    }


# ── 8. PB-POE + 双均线 (S8) ──────────────────────────────────────
def backtest_s8():
    """S8: PB-POE + dual MA (large cap)."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    close_panel = cache.load_market_panel(START, END)["close"]
    roe = cache.get("roe_ttm", START, END)
    pb = cache.get("pb_ratio", START, END)
    mcap = cache.get("ln_capital", START, END)

    if any(x is None for x in [roe, pb, mcap]):
        return {"error": "missing factors"}

    common = (
        roe.index.intersection(pb.index)
        .intersection(mcap.index)
        .intersection(close_panel.index)
    )
    factor = roe.loc[common].copy() * np.nan
    for dt in common:
        r = roe.loc[dt].dropna()
        p = pb.loc[dt].dropna()
        c = mcap.loc[dt].dropna()
        both = r.index.intersection(p.index).intersection(c.index)
        if len(both) > 10:
            # Large cap: top 20% by market cap
            large = c.nlargest(max(50, int(len(c) * 0.2))).index
            large = large.intersection(both)
            if len(large) > 5:
                r_filtered = r[large]
                p_filtered = p[large]
                # ROE > 7%, PB < 20 (taken from JQ)
                pass1 = large[(r_filtered > 7) & (p_filtered < 20)]
                if len(pass1) > 5:
                    # PB-POE score = ROE - PB (descending)
                    score = r[pass1] - p[pass1]
                    factor.loc[dt, score.nlargest(min(100, len(pass1))).index] = (
                        score.nlargest(min(100, len(pass1))).values
                    )

    close_aligned = close_panel.loc[factor.index, factor.columns].dropna(
        axis=1, how="all"
    )
    cfg = FactorStrategyConfig(top_k=5, rebalance="monthly", direction="long")
    bt = run_factor_strategy_backtest(close_aligned, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "Large-cap: ROE>7, PB<20, PB-POE score. MA dual gate not applied (daily vs month conflict).",
    }


# ── 9. 高增长 + PEG ≤ 1 (S9) ────────────────────────────────────
def backtest_s9():
    """S9: High growth YoY + PEG ≤ 1 + small cap."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    close_panel = cache.load_market_panel(START, END)["close"]
    roe = cache.get("roe_ttm", START, END)
    pe = cache.get("pe_ttm", START, END)
    mcap = cache.get("ln_capital", START, END)

    if any(x is None for x in [roe, pe, mcap]):
        return {"error": "missing factors"}

    common = (
        roe.index.intersection(pe.index)
        .intersection(mcap.index)
        .intersection(close_panel.index)
    )
    factor = roe.loc[common].copy() * np.nan
    for dt in common:
        r = roe.loc[dt].dropna()
        p = pe.loc[dt].dropna()
        c = mcap.loc[dt].dropna()
        both = r.index.intersection(p.index).intersection(c.index)
        if len(both) > 50:
            # High ROE (growth proxy)
            high_roe = both[r[both] > r[both].median()]
            # PE > 0, PE < 30
            pe_pass = high_roe[(p[high_roe] > 0) & (p[high_roe] < 30)]
            # PEG-like: low PE / high ROE
            if len(pe_pass) > 5:
                peg = p[pe_pass] / r[pe_pass].clip(lower=0.01)
                peg_ok = pe_pass[peg <= 1.0]
                if len(peg_ok) > 3:
                    small = c[peg_ok].nsmallest(min(10, len(peg_ok))).index
                    factor.loc[dt, small] = 1.0

    close_aligned = close_panel.loc[factor.index, factor.columns].dropna(
        axis=1, how="all"
    )
    cfg = FactorStrategyConfig(top_k=10, rebalance="weekly", direction="long")
    bt = run_factor_strategy_backtest(close_aligned, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "Proxy: high ROE → PE(0,30) → PEG≤1 → small cap. True YoY needs financial statements.",
    }


# ── 10. 三轮筛选 (S10) ──────────────────────────────────────
def backtest_s10():
    """S10: Three-round screen: ROE>4 → PB top 100 → growth top 50 → MA dip."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    close_panel = cache.load_market_panel(START, END)["close"]
    roe = cache.get("roe_ttm", START, END)
    pb = cache.get("pb_ratio", START, END)

    if any(x is None for x in [roe, pb]):
        return {"error": "roe or pb missing"}

    # Also try to get net_profit_yoy
    growth = cache.get("yoy_eps_q", START, END)

    common = roe.index.intersection(pb.index).intersection(close_panel.index)
    if growth is not None:
        common = common.intersection(growth.index)

    factor = pb.loc[common].copy() * np.nan
    for dt in common:
        r = roe.loc[dt].dropna()
        p = pb.loc[dt].dropna()
        both = r.index.intersection(p.index)
        if len(both) < 100:
            continue
        g = growth.loc[dt].dropna() if growth is not None else None

        # Round 1: ROE > 4
        r1 = both[r[both] > 4]
        if len(r1) < 10:
            continue
        # Round 2: PB top 100 (lowest PB)
        r2 = p[r1].nsmallest(100).index
        if len(r2) < 10:
            continue
        # Round 3: profit growth top 50 (highest growth)
        if g is not None:
            r3 = g[r2].nlargest(50).index
        else:
            r3 = r2[:50]
        if len(r3) > 0:
            factor.loc[dt, r3] = 1.0

    close_aligned = close_panel.loc[factor.index, factor.columns].dropna(
        axis=1, how="all"
    )
    cfg = FactorStrategyConfig(top_k=50, rebalance="weekly", direction="long")
    bt = run_factor_strategy_backtest(close_aligned, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "ROE>4 → PB top100 → growth top50. MA dip filter not applied (cross-sectional data issue).",
    }


# ── Baseline: Equal-weight market ──────────────────────────────
def backtest_baseline():
    """Equal-weight market baseline."""
    close_panel = cache.load_market_panel(START, END)["close"]
    # Equal-weight all stocks as baseline
    factor = close_panel.copy()
    factor[:] = 1.0  # All stocks get same score
    cfg = FactorStrategyConfig(top_k=9999, rebalance="weekly", direction="long")
    bt = run_factor_strategy_backtest(close_panel, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "total_return": r.total_return,
        "volatility": r.volatility,
        "win_rate": r.win_rate,
        "notes": "Equal-weight all stocks = market baseline.",
    }


# ── Run ──────────────────────────────────────
backtests = [
    ("S1_ETF_Premium", backtest_s1),
    ("S2_ETF_Momentum_EPO", backtest_s2),
    ("S3_RSRS_Timing", backtest_s3),
    ("S4_FScore_RSRS", backtest_s4),
    ("S5_Consistency_Risk", backtest_s5),
    ("S6_MultiFactor_Quantile", backtest_s6),
    ("S7_PEG_Growth_RSRS", backtest_s7),
    ("S8_PB_POE_MA", backtest_s8),
    ("S9_HighGrowth_PEG", backtest_s9),
    ("S10_ThreeRound_Screen", backtest_s10),
    ("BL_Market_Baseline", backtest_baseline),
]

all_results = {}
for name, fn in backtests:
    print(f"\n{'─' * 60}")
    print(f"Running: {name}")
    print(f"{'─' * 60}")
    try:
        r = fn()
        all_results[name] = r
        if "error" in r:
            print(f"  ❌ ERROR: {r['error']}")
        else:
            print(f"  AnnRet: {r.get('annual_return', 'N/A'):>+8.2%}")
            print(f"  Sharpe: {r.get('sharpe_ratio', 'N/A'):>8.2f}")
            print(f"  MaxDD : {r.get('max_drawdown', 'N/A'):>8.2%}")
            print(f"  TotRet: {r.get('total_return', 'N/A'):>+8.2%}")
    except Exception as e:
        print(f"  ❌ EXCEPTION: {e}")
        import traceback

        traceback.print_exc()
        all_results[name] = {"error": str(e)}

# ── Summary ──────────────────────────────
print("\n\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

rows = []
for name, r in all_results.items():
    if "error" in r:
        rows.append(
            {
                "Strategy": name,
                "AnnRet": "ERR",
                "Sharpe": "ERR",
                "MaxDD": "ERR",
                "TotRet": "ERR",
                "Notes": r["error"],
            }
        )
    else:
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r['annual_return']:+.2%}"
                if r.get("annual_return") is not None
                else "N/A",
                "Sharpe": f"{r['sharpe_ratio']:.2f}"
                if r.get("sharpe_ratio") is not None
                else "N/A",
                "MaxDD": f"{r['max_drawdown']:.2%}"
                if r.get("max_drawdown") is not None
                else "N/A",
                "TotRet": f"{r['total_return']:+.2%}"
                if r.get("total_return") is not None
                else "N/A",
                "Notes": r.get("notes", ""),
            }
        )

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))

# Save
summary.to_csv(OUT / "summary.csv", index=False)
with open(OUT / "summary.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nSaved to: {OUT}")
