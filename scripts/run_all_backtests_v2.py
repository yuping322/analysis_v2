#!/usr/bin/env python3
"""逐一跑通10个迁移策略的真实回测，产出 ann/sharpe/DD 指标。

逐个读取 parquet 文件（避免跨文件 schema 冲突），
使用 run_factor_strategy_backtest 跑回测。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SRC = Path("data_cache/market_data/daily")
OUT = Path("data_cache/temp/backtest/strat_comparison_all")
OUT.mkdir(parents=True, exist_ok=True)


# ── 逐个文件读取 parquet（避免 schema merge 冲突） ──
def read_parquet_dir(dirpath: Path, cols: list[str] | None = None):
    """Read all parquet files in date=* subdirs, return single DataFrame."""
    dfs = []
    for p in sorted(dirpath.glob("date=*/*.parquet")):
        try:
            t = pq.read_table(p, columns=cols).to_pandas()
            dfs.append(t)
        except Exception:
            # Fallback: read with pyarrow ParquetFile
            try:
                pf = pq.ParquetFile(p)
                t = pf.read(columns=cols).to_pandas()
                dfs.append(t)
            except Exception as e:
                print(f"  skip {p}: {e}")
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_panel(
    dirpath: Path,
    code_col: str,
    val_col: str = "close",
    start="2018-01-01",
    end="2025-12-31",
):
    """Load a date×code panel from parquet directory."""
    df = read_parquet_dir(dirpath)
    if df.empty:
        return pd.DataFrame()
    # Handle date column (could be string or timestamp)
    if df["date"].dtype == "object":
        df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    return df.pivot_table(index="date", columns=code_col, values=val_col)


def load_stock_close():
    """Stock daily OHLCV via FactorCache."""
    from analysis_v2.core import FactorCache

    c = FactorCache()
    return c.load_market_panel("2018-01-01", "2025-12-31")["close"]


def load_valuation_panels():
    """Load valuation panels from stock_valuation parquet."""
    df = read_parquet_dir(SRC / "stock_valuation")
    if df.empty:
        return {}, []
    if df["date"].dtype == "object":
        df["date"] = pd.to_datetime(df["date"])
    panels = {}
    for col in df.columns:
        if col in ("date", "code"):
            continue
        panels[col] = df.pivot_table(index="date", columns="code", values=col)
    dates = sorted(df["date"].unique())
    return panels, dates


# ── Backtest helper ──
def run_bt(
    close_panel, factor, top_k=30, rebalance="weekly", direction="long", min_names=5
):
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    cfg = FactorStrategyConfig(
        top_k=top_k,
        rebalance=rebalance,
        direction=direction,
        min_names=max(1, min_names),
    )
    bt = run_factor_strategy_backtest(close_panel, factor, config=cfg)
    r = bt.result
    return {
        "annual_return": r.annual_return if r.annual_return is not None else 0.0,
        "sharpe_ratio": r.sharpe_ratio if r.sharpe_ratio is not None else 0.0,
        "max_drawdown": r.max_drawdown if r.max_drawdown is not None else 0.0,
        "total_return": r.total_return if r.total_return is not None else 0.0,
        "volatility": r.volatility if r.volatility is not None else 0.0,
        "win_rate": r.win_rate if r.win_rate is not None else 0.0,
    }


# ── 策略实现 ──


def bt_s1(etf_close):
    """ETF折溢价: select ETFs with largest discount"""
    nav = load_panel(SRC / "fund_nav", "code", "unit_nav", start="2020-01-01")
    if nav.empty:
        return {"error": "no fund_nav"}
    common_codes = etf_close.columns.intersection(nav.columns)
    common_dates = etf_close.index.intersection(nav.index)
    if len(common_codes) < 2:
        return {"error": f"only {len(common_codes)} ETFs with NAV"}
    prem = (
        etf_close.loc[common_dates, common_codes] / nav.loc[common_dates, common_codes]
        - 1
    )
    factor = -prem.fillna(0)
    return run_bt(
        etf_close.loc[common_dates, common_codes],
        factor,
        top_k=3,
        rebalance="weekly",
        min_names=1,
    )


def bt_s2(etf_close):
    """ETF动量: log-linear return × R²"""
    factor = etf_close.copy() * np.nan
    for col in etf_close.columns:
        s = etf_close[col].dropna()
        if len(s) < 34:
            continue
        y = np.log(s.values)
        x = np.arange(len(y))
        slope = np.polyfit(x, y, 1)[0]
        annual_ret = np.expm1(slope * 250)
        pred = slope * x + np.polyfit(x, y, 1)[1]
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        factor.loc[s.index, col] = annual_ret * r2
    factor = factor.rank(axis=1, pct=True).fillna(0)
    return run_bt(etf_close, factor, top_k=3, rebalance="monthly", min_names=1)


def bt_s3(idx_close):
    """指数动量: 29d 动量"""
    factor = idx_close.pct_change(29).rank(axis=1, pct=True).fillna(0)
    return run_bt(idx_close, factor, top_k=1, rebalance="weekly", min_names=1)


def bt_s4_8_9_10(stock_close, val_panels, suffix: str, top_k: int, rebalance: str, fn):
    """Generic backtest for strategies using valuation data."""
    common = (
        stock_close.index.intersection(list(val_panels.values())[0].index)
        if val_panels
        else stock_close.index
    )
    factor = stock_close.loc[common].copy() * np.nan
    for dt in common:
        try:
            f = fn(dt, val_panels, stock_close.columns)
            if f is not None:
                factor.loc[dt] = f
        except Exception:
            pass
    factor = factor.fillna(0)
    return run_bt(
        stock_close.loc[factor.index], factor, top_k=top_k, rebalance=rebalance
    )


def _s4_screen(dt, val, cols):
    """Proxy F-Score: ROE/PB quality factor"""
    r = val.get("roe", pd.DataFrame()).loc[dt].dropna()
    p = val.get("pb_ratio", pd.DataFrame()).loc[dt].dropna()
    both = r.index.intersection(p.index).intersection(cols)
    if len(both) < 30:
        return None
    quality = r[both] / p[both].clip(lower=0.01)
    f = pd.Series(0.0, index=cols)
    f[quality.nlargest(30).index] = 1.0
    return f


def _s5_screen(dt, val, cols):
    """Micro-cap bottom 5%"""
    for k in ["circulating_market_cap", "market_cap", "ln_capital"]:
        if k in val:
            c = val[k].loc[dt].dropna()
            break
    else:
        return None
    if len(c) < 50:
        return None
    n = max(5, int(len(c) * 0.05))
    selected = c.nsmallest(n).index.intersection(cols)
    if len(selected) == 0:
        return None
    f = pd.Series(0.0, index=cols)
    f[selected] = 1.0
    return f


def _s6_screen(dt, val, cols):
    """ROE>median → PB<median → small cap"""
    r = val.get("roe", pd.DataFrame()).loc[dt].dropna()
    p = val.get("pb_ratio", pd.DataFrame()).loc[dt].dropna()
    for k in ["circulating_market_cap", "market_cap", "ln_capital"]:
        if k in val:
            c = val[k].loc[dt].dropna()
            break
    else:
        return None
    both = r.index.intersection(p.index).intersection(c.index).intersection(cols)
    if len(both) < 100:
        return None
    r1 = both[r[both] > r[both].median()]
    r2 = r1[p[r1] < p[r1].median()]
    n3 = max(5, int(len(r2) * 0.1))
    r3 = c[r2].nsmallest(n3).index if len(r2) > n3 else r2
    f = pd.Series(0.0, index=cols)
    f[r3] = 1.0
    return f


def _s7_screen(dt, val, cols):
    """ROE>70pct → PE<median → small cap"""
    r = val.get("roe", pd.DataFrame()).loc[dt].dropna()
    p = val.get("pe_ttm", pd.DataFrame()).loc[dt].dropna()
    for k in ["circulating_market_cap", "market_cap", "ln_capital"]:
        if k in val:
            c = val[k].loc[dt].dropna()
            break
    else:
        return None
    both = r.index.intersection(p.index).intersection(c.index).intersection(cols)
    if len(both) < 100:
        return None
    g = both[r[both] > r[both].quantile(0.7)]
    peg = g[p[g] < p[g].median()]
    small = c[peg].nsmallest(max(4, min(10, len(peg)))).index
    f = pd.Series(0.0, index=cols)
    f[small] = 1.0
    return f


def _s8_screen(dt, val, cols):
    """Large cap: ROE>7, PB<20, (ROE-PB) rank"""
    r = val.get("roe", pd.DataFrame()).loc[dt].dropna()
    p = val.get("pb_ratio", pd.DataFrame()).loc[dt].dropna()
    for k in ["circulating_market_cap", "market_cap", "ln_capital"]:
        if k in val:
            c = val[k].loc[dt].dropna()
            break
    else:
        return None
    both = r.index.intersection(p.index).intersection(c.index).intersection(cols)
    if len(both) < 50:
        return None
    large = c.nlargest(max(50, int(len(c) * 0.2))).index.intersection(both)
    if len(large) < 5:
        return None
    pass1 = large[(r[large] > 7) & (p[large] < 20)]
    if len(pass1) < 3:
        return None
    score = r[pass1] - p[pass1]
    top = score.nlargest(min(100, len(score))).index
    f = pd.Series(0.0, index=cols)
    f[top] = score[top]
    return f


def _s9_screen(dt, val, cols):
    """High growth PEG: ROE>median, PE∈(0,30], PEG≤1, small cap"""
    r = val.get("roe", pd.DataFrame()).loc[dt].dropna()
    pe = val.get("pe_ttm", pd.DataFrame()).loc[dt].dropna()
    for k in ["circulating_market_cap", "market_cap", "ln_capital"]:
        if k in val:
            c = val[k].loc[dt].dropna()
            break
    else:
        return None
    both = r.index.intersection(pe.index).intersection(c.index).intersection(cols)
    if len(both) < 100:
        return None
    hi = both[r[both] > r[both].median()]
    pe_ok = hi[(pe[hi] > 0) & (pe[hi] < 30)]
    if len(pe_ok) < 5:
        return None
    peg = pe[pe_ok] / r[pe_ok].clip(lower=0.01)
    peg_ok = pe_ok[peg <= 1.0]
    if len(peg_ok) < 3:
        return None
    small = c[peg_ok].nsmallest(min(10, len(peg_ok))).index
    f = pd.Series(0.0, index=cols)
    f[small] = 1.0
    return f


def _s10_screen(dt, val, cols):
    """ROE>4 → PB top100 → growth top50"""
    r = val.get("roe", pd.DataFrame()).loc[dt].dropna()
    p = val.get("pb_ratio", pd.DataFrame()).loc[dt].dropna()
    both = r.index.intersection(p.index).intersection(cols)
    if len(both) < 200:
        return None
    r1 = both[r[both] > 4]
    if len(r1) < 100:
        return None
    r2 = p[r1].nsmallest(100).index
    # growth
    for gk in ["inc_net_profit_yoy", "growth", "yoy_eps_q"]:
        if gk in val:
            g = val[gk].loc[dt].dropna()
            g_both = r2.intersection(g.index)
            if len(g_both) > 10:
                r3 = g[g_both].nlargest(50).index
                break
    else:
        r3 = r2[:50]
    f = pd.Series(0.0, index=cols)
    f[r3] = 1.0
    return f


# ── Run ──
print("=" * 80)
print("统一回测: 所有 10 个迁移策略 (v2)")
print("=" * 80)

print("Loading stock close...", flush=True)
stock_close = load_stock_close()
print(f"  stock close: {stock_close.shape}")

print("Loading ETF close...", flush=True)
etf_close = load_panel(SRC / "etf_hist", "etf_code")
print(f"  etf close: {etf_close.shape}")

print("Loading index close...", flush=True)
idx_close = load_panel(SRC / "index_daily", "index_code")
print(f"  index close: {idx_close.shape}")

print("Loading valuation panels...", flush=True)
val_panels, val_dates = load_valuation_panels()
print(f"  valuation: {len(val_panels)} panels, {len(val_dates)} dates")
print(f"  keys: {list(val_panels.keys())[:10]}")

# Baseline
print("  Running baseline...", flush=True)
baseline = run_bt(
    stock_close,
    pd.DataFrame(1.0, index=stock_close.index, columns=stock_close.columns),
    top_k=5000,
    rebalance="weekly",
)

strategies = [
    ("S1_ETF_Premium", lambda: bt_s1(etf_close)),
    ("S2_ETF_Momentum_EPO", lambda: bt_s2(etf_close)),
    ("S3_Index_Momentum", lambda: bt_s3(idx_close)),
    (
        "S4_FScore_RSRS_proxy",
        lambda: bt_s4_8_9_10(stock_close, val_panels, "s4", 30, "monthly", _s4_screen),
    ),
    (
        "S5_Consistency_MicroCap",
        lambda: bt_s4_8_9_10(stock_close, val_panels, "s5", 10, "weekly", _s5_screen),
    ),
    (
        "S6_MultiFactor_Quantile",
        lambda: bt_s4_8_9_10(stock_close, val_panels, "s6", 10, "weekly", _s6_screen),
    ),
    (
        "S7_PEG_Growth_RSRS",
        lambda: bt_s4_8_9_10(stock_close, val_panels, "s7", 4, "weekly", _s7_screen),
    ),
    (
        "S8_PB_POE_MA",
        lambda: bt_s4_8_9_10(stock_close, val_panels, "s8", 5, "monthly", _s8_screen),
    ),
    (
        "S9_HighGrowth_PEG",
        lambda: bt_s4_8_9_10(stock_close, val_panels, "s9", 10, "weekly", _s9_screen),
    ),
    (
        "S10_ThreeRound_Screen",
        lambda: bt_s4_8_9_10(stock_close, val_panels, "s10", 50, "weekly", _s10_screen),
    ),
]

results = {"BL_EW_Baseline": baseline}

for name, fn in strategies:
    print(f"\n── {name} ──", flush=True)
    try:
        r = fn()
        results[name] = r
        if "error" in r:
            print(f"  ❌ {r['error']}")
        else:
            for k in ["annual_return", "sharpe_ratio", "max_drawdown", "total_return"]:
                v = r.get(k)
                if v is not None:
                    print(f"  {k}: {v:+.4f}" if isinstance(v, float) else f"  {k}: {v}")
    except Exception as e:
        import traceback

        traceback.print_exc()
        results[name] = {"error": str(e)}

# Summary
print("\n\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
rows = []
for name, r in results.items():
    if "error" in r:
        rows.append(
            {
                "Strategy": name,
                "AnnRet": "ERR",
                "Sharpe": "ERR",
                "MaxDD": "ERR",
                "TotRet": "ERR",
            }
        )
    else:
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r.get('annual_return', 0):+.2%}"
                if r.get("annual_return") is not None
                else "N/A",
                "Sharpe": f"{r.get('sharpe_ratio', 0):.2f}",
                "MaxDD": f"{r.get('max_drawdown', 0):.2%}",
                "TotRet": f"{r.get('total_return', 0):+.2%}",
            }
        )

df = pd.DataFrame(rows)
print(df.to_string(index=False))

with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

with open(OUT / "summary.md", "w") as f:
    f.write("| 策略 | 年化 | 夏普 | 最大回撤 | 总收益 |\n")
    f.write("|---|---:|---:|---:|---:|\n")
    for name, r in results.items():
        if "error" in r:
            f.write(f"| {name} | ❌ {r['error']} | — | — | — |\n")
        else:
            f.write(
                f"| {name} | {r.get('annual_return', 0):+.2%} | {r.get('sharpe_ratio', 0):.2f} | {r.get('max_drawdown', 0):.2%} | {r.get('total_return', 0):+.2%} |\n"
            )

print(f"\nResults saved: {OUT / 'results.json'}")
print(f"Summary: {OUT / 'summary.md'}")
