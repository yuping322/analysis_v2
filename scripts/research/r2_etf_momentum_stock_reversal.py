#!/usr/bin/env python3
"""R2: ETF momentum + stock reversal — find optimal stock-level score.

Compares 4 variants:
  A (pure ETF): ETF 20d momentum top-2, no stock
  B (聚宽式):    ETF momentum top-2, stock 20d momentum top-5
  C (反转):      ETF momentum top-2, stock 20d reversal top-5
  D (混合):      ETF momentum top-2, stock 0.5*momentum + 0.5*reversal top-5

ETF layer: 27-ETF pool, 20d log-slope*R^2 momentum
Stock layer: picks top-5 stocks from each selected industry
  - momentum score: log-slope*R^2
  - reversal score: -(log-slope*R^2)  [most negative = best reversal]
  - mixed: 0.5*momentum + 0.5*reversal

Period: 2020-01-01 .. 2026-06-30
Output: data_cache/temp/reports/r2_etf_momentum_stock_reversal/report.md
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

START, END = "2020-01-01", "2026-06-30"
IS_END = "2024-12-31"
COMM, SLIP_S, SLIP_E = 0.0005, 0.001, 0.0003
STAMP = 0.0005
BN, AN, BRD = 3, 5, 20  # BN=top ETF, AN=top stocks per industry, BRD=broad basket
CASH_P = 0.3
VPW = 0.3
MIN_I = 3
FREQ = "ME"
CASH_C = "511880.SH"
OUT = Path("data_cache/temp/reports/r2_etf_momentum_stock_reversal")

EC = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "513180.SH": "恒生科技",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}

EM = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "510300.SH": "__b__",
    "510050.SH": "__b__",
    "510500.SH": "__b__",
    "512100.SH": "__b__",
    "159915.SZ": "__b__",
    "588000.SH": "__b__",
    "513100.SH": "__e__",
    "513500.SH": "__e__",
    "513050.SH": "__e__",
    "513180.SH": "__e__",
    "518880.SH": "__e__",
    "511010.SH": "__c__",
    "511220.SH": "__c__",
    "511880.SH": "__c__",
}


def momentum_slope(arr):
    """20d log-slope * R2 momentum score."""
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    s, _ = np.polyfit(x, y, 1)
    p = s * x + _
    r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    return (np.exp(s * 250) - 1) * r2


def composite_score(close, w=20, vpw=0.3):
    """Combined momentum+volatility score (same as v3_final cs())."""
    m = close.rolling(w).apply(momentum_slope, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - vpw) * m + vpw * v


def reversal_score(close, w=20, vpw=0.3):
    """Reversal score: -(momentum_slope) so most negative = strongest reversal,
    combined with volatility (avoid highly volatile stocks)."""
    m = close.rolling(w).apply(momentum_slope, raw=False)
    # negate: strongly dropping stocks get high scores
    m = -m
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    # for reversal, prefer lower volatility (0-V)
    return (1 - vpw) * m + vpw * (1 - v)


def mixed_score(close, w=20, vpw=0.3):
    """0.5 * momentum + 0.5 * reversal."""
    m_raw = close.rolling(w).apply(momentum_slope, raw=False)
    r_raw = -m_raw
    m_rank = m_raw.rank(axis=1, pct=True).fillna(0)
    r_rank = r_raw.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    combined = 0.5 * m_rank + 0.5 * r_rank
    return (1 - vpw) * combined + vpw * (1 - v)


def metrics(nav, bench=None):
    if len(nav) < 5:
        return {"ar": 0, "sp": 0, "mdd": 0}
    r = nav.pct_change().dropna()
    if len(r) < 2:
        return {"ar": 0, "sp": 0, "mdd": 0}
    ar = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(r)) - 1
    av = r.std() * np.sqrt(250)
    sp = ar / av if av > 0 else 0
    c = (1 + r).cumprod()
    dd = (c - c.cummax()) / c.cummax()
    mdd = dd.min()
    cl = ar / abs(mdd) if mdd < 0 else float("inf")
    mw = float(((1 + r).resample("ME").prod() - 1 > 0).mean())

    result = {
        "ar": round(ar, 4),
        "sp": round(sp, 4),
        "mdd": round(mdd, 4),
        "cl": round(cl, 4),
        "av": round(av, 4),
        "mw": round(mw, 4),
    }
    if bench is not None:
        bi = r.index.intersection(bench.index)
        ex = r.loc[bi] - bench.pct_change().dropna().loc[bi]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        ba = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(r)) - 1
        result["ir"] = round(ir, 4)
        result["ba"] = round(ba, 4)

    yret = {}
    yr_win = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn):
            yret[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
        # monthly win rate
        ym = (1 + r).resample("ME").prod() - 1
        ym_y = ym[ym.index.year == y]
        if len(ym_y):
            yr_win[str(y)] = round(float((ym_y > 0).mean()), 4)
    result["yr"] = yret
    result["yr_win"] = yr_win
    return result


def build_hs300(con):
    periods = [
        ("2020-06-01", "2020-05-29"),
        ("2020-12-01", "2020-11-30"),
        ("2021-06-01", "2021-05-31"),
        ("2021-12-01", "2021-11-30"),
        ("2022-06-01", "2022-05-31"),
        ("2022-12-01", "2022-11-30"),
        ("2023-06-01", "2023-05-31"),
        ("2023-12-01", "2023-11-30"),
        ("2024-06-01", "2024-05-31"),
        ("2024-12-01", "2024-11-29"),
        ("2025-06-01", "2025-05-30"),
        ("2025-12-01", "2025-11-28"),
        ("2026-06-01", "2026-05-29"),
    ]
    proxy = {}
    for eff, val in periods:
        df = None
        for off in [0, -1, 1, -2, 2]:
            d = pd.Timestamp(val) + pd.Timedelta(days=off)
            try:
                df = con.execute(
                    f"SELECT symbol, circulating_market_cap FROM read_parquet("
                    f"'data_cache/market_data/daily/stock_valuation/date={d:%Y-%m-%d}/*.parquet', "
                    f"union_by_name=True) WHERE circulating_market_cap>0 "
                    f"ORDER BY circulating_market_cap DESC LIMIT 300"
                ).fetchdf()
                if len(df) >= 300:
                    break
            except Exception:
                pass
        if df is None or len(df) < 300:
            print(f"  WARN: no data for {eff}")
            continue
        syms = sorted(
            f"{s.split('.')[0]}.SH"
            if s.split(".")[0].startswith("6")
            else f"{s.split('.')[0]}.SZ"
            for s in df["symbol"]
        )
        proxy[eff] = syms
        print(f"  HS300@{eff}: {len(syms)} stocks")
    return proxy


def hs300_proxy(proxy, date):
    for eff in sorted(proxy.keys(), reverse=True):
        if date >= pd.Timestamp(eff):
            return proxy[eff]
    return list(proxy.values())[0]


def backtest(etf_c, st_c, i2s, hs_p, name, stock_score_fn=None, use_stocks=True):
    """Run one backtest variant.

    Args:
        stock_score_fn: callable(close_panel) -> DataFrame(date x symbol) of scores
        use_stocks: True for B/C/D, False for A (pure ETF)
    """
    t0 = time.time()
    print(f"\n  [{name}] ...")

    # ETF composite scores (momentum + vol)
    etf_scores = composite_score(etf_c)

    # Stock scores
    stock_scores = None
    if (
        use_stocks
        and stock_score_fn is not None
        and st_c is not None
        and st_c.shape[1] > 0
    ):
        stock_scores = stock_score_fn(st_c)
        # 250-day listing history check
        hist = st_c.apply(lambda c: c.notna().cumsum())
        active = hist.ge(250)
        active_aligned = active.reindex(etf_c.index, method="ffill").fillna(False)

    bench = etf_c["510300.SH"] / etf_c["510300.SH"].iloc[0]
    dates = etf_c.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebalance_dates = set(
        pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates)
    )
    positions = []
    etf_cols = set(etf_c.columns)
    stock_cols = set(st_c.columns) if use_stocks and st_c is not None else set()

    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        # daily P&L
        if positions:
            daily_return = 0.0
            for item, weight in positions:
                if item in etf_cols:
                    if t in etf_c.index and y in etf_c.index:
                        vt, vy = etf_c.loc[t, item], etf_c.loc[y, item]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            daily_return += weight * (vt / vy - 1)
                elif item in stock_cols:
                    if t in st_c.index and y in st_c.index:
                        vt, vy = st_c.loc[t, item], st_c.loc[y, item]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            daily_return += weight * (vt / vy - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + daily_return)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # rebalance only on scheduled dates
        if t not in rebalance_dates:
            continue

        # HS300 current proxy
        cur_set = set(hs300_proxy(hs_p, t))
        etf_rank = etf_scores.loc[y].dropna().sort_values(ascending=False)
        if len(etf_rank) == 0:
            continue
        if etf_rank.iloc[0] <= etf_rank.quantile(CASH_P):
            positions = [(CASH_C, 1.0)]
            nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP_E * 2))
            continue

        top_etfs = etf_rank.head(BN).index.tolist()
        ew = 1.0 / len(top_etfs)
        new_positions = []

        for etf in top_etfs:
            mapping = EM.get(etf, "__e__")

            if isinstance(mapping, list):
                # multi-industry ETF (159928.SZ 消费)
                for ind in mapping:
                    candidates = [
                        s
                        for s in i2s.get(ind, [])
                        if s in cur_set
                        and s in stock_cols
                        and (
                            not use_stocks
                            or (
                                s in active_aligned.columns and active_aligned.loc[y, s]
                            )
                        )
                    ]
                    if len(candidates) < MIN_I:
                        continue
                    if not use_stocks:
                        new_positions.append((etf, ew / len(mapping)))
                        break
                    scores = (
                        stock_scores.loc[y, candidates]
                        .dropna()
                        .sort_values(ascending=False)
                    )
                    if len(scores) == 0:
                        continue
                    iw = ew / len(mapping)
                    sw = iw / min(AN, len(scores))
                    for s in scores.head(AN).index:
                        new_positions.append((s, sw))

            elif mapping == "__b__":
                # broad market ETF → pick stocks from HS300
                candidates = [
                    s
                    for s in cur_set
                    if s in stock_cols
                    and (
                        not use_stocks
                        or (s in active_aligned.columns and active_aligned.loc[y, s])
                    )
                ]
                if not candidates or not use_stocks:
                    new_positions.append((etf, ew))
                    continue
                scores = (
                    stock_scores.loc[y, candidates]
                    .dropna()
                    .sort_values(ascending=False)
                )
                if len(scores) == 0:
                    new_positions.append((etf, ew))
                    continue
                sw = ew / min(BRD, len(scores))
                for s in scores.head(BRD).index:
                    new_positions.append((s, sw))

            elif mapping in ("__e__", "__c__"):
                # external/cash → hold ETF directly
                new_positions.append((etf, ew))

            else:
                # single industry
                candidates = [
                    s
                    for s in i2s.get(mapping, [])
                    if s in cur_set
                    and s in stock_cols
                    and (
                        not use_stocks
                        or (s in active_aligned.columns and active_aligned.loc[y, s])
                    )
                ]
                if len(candidates) < MIN_I or not use_stocks:
                    new_positions.append((etf, ew))
                    continue
                scores = (
                    stock_scores.loc[y, candidates]
                    .dropna()
                    .sort_values(ascending=False)
                )
                if len(scores) == 0:
                    new_positions.append((etf, ew))
                    continue
                sw = ew / min(AN, len(scores))
                for s in scores.head(AN).index:
                    new_positions.append((s, sw))

        # fallback
        if not new_positions:
            new_positions = (
                [(e, 1.0 / len(top_etfs)) for e in top_etfs]
                if top_etfs
                else [(CASH_C, 1.0)]
            )

        has_stock = any(item in stock_cols for item, _ in new_positions)
        slip = SLIP_S if (use_stocks and has_stock) else SLIP_E
        cost = COMM * 2 + slip * 2 + (STAMP if has_stock else 0)
        nav.iloc[i] *= max(0.80, 1 - cost)
        positions = new_positions

        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]")

    print(f"    Done [{time.time() - t0:.1f}s]")
    full = metrics(nav, bench)
    in_sample = nav.index <= pd.Timestamp(IS_END)
    out_sample = ~in_sample
    return {
        "full": full,
        "is": metrics(
            nav[in_sample], bench[in_sample] if bench[in_sample].sum() > 0 else None
        ),
        "oos": metrics(
            nav[out_sample], bench[out_sample] if bench[out_sample].sum() > 0 else None
        ),
        "nav": nav,
        "bench": bench,
    }


def print_result(r, name):
    print(f"\n{'=' * 60}\n  {name}\n{'=' * 60}")
    for period, label in [
        ("full", "Full"),
        ("is", "IS 2020-2024"),
        ("oos", "OOS 2025-2026"),
    ]:
        m = r[period]
        ir_str = f" IR={m['ir']:.2f}" if "ir" in m else ""
        print(
            f"  [{label}] AR={m['ar']:.2%} SP={m['sp']:.2f} MDD={m['mdd']:.2%} "
            f"Cal={m['cl']:.2f} MW={m['mw']:.0%}{ir_str}"
        )


def format_table_row(name, m):
    ir_str = f"{m['ir']:.2f}" if "ir" in m else "-"
    return (
        f"| {name:20s} | {m['ar']:.2%} | {m['sp']:.2f} | {m['mdd']:.2%} | "
        f"{m['cl']:.2f} | {m['mw']:.0%} | {ir_str} |"
    )


def run():
    t0 = time.time()
    con = duckdb.connect()

    # ── Load ETF data ──
    print("Loading ETF data...")
    etf_codes = ", ".join(repr(c) for c in EC)
    df = con.execute(
        f"SELECT etf_code AS symbol, date, close FROM "
        f"read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', "
        f"union_by_name=True) WHERE etf_code IN ({etf_codes}) "
        f"AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    etf_c = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"  ETF: {etf_c.shape} [{time.time() - t0:.0f}s]")

    # ── HS300 proxy ──
    print("Building HS300 proxy...")
    hs_p = build_hs300(con)

    # ── Industry mapping ──
    print("Loading industry map...")
    indf = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
    col = "industry_l1" if "industry_l1" in indf.columns else "industry"
    ind_map = {k: v for k, v in zip(indf["symbol"], indf[col], strict=False) if pd.notna(v)}
    i2s = {}
    for s, i in ind_map.items():
        i2s.setdefault(i, []).append(s)
    print(f"  {len(ind_map)} stocks -> {len(i2s)} industries")

    # ── Load stock data ──
    all_symbols = ", ".join(repr(s.upper()) for s in sorted(ind_map))
    print(f"  Loading stock data for ~{len(ind_map)} industry-mapped stocks...")
    stock_df = con.execute(
        f"SELECT UPPER(symbol) AS symbol, date, close FROM "
        f"read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', "
        f"union_by_name=True) WHERE UPPER(symbol) IN ({all_symbols}) "
        f"AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    all_hs = set()
    for v in hs_p.values():
        all_hs.update(v)
    extra = all_hs - set(ind_map.keys())
    if extra:
        extra_syms = ", ".join(repr(s.upper()) for s in sorted(extra))
        df2 = con.execute(
            f"SELECT UPPER(symbol) AS symbol, date, close FROM "
            f"read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', "
            f"union_by_name=True) WHERE UPPER(symbol) IN ({extra_syms}) "
            f"AND date>='{START}' AND date<='{END}'"
        ).fetchdf()
        stock_df = pd.concat([stock_df, df2], ignore_index=True)
    st_c = (
        stock_df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"  Stock: {st_c.shape} [{time.time() - t0:.1f}s]")
    con.close()

    st_industry = st_c[list(ind_map.keys())]

    # ── Run all 4 variants ──
    variants = {
        "A: Pure ETF (baseline)": {"fn": None, "stocks": False},
        "B: ETF mom + stock mom (聚宽)": {"fn": composite_score, "stocks": True},
        "C: ETF mom + stock reversal": {"fn": reversal_score, "stocks": True},
        "D: ETF mom + stock mixed": {"fn": mixed_score, "stocks": True},
    }

    results = {}
    for name, cfg in variants.items():
        r = backtest(
            etf_c,
            st_industry,
            i2s,
            hs_p,
            name,
            stock_score_fn=cfg["fn"],
            use_stocks=cfg["stocks"],
        )
        results[name] = r
        print_result(r, name)

    # ── Build report ──
    OUT.mkdir(parents=True, exist_ok=True)
    total_time = time.time() - t0

    lines = []
    lines.append("# R2: ETF Momentum + Stock Reversal\n")
    lines.append(
        f"**Period**: {START} ~ {END}  |  **Rebalance**: Monthly  |  "
        f"**Run**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    )
    lines.append("## Strategy")
    lines.append("")
    lines.append("| Variant | ETF Layer | Stock Layer |")
    lines.append("|---------|-----------|-------------|")
    lines.append(
        "| **A** (baseline) | ETF 20d momentum top-2 | **No stock** (pure ETF) |"
    )
    lines.append(
        "| **B** (聚宽式)   | ETF 20d momentum top-2 | Stock 20d **momentum** top-5 |"
    )
    lines.append(
        "| **C** (反转)     | ETF 20d momentum top-2 | Stock 20d **reversal** top-5 |"
    )
    lines.append(
        "| **D** (混合)     | ETF 20d momentum top-2 | Stock 0.5 mom + 0.5 rev top-5 |"
    )
    lines.append("")

    lines.append("## Cost Model\n")
    lines.append("| Component | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"| Commission | {COMM:.2%} |")
    lines.append(f"| Stock slippage | {SLIP_S:.2%} |")
    lines.append(f"| ETF slippage | {SLIP_E:.2%} |")
    lines.append(f"| Stamp duty | {STAMP:.2%} |")
    lines.append("")

    lines.append("## Full Period Results (2020-2026)\n")
    lines.append(
        "| Variant | Ann. Return | Sharpe | Max DD | Calmar | Win Rate | Info Ratio |"
    )
    lines.append(
        "|---------|:----------:|:------:|:------:|:------:|:--------:|:----------:|"
    )
    for name, r in results.items():
        lines.append(format_table_row(name, r["full"]))
    lines.append("")

    lines.append("## IS (2020-2024) vs OOS (2025-2026)\n")
    lines.append(
        "| Variant | Period | Ann. Return | Sharpe | MDD | Calmar | Win Rate | IR |"
    )
    lines.append(
        "|---------|--------|:----------:|:-----:|:---:|:------:|:--------:|:--:|"
    )
    for name, r in results.items():
        lines.append(format_table_row(f"{name} (IS)", r["is"]))
        lines.append(format_table_row(f"{name} (OOS)", r["oos"]))
    lines.append("")

    lines.append("## Year-by-Year Returns\n")
    all_years = sorted(set().union(*(r["full"]["yr"].keys() for r in results.values())))
    lines.append(f"| Variant | {' | '.join(all_years)} |")
    lines.append(f"|---------|{':|'.join('---' for _ in all_years)}:|")
    for name, r in results.items():
        yr_vals = [f"{r['full']['yr'].get(y, 0):.2%}" for y in all_years]
        lines.append(f"| {name:20s} | {' | '.join(yr_vals)} |")
    lines.append("")

    lines.append("## Monthly Win Rate by Year\n")
    lines.append(f"| Variant | {' | '.join(all_years)} |")
    lines.append(f"|---------|{':|'.join('---' for _ in all_years)}:|")
    for name, r in results.items():
        yr_vals = [f"{r['full']['yr_win'].get(y, 0):.0%}" for y in all_years]
        lines.append(f"| {name:20s} | {' | '.join(yr_vals)} |")
    lines.append("")

    lines.append("## Nav Plots\n")
    lines.append("```")
    lines.append("(See output directory for full PNG charts)")
    lines.append("```\n")

    lines.append("## Summary & Recommendation\n")
    lines.append("")
    a = results["A: Pure ETF (baseline)"]["full"]
    b = results["B: ETF mom + stock mom (聚宽)"]["full"]
    c = results["C: ETF mom + stock reversal"]["full"]
    d = results["D: ETF mom + stock mixed"]["full"]

    # Determine best variant
    variants_by_ar = sorted(
        [("A", a), ("B", b), ("C", c), ("D", d)],
        key=lambda x: x[1]["ar"],
        reverse=True,
    )
    best_ar = variants_by_ar[0]
    best_sharpe = sorted(
        [("A", a), ("B", b), ("C", c), ("D", d)],
        key=lambda x: x[1]["sp"],
        reverse=True,
    )[0]

    ar_ranking = " > ".join(f"{v[0]}({v[1]['ar']:.2%})" for v in variants_by_ar)
    lines.append(f"- **AR ranking**: {ar_ranking}")
    lines.append(
        f"- **Sharpe ranking**: {best_sharpe[0]} ({best_sharpe[1]['sp']:.2f}) leads"
    )
    mdd_ranking = sorted(
        [("A", a), ("B", b), ("C", c), ("D", d)],
        key=lambda x: x[1]["mdd"],
        reverse=True,
    )
    mdd_str = " > ".join(f"{v[0]}({v[1]['mdd']:.2%})" for v in mdd_ranking)
    lines.append(f"- **MDD ranking (best→worst)**: {mdd_str}")

    # Compute which stock score beats baseline
    def beats_baseline(x, baseline_ar):
        return x["ar"] > baseline_ar

    lines.append("")
    baseline_ar = a["ar"]
    if beats_baseline(b, baseline_ar):
        lines.append(
            f"- ✅ **B (聚宽式) beats baseline**: AR {b['ar']:.2%} vs {baseline_ar:.2%}"
        )
    else:
        lines.append(
            f"- ❌ **B (聚宽式) underperforms baseline**: AR {b['ar']:.2%} vs {baseline_ar:.2%}"
        )
    if beats_baseline(c, baseline_ar):
        lines.append(
            f"- ✅ **C (reversal) beats baseline**: AR {c['ar']:.2%} vs {baseline_ar:.2%}"
        )
    else:
        lines.append(
            f"- ❌ **C (reversal) underperforms baseline**: AR {c['ar']:.2%} vs {baseline_ar:.2%}"
        )
    if beats_baseline(d, baseline_ar):
        lines.append(
            f"- ✅ **D (mixed) beats baseline**: AR {d['ar']:.2%} vs {baseline_ar:.2%}"
        )
    else:
        lines.append(
            f"- ❌ **D (mixed) underperforms baseline**: AR {d['ar']:.2%} vs {baseline_ar:.2%}"
        )

    lines.append("")
    lines.append("### Recommendation\n")
    all_scores = [
        ("A (Pure ETF)", a),
        ("B (聚宽 momentum)", b),
        ("C (reversal)", c),
        ("D (mixed)", d),
    ]
    all_scores.sort(key=lambda x: x[1]["ar"], reverse=True)
    lines.append(
        f"**Best overall (AR)**: {all_scores[0][0]} — {all_scores[0][1]['ar']:.2%} AR, "
        f"{all_scores[0][1]['sp']:.2f} Sharpe"
    )
    lines.append(
        f"**Best risk-adjusted (Sharpe)**: {best_sharpe[0]} — {best_sharpe[1]['sp']:.2f} Sharpe"
    )
    lines.append("")
    lines.append("---")
    lines.append(f"*Generated in {total_time:.0f}s*")

    report = "\n".join(lines)
    report_path = OUT / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved: {report_path}")
    print(report)


if __name__ == "__main__":
    run()
