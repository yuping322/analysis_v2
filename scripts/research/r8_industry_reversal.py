#!/usr/bin/env python3
"""R8: ETF momentum rotation → within-industry reversal stock picking.

R9 found strongest within-industry reversal IC in 计算机/传媒/国防军工 (+7%).
R2 found ETF momentum + stock reversal beats pure ETF.
This test combines both and decomposes per-industry alpha.

Variants:
  A: Pure ETF (baseline)
  B: ETF momentum → within-industry reversal (20d) stock picking
  C: ETF momentum → within-industry momentum (20d) stock picking
  D: ETF momentum → cross-industry reversal (all HS300, no industry filter)

Plus per-industry contribution: run strategy with ONLY each industry.

Period: 2020-01-01 to 2026-06-30
Cost: COMM=0.0005, SLIP_S=0.001, STAMP=0.0005
"""

from __future__ import annotations

import json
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
BN = 2  # top-2 ETFs
AN = 3  # top-3 reversal stocks per industry
BRD = 30  # HS300 basket for pure stock strategy
MIN_I = 5  # minimum stocks per industry
FREQ = "ME"  # monthly rebalance
CASH_C = "511880.SH"
CASH_P = 0.30  # go to cash when ETF scores below this quantile
VPW = 0.30  # volatility penalty weight
REV_W = 20  # reversal lookback
OUT = Path("data_cache/temp/reports/r8_industry_reversal")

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
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    s, _ = np.polyfit(x, y, 1)
    p = s * x + _
    r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    return (np.exp(s * 250) - 1) * r2


def etf_composite_score(close, w=REV_W, vpw=VPW):
    m = close.rolling(w).apply(momentum_slope, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - vpw) * m + vpw * v


def within_industry_score(close_panel, industry_map, w=REV_W, use_reversal=True):
    """For each stock, compute rank within its SW L1 industry.

    use_reversal=True:  score = -close.pct_change(w), rank within industry (high = loser)
    use_reversal=False: score = +close.pct_change(w), rank within industry (high = winner)
    """
    ret = close_panel.pct_change(w)
    scores = -ret if use_reversal else ret
    industries = industry_map
    all_inds = sorted(set(industries.values()))
    result = pd.DataFrame(index=scores.index, columns=scores.columns, dtype=float)
    for ind in all_inds:
        ind_stocks = [
            s for s, i in industries.items() if i == ind and s in scores.columns
        ]
        if len(ind_stocks) < MIN_I:
            for s in ind_stocks:
                result[s] = 0.0
            continue
        sub = scores[ind_stocks]
        ranks = sub.rank(axis=1, pct=True, na_option="keep")
        for s in ind_stocks:
            result[s] = ranks[s]
    return result.fillna(0.0)


def cross_sectional_score(close_panel, w=REV_W, use_reversal=True):
    """Score across ALL stocks (no industry filter)."""
    ret = close_panel.pct_change(w)
    scores = -ret if use_reversal else ret
    return scores.rank(axis=1, pct=True).fillna(0.0)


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
        result["ir"] = round(ir, 4)
    yret = {}
    yr_win = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn):
            yret[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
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


def backtest(etf_c, st_c, i2s, hs_p, name, stock_score_df=None, use_stocks=True):
    """Run one backtest variant.

    Args:
        stock_score_df: DataFrame(date x symbol) of pre-computed stock scores.
            None for pure ETF (variant A).
        use_stocks: True when we pick stocks, False for pure ETF.
    """
    t0 = time.time()
    print(f"\n  [{name}] ...")

    etf_scores = etf_composite_score(etf_c)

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

        if t not in rebalance_dates:
            continue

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
                for ind in mapping:
                    candidates = [
                        s for s in i2s.get(ind, []) if s in cur_set and s in stock_cols
                    ]
                    if len(candidates) < MIN_I:
                        continue
                    if not use_stocks or stock_score_df is None:
                        new_positions.append((etf, ew / len(mapping)))
                        break
                    scores = (
                        stock_score_df.loc[y, candidates]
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
                candidates = [s for s in cur_set if s in stock_cols]
                if not candidates or not use_stocks or stock_score_df is None:
                    new_positions.append((etf, ew))
                    continue
                scores = (
                    stock_score_df.loc[y, candidates]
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
                new_positions.append((etf, ew))

            else:
                candidates = [
                    s for s in i2s.get(mapping, []) if s in cur_set and s in stock_cols
                ]
                if len(candidates) < MIN_I or not use_stocks or stock_score_df is None:
                    new_positions.append((etf, ew))
                    continue
                scores = (
                    stock_score_df.loc[y, candidates]
                    .dropna()
                    .sort_values(ascending=False)
                )
                if len(scores) == 0:
                    new_positions.append((etf, ew))
                    continue
                sw = ew / min(AN, len(scores))
                for s in scores.head(AN).index:
                    new_positions.append((s, sw))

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


def build_report(results, ind_results, ind_industries, per_industry, extra_navs):
    lines = []
    lines.append("# R8: ETF Momentum Rotation → Within-Industry Reversal\n")
    lines.append(
        f"**Period**: {START} ~ {END}  |  **Rebalance**: Monthly  |  "
        f"**Run**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    )

    lines.append("## Strategy Variants\n")
    lines.append("| Var | ETF Layer | Stock Layer | Description |")
    lines.append("|-----|-----------|-------------|-------------|")
    lines.append("| **A** | 20d momentum top-2 | **None** | Pure ETF baseline |")
    lines.append(
        "| **B** | 20d momentum top-2 | Within-industry **reversal** (20d) top-3 | Reversal stock picking within ETF-mapped SW L1 industries |"
    )
    lines.append(
        "| **C** | 20d momentum top-2 | Within-industry **momentum** (20d) top-3 | Momentum stock picking within ETF-mapped SW L1 industries |"
    )
    lines.append(
        "| **D** | 20d momentum top-2 | **Cross-industry reversal** (20d) top-3 | Reversal stock picking across all HS300 (no industry filter) |"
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

    # ── Main results ──
    lines.append("## Main Results\n")
    lines.append(
        "| Variant | AnnReturn | Sharpe | MaxDD | Calmar | WinRate | InfoRatio |"
    )
    lines.append(
        "|---------|:---------:|:-----:|:-----:|:------:|:-------:|:---------:|"
    )
    for name in [
        "A: Pure ETF",
        "B: Industry reversal",
        "C: Industry momentum",
        "D: Cross reversal",
    ]:
        r = results[name]
        lines.append(format_table_row(name, r["full"]))
    lines.append("")

    lines.append("### IS (2020-2024) vs OOS (2025-2026)\n")
    lines.append(
        "| Variant | Period | AnnReturn | Sharpe | MDD | Calmar | WinRate | IR |"
    )
    lines.append(
        "|---------|--------|:---------:|:-----:|:---:|:------:|:-------:|:--:|"
    )
    for name in [
        "A: Pure ETF",
        "B: Industry reversal",
        "C: Industry momentum",
        "D: Cross reversal",
    ]:
        r = results[name]
        lines.append(format_table_row(f"{name} (IS)", r["is"]))
        lines.append(format_table_row(f"{name} (OOS)", r["oos"]))
    lines.append("")

    lines.append("### Year-by-Year Returns\n")
    all_years = sorted(set().union(*(r["full"]["yr"].keys() for r in results.values())))
    lines.append(f"| Variant | {' | '.join(all_years)} |")
    lines.append(f"|---------|{':|'.join('---' for _ in all_years)}:|")
    for name in [
        "A: Pure ETF",
        "B: Industry reversal",
        "C: Industry momentum",
        "D: Cross reversal",
    ]:
        r = results[name]
        yr_vals = [f"{r['full']['yr'].get(y, 0):.2%}" for y in all_years]
        lines.append(f"| {name:20s} | {' | '.join(yr_vals)} |")
    lines.append("")

    lines.append("### Monthly Win Rate by Year\n")
    lines.append(f"| Variant | {' | '.join(all_years)} |")
    lines.append(f"|---------|{':|'.join('---' for _ in all_years)}:|")
    for name in [
        "A: Pure ETF",
        "B: Industry reversal",
        "C: Industry momentum",
        "D: Cross reversal",
    ]:
        r = results[name]
        yr_vals = [f"{r['full']['yr_win'].get(y, 0):.0%}" for y in all_years]
        lines.append(f"| {name:20s} | {' | '.join(yr_vals)} |")
    lines.append("")

    # ── Industry contribution ──
    lines.append("## Per-Industry Alpha Contribution\n")
    lines.append(
        "Run the strategy with ONLY one industry at a time (forced ETF→industry mapping).\n"
    )
    lines.append(
        "**Question**: Which industries add alpha to ETF rotation? Which hurt?\n"
    )

    # Sort industries by Sharpe
    ind_list = []
    for ind in per_industry:
        r = per_industry[ind]
        ind_list.append(
            (
                ind,
                r["full"]["ar"],
                r["full"]["sp"],
                r["full"]["mdd"],
                r["full"]["cl"],
                r["full"]["mw"],
                r["full"].get("ir", 0),
                r["oos"]["sp"] if "sp" in r["oos"] else 0,
            )
        )
    ind_list.sort(key=lambda x: x[2], reverse=True)

    lines.append(
        "| Rank | Industry | AnnReturn | Sharpe | MDD | Calmar | WinRate | OOS Sharpe |"
    )
    lines.append(
        "|:----:|----------|:---------:|:-----:|:---:|:------:|:-------:|:----------:|"
    )
    for i, (ind, ar, sp, mdd, cl, mw, _ir, oos_sp) in enumerate(ind_list):
        if sp == 0 and mdd == 0 and ar == 0:
            continue
        lines.append(
            f"| {i + 1} | {ind} | {ar:.2%} | {sp:.2f} | {mdd:.2%} | {cl:.2f} | {mw:.0%} | {oos_sp:.2f} |"
        )
    lines.append("")

    # Year-by-year for top/bottom industries
    lines.append("### Top-5 Industries: Year-by-Year\n")
    top5 = [x for x in ind_list if x[2] > -99][:5]  # best 5 by Sharpe
    if top5:
        all_yrs = sorted(
            set().union(*(per_industry[t[0]]["full"]["yr"].keys() for t in top5))
        )
        cols = " | ".join(all_yrs)
        lines.append(f"| Industry | AnnReturn | Sharpe | {cols} |")
        lines.append(
            f"|----------|:---------:|:-----:|{':|'.join('---' for _ in all_yrs)}:|"
        )
        for ind, ar, sp, mdd, cl, mw, _ir, oos_sp in top5:
            yr_strs = [
                f"{per_industry[ind]['full']['yr'].get(y, 0):.2%}" for y in all_yrs
            ]
            lines.append(f"| {ind} | {ar:.2%} | {sp:.2f} | {' | '.join(yr_strs)} |")
        lines.append("")

    # Worst industries
    lines.append("### Bottom-5 Industries: Year-by-Year\n")
    bottom5 = [x for x in ind_list if x[2] < 99][-5:]  # worst 5
    if bottom5:
        all_yrs = sorted(
            set().union(*(per_industry[t[0]]["full"]["yr"].keys() for t in bottom5))
        )
        cols = " | ".join(all_yrs)
        lines.append(f"| Industry | AnnReturn | Sharpe | {cols} |")
        lines.append(
            f"|----------|:---------:|:-----:|{':|'.join('---' for _ in all_yrs)}:|"
        )
        for ind, ar, sp, mdd, cl, mw, _ir, oos_sp in bottom5:
            yr_strs = [
                f"{per_industry[ind]['full']['yr'].get(y, 0):.2%}" for y in all_yrs
            ]
            lines.append(f"| {ind} | {ar:.2%} | {sp:.2f} | {' | '.join(yr_strs)} |")
        lines.append("")

    # ── Summary ──
    lines.append("## Summary\n")

    a = results["A: Pure ETF"]["full"]
    b = results["B: Industry reversal"]["full"]
    c = results["C: Industry momentum"]["full"]
    d = results["D: Cross reversal"]["full"]

    variants_by_ar = sorted(
        [("A (ETF)", a), ("B (ind rev)", b), ("C (ind mom)", c), ("D (cross rev)", d)],
        key=lambda x: x[1]["ar"],
        reverse=True,
    )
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

    lines.append("")
    baseline_ar = a["ar"]
    for label, r_ in [
        ("B (industry reversal)", b),
        ("C (industry momentum)", c),
        ("D (cross reversal)", d),
    ]:
        if r_["ar"] > baseline_ar:
            lines.append(
                f"- ✅ **{label} beats baseline**: AR {r_['ar']:.2%} vs {baseline_ar:.2%}"
            )
        else:
            lines.append(
                f"- ❌ **{label} underperforms baseline**: AR {r_['ar']:.2%} vs {baseline_ar:.2%}"
            )

    # Per-industry analysis
    lines.append("")
    lines.append("### Per-Industry Alpha to ETF Rotation\n")
    best_ind = sorted(ind_list, key=lambda x: x[1], reverse=True)[:3]
    worst_ind = sorted(ind_list, key=lambda x: x[1])[:3]
    lines.append(
        f"- **Top alpha industries**: {', '.join(f'{x[0]}({x[1]:.2%})' for x in best_ind)}"
    )
    lines.append(
        f"- **Worst alpha industries**: {', '.join(f'{x[0]}({x[1]:.2%})' for x in worst_ind)}"
    )

    best_ind_s = sorted(ind_list, key=lambda x: x[2], reverse=True)[:3]
    worst_ind_s = sorted(ind_list, key=lambda x: x[2])[:3]
    lines.append(
        f"- **Best risk-adjusted industries**: {', '.join(f'{x[0]}({x[2]:.2f})' for x in best_ind_s)}"
    )
    lines.append(
        f"- **Worst risk-adjusted industries**: {', '.join(f'{x[0]}({x[2]:.2f})' for x in worst_ind_s)}"
    )
    lines.append("")

    lines.append("### Conclusion\n")
    # Find best overall
    all_opts = [
        ("A (Pure ETF)", a),
        ("B (Industry reversal)", b),
        ("C (Industry momentum)", c),
        ("D (Cross reversal)", d),
    ]
    all_opts.sort(key=lambda x: x[1]["ar"], reverse=True)
    lines.append(
        f"**Best overall (AR)**: {all_opts[0][0]} — {all_opts[0][1]['ar']:.2%} AR, {all_opts[0][1]['sp']:.2f} Sharpe"
    )
    best_s = sorted(all_opts, key=lambda x: x[1]["sp"], reverse=True)
    lines.append(
        f"**Best risk-adjusted (Sharpe)**: {best_s[0][0]} — {best_s[0][1]['sp']:.2f} Sharpe, {best_s[0][1]['ar']:.2%} AR"
    )
    lines.append("")

    # Key findings
    lines.append("### Key Findings\n")
    # Does within-industry reversal beat cross-industry?
    if b["ar"] > d["ar"]:
        lines.append(
            f"- ✅ **Within-industry reversal beats cross-industry reversal**: {b['ar']:.2%} vs {d['ar']:.2%}"
        )
    else:
        lines.append(
            f"- ❌ **Cross-industry reversal beats within-industry**: {d['ar']:.2%} vs {b['ar']:.2%}"
        )
    # Does reversal beat momentum in stock selection?
    if b["ar"] > c["ar"]:
        lines.append(
            f"- ✅ **Reversal beats momentum in stock selection**: {b['ar']:.2%} vs {c['ar']:.2%}"
        )
    else:
        lines.append(
            f"- ❌ **Momentum beats reversal in stock selection**: {c['ar']:.2%} vs {b['ar']:.2%}"
        )
    # Does any stock variant beat pure ETF?
    stock_beats = [
        (n, r) for n, r in [("B", b), ("C", c), ("D", d)] if r["ar"] > a["ar"]
    ]
    if stock_beats:
        lines.append(
            f"- ✅ **Stock selection adds alpha to ETF rotation**: {', '.join(s[0] for s in stock_beats)} beat baseline"
        )
    else:
        lines.append(
            "- ❌ **Stock selection detracts from ETF rotation: all variants underperform baseline**"
        )

    lines.append("")
    lines.append("---\n*Generated by r8_industry_reversal.py*")

    return "\n".join(lines)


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

    # ── Pre-compute stock scores ──
    print("Pre-computing stock scores...")

    # B: within-industry reversal
    b_scores = within_industry_score(st_industry, ind_map, w=REV_W, use_reversal=True)

    # C: within-industry momentum
    c_scores = within_industry_score(st_industry, ind_map, w=REV_W, use_reversal=False)

    # D: cross-industry reversal (all HS300, no filter)
    all_stocks = st_c
    d_scores = cross_sectional_score(all_stocks, w=REV_W, use_reversal=True)

    print(f"  Scores: B={b_scores.shape}, C={c_scores.shape}, D={d_scores.shape}")

    # ── Run main variants ──
    variants = {
        "A: Pure ETF": {"scores": None, "stocks": False},
        "B: Industry reversal": {"scores": b_scores, "stocks": True},
        "C: Industry momentum": {"scores": c_scores, "stocks": True},
        "D: Cross reversal": {"scores": d_scores, "stocks": True},
    }

    results = {}
    for name, cfg in variants.items():
        r = backtest(
            etf_c,
            st_industry,
            i2s,
            hs_p,
            name,
            stock_score_df=cfg["scores"],
            use_stocks=cfg["stocks"],
        )
        results[name] = r
        print_result(r, name)

    # ── Per-industry contribution ──
    print("\n\nRunning per-industry contribution analysis...")
    per_industry = {}
    ind_industries = {}
    for ind in sorted(i2s.keys()):
        stocks = i2s[ind]
        if len(stocks) < MIN_I:
            continue
        ind_industries[ind] = stocks
        # Build a fake i2s with only this industry
        fake_i2s = {ind: stocks}
        # The score is within-industry reversal for this industry
        ind_panel = st_industry[list(stocks)]
        b_ind = within_industry_score(
            ind_panel, dict.fromkeys(stocks, ind), w=REV_W, use_reversal=True
        )
        r = backtest(
            etf_c,
            ind_panel,
            fake_i2s,
            hs_p,
            f"Only {ind}",
            stock_score_df=b_ind,
            use_stocks=True,
        )
        per_industry[ind] = r
        print(
            f"  {ind}: AR={r['full']['ar']:.2%} SP={r['full']['sp']:.2f} MDD={r['full']['mdd']:.2%}"
        )

    # ── Build report ──
    OUT.mkdir(parents=True, exist_ok=True)
    total_time = time.time() - t0

    # Build extra nav dict for any charting (not used in text report)
    extra_navs = {k: v["nav"] for k, v in per_industry.items()}

    report = build_report(results, "", list(i2s.keys()), per_industry, extra_navs)

    report_path = OUT / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved: {report_path}")

    # Saved structured result
    result_data = {}
    for name, r in results.items():
        result_data[name] = {
            k: v for k, v in r["full"].items() if k != "yr" and k != "yr_win"
        }
    for ind, r in per_industry.items():
        result_data[f"industry_{ind}"] = {
            k: v for k, v in r["full"].items() if k != "yr" and k != "yr_win"
        }

    (OUT / "result.json").write_text(
        json.dumps(result_data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print(report)
    print(f"\nTotal: {total_time:.0f}s")


if __name__ == "__main__":
    run()
