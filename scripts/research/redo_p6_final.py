#!/usr/bin/env python3
"""
三部曲: P6 表达式引擎版 + 正确千三成本(只扣做多端) + yoy_eps_q 混合策略

Part 1: P6 表达式引擎版 + 正确成本（做多端收千三，做空端不收）
Part 2: P6 + yoy_eps_q 混合策略（P6_40d, YoyOnly, Hybrid）
Part 3: 最终对比表

输出: data_cache/temp/research/redo_p6_final/
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis_v2.core import FactorCache
from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

START = "2018-01-01"
END = "2025-12-31"
OUT_DIR = Path("data_cache") / "temp" / "research" / "redo_p6_final"
COST_RATES = [0.0, 0.001, 0.002, 0.003]

P6_EXPRESSIONS = [
    "rank(-1 * power(ts_std(close, 20), 2))",
    "rank(-1 * power(ts_std(volume, 20), 2))",
    "rank(-1 * ts_mean(volume / sma(volume, 20), 20))",
    "-1 * rank(ts_std(rank(close), 15))",
]
P6_WEIGHTS = [0.30, 0.25, 0.25, 0.20]


def load_data():
    cache = FactorCache()
    print("Loading market panel 2018-2025 ...")
    mp = cache.load_market_panel(START, END)
    close = mp["close"]
    volume = mp["volume"]
    print(f"  close: {close.shape}, volume: {volume.shape}")

    print("Loading yoy_eps_q ...")
    yoy = cache.get("yoy_eps_q", START, END)
    if yoy.empty:
        yoy = cache.get("yoy_eps", START, END)
    print(f"  yoy_eps_q: {yoy.shape}")

    returns = close.pct_change(fill_method=None)
    print(f"  returns: {returns.shape}")

    return close, volume, returns, yoy


def build_panel_df(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    panel = pd.DataFrame(
        {
            "close": close.stack().reorder_levels(["date", "symbol"]).sort_index(),
            "volume": volume.stack().reorder_levels(["date", "symbol"]).sort_index(),
        }
    )
    return panel.dropna(how="all")


def compute_p6_factors(close: pd.DataFrame, volume: pd.DataFrame) -> list[pd.DataFrame]:
    panel = build_panel_df(close, volume)
    adv20 = volume.rolling(20, min_periods=5).mean()
    adv20_stacked = adv20.stack().reorder_levels(["date", "symbol"]).sort_index()
    raw_columns = {"adv20": adv20_stacked}

    results = []
    names = ["p1_close_var", "p2_vol_var", "p3_turnover", "p4_close_rank_std"]
    for i, (name, expr) in enumerate(zip(names, P6_EXPRESSIONS, strict=True)):
        print(f"  Computing {name} ...")
        try:
            s = evaluate_panel_expression(expr, panel, raw_columns=raw_columns)
            if s.isna().all():
                msg = "all NaN"
                raise ValueError(msg)
        except Exception as e:
            print(f"    expression failed ({e}), falling back to manual ...")
            s = _manual_compute(i, close, volume, adv20)
        panel_df = s.unstack().sort_index()
        panel_df = panel_df[sorted(panel_df.columns)]
        results.append(panel_df)
        print(f"    -> {panel_df.shape}, NaN%={panel_df.isna().mean().mean():.1%}")

    return results


def _manual_compute(
    idx: int, close: pd.DataFrame, volume: pd.DataFrame, adv20: pd.DataFrame
) -> pd.Series:
    if idx == 0:
        raw = -close.rolling(20, min_periods=5).var()
    elif idx == 1:
        raw = -volume.rolling(20, min_periods=5).var()
    elif idx == 2:
        ratio = volume / adv20.replace(0, np.nan)
        raw = -ratio.rolling(20, min_periods=5).mean()
    elif idx == 3:
        rank_pct = close.rank(axis=1, pct=True)
        raw = -rank_pct.mul(100).rolling(15, min_periods=5).std()
    else:
        raw = close * np.nan
    raw = raw.replace([np.inf, -np.inf], np.nan)
    ranked = raw.rank(axis=1, pct=True)
    return ranked.stack().reorder_levels(["date", "symbol"]).sort_index()


def ls_portfolio_with_cost(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    rebal_period: int = 20,
    top_n: int = 30,
    cost_rate: float = 0.0,
) -> pd.Series:
    """
    Long-short portfolio. Cost only on long side: each rebalance day,
    we buy top_n stocks → cost = cost_rate * 1.0 (full notional turnover on long side).
    Short side: no cost.
    """
    common_symbols = factor.columns.intersection(returns.columns)
    common_dates = factor.index.intersection(returns.index)
    factor = factor.loc[common_dates, common_symbols]
    ret = returns.loc[common_dates, common_symbols]

    daily_ret = pd.Series(0.0, index=factor.index)
    rebal_dates = factor.index[::rebal_period]

    for rd in rebal_dates:
        if rd not in factor.index:
            continue
        idx = factor.index.get_loc(rd)
        next_idx = min(idx + rebal_period, len(factor))

        row = factor.loc[rd].dropna()
        if len(row) < top_n * 2 + 10:
            continue

        sorted_vals = row.sort_values()
        long_stocks = sorted_vals.index[-top_n:]
        short_stocks = sorted_vals.index[:top_n]

        long_pos = pd.Series(0.0, index=common_symbols)
        short_pos = pd.Series(0.0, index=common_symbols)
        long_pos[long_stocks] = 1.0 / top_n
        short_pos[short_stocks] = -1.0 / top_n

        for di in range(idx, next_idx):
            if di >= len(factor):
                break
            dt = factor.index[di]
            if dt not in ret.index:
                continue
            long_ret = (long_pos * ret.loc[dt]).sum()
            short_ret = (short_pos * ret.loc[dt]).sum()

            # Cost only on rebalance day, long side only
            cost_adj = 0.0
            if di == idx and cost_rate > 0:
                cost_adj = cost_rate * 1.0  # buy top_n with full notional

            daily_ret.loc[dt] = long_ret + short_ret - cost_adj

    return daily_ret


def compute_metrics(returns: pd.Series) -> dict:
    ret_clean = returns.dropna()
    if len(ret_clean) < 10:
        return {
            "ann_ret": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "calmar": 0.0,
            "win_rate": 0.0,
        }
    cum = (1 + ret_clean).cumprod()
    n_years = len(ret_clean) / 252
    ann_ret = (
        float(cum.iloc[-1] ** (1 / n_years) - 1)
        if n_years > 0 and cum.iloc[-1] > 0
        else 0.0
    )
    ann_vol = float(ret_clean.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    dd = cum / cum.cummax() - 1
    mdd = float(dd.min())
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0.0
    win_rate = float((ret_clean > 0).mean())
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "calmar": calmar,
        "win_rate": win_rate,
    }


def yearly_metrics(returns: pd.Series) -> dict[str, dict]:
    years = {}
    for y in range(2018, 2026):
        yr = returns[returns.index.year == y]
        if len(yr) > 30:
            years[str(y)] = compute_metrics(yr)
    return years


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    close, volume, returns, yoy = load_data()

    # ============================================================
    # Part 1: P6 expression engine + correct cost
    # ============================================================
    print("\n" + "=" * 60)
    print("Part 1: P6 Expression Engine + Correct Cost")
    print("=" * 60)

    p6_raw = compute_p6_factors(close, volume)

    # Align all factors
    common_dates = pd.to_datetime(
        sorted(set.intersection(*(set(f.index) for f in [yoy, *p6_raw])))
    )
    common_symbols = sorted(
        set.intersection(*(set(f.columns) for f in [yoy, *p6_raw, returns]))
    )
    print(
        f"\nCommon alignment: {len(common_dates)} dates x {len(common_symbols)} stocks"
    )

    p6_a = [f.loc[common_dates, common_symbols] for f in p6_raw]
    yoy_a = yoy.loc[common_dates, common_symbols]
    ret_a = returns.loc[common_dates, common_symbols]

    # Build P6 composite
    p6_20d = pd.DataFrame(0.0, index=common_dates, columns=common_symbols)
    p6_40d = pd.DataFrame(0.0, index=common_dates, columns=common_symbols)
    for p, w in zip(p6_a, P6_WEIGHTS, strict=True):
        p6_20d += p * w
        p6_40d += p * w

    # Run P6_20d backtest with correct cost (long-only cost)
    print("\n[Part 1] Running P6_20d backtest with correct long-only cost ...")
    p6_20d_results = {}
    for cost in COST_RATES:
        r = ls_portfolio_with_cost(p6_20d, ret_a, rebal_period=20, cost_rate=cost)
        p6_20d_results[cost] = r
        m = compute_metrics(r)
        print(
            f"  cost={cost:.1%}: sharpe={m['sharpe']:.4f}, ann_ret={m['ann_ret']:.2%}"
        )

    print("\n[Part 1] Running P6_40d backtest with correct long-only cost ...")
    p6_40d_results = {}
    for cost in COST_RATES:
        r = ls_portfolio_with_cost(p6_40d, ret_a, rebal_period=40, cost_rate=cost)
        p6_40d_results[cost] = r
        m = compute_metrics(r)
        print(
            f"  cost={cost:.1%}: sharpe={m['sharpe']:.4f}, ann_ret={m['ann_ret']:.2%}"
        )

    # ============================================================
    # Part 2: P6 + yoy_eps_q hybrid
    # ============================================================
    print("\n" + "=" * 60)
    print("Part 2: P6 + yoy_eps_q Hybrid Strategies")
    print("=" * 60)

    # YoyOnly: single factor, 20d rebalance
    print("\nRunning YoyOnly (20d) ...")
    yoy_results = {}
    for cost in COST_RATES:
        r = ls_portfolio_with_cost(yoy_a, ret_a, rebal_period=20, cost_rate=cost)
        yoy_results[cost] = r
        m = compute_metrics(r)
        print(
            f"  cost={cost:.1%}: sharpe={m['sharpe']:.4f}, ann_ret={m['ann_ret']:.2%}"
        )

    # Hybrid: 0.7*P6_40d + 0.3*yoy_eps_q, 40d rebalance
    print("\nRunning Hybrid (0.7*P6_40d + 0.3*yoy, 40d) ...")
    hybrid_raw = p6_40d * 0.7 + yoy_a * 0.3
    hybrid_results = {}
    for cost in COST_RATES:
        r = ls_portfolio_with_cost(hybrid_raw, ret_a, rebal_period=40, cost_rate=cost)
        hybrid_results[cost] = r
        m = compute_metrics(r)
        print(
            f"  cost={cost:.1%}: sharpe={m['sharpe']:.4f}, ann_ret={m['ann_ret']:.2%}"
        )

    # Market benchmark (equal weight)
    print("\nRunning EW benchmark ...")
    ew_signal = pd.DataFrame(
        1.0 / len(common_symbols), index=common_dates, columns=common_symbols
    )
    ew_ret = ls_portfolio_with_cost(ew_signal, ret_a, rebal_period=20, cost_rate=0.0)

    # ============================================================
    # Part 3: Final comparison table
    # ============================================================
    print("\n" + "=" * 60)
    print("Part 3: Final Comparison Table")
    print("=" * 60)

    strategies = {
        "P6_20d": p6_20d_results,
        "P6_40d": p6_40d_results,
        "YoyOnly": yoy_results,
        "Hybrid": hybrid_results,
    }

    # Build report
    lines = []
    lines.append(
        "# P6 最终回测 — 表达式引擎 + 正确千三成本(只扣做多端) + yoy_eps_q 混合策略"
    )
    lines.append("")
    lines.append(f"- 数据范围: {START} → {END}")
    lines.append(f"- 股票池: {len(common_symbols)} 只 (P6 + yoy_eps_q + returns 交集)")
    lines.append(f"- 交易日: {len(common_dates)}")
    lines.append("")
    lines.append("## 策略定义")
    lines.append("")
    lines.append("| 策略 | 因子 | 权重 | 调仓周期 | 说明 |")
    lines.append("|------|------|------|---------|------|")
    lines.append(
        "| P6_20d | p1~p4 表达式引擎 | [0.30, 0.25, 0.25, 0.20] | 20d | 原始 P6 |"
    )
    lines.append(
        "| P6_40d | p1~p4 表达式引擎 | [0.30, 0.25, 0.25, 0.20] | 40d | 低频 P6 |"
    )
    lines.append("| YoyOnly | yoy_eps_q | 1.0 | 20d | 单因子 |")
    lines.append("| Hybrid | 0.7×P6_40d + 0.3×yoy | — | 40d | 混合 |")
    lines.append("| 市场等权 | — | 等权 | — | 基准 |")
    lines.append("")
    lines.append("### 交易成本约定")
    lines.append("")
    lines.append(
        "- **做多端**: 调仓日买入金额 × cost_rate（千三成本 = 买入金额 × 0.3%）"
    )
    lines.append("- **做空端**: 不收成本（A股融券卖出限制下不计）")
    lines.append("- 持仓权重: top-30 做多 / bottom-30 做空, 等权")
    lines.append("")

    # Table: All strategies comparison
    lines.append("## 最终对比表")
    lines.append("")
    lines.append("| 策略 | 年化收益 | Sharpe(无成本) | Sharpe(千三) | MDD |")
    lines.append("|:---|:---:|:---:|:---:|:---:|")

    m_ew = compute_metrics(ew_ret)
    for sname in ["P6_20d", "P6_40d", "YoyOnly", "Hybrid"]:
        rdict = strategies[sname]
        r_nocost = rdict[0.0]
        r_cost3 = rdict[0.003]
        m = compute_metrics(r_nocost)
        m3 = compute_metrics(r_cost3)
        ann_ret_str = f"{m['ann_ret']:.2%}"
        sh_nc = f"{m['sharpe']:.3f}"
        sh_c3 = f"{m3['sharpe']:.3f}"
        mdd_str = f"{m['mdd']:.2%}"
        lines.append(f"| {sname} | {ann_ret_str} | {sh_nc} | {sh_c3} | {mdd_str} |")

    # EW
    lines.append(
        f"| 市场等权 | {m_ew['ann_ret']:.2%} | {m_ew['sharpe']:.3f} | — | {m_ew['mdd']:.2%} |"
    )

    lines.append("")
    lines.append("## 逐年 Sharpe 对比（千三成本）")
    lines.append("")
    years_list = [str(y) for y in range(2018, 2026)]
    lines.append("| 策略 | " + " | ".join(years_list) + " |")
    lines.append("|:---|" + ":---|" * len(years_list))

    for sname in ["P6_20d", "P6_40d", "YoyOnly", "Hybrid"]:
        r = strategies[sname][0.003]
        yr_sharpes = yearly_metrics(r)
        vals = []
        for y in years_list:
            if y in yr_sharpes:
                vals.append(f"{yr_sharpes[y]['sharpe']:.3f}")
            else:
                vals.append("N/A")
        lines.append(f"| {sname} | {' | '.join(vals)} |")

    lines.append("")
    lines.append("## 逐年年化收益（千三成本）")
    lines.append("")
    lines.append("| 策略 | " + " | ".join(years_list) + " |")
    lines.append("|:---|" + ":---|" * len(years_list))

    for sname in ["P6_20d", "P6_40d", "YoyOnly", "Hybrid"]:
        r = strategies[sname][0.003]
        yr_m = yearly_metrics(r)
        vals = []
        for y in years_list:
            if y in yr_m:
                vals.append(f"{yr_m[y]['ann_ret']:.2%}")
            else:
                vals.append("N/A")
        lines.append(f"| {sname} | {' | '.join(vals)} |")

    lines.append("")
    lines.append("## 交易成本对 Sharpe 的影响")
    lines.append("")
    lines.append("| 成本 | P6_20d | P6_40d | YoyOnly | Hybrid |")
    lines.append("|:---:|:---:|:---:|:---:|:---:|")

    for cost in COST_RATES:
        vals = []
        for sname in ["P6_20d", "P6_40d", "YoyOnly", "Hybrid"]:
            r = strategies[sname][cost]
            m = compute_metrics(r)
            vals.append(f"{m['sharpe']:.4f}")
        cost_label = "无成本" if cost == 0 else f"千{cost * 1000:.0f}"
        lines.append(f"| {cost_label} | {' | '.join(vals)} |")

    lines.append("")
    lines.append("## P6 因子表达式")
    lines.append("")
    lines.append("| 因子 | 表达式 | 权重 |")
    lines.append("|------|--------|------|")
    for expr, w in zip(P6_EXPRESSIONS, P6_WEIGHTS, strict=True):
        lines.append(f"| p | `{expr}` | {w} |")
    lines.append("")
    lines.append("### 因子计算方式")
    lines.append("")
    lines.append("- 优先使用 `evaluate_panel_expression`（表达式引擎）")
    lines.append("- 如果表达式引擎失败 → fallback 到 pandas 手动计算")
    lines.append("")

    report_path = OUT_DIR / "report.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"\nReport: {report_path}")

    # Result JSON
    result_json = {
        "n_symbols": len(common_symbols),
        "n_dates": len(common_dates),
        "strategies": {},
    }
    for sname in ["P6_20d", "P6_40d", "YoyOnly", "Hybrid"]:
        rdict = strategies[sname]
        for cost, ret in rdict.items():
            key = f"{sname}_cost{cost:.0%}" if cost > 0 else f"{sname}_nocost"
            m = compute_metrics(ret)
            result_json["strategies"][key] = {
                "ann_ret": round(m["ann_ret"], 6),
                "ann_vol": round(m["ann_vol"], 6),
                "sharpe": round(m["sharpe"], 6),
                "mdd": round(m["mdd"], 6),
                "calmar": round(m["calmar"], 6),
                "win_rate": round(m["win_rate"], 6),
                "cost": cost,
            }
            # Yearly
            result_json["strategies"][key]["yearly"] = {}
            for y, ym in yearly_metrics(ret).items():
                result_json["strategies"][key]["yearly"][y] = {
                    "sharpe": round(ym["sharpe"], 6),
                    "ann_ret": round(ym["ann_ret"], 6),
                }

    m_ew = compute_metrics(ew_ret)
    result_json["strategies"]["EW_Benchmark"] = {
        "ann_ret": round(m_ew["ann_ret"], 6),
        "ann_vol": round(m_ew["ann_vol"], 6),
        "sharpe": round(m_ew["sharpe"], 6),
        "mdd": round(m_ew["mdd"], 6),
    }

    json_path = OUT_DIR / "result.json"
    json_path.write_text(json.dumps(result_json, indent=2, default=str) + "\n")
    print(f"JSON:   {json_path}")

    print("\nDONE")


if __name__ == "__main__":
    main()
