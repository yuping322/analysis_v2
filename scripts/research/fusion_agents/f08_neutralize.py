#!/usr/bin/env python3
"""
f08_neutralize.py — 风格中性化融合

对比 baseline(原始等权) vs 中性化等权 vs 中性化+IC加权。

中性化: 每日截面 WLS(log_market_cap) 取残差 → 截面 rank 标准化

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/f08_neutralize.py
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header, print_table, subheader
from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

START, END = "2024-01-01", "2026-06-01"
TRAIN_WIN, HOLD_WIN = 60, 21
MIN_STOCKS = 30

FACTOR_NAMES = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "corr_c10_only",
]


def compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    return -close.pct_change(window) / delta


def _metrics(ret: pd.Series) -> dict[str, float]:
    if len(ret) < 5:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "calmar": 0.0,
            "win_rate": 0.0,
        }
    ann_ret = float(ret.mean() * 252)
    ann_std = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / ann_std if ann_std > 1e-8 else 0.0
    cum = (1 + ret).cumprod()
    mdd = float(((cum - cum.cummax()) / cum.cummax()).min())
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-8 else 0.0
    win_rate = float((ret > 0).mean())
    return {
        "ann_ret": round(ann_ret, 4),
        "sharpe": round(sharpe, 4),
        "mdd": round(mdd, 4),
        "calmar": round(calmar, 4),
        "win_rate": round(win_rate, 4),
    }


def daily_cross_sectional_ic(
    factor: pd.DataFrame, returns: pd.DataFrame, min_stocks: int = 30
) -> pd.Series:
    common_dates = factor.index.intersection(returns.index)
    common_syms = factor.columns.intersection(returns.columns)
    vals = []
    for dt in common_dates:
        f = factor.loc[dt, common_syms].dropna()
        r = returns.loc[dt, common_syms]
        both = f.index.intersection(r.index)
        if len(both) < min_stocks:
            vals.append(np.nan)
        else:
            vals.append(float(f[both].corr(r[both], method="spearman")))
    return pd.Series(index=common_dates, data=vals)


def neutralize_panel(
    factor: pd.DataFrame,
    log_mcap: pd.DataFrame,
) -> pd.DataFrame:
    """每日截面 WLS(log_market_cap) 残差化。

    每日期望: y = factor, x = log_mcap, 权重 = 1 (OLS with log_mcap).
    用 WLS 残差 (实际 OLS, 因为 w=1).
    """
    common_idx = factor.index.intersection(log_mcap.index)
    common_syms = factor.columns.intersection(log_mcap.columns)
    result = factor.copy()
    for dt in common_idx:
        f = factor.loc[dt, common_syms].dropna()
        mc = log_mcap.loc[dt, common_syms]
        both = f.index.intersection(mc.index)
        if len(both) < MIN_STOCKS:
            result.loc[dt, common_syms] = np.nan
            continue
        y = f[both].values.astype(float)
        X = mc[both].values.astype(float)
        valid = np.isfinite(y) & np.isfinite(X)
        y = y[valid]
        X = X[valid]
        if len(y) < MIN_STOCKS:
            result.loc[dt, common_syms] = np.nan
            continue
        Xc = np.column_stack([np.ones_like(X), X])
        try:
            beta = np.linalg.lstsq(Xc, y, rcond=None)[0]
            resid = y - Xc @ beta
            result.loc[dt, both[valid]] = resid
        except np.linalg.LinAlgError:
            result.loc[dt, common_syms] = np.nan
    return result


def rank_standardize(panel: pd.DataFrame) -> pd.DataFrame:
    """截面 rank → [0,1] 标准化."""
    return panel.rank(axis=1, pct=True)


def rolling_portfolio(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    train_win: int = 60,
    hold_win: int = 21,
    method: str = "equal",
) -> pd.Series:
    common_idx = returns.index
    for p in factor_panels.values():
        common_idx = common_idx.intersection(p.index)
    common_syms = returns.columns
    for p in factor_panels.values():
        common_syms = common_syms.intersection(p.columns)
    if len(common_idx) < train_win + hold_win or len(common_syms) < 30:
        return pd.Series(dtype=float)

    all_dates = sorted(common_idx)
    pos_series = pd.Series(index=all_dates, dtype=float)

    ds = pd.Series(index=all_dates, data=all_dates)
    rebalance_dates = [g.iloc[0] for _, g in ds.groupby(ds.dt.to_period("M"))]

    for rb_date in rebalance_dates:
        rb_idx = all_dates.index(rb_date)
        if rb_idx < train_win:
            continue
        hold_end = min(rb_idx + hold_win, len(all_dates))
        if rb_idx >= hold_end:
            continue

        train_s = all_dates[rb_idx - train_win]
        train_e = all_dates[rb_idx - 1]

        if method == "ic_weight":
            ic_vals = {}
            for name, panel in factor_panels.items():
                f_train = panel.loc[train_s:train_e, common_syms]
                r_train = returns.loc[train_s:train_e, common_syms]
                ic_series = daily_cross_sectional_ic(f_train, r_train, min_stocks=30)
                ic_clean = ic_series.dropna()
                ic_vals[name] = float(ic_clean.mean()) if len(ic_clean) > 0 else 0.0
            pos_w = {k: max(v, 0.0) for k, v in ic_vals.items()}
            total = sum(pos_w.values())
            weights = (
                {k: v / total for k, v in pos_w.items()}
                if total > 1e-10
                else ({n: 1.0 / len(factor_panels) for n in factor_panels})
            )
        else:
            n = len(factor_panels)
            weights = dict.fromkeys(factor_panels, 1.0 / n)

        for i in range(rb_idx, hold_end):
            dt = all_dates[i]
            daily_ret = 0.0
            n_contrib = 0
            for name, panel in factor_panels.items():
                w = weights[name]
                if w <= 0:
                    continue
                f_row = panel.loc[dt, common_syms].dropna()
                r_row = returns.loc[dt, common_syms]
                both = f_row.index.intersection(r_row.index)
                if len(both) < 30:
                    continue
                n_long = max(len(both) // 5, 1)
                top = f_row[both].sort_values(ascending=False).index[:n_long]
                daily_ret += w * float(r_row[top].mean())
                n_contrib += 1
            if n_contrib > 0:
                pos_series.loc[dt] = daily_ret

    return pos_series.dropna()


def compute_corr_with_benchmark(
    ret: pd.Series,
    bench_ret: pd.Series,
) -> float:
    both = ret.index.intersection(bench_ret.index)
    if len(both) < 10:
        return 0.0
    return float(ret[both].corr(bench_ret[both]))


def main():
    t0 = time.time()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    header("风格中性化融合 — f08_neutralize")

    # 1. Load 8 factors
    subheader("加载因子数据")
    cache = FactorCache()
    panels = {}
    for name in FACTOR_NAMES:
        p = cache.get(name, START, END)
        if p is None or p.empty:
            logger.warning("因子 %s 为空, 跳过", name)
            continue
        panels[name] = p
        print(f"  {name}: {p.shape}")

    # 2. Load close, compute STR + returns
    subheader("加载行情 + 算 STR + 日收益")
    mkt = cache.load_market_panel(START, END, columns=["close"])
    close = mkt.get("close")
    if close is None or close.empty:
        print("  ERROR: 无行情数据")
        return

    str_panel = compute_str(close, window=5, delta=1.0)
    panels["STR(5d)"] = str_panel
    print(f"  STR(5d): {str_panel.shape}")

    returns = close.pct_change().shift(-1)
    print(f"  returns: {returns.shape}")

    # 3. Load industry + market_cap (for neutralization)
    subheader("加载行业 + 市值数据")
    industry = cache.load_meta_panel("industry")
    if isinstance(industry, pd.DataFrame) and not industry.empty:
        industry = industry[["symbol", "industry_l1"]].copy()
        industry["symbol"] = industry["symbol"].str.lower()
        print(
            f"  industry: {len(industry)} symbols, "
            f"{industry['industry_l1'].nunique()} industries"
        )
    else:
        industry = None
        print("  WARNING: 无行业数据, 中性化仅用市值")

    # Load market_cap from stock_valuation
    val = cache.load_meta_panel("stock_valuation", start=START, end=END)
    if isinstance(val, dict) and val:
        print(f"  stock_valuation: {len(val)} dates loaded")
        market_cap = {}
        for dt_str, df in val.items():
            df = df.copy()
            df["symbol"] = df["symbol"].str.lower()
            market_cap[dt_str] = df[["symbol", "market_cap", "circulating_market_cap"]]
        has_mcap = True
    else:
        market_cap = {}
        has_mcap = False
        print("  WARNING: 无市值数据, 用 rank 残差近似中性化")

    # 4. Align all panels
    subheader("对齐面板")
    common_syms = returns.columns
    for p in panels.values():
        common_syms = common_syms.intersection(p.columns)
    for name in list(panels.keys()):
        panels[name] = panels[name][common_syms]

    common_idx = returns.index
    for p in panels.values():
        common_idx = common_idx.intersection(p.index)
    for name in list(panels.keys()):
        panels[name] = panels[name].loc[common_idx]
    returns = returns.loc[common_idx]
    print(f"  交易日: {len(common_idx)}, 股票数: {len(common_syms)}")

    # Restrict to industry-known stocks if industry is available
    if industry is not None:
        ind_syms = set(industry["symbol"].unique())
        common_syms_list = [s for s in common_syms if s in ind_syms]
        if len(common_syms_list) < MIN_STOCKS:
            print("  WARNING: industry 覆盖不足, 跳过行业过滤")
        else:
            common_syms = common_syms.intersection(common_syms_list)
            for name in list(panels.keys()):
                panels[name] = panels[name][common_syms]
            returns = returns[common_syms]
            print(f"  过滤后 (行业已知): {len(common_syms)} 股票")

    # 5. Build log_mcap panel aligned to trading dates
    subheader("构建 log_mcap 面板")
    log_mcap = pd.DataFrame(np.nan, index=common_idx, columns=common_syms)
    if has_mcap and market_cap:
        for dt_str, df in market_cap.items():
            dt = pd.to_datetime(dt_str)
            if dt not in common_idx:
                continue
            df = df.set_index("symbol")
            syms_in = df.index.intersection(common_syms)
            mcap = df.loc[syms_in, "market_cap"].astype(float)
            mcap = mcap[mcap > 0]
            if len(mcap) > 10:
                log_mcap.loc[dt, mcap.index] = np.log(mcap)

        # Forward-fill log_mcap (max 5 days)
        log_mcap = log_mcap.ffill(limit=5)
        valid_dates = log_mcap.dropna(how="all").index
        n_valid = len(valid_dates)
        print(f"  log_mcap: {n_valid}/{len(common_idx)} 天有数据")
    else:
        print("  无市值数据, 用 rank 残差作为近似中性化")

    # 6. Neutralize each factor
    subheader("中性化处理")
    neutral_panels = {}
    for name, panel in panels.items():
        if has_mcap:
            neu = neutralize_panel(panel, log_mcap)
        else:
            # 简易: rank 残差 = rank - mean(rank)
            neu = panel.rank(axis=1, pct=True).subtract(
                panel.rank(axis=1, pct=True).mean(axis=1), axis=0
            )
        neu_rk = rank_standardize(neu)
        neutral_panels[name] = neu_rk
        orig_rk = rank_standardize(panel)
        panels[name] = orig_rk
        corr_before_after = (
            panel.stack().corr(neu.stack())
            if (panel.notna().sum().sum() > 0 and neu.notna().sum().sum() > 0)
            else 0.0
        )
        print(f"  {name}: 中性化前后相关系数 = {corr_before_after:.4f}")

    # 7. Rolling backtest
    subheader("滚动回测 (Train=60d, Hold=21d)")

    eq_ret = rolling_portfolio(panels, returns, TRAIN_WIN, HOLD_WIN, method="equal")
    print(f"  Baseline(原始等权): {len(eq_ret)} 个交易日")

    neu_eq_ret = rolling_portfolio(
        neutral_panels, returns, TRAIN_WIN, HOLD_WIN, method="equal"
    )
    print(f"  中性化+等权:        {len(neu_eq_ret)} 个交易日")

    neu_ic_ret = rolling_portfolio(
        neutral_panels, returns, TRAIN_WIN, HOLD_WIN, method="ic_weight"
    )
    print(f"  中性化+IC加权:      {len(neu_ic_ret)} 个交易日")

    if eq_ret.empty and neu_eq_ret.empty:
        print("  ERROR: 回测结果均为空")
        return

    # 8. Metrics
    eq_m = _metrics(eq_ret)
    neu_eq_m = _metrics(neu_eq_ret)
    neu_ic_m = _metrics(neu_ic_ret)

    # 9. Correlation with benchmark (equal-weight market)
    bench = returns.mean(axis=1)
    eq_corr = compute_corr_with_benchmark(eq_ret, bench)
    neu_eq_corr = compute_corr_with_benchmark(neu_eq_ret, bench)
    neu_ic_corr = compute_corr_with_benchmark(neu_ic_ret, bench)

    results_df = pd.DataFrame(
        {
            "指标": [
                "年化收益",
                "夏普比",
                "最大回撤",
                "卡玛比",
                "胜率",
                "与市场相关性",
            ],
            "Baseline(原始等权)": [
                f"{eq_m['ann_ret'] * 100:.2f}%",
                f"{eq_m['sharpe']:.3f}",
                f"{eq_m['mdd'] * 100:.2f}%",
                f"{eq_m['calmar']:.3f}",
                f"{eq_m['win_rate'] * 100:.1f}%",
                f"{eq_corr:.4f}",
            ],
            "中性化+等权": [
                f"{neu_eq_m['ann_ret'] * 100:.2f}%",
                f"{neu_eq_m['sharpe']:.3f}",
                f"{neu_eq_m['mdd'] * 100:.2f}%",
                f"{neu_eq_m['calmar']:.3f}",
                f"{neu_eq_m['win_rate'] * 100:.1f}%",
                f"{neu_eq_corr:.4f}",
            ],
            "中性化+IC加权": [
                f"{neu_ic_m['ann_ret'] * 100:.2f}%",
                f"{neu_ic_m['sharpe']:.3f}",
                f"{neu_ic_m['mdd'] * 100:.2f}%",
                f"{neu_ic_m['calmar']:.3f}",
                f"{neu_ic_m['win_rate'] * 100:.1f}%",
                f"{neu_ic_corr:.4f}",
            ],
        }
    )
    print_table(results_df, "三策略绩效对比")

    # 10. IC comparison: raw vs neutralized
    subheader("IC 对比 (全区间平均)")

    eval_engine = FactorEval()
    ic_comparison = []
    for name in list(panels.keys()):
        raw_ic = eval_engine.ic(panels[name], returns, min_stocks=MIN_STOCKS)
        neu_ic = eval_engine.ic(neutral_panels[name], returns, min_stocks=MIN_STOCKS)
        raw_mean = float(raw_ic.dropna().mean()) if len(raw_ic.dropna()) > 0 else 0.0
        neu_mean = float(neu_ic.dropna().mean()) if len(neu_ic.dropna()) > 0 else 0.0
        ic_comparison.append(
            {
                "因子": name,
                "原始IC": f"{raw_mean:.4f}",
                "中性化IC": f"{neu_mean:.4f}",
                "变化": f"{neu_mean - raw_mean:+.4f}",
            }
        )
    ic_df = pd.DataFrame(ic_comparison)
    print_table(ic_df, "因子 IC 变化")

    # 11. Correlation analysis
    subheader("与市场基准的相关性")

    corr_df = pd.DataFrame(
        {
            "策略": ["Baseline(原始等权)", "中性化+等权", "中性化+IC加权"],
            "与市场相关性": [
                f"{eq_corr:.4f}",
                f"{neu_eq_corr:.4f}",
                f"{neu_ic_corr:.4f}",
            ],
        }
    )
    print_table(corr_df, "风格暴露分析")

    corr_reduced = neu_eq_corr < eq_corr
    sharpe_improved = neu_eq_m["sharpe"] > eq_m["sharpe"]

    # 12. Save results
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = CACHE_DIR / "temp" / "research" / "fusion_agents" / f"f08_neutralize_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "method": "风格中性化融合",
        "start": START,
        "end": END,
        "factors": [*FACTOR_NAMES, "STR(5d)"],
        "neutralization": "WLS(log_market_cap) + rank_standardize",
        "has_industry_data": industry is not None,
        "has_market_cap_data": has_mcap,
        "baseline": eq_m,
        "neutralized_equal": neu_eq_m,
        "neutralized_ic_weighted": neu_ic_m,
        "correlation_with_market": {
            "baseline": round(eq_corr, 4),
            "neutralized_equal": round(neu_eq_corr, 4),
            "neutralized_ic_weighted": round(neu_ic_corr, 4),
        },
        "ic_comparison": ic_comparison,
        "improvement_neutralized_equal": {
            "sharpe": round(neu_eq_m["sharpe"] - eq_m["sharpe"], 4),
            "ann_ret": round(neu_eq_m["ann_ret"] - eq_m["ann_ret"], 4),
            "calmar": round(neu_eq_m["calmar"] - eq_m["calmar"], 4),
            "correlation_reduction": round(eq_corr - neu_eq_corr, 4),
        },
        "improvement_neutralized_ic": {
            "sharpe": round(neu_ic_m["sharpe"] - eq_m["sharpe"], 4),
            "ann_ret": round(neu_ic_m["ann_ret"] - eq_m["ann_ret"], 4),
            "calmar": round(neu_ic_m["calmar"] - eq_m["calmar"], 4),
            "correlation_reduction": round(eq_corr - neu_ic_corr, 4),
        },
        "conclusions": {
            "correlation_reduced": corr_reduced,
            "sharpe_improved_neutralized_equal": sharpe_improved,
            "summarization": (
                f"中性化{'降低' if corr_reduced else '未降低'}与市场相关性 "
                f"(从 {eq_corr:.4f} 到 {neu_eq_corr:.4f}), "
                f"Sharpe {'提升' if sharpe_improved else '未提升'} "
                f"(从 {eq_m['sharpe']:.3f} 到 {neu_eq_m['sharpe']:.3f})"
            ),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    result_path = out_dir / "result.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存: {result_path}")
    print(f"耗时: {time.time() - t0:.1f}s")
    print(
        f"\n结论: 中性化{'降低' if corr_reduced else '未降低'}与市场相关性 "
        f"(Δ={result['improvement_neutralized_equal']['correlation_reduction']:+.4f}), "
        f"Sharpe {'提升' if sharpe_improved else '未提升'} "
        f"(Δ={result['improvement_neutralized_equal']['sharpe']:+.3f})"
    )


if __name__ == "__main__":
    main()
