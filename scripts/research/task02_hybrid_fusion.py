#!/usr/bin/env python3
"""task02: 混合融合 — ML 选因子(liquidity_amihud) + Fusion RiskParity 逆波动率加权.

方案A: ML_S3_LiqOnly — 单因子 liquidity_amihud, 对照
方案B: RiskParity — 8因子逆波动率加权, 对照
方案C: 混合融合 — 先过 liquidity_amihud 筛选(保留 rank>0.5 的股票), 再逆波动率加权

每年1个 walk-forward 窗口(2018-2025), 每年初重新算权重.
对Fusion_RiskParity的逆波动率权重, 每年开头上一年全年的vol算.

输出: data_cache/temp/research/task02_hybrid_fusion/report.md
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CACHE_DIR

START = "2018-01-01"
END = "2025-12-31"

# 8核心因子（去掉不可用的 money_flow_20）
FACTORS_8 = [
    "liquidity_amihud",
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "corr_c10_only",
]

OUTPUT_DIR = CACHE_DIR / "temp" / "research" / "task02_hybrid_fusion"


# ── 数据加载 ──


def load_data(cache: FactorCache):
    """加载因子面板、行情面板, 不强制全局对齐(各方案自己处理)."""
    print("  loading factor panels ...")
    factor_panels = {}
    for f in FACTORS_8:
        fp = cache.get(f, START, END)
        if fp is not None and not fp.empty:
            factor_panels[f] = fp
            print(f"    {f}: {fp.shape}")
        else:
            print(f"    {f}: empty, skipping")

    print("  loading market panel ...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    # 前向收益: 今日信号 → 明日收益
    returns = close.pct_change(fill_method=None).shift(-1)

    # 只对齐行情日期, 各方案按需选因子
    market_dates = sorted(set(close.index) & set(returns.index))
    market_dates = [d for d in market_dates if d in close.index]

    print(
        f"  market dates: {market_dates[0].strftime('%Y-%m-%d')} → {market_dates[-1].strftime('%Y-%m-%d')} ({len(market_dates)} days)"
    )
    print(f"  stocks: {close.shape[1]}")
    return factor_panels, close, returns, market_dates


# ── 截面收益计算 ──


def cross_sectional_returns(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """每日截面: 多 top-50 空 bottom-50, 等权.

    使用前向收益: 今日信号 → 明日收益.
    """
    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]

    out = pd.Series(index=common_dates, dtype=float)
    f_vals = f.values
    r_vals = r.values
    for i in range(len(common_dates)):
        f_t = f_vals[i]
        r_t = r_vals[i]
        mask = np.isfinite(f_t) & np.isfinite(r_t)
        if mask.sum() < 100:
            continue
        order = np.argsort(f_t[mask])
        idx_all = np.where(mask)[0]
        long_idx = idx_all[order[-50:]]
        short_idx = idx_all[order[:50]]
        out.iloc[i] = float(r_t[long_idx].mean() - r_t[short_idx].mean())
    return out.dropna()


# ── 方案A: liquidity_amihud 单因子 ──


def scheme_a_liquidity_only(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    close: pd.DataFrame,
    eval_engine: FactorEval,
) -> tuple[pd.Series, dict]:
    """单因子 liquidity_amihud, 每日截面多空."""
    liq = factor_panels["liquidity_amihud"]
    pnl = cross_sectional_returns(liq, returns)
    metrics = compute_metrics(pnl, eval_engine, liq, returns)
    return pnl, metrics


# ── 方案B: RiskParity 逆波动率 ──


def _factor_ls_returns(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """单因子每日 top-50 多空收益."""
    return cross_sectional_returns(factor, returns)


def _inv_vol_weights(
    ls_returns: dict[str, pd.Series], factors: list[str]
) -> dict[str, float]:
    """逆波动率权重: w_i = (1/vol_i) / sum(1/vol_j)."""
    vols = {}
    for f in factors:
        ls = ls_returns.get(f)
        if ls is not None and len(ls) > 20:
            vol = ls.std()
            if vol > 1e-10:
                vols[f] = 1.0 / vol
    total_inv = sum(vols.values())
    return {f: v / total_inv for f, v in vols.items()}


def scheme_b_risk_parity(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    close: pd.DataFrame,
    all_dates: list[pd.Timestamp],
    eval_engine: FactorEval,
) -> tuple[pd.Series, dict]:
    """8因子逆波动率加权, 每年初用上年全年vol重算权重."""
    factors = [f for f in FACTORS_8 if f in factor_panels]
    print(f"  B: {len(factors)} factors")

    # 计算每因子的日 LS 收益
    ls_by_factor = {}
    for f in factors:
        ls_by_factor[f] = _factor_ls_returns(factor_panels[f], returns)

    ls_df = pd.DataFrame(ls_by_factor)

    # 按年划分 walk-forward: 2019-2025 (每年用上年全年数据算vol)
    years = sorted(set(d.year for d in all_dates))
    # 第一年(2018)作为 initial train
    train_years = [y for y in years if y > years[0]]

    pnl_dates = all_dates[all_dates.index(all_dates[0]) :]
    pnl = pd.Series(0.0, index=ls_df.index, dtype=float)
    weights_history = {}

    for test_year in train_years:
        train_start = pd.Timestamp(f"{test_year - 1}-01-01")
        train_end = pd.Timestamp(f"{test_year - 1}-12-31")
        test_start = pd.Timestamp(f"{test_year}-01-01")
        test_end = pd.Timestamp(f"{test_year}-12-31")

        if test_start not in ls_df.index:
            # try nearby
            mask = ls_df.index >= test_start
            if not mask.any():
                continue
            test_start = ls_df.index[mask][0]
        if train_start not in ls_df.index:
            mask = ls_df.index >= train_start
            if not mask.any():
                continue
            train_start = ls_df.index[mask][0]

        # 截取训练期
        train_mask = (ls_df.index >= train_start) & (ls_df.index <= train_end)
        train_ls = ls_df.loc[train_mask]

        # 逆波动率权重 (用训练期的vol)
        vols = {}
        for f in factors:
            ls_s = train_ls[f].dropna()
            if len(ls_s) > 20:
                v = ls_s.std()
                if v > 1e-10:
                    vols[f] = 1.0 / v
        total_inv = sum(vols.values())
        w = {f: v / total_inv for f, v in vols.items()}
        weights_history[test_year] = w

        # 应用: 测试期所有日期用该权重
        test_mask = (ls_df.index >= test_start) & (ls_df.index <= test_end)
        for d in ls_df.index[test_mask]:
            val = 0.0
            for f in factors:
                if d in ls_df.index and f in w:
                    ls_v = ls_df.loc[d, f]
                    if np.isfinite(ls_v):
                        val += ls_v * w[f]
            pnl.loc[d] = val

    pnl = pnl.replace(0.0, np.nan).dropna()

    # 构建复合因子面板用于IC评估 (加权合成)
    composite = _build_composite_factor(
        factor_panels, factors, weights_history, all_dates
    )
    metrics = compute_metrics(pnl, eval_engine, composite, returns)
    metrics["weights_history"] = weights_history
    return pnl, metrics


# ── 方案C: 混合融合 ──


def _liquidity_filter(
    liquidity: pd.DataFrame,
    date: pd.Timestamp,
) -> set:
    """liquidity_amihud 截面 rank > 0.5 的股票."""
    f_t = liquidity.loc[date].dropna()
    if len(f_t) < 20:
        return set()
    rank = f_t.rank(pct=True)
    return set(rank[rank > 0.5].index)


def scheme_c_hybrid_fusion(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    close: pd.DataFrame,
    all_dates: list[pd.Timestamp],
    eval_engine: FactorEval,
) -> tuple[pd.Series, dict]:
    """混合融合: liquidity_amihud 筛选 → 剩余股票上逆波动率加权.

    - 每日先筛 rank>0.5 的股票
    - 在这些股票上, 用所有因子的复合信号加权
    - 每年初用上年全年vol算权重
    """
    factors = [f for f in FACTORS_8 if f in factor_panels and f != "liquidity_amihud"]
    liquidity = factor_panels["liquidity_amihud"]
    print(f"  C: {len(factors) + 1} factors (liquidity_amihud + {len(factors)} core)")

    # 每年 walk-forward 权重
    years = sorted(set(d.year for d in all_dates))
    train_years = [y for y in years if y > years[0]]

    pnl = pd.Series(dtype=float)
    weights_history = {}

    for test_year in train_years:
        train_start = pd.Timestamp(f"{test_year - 1}-01-01")
        train_end = pd.Timestamp(f"{test_year - 1}-12-31")
        test_start = pd.Timestamp(f"{test_year}-01-01")
        test_end = pd.Timestamp(f"{test_year}-12-31")

        # 训练期: 计算每因子的多空收益用于算vol
        train_dates = [d for d in all_dates if train_start <= d <= train_end]
        test_dates = [d for d in all_dates if test_start <= d <= test_end]
        if not test_dates:
            continue

        train_ls_by_factor = {}
        for f in factors:
            fp = factor_panels[f]
            ls_list = []
            for d in train_dates:
                if d not in fp.index or d not in returns.index:
                    continue
                f_t = fp.loc[d]
                r_t = returns.loc[d]
                # 只在流动性 rank>0.5 的股票上
                filter_set = _liquidity_filter(liquidity, d)
                if len(filter_set) < 20:
                    continue
                keep = [c for c in f_t.index if c in filter_set and c in r_t.index]
                if len(keep) < 100:
                    continue
                f_sub = f_t[keep]
                r_sub = r_t[keep]
                mask = f_sub.notna() & r_sub.notna()
                if mask.sum() < 100:
                    continue
                f_vals = f_sub[mask]
                r_vals = r_sub[mask]
                idx = f_vals.argsort()
                long_ret = r_vals.iloc[idx[-50:]].mean()
                short_ret = r_vals.iloc[idx[:50]].mean()
                ls_list.append(long_ret - short_ret)
            train_ls_by_factor[f] = np.array(ls_list) if ls_list else np.array([])

        # 逆波动率权重
        vols = {}
        for f in factors:
            ls_arr = train_ls_by_factor.get(f, np.array([]))
            if len(ls_arr) > 20:
                v = float(np.nanstd(ls_arr))
                if v > 1e-10:
                    vols[f] = 1.0 / v
        total_inv = sum(vols.values())
        w = {f: v / total_inv for f, v in vols.items()} if total_inv > 0 else {}
        weights_history[test_year] = w

        # 应用: 测试期
        for d in test_dates:
            if d not in liquidity.index or d not in returns.index:
                continue
            filter_set = _liquidity_filter(liquidity, d)
            if len(filter_set) < 20:
                continue
            val = 0.0
            count = 0
            for f in factors:
                if f not in w or d not in factor_panels[f].index:
                    continue
                fp = factor_panels[f].loc[d]
                r_t = returns.loc[d]
                keep = [c for c in fp.index if c in filter_set and c in r_t.index]
                if len(keep) < 100:
                    continue
                f_sub = fp[keep]
                r_sub = r_t[keep]
                mask = f_sub.notna() & r_sub.notna()
                if mask.sum() < 100:
                    continue
                f_vals = f_sub[mask]
                r_vals = r_sub[mask]
                idx = f_vals.argsort()
                long_ret = r_vals.iloc[idx[-50:]].mean()
                short_ret = r_vals.iloc[idx[:50]].mean()
                val += (long_ret - short_ret) * w.get(f, 0.0)
                count += 1
            if count > 0:
                pnl.loc[d] = val

    pnl = pnl.dropna()
    if pnl.empty:
        return pnl, {
            "ann_ret": 0,
            "sharpe": 0,
            "max_dd": 0,
            "ic_mean": 0,
            "ir": 0,
            "n_days": 0,
        }

    # 复合因子面板: 使用 liquidity_amihud 筛选后的加权组合
    composite = _build_hybrid_composite(
        factor_panels, factors, weights_history, liquidity, all_dates
    )
    metrics = compute_metrics(pnl, eval_engine, composite, returns)
    metrics["weights_history"] = weights_history
    return pnl, metrics


def _build_composite_factor(
    factor_panels: dict[str, pd.DataFrame],
    factors: list[str],
    weights_history: dict,
    all_dates: list[pd.Timestamp],
) -> pd.DataFrame | None:
    """构建加权复合因子面板 (用于IC评估)."""
    # 用最新的权重
    if not weights_history:
        return None
    latest_year = max(weights_history.keys())
    w = weights_history[latest_year]
    if not w:
        return None

    composite = None
    for f, weight in w.items():
        if f not in factor_panels:
            continue
        fp = factor_panels[f]
        weighted = fp * weight
        if composite is None:
            composite = weighted.copy()
        else:
            composite = composite.add(weighted, fill_value=0)
    return composite


def _build_hybrid_composite(
    factor_panels: dict[str, pd.DataFrame],
    factors: list[str],
    weights_history: dict,
    liquidity: pd.DataFrame,
    all_dates: list[pd.Timestamp],
) -> pd.DataFrame | None:
    """构建混合融合的复合因子 (liquidity筛选后加权)."""
    if not weights_history:
        return None
    latest_year = max(weights_history.keys())
    w = weights_history[latest_year]
    if not w:
        return None

    composite = None
    for f, weight in w.items():
        if f not in factor_panels:
            continue
        fp = factor_panels[f].copy()
        # 对每个日期, 只在流动性 rank>0.5 的股票上保留值
        for d in fp.index:
            if d in liquidity.index:
                filter_set = _liquidity_filter(liquidity, d)
                if filter_set:
                    for c in fp.columns:
                        if c not in filter_set:
                            fp.loc[d, c] = np.nan
        weighted = fp * weight
        if composite is None:
            composite = weighted.copy()
        else:
            composite = composite.add(weighted, fill_value=0)
    return composite


# ── 指标 + IC ──


def compute_metrics(
    pnl: pd.Series,
    eval_engine: FactorEval,
    factor_panel: pd.DataFrame | None,
    returns: pd.DataFrame,
) -> dict:
    """计算收益指标 + 因子IC."""
    if pnl.empty:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "vol": 0.0,
            "win_rate": 0.0,
            "n_days": 0,
            "ic_mean": 0.0,
            "ir": 0.0,
        }

    rets = pnl.dropna()
    n = len(rets)
    total = float((1 + rets).prod())
    ann_ret = float(total ** (252 / n) - 1) if n > 0 else 0.0
    sd = float(rets.std())
    vol = float(sd * np.sqrt(252))
    sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    cum = (1 + rets).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    win_rate = float((rets > 0).mean())

    # IC评估
    ic_mean = 0.0
    ir = 0.0
    if factor_panel is not None and not factor_panel.empty:
        common_dates = factor_panel.index.intersection(returns.index)
        common_symbols = factor_panel.columns.intersection(returns.columns)
        if len(common_dates) > 10 and len(common_symbols) > 10:
            fp = factor_panel.loc[common_dates, common_symbols]
            rp = returns.loc[common_dates, common_symbols]
            try:
                ic_series = eval_engine.ic(fp, rp)
                if ic_series is not None and len(ic_series) > 0:
                    ic_mean = float(ic_series.mean())
                    ic_std = float(ic_series.std())
                    ir = float(ic_mean / ic_std) if ic_std > 1e-8 else 0.0
            except Exception:
                pass

    return {
        "ann_ret": ann_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "vol": vol,
        "win_rate": win_rate,
        "n_days": n,
        "ic_mean": ic_mean,
        "ir": ir,
    }


# ── 按年分解 ──


def yearly_metrics(pnl: pd.Series) -> dict[int, dict]:
    """按年计算收益指标."""
    years = {}
    for year in sorted(set(d.year for d in pnl.index)):
        y_pnl = pnl[[d for d in pnl.index if d.year == year]]
        if len(y_pnl) < 20:
            continue
        rets = y_pnl.dropna()
        n = len(rets)
        total = float((1 + rets).prod())
        ann_ret = float(total ** (252 / n) - 1) if n > 0 else 0.0
        sd = float(rets.std())
        sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
        cum = (1 + rets).cumprod()
        dd = cum / cum.cummax() - 1
        max_dd = float(dd.min())
        years[year] = {
            "ann_ret": ann_ret,
            "sharpe": sharpe,
            "max_dd": max_dd,
            "n_days": n,
        }
    return years


# ── 输出 ──


def render_report(
    scheme_a: tuple[pd.Series, dict],
    scheme_b: tuple[pd.Series, dict],
    scheme_c: tuple[pd.Series, dict],
    factors: list[str],
    elapsed: float,
    data_note: str = "",
) -> str:
    lines = []
    lines.append("# Task02: 混合融合 — ML选因子 + Fusion RiskParity 逆波动率加权\n")
    lines.append(f"**区间**: {START} → {END}  |  **因子**: {', '.join(factors)}\n")
    if data_note:
        lines.append(f"> **数据说明**: {data_note}\n")

    schemes = [
        ("A: ML_S3_LiqOnly(单因子)", scheme_a),
        ("B: RiskParity(8因子逆波动率)", scheme_b),
        ("C: 混合融合(A筛选→B加权)", scheme_c),
    ]

    lines.append("## 1. 全期绩效对比 (2018-2025)\n")
    rows = []
    for name, (_, m) in schemes:
        rows.append(
            f"| {name:40s} "
            f"| {m.get('ann_ret', 0) * 100:+.2f}% "
            f"| {m.get('sharpe', 0):.3f} "
            f"| {m.get('max_dd', 0) * 100:.2f}% "
            f"| {m.get('calmar', 0):.2f} "
            f"| {m.get('win_rate', 0) * 100:.1f}% "
            f"| {m.get('ic_mean', 0):+.4f} "
            f"| {m.get('ir', 0):.3f} "
            f"| {m.get('n_days', 0)} |"
        )
    lines.append("| 方案 | AnnRet | Sharpe | MDD | Calmar | 胜率 | IC | IR | 天数 |")
    lines.append(
        "|------|--------|--------|-----|--------|------|-----|------|--------|"
    )
    for r in rows:
        lines.append(r)
    lines.append("")

    lines.append("## 2. 逐年绩效对比\n")
    for name, (pnl, _) in schemes:
        lines.append(f"### {name}\n")
        yearly = yearly_metrics(pnl)
        if yearly:
            lines.append("| 年份 | AnnRet | Sharpe | MDD | 天数 |")
            lines.append("|------|--------|--------|-----|------|")
            for y in sorted(yearly):
                m = yearly[y]
                lines.append(
                    f"| {y} "
                    f"| {m['ann_ret'] * 100:+.2f}% "
                    f"| {m['sharpe']:.3f} "
                    f"| {m['max_dd'] * 100:.2f}% "
                    f"| {m['n_days']} |"
                )
            lines.append("")
        else:
            lines.append("(无数据)\n")

    lines.append("## 3. 权重分析\n")
    for name, (_, m) in schemes:
        if "weights_history" in m:
            lines.append(f"### {name} — 权重\n")
            wh = m["weights_history"]
            lines.append("| 年份 | " + " | ".join(factors) + " |")
            lines.append("|------|" + "|".join(["---"] * len(factors)) + "|")
            for y in sorted(wh):
                w = wh[y]
                w_str = " | ".join(f"{w.get(f, 0) * 100:.1f}%" for f in factors)
                lines.append(f"| {y} | {w_str} |")
            lines.append("")

    lines.append(
        f"\n---\n*生成时间: {datetime.now(tz=timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S')}  |  耗时: {elapsed:.1f}s*\n"
    )
    return "\n".join(lines)


def main():
    t0 = time.time()
    print("Task02: 混合融合 — ML选因子 + Fusion RiskParity")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cache = FactorCache()
    eval_engine = FactorEval()

    print("\n[1] 加载数据 ...")
    factor_panels, close, returns, all_dates = load_data(cache)
    factors = [f for f in FACTORS_8 if f in factor_panels]
    print(f"    有效因子: {len(factors)}")

    print("\n[2] 方案A: ML_S3_LiqOnly(单因子) ...")
    pnl_a, metrics_a = scheme_a_liquidity_only(
        factor_panels, returns, close, eval_engine
    )
    print(
        f"    AnnRet={metrics_a['ann_ret'] * 100:+.2f}% Sharpe={metrics_a['sharpe']:.3f}"
    )

    print("\n[3] 方案B: RiskParity(8因子逆波动率) ...")
    pnl_b, metrics_b = scheme_b_risk_parity(
        factor_panels, returns, close, all_dates, eval_engine
    )
    print(
        f"    AnnRet={metrics_b['ann_ret'] * 100:+.2f}% Sharpe={metrics_b['sharpe']:.3f}"
    )

    print("\n[4] 方案C: 混合融合 ...")
    pnl_c, metrics_c = scheme_c_hybrid_fusion(
        factor_panels, returns, close, all_dates, eval_engine
    )
    print(
        f"    AnnRet={metrics_c['ann_ret'] * 100:+.2f}% Sharpe={metrics_c['sharpe']:.3f}"
    )

    print("\n[5] 生成数据覆盖说明 ...")
    # 统计各因子可用年份
    yrs = list(range(2018, 2026))
    cov_lines = []
    for f in factors:
        fp = factor_panels.get(f)
        if fp is None:
            cov_lines.append(f"{f}: 不可用")
            continue
        yr_strs = []
        for y in yrs:
            sub = fp[fp.index.year == y]
            if len(sub) > 0:
                v = sub.notna().sum().sum() / sub.size
                yr_strs.append(f"{y}({v:.0%})")
            else:
                yr_strs.append(f"{y}(无)")
        cov_lines.append(f"{f}: {' '.join(yr_strs)}")
    data_note = "; ".join(cov_lines)
    print(f"    {data_note}")

    print("\n[6] 生成报告 ...")
    report = render_report(
        (pnl_a, metrics_a),
        (pnl_b, metrics_b),
        (pnl_c, metrics_c),
        factors,
        time.time() - t0,
        data_note=data_note,
    )

    report_path = OUTPUT_DIR / "report.md"
    report_path.write_text(report, encoding="utf-8")

    result = {
        "scheme_a_liq_only": metrics_a,
        "scheme_b_risk_parity": metrics_b,
        "scheme_c_hybrid_fusion": metrics_c,
        "params": {
            "start": START,
            "end": END,
            "factors": factors,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json_path = OUTPUT_DIR / "result.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    print("\n[6] 结果已写入:")
    print(f"    report: {report_path}")
    print(f"    json:   {json_path}")
    print(report)
    print(f"耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
