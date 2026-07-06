#!/usr/bin/env python3
"""Task 01 — Walk-forward Top-4 策略稳定性验证 (2018 → 2025).

每年作为一个 walk-forward 窗口, 全年用同一组权重;
仅 Fusion_RiskParity 在每年初用上一年全年 vol 算逆波动率权重.

四个 Top-4 策略:
  - ML_S3_LiqOnly:        liquidity_amihud 单因子 (取负 — 越小越好的 illiquidity 倒置)
  - Fusion_RiskParity:    4 因子逆波动率加权 (volatility = 1/sigma_i / sum)
  - ML_S1_YoyOnly:        yoy_eps_q 单因子
  - ML_S8_GrowthDefense:  dim_quality + yoy_eps_q 等权

输出: data_cache/temp/research/task01_walkforward_top4/report.md
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

START = "2018-01-01"
END = "2025-12-31"
YEARS = list(range(2018, 2026))  # 2018 .. 2025

FACTOR_NAMES = ["liquidity_amihud", "yoy_eps_q", "dim_quality"]

STRATEGIES = [
    "ML_S3_LiqOnly",
    "Fusion_RiskParity",
    "ML_S1_YoyOnly",
    "ML_S8_GrowthDefense",
]

OUT_DIR = Path("data_cache/temp/research/task01_walkforward_top4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUT_DIR / "report.md"
RESULT_PATH = OUT_DIR / "result.json"


# ── Strategy composite score panel ──────────────────────────────


def _rank_standardize(panel: pd.DataFrame) -> pd.DataFrame:
    """截面 rank → [0, 1] 标准化; 解决单因子在不同日期的尺度差异."""
    return panel.rank(axis=1, pct=True) - 0.5


def build_strategy_panel(
    strategy: str,
    factors: dict[str, pd.DataFrame],
    year: int,
    prev_year_vol: pd.Series | None = None,
) -> pd.DataFrame:
    """构建某个策略在某一年的截面得分面板 (date × symbol).

    Args:
        strategy: 策略名
        factors: {factor_name: date × symbol DataFrame}
        year: 当前年份
        prev_year_vol: 仅 Fusion_RiskParity 使用, 上一年各因子的年化波动率
                       (用于决定逆波动率权重); 第一年的 fallback = 等权.
    """
    s_year, e_year = f"{year}-01-01", f"{year}-12-31"

    if strategy == "ML_S3_LiqOnly":
        # liquidity_amihud: 值越大=流动性越差, 取负 → 流动性越好得分越高
        panel = factors["liquidity_amihud"].loc[s_year:e_year]
        return _rank_standardize(-panel)

    if strategy == "ML_S1_YoyOnly":
        panel = factors["yoy_eps_q"].loc[s_year:e_year]
        return _rank_standardize(panel)

    if strategy == "ML_S8_GrowthDefense":
        # dim_quality + yoy_eps_q 等权 (截面 rank 标准化后求均值)
        dq = _rank_standardize(factors["dim_quality"].loc[s_year:e_year])
        yoy = _rank_standardize(factors["yoy_eps_q"].loc[s_year:e_year])
        # 对齐到共同日期/符号
        common_dates = dq.index.intersection(yoy.index)
        common_syms = dq.columns.intersection(yoy.columns)
        return (dq.loc[common_dates, common_syms] + yoy.loc[common_dates, common_syms]) / 2.0

    if strategy == "Fusion_RiskParity":
        # 逆波动率加权: w_i = (1/sigma_i) / sum_j (1/sigma_j)
        rank_panels = {n: _rank_standardize(factors[n].loc[s_year:e_year]) for n in FACTOR_NAMES}

        # 权重确定
        if prev_year_vol is None or prev_year_vol.dropna().empty:
            weights = {n: 1.0 / len(FACTOR_NAMES) for n in FACTOR_NAMES}
            log.info("  Fusion_RiskParity year=%d: 等权 fallback (无上一年 vol)", year)
        else:
            inv_vol = 1.0 / prev_year_vol.reindex(FACTOR_NAMES).replace(0, np.nan)
            inv_vol = inv_vol.fillna(0.0)  # 缺失或 0 → 权重 0
            total = inv_vol.sum()
            if total <= 0 or not np.isfinite(total):
                weights = {n: 1.0 / len(FACTOR_NAMES) for n in FACTOR_NAMES}
                log.warning("  Fusion_RiskParity year=%d: 上一年 vol 全 0, fallback 等权", year)
            else:
                weights = {n: float(inv_vol[n] / total) for n in FACTOR_NAMES}
            log.info(
                "  Fusion_RiskParity year=%d weights: %s",
                year,
                {k: round(v, 4) for k, v in weights.items()},
            )

        # 对齐所有面板到共同日期/符号
        aligned = pd.concat(
            {n: rank_panels[n] for n in FACTOR_NAMES},
            axis=0,
        )
        common_dates = rank_panels[FACTOR_NAMES[0]].index
        common_syms = rank_panels[FACTOR_NAMES[0]].columns
        for n in FACTOR_NAMES[1:]:
            common_dates = common_dates.intersection(rank_panels[n].index)
            common_syms = common_syms.intersection(rank_panels[n].columns)

        composite = pd.DataFrame(
            0.0, index=common_dates, columns=common_syms
        )
        for n in FACTOR_NAMES:
            composite = composite.add(
                rank_panels[n].loc[common_dates, common_syms] * weights[n],
                fill_value=0.0,
            )
        return composite

    raise ValueError(f"Unknown strategy: {strategy}")


# ── Backtest ────────────────────────────────────────────────────


def backtest_top4(
    score_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    top_n: int = 4,
) -> dict:
    """Top-N 选股等权日度调仓回测.

    Args:
        score_panel: date × symbol 策略综合得分
        returns_panel: date × symbol 日收益 (小数, e.g. 0.012 = 1.2%)
        top_n: 每日取分数最高的 N 只股票

    Returns:
        {daily_returns, ann_ret, sharpe, mdd, n_days, n_dates}
    """
    common_dates = score_panel.index.intersection(returns_panel.index)
    if len(common_dates) < 2:
        return {"ann_ret": np.nan, "sharpe": np.nan, "mdd": np.nan, "n_days": 0}

    daily_rets = []
    for i, t in enumerate(common_dates[:-1]):
        score_t = score_panel.loc[t].dropna()
        ret_next = returns_panel.loc[common_dates[i + 1]]
        common = score_t.index.intersection(ret_next.index)
        if len(common) < top_n:
            daily_rets.append(np.nan)
            continue
        top = score_t.loc[common].nlargest(top_n)
        port_ret = ret_next.loc[top.index].mean()
        daily_rets.append(float(port_ret))

    s = pd.Series(daily_rets, index=common_dates[:-1]).dropna()
    if len(s) < 5:
        return {"ann_ret": np.nan, "sharpe": np.nan, "mdd": np.nan, "n_days": len(s)}

    ann_ret = float(s.mean() * 252)
    std = float(s.std())
    sharpe = float(ann_ret / std * np.sqrt(252)) if std > 0 else np.nan
    cum = (1 + s).cumprod()
    mdd = float((cum / cum.cummax() - 1).min())

    return {
        "ann_ret": ann_ret,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": len(s),
    }


# ── Volatility per factor (for RiskParity in next year) ────────


def compute_yearly_factor_vol(
    factors: dict[str, pd.DataFrame],
    year: int,
    returns_panel: pd.DataFrame,
) -> pd.Series:
    """对每个因子在该年内的因子值序列计算年化波动率 (截面日均值的 std × sqrt(252)).

    其语义: 因子分值本身波动越大 → 信号越不稳定 → 权重越小.
    """
    s_year, e_year = f"{year}-01-01", f"{year}-12-31"
    vols = {}
    for n, p in factors.items():
        sub = p.loc[s_year:e_year]
        cross_mean = sub.mean(axis=1)  # 每日截面均值
        if len(cross_mean.dropna()) < 5:
            vols[n] = np.nan
            continue
        vols[n] = float(cross_mean.std() * np.sqrt(252))
    return pd.Series(vols)


# ── IC per strategy per year (using FactorEval) ─────────────────


def compute_yearly_ic(
    score_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
) -> dict:
    """用 FactorEval.ic() 计算策略综合得分 vs 次日收益的截面 IC."""
    # 对齐: t 日的 score vs t+1 日的 returns
    common_dates = score_panel.index.intersection(returns_panel.index)
    common_syms = score_panel.columns.intersection(returns_panel.columns)
    if len(common_dates) < 5:
        return {"mean_ic": np.nan, "ir": np.nan, "n_days": 0}

    score_a = score_panel.loc[common_dates, common_syms]
    # 构造次日收益, 对齐到 t 行
    ret_a = returns_panel.loc[common_dates, common_syms].shift(-1)
    ret_a = ret_a.iloc[:-1]
    score_a = score_a.iloc[:-1]

    ev = FactorEval()
    ic_series = ev.ic(score_a, ret_a, method="rank", min_stocks=30)
    summary = ev.ic_summary(ic_series)
    return {
        "mean_ic": summary.get("mean_ic", np.nan),
        "ir": summary.get("ir", np.nan),
        "n_days": summary.get("n_days", 0),
    }


# ── Main ────────────────────────────────────────────────────────


def main() -> None:
    t0 = time.time()
    log.info("=== Task 01 Walk-forward Top-4 ===")
    log.info("Loading factors %s", FACTOR_NAMES)
    cache = FactorCache()
    factors_dict, returns_panel = cache.with_returns(
        FACTOR_NAMES, START, END, ffill_days=5
    )
    log.info("Factors loaded: %d dates, returns: %d dates",
             len(factors_dict[FACTOR_NAMES[0]]), len(returns_panel))

    # 输出容器: {strategy: {year: metrics}}
    yearly_metrics: dict[str, dict[int, dict]] = {s: {} for s in STRATEGIES}
    yearly_ic: dict[str, dict[int, dict]] = {s: {} for s in STRATEGIES}

    prev_year_vol: pd.Series | None = None

    for year in YEARS:
        log.info("--- Year %d ---", year)
        for strat in STRATEGIES:
            score = build_strategy_panel(strat, factors_dict, year, prev_year_vol)
            metrics = backtest_top4(score, returns_panel, top_n=4)
            ic_stats = compute_yearly_ic(score, returns_panel)
            yearly_metrics[strat][year] = metrics
            yearly_ic[strat][year] = ic_stats
            log.info(
                "  %-20s year=%d AnnRet=%+.2f%% Sharpe=%.2f MDD=%.2f%% IC=%.4f",
                strat, year,
                metrics["ann_ret"] * 100 if not np.isnan(metrics["ann_ret"]) else float("nan"),
                metrics["sharpe"] if not np.isnan(metrics["sharpe"]) else float("nan"),
                metrics["mdd"] * 100 if not np.isnan(metrics["mdd"]) else float("nan"),
                ic_stats["mean_ic"] if not np.isnan(ic_stats["mean_ic"]) else float("nan"),
            )

        # 用该年因子值构建的 score 的波动率作为明年的 RiskParity 输入?
        # — 按规定: 用上一年全年 vol 算逆波动率权重. 此处使用因子本身波动率.
        prev_year_vol = compute_yearly_factor_vol(factors_dict, year, returns_panel)

    # ── 汇总 ──
    summary_rows = []
    for strat in STRATEGIES:
        m = yearly_metrics[strat]
        valid_years = [y for y in YEARS if not np.isnan(m[y].get("ann_ret", np.nan))]
        if not valid_years:
            summary_rows.append({
                "Strategy": strat,
                "AvgAnnRet(%)": np.nan,
                "AvgSharpe": np.nan,
                "AvgMDD(%)": np.nan,
                "WinRate": np.nan,
                "N_Years": 0,
            })
            continue
        ann_rets = [m[y]["ann_ret"] for y in valid_years]
        sharpes = [m[y]["sharpe"] for y in valid_years]
        mdds = [m[y]["mdd"] for y in valid_years]
        win_rate = sum(1 for r in ann_rets if r > 0) / len(valid_years)
        summary_rows.append({
            "Strategy": strat,
            "AvgAnnRet(%)": round(float(np.mean(ann_rets)) * 100, 2),
            "AvgSharpe": round(float(np.mean(sharpes)), 3),
            "AvgMDD(%)": round(float(np.mean(mdds)) * 100, 2),
            "WinRate": round(win_rate, 4),
            "N_Years": len(valid_years),
        })

    summary_df = pd.DataFrame(summary_rows)

    # ── Write report.md ──
    lines = []
    lines.append("# Task 01 — Walk-forward Top-4 策略稳定性验证 (2018 → 2025)\n")
    lines.append(f"\n生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"\n回测区间: {START} → {END}  | Top-N = 4 | 调仓: 日度等权\n")
    lines.append("\n## 1. 策略定义\n")
    lines.append("\n| 策略 | 因子构成 | 权重规则 |")
    lines.append("\n|---|---|---|")
    lines.append("\n| ML_S3_LiqOnly | liquidity_amihud (取负) | 单因子等权 |")
    lines.append("\n| Fusion_RiskParity | liquidity_amihud + yoy_eps_q + dim_quality | 逆波动率加权 (年初用上一年 vol; 首年等权) |")
    lines.append("\n| ML_S1_YoyOnly | yoy_eps_q | 单因子等权 |")
    lines.append("\n| ML_S8_GrowthDefense | dim_quality + yoy_eps_q | 等权 (1/2, 1/2) |")
    lines.append("\n\n## 2. 每年绩效明细\n")
    for strat in STRATEGIES:
        lines.append(f"\n### {strat}\n")
        lines.append("\n| 年份 | AnnRet(%) | Sharpe | MDD(%) | IC均值 | IR |")
        lines.append("\n|---:|---:|---:|---:|---:|---:|")
        for year in YEARS:
            m = yearly_metrics[strat][year]
            ic = yearly_ic[strat][year]
            lines.append(
                f"\n| {year} | "
                f"{m['ann_ret']*100:+.2f} | {m['sharpe']:.2f} | {m['mdd']*100:.2f} | "
                f"{ic['mean_ic']:+.4f} | {ic['ir']:.2f} |"
            )
    lines.append("\n\n## 3. 8年汇总\n")
    lines.append("\n| 策略 | 8年AnnRet均值(%) | Sharpe均值 | MDD均值(%) | WinRate(年正收益占比) | 年数 |")
    lines.append("\n|---|---:|---:|---:|---:|---:|")
    for _, row in summary_df.iterrows():
        lines.append(
            f"\n| {row['Strategy']} | {row['AvgAnnRet(%)']:+.2f} | {row['AvgSharpe']:.3f} | "
            f"{row['AvgMDD(%)']:.2f} | {row['WinRate']:.2%} | {row['N_Years']} |"
        )
    lines.append("\n")
    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    log.info("Report written to %s", REPORT_PATH)

    # ── JSON ──
    import json
    result = {
        "strategies": STRATEGIES,
        "years": YEARS,
        "yearly_metrics": {
            s: {y: {k: (float(v) if isinstance(v, (int, float)) and not np.isnan(v) else None)
                    for k, v in yearly_metrics[s][y].items()} for y in YEARS}
            for s in STRATEGIES
        },
        "yearly_ic": {
            s: {y: {k: (float(v) if isinstance(v, (int, float)) and not np.isnan(v) else None)
                    for k, v in yearly_ic[s][y].items()} for y in YEARS}
            for s in STRATEGIES
        },
        "summary": summary_df.to_dict(orient="records"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("JSON written to %s", RESULT_PATH)
    log.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
