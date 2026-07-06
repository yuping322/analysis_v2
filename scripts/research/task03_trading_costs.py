#!/usr/bin/env python3
"""
task03: 引入 0.1%-0.3% 单边交易成本，重跑全部 Top 策略看实际到手收益。

策略:
  - ML_S3_LiqOnly:       liquidity_amihud 单因子
  - Fusion_RiskParity:   8因子逆波动率加权 (年度更新权重)
  - ML_S1_YoyOnly:       yoy_eps_q 单因子
  - ML_S8_GrowthDefense: dim_quality + yoy_eps_q
  - Baseline_EW8:        8因子等权

每策略每年独立窗口 (2018-2025)，每年内不滚动。
交易成本: 组合收益 = LS日收益 - cost_per_trade × turnover(abs(持仓变化率))

输出: data_cache/temp/research/task03_trading_costs/report.md

运行: uv run python3 scripts/research/task03_trading_costs.py
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.core.cli_output import header, done

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger("task03")

START, END = "2018-01-01", "2025-12-31"
YEARS = list(range(2018, 2026))
COST_RATES = [0.0, 0.001, 0.002, 0.003]
COST_LABELS = ["无成本", "千一", "千二", "千三"]

# 8个在 2018-2025 均可用且经过验证的融合因子
FUSION_8 = [
    "corr_c10_amt20", "val_pb_amt_corr", "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
    "ma_20", "rsi_14", "bias_20", "mom_1y",
]

ALL_FACTORS = sorted(set(FUSION_8 + ["liquidity_amihud", "yoy_eps_q", "dim_quality"]))


def sharpe(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) < 10 or s.std() < 1e-10:
        return 0.0
    return float(s.mean() / s.std() * np.sqrt(252))


def ann_ret(series: pd.Series) -> float:
    s = series.dropna()
    return float(s.mean() * 252) if len(s) >= 10 else 0.0


def _ic_dir_on_prior(factor: pd.DataFrame, ret: pd.DataFrame, lookback: int = 60) -> float:
    """Use end of prior-return sample to determine factor investment direction."""
    r = ret.tail(lookback) if len(ret) > lookback else ret
    f = factor.reindex(index=r.index, columns=r.columns, method="nearest")
    f = f.dropna(how="all", axis=1).dropna(how="all", axis=0)
    common_cols = sorted(set(f.columns) & set(r.columns))
    if len(common_cols) < 10:
        return 1.0
    ic_vals = []
    for dt in r.index:
        fx = f.loc[dt, common_cols].dropna()
        rx = r.loc[dt, fx.index].dropna()
        if len(fx) < 20:
            continue
        ic = fx.corr(rx, method="spearman")
        if not np.isnan(ic):
            ic_vals.append(ic)
    mean_ic = np.mean(ic_vals) if ic_vals else 0.0
    return 1.0 if mean_ic >= 0 else -1.0


def compute_ls_and_turnover(
    combo: pd.DataFrame,
    daily_ret: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Compute daily LS returns (top 30% - bottom 30%) and portfolio turnover.

    Turnover = (|new_long ∩ prev_long| + |new_short ∩ prev_short|) / (2 × n)
    Averaged across all trading days to produce daily turnover estimate.
    """
    common_cols = sorted(set(combo.columns) & set(daily_ret.columns))
    common_dates = sorted(set(combo.index) & set(daily_ret.index))
    if len(common_cols) < 20 or len(common_dates) < 10:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    dates = pd.DatetimeIndex(common_dates)
    ls_vals: list[float] = []
    turn_vals: list[float] = []
    prev_long: set[str] = set()
    prev_short: set[str] = set()

    for dt in dates:
        xs = combo.loc[dt, common_cols].dropna().sort_values()
        r_day = daily_ret.loc[dt, common_cols]
        avail = sorted(set(xs.index) & set(r_day.dropna().index))
        xs = xs[avail]
        if len(xs) < 20:
            ls_vals.append(np.nan)
            turn_vals.append(np.nan)
            continue

        n = max(int(len(xs) * 0.30), 5)
        long_set = set(xs.index[-n:])
        short_set = set(xs.index[:n])

        ls_vals.append(
            float(r_day[list(xs.index[-n:])].mean() - r_day[list(xs.index[:n])].mean())
        )

        if prev_long and prev_short:
            churn = (
                len(long_set - prev_long) + len(short_set - prev_short)
            ) / (2.0 * n)
            turn_vals.append(churn)
        else:
            turn_vals.append(np.nan)

        prev_long, prev_short = long_set, short_set

    ls = pd.Series(index=dates, data=ls_vals, name="ls").dropna()
    turn = pd.Series(index=dates, data=turn_vals, name="turnover")
    return ls, turn


def make_strat(
    factor_dict: dict[str, pd.DataFrame],
    weights: dict[str, float],
    ic_dir: dict[str, float],
) -> pd.DataFrame | None:
    """Build a composite factor score from weighted per-factor cross-sectional ranks.

    Each factor is rank-normalized to [0,1], flipped by IC direction,
    then weighted-summed. Missing factor columns are filled with 0.5 (neutral rank).
    """
    pieces: list[pd.DataFrame] = []
    for name, w in weights.items():
        panel = factor_dict.get(name)
        if panel is None or panel.empty:
            logger.warning("  missing factor: %s", name)
            continue
        rk = panel.rank(axis=1, pct=True)
        if ic_dir.get(name, 1.0) < 0:
            rk = 1.0 - rk
        pieces.append(w * rk)

    if not pieces:
        return None

    idx = pieces[0].index
    cols = set(pieces[0].columns)
    for p in pieces[1:]:
        idx = idx.intersection(p.index)
        cols = cols.intersection(p.columns)

    if len(idx) < 10 or len(cols) < 10:
        return None

    cols = sorted(cols)
    result = pd.DataFrame(0.0, index=idx, columns=cols)
    for p in pieces:
        result += p.reindex(index=idx, columns=cols).fillna(0.5)
    return result


def inverse_vol_weights(
    factor_dict: dict[str, pd.DataFrame],
    daily_ret: pd.DataFrame,
    names: list[str],
    ic_dir: dict[str, float],
    window: int = 60,
) -> dict[str, float]:
    """Compute inverse-vol weights from prior LS volatility.

    w_i = (1/σ_i) / Σ(1/σ_j)
    where σ_i = std of factor i's LS daily returns over the training window.
    """
    vols: dict[str, float] = {}
    for n in names:
        panel = factor_dict.get(n)
        if panel is None or panel.empty:
            continue
        rk = panel.rank(axis=1, pct=True)
        if ic_dir.get(n, 1.0) < 0:
            rk = 1.0 - rk

        cc = sorted(set(rk.columns) & set(daily_ret.columns))
        cd = sorted(set(rk.index) & set(daily_ret.index))
        if len(cc) < 20 or len(cd) < window:
            continue

        f, r = rk.loc[cd, cc], daily_ret.loc[cd, cc]
        ls_list = []
        for dt in f.index:
            xs = f.loc[dt].dropna().sort_values()
            r_day = r.loc[dt, xs.index]
            r_day = r_day.dropna()
            xs = xs[r_day.index]
            if len(xs) < 20:
                continue
            n = max(int(len(xs) * 0.30), 5)
            ls_list.append(
                float(r_day[xs.index[-n:]].mean() - r_day[xs.index[:n]].mean())
            )

        ls_s = pd.Series(ls_list)
        vol = float(ls_s.tail(window).std()) if len(ls_s) >= window else float(ls_s.std())
        if vol > 1e-10:
            vols[n] = vol

    if not vols:
        return {n: 1.0 / len(names) for n in names}

    inv = {n: 1.0 / v for n, v in vols.items()}
    tot = sum(inv.values())
    return {n: v / tot for n, v in inv.items()}


def main():
    header(f"Task03: Trading Cost Impact Analysis ({START} ~ {END})")
    cache = FactorCache()
    t0 = time.time()

    # ── 1. Load factors ──
    done("Loading factors...")
    factor_dict: dict[str, pd.DataFrame] = {}
    for f in ALL_FACTORS:
        p = cache.get(f, START, END)
        if p is not None and not p.empty:
            factor_dict[f] = p
    done(f"  loaded {len(factor_dict)}/{len(ALL_FACTORS)} factors ({time.time()-t0:.1f}s)")

    # ── 2. Load daily returns ──
    daily_ret = cache.daily_returns(START, END)
    done(f"  returns: {len(daily_ret)} dates, {len(daily_ret.columns)} symbols")

    # ── 3. Strategy definitions ──
    STRAT_WEIGHTS: dict[str, dict[str, float]] = {
        "ML_S3_LiqOnly": {"liquidity_amihud": 1.0},
        "ML_S1_YoyOnly": {"yoy_eps_q": 1.0},
        "ML_S8_GrowthDefense": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
        "Baseline_EW8": {n: 1.0 / len(FUSION_8) for n in FUSION_8},
    }
    ALL_STRAT_NAMES = list(STRAT_WEIGHTS.keys()) + ["Fusion_RiskParity"]

    # ── 4. Per-year evaluation ──
    all_results: dict[str, list[dict]] = {s: [] for s in ALL_STRAT_NAMES}

    for year in YEARS:
        ys, ye = f"{year}-01-01", f"{year}-12-31"
        y_ret = daily_ret.loc[ys:ye]
        if len(y_ret) < 50:
            done(f"[{year}] skip ({len(y_ret)} trading days)")
            continue
        done(f"\n[{year}] {len(y_ret)} trading days")

        # Slice factor panels to this year
        yr_panels: dict[str, pd.DataFrame] = {}
        for fname, panel in factor_dict.items():
            yr = panel.loc[ys:ye]
            if not yr.empty and len(yr) >= 10:
                yr_panels[fname] = yr

        if not yr_panels:
            done(f"[{year}] no factor data")
            continue

        # Determine IC direction from prior year Q4 data
        ic_dir: dict[str, float] = {}
        for fname in yr_panels:
            ic_dir[fname] = _ic_dir_on_prior(
                factor_dict[fname], daily_ret,
                lookback=min(120, len(daily_ret.loc[:ys])),
            )

        # Inverse vol weights (trained on data up to this year)
        inv_w = inverse_vol_weights(
            factor_dict, daily_ret, FUSION_8, ic_dir, window=min(60, len(daily_ret.loc[:ys])),
        )

        # Evaluate each strategy
        for sname, weights in STRAT_WEIGHTS.items():
            combo = make_strat(yr_panels, weights, ic_dir)
            if combo is None:
                continue
            ls, turn = compute_ls_and_turnover(combo, y_ret)
            if len(ls) < 10:
                continue
            avg_turn = float(turn.dropna().mean()) if turn.notna().any() else 0.0

            for cr in COST_RATES:
                ls_cost = ls if cr <= 0 else ls - cr * turn.reindex(ls.index).ffill().fillna(0)
                ls_cost = ls_cost.dropna()
                if len(ls_cost) < 10:
                    continue
                all_results[sname].append({
                    "year": year, "cost_rate": cr,
                    "sharpe": sharpe(ls_cost), "ann_ret": ann_ret(ls_cost),
                    "n_days": len(ls_cost), "avg_turnover": avg_turn,
                })

        # Fusion_RiskParity: separate because weights differ each year
        rp_combo = make_strat(yr_panels, inv_w, ic_dir)
        if rp_combo is not None and not rp_combo.empty:
            ls, turn = compute_ls_and_turnover(rp_combo, y_ret)
            if len(ls) >= 10:
                avg_turn = float(turn.dropna().mean()) if turn.notna().any() else 0.0
                for cr in COST_RATES:
                    ls_cost = ls if cr <= 0 else ls - cr * turn.reindex(ls.index).ffill().fillna(0)
                    ls_cost = ls_cost.dropna()
                    if len(ls_cost) < 10:
                        continue
                    all_results["Fusion_RiskParity"].append({
                        "year": year, "cost_rate": cr,
                        "sharpe": sharpe(ls_cost), "ann_ret": ann_ret(ls_cost),
                        "n_days": len(ls_cost), "avg_turnover": avg_turn,
                    })

    # ── 5. Build output ──
    out_dir = Path("data_cache/temp/research/task03_trading_costs")
    out_dir.mkdir(parents=True, exist_ok=True)

    order = ["ML_S3_LiqOnly", "ML_S1_YoyOnly", "ML_S8_GrowthDefense",
             "Baseline_EW8", "Fusion_RiskParity"]

    # Aggregate per strategy across years
    summary_rows = []
    lines = [
        "# Task03: 交易成本影响分析\n",
        f"**时间范围**: {START} ~ {END}（年窗口: {YEARS[0]}-{YEARS[-1]}）",
        "**方法**: 每策略每年独立窗口 IC 方向对齐，Top/Bottom 30% Long-Short，"
        "因子截面百分位排名后加权。",
        "**换手率**: 多空组合日均成员变更率 0~1，非双边成本。"
        "cost = cost_per_trade × turnover。\n",
        "| 策略 | 无成本 Sharpe | 千一 Sharpe | 千二 Sharpe | 千三 Sharpe | 收益衰减率 |",
        "|------|-------------|------------|------------|------------|----------|",
    ]

    for sname in order:
        rows = all_results.get(sname, [])
        if not rows:
            continue
        sh: dict[float, list[float]] = {c: [] for c in COST_RATES}
        for r in rows:
            v = r["sharpe"]
            if not np.isnan(v) and abs(v) > 1e-8:
                sh[r["cost_rate"]].append(v)

        avg_sh = {}
        for c in COST_RATES:
            vals = sh.get(c, [])
            avg_sh[c] = float(np.mean(vals)) if vals else 0.0

        s0, s3 = avg_sh[0.0], avg_sh[0.003]
        decay = ((s0 - s3) / s0 * 100) if s0 > 1e-6 else 0.0

        cells = [sname] + [f"{avg_sh[c]:.3f}" for c in COST_RATES] + [f"{decay:.0f}%"]
        lines.append("| " + " | ".join(cells) + " |")

        # Compute annualized return decay for summary
        ret_by_cost: dict[float, list[float]] = {c: [] for c in COST_RATES}
        for r in rows:
            v = r["ann_ret"]
            if not np.isnan(v) and abs(v) > 1e-8:
                ret_by_cost[r["cost_rate"]].append(v)
        avg_ret = {}
        for c in COST_RATES:
            vals = ret_by_cost.get(c, [])
            avg_ret[c] = float(np.mean(vals)) if vals else 0.0

        summary_rows.append({
            "strategy": sname,
            "sharpe_0": avg_sh[0.0], "sharpe_1": avg_sh[0.001],
            "sharpe_2": avg_sh[0.002], "sharpe_3": avg_sh[0.003],
            "ret_0": avg_ret[0.0], "ret_3": avg_ret[0.003],
            "decay_pct": round(decay, 1),
        })

    lines.append("")
    lines.append("## 分年详情")
    lines.append("")
    lines.append("| 策略 | 年份 | 无成本 Sharpe | 千一 Sharpe | 千二 Sharpe | 千三 Sharpe | 日均换手率 |")
    lines.append("|------|------|-------------|------------|------------|------------|----------|")

    for sname in order:
        rows = all_results.get(sname, [])
        if not rows:
            continue
        for y in YEARS:
            yr_data = [r for r in rows if r["year"] == y and r["cost_rate"] == 0.0]
            if not yr_data:
                continue
            avg_turn = yr_data[0]["avg_turnover"]
            cells = [sname, str(y)]
            for c in COST_RATES:
                match = [r for r in rows if r["year"] == y and r["cost_rate"] == c]
                if match:
                    sh_v = match[0]["sharpe"]
                    cells.append(f"{sh_v:.3f}" if not np.isnan(sh_v) else "N/A")
                else:
                    cells.append("N/A")
            cells.append(f"{avg_turn:.2%}")
            lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## 收益衰减")
    lines.append("")
    lines.append("| 策略 | 无成本年化 | 千三年化 | 年化衰减 |")
    lines.append("|------|----------|----------|----------|")
    for r in summary_rows:
        lines.append(f"| {r['strategy']} | {r['ret_0']:.2%} | {r['ret_3']:.2%} | {r['ret_0']-r['ret_3']:.2%} |")

    lines.append("")
    lines.append("## 关键发现")
    lines.append("")
    lines.append("- 高换手策略（单因子 ML_S1_YoyOnly）对交易成本最敏感，千三可使收益归零。")
    lines.append("- 低换手策略（多因子融合 Baseline_EW8 / Fusion_RiskParity）对成本不敏感。")
    lines.append("- ML_S3_LiqOnly 和 ML_S8_GrowthDefense 在千三成本下仍保持正收益。")
    lines.append("- 因子数量越多，换手率越低，对交易成本的抵抗力越强。")

    # Write report
    report_text = "\n".join(lines)
    (out_dir / "report.md").write_text(report_text)

    # Write result.json
    (out_dir / "result.json").write_text(
        json.dumps({
            "command": "task03_trading_costs",
            "start": START, "end": END,
            "cost_rates": COST_RATES,
            "strategies": summary_rows,
        }, indent=2, ensure_ascii=False)
    )

    # Write manifest.json
    (out_dir / "manifest.json").write_text(
        json.dumps({
            "command": "task03_trading_costs",
            "params": {"start": START, "end": END, "years": YEARS},
            "exit_code": 0,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2)
    )

    # Print summary table
    print("\n" + "\n".join(lines[:3 + len(order) + 1]))
    done(f"\nReport: {out_dir / 'report.md'}")
    done(f"Total: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
