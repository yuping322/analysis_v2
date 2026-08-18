#!/usr/bin/env python3
"""
f06: 逆波动率融合 — 权重 ∝ 1/σ_i，按月调仓，60天滚动训练。

对比：等权 baseline vs 逆波动率加权。
每月末：算过去60天每因子 Long-Short 日收益的 std，权重 = (1/σ_i)/sum(1/σ_j)。
下月按该权重融合因子截面 rank → 选 top/bot 30% 做 Long-Short。

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/f06_inverse_vol.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache

warnings.filterwarnings("ignore")

cache = FactorCache()

DATA_START = "2024-01-01"
DATA_END = "2026-06-01"

FACTOR_NAMES = [
    "pb_ratio",
    "pe_ratio",
    "market_cap",
    "turnover_rate",
    "momentum",
    "residual_volatility",
    "ln_volume_mean_1m",
    "alpha_composite_score",
]

TRAIN_WINDOW = 60
TOP_BOT_PCT = 0.30

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/fusion_f06_{TS}")
OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()


def compute_str(
    factor_panels: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    scores = []
    for _name, panel in factor_panels.items():
        if panel.empty:
            continue
        scores.append(panel.rank(axis=1, pct=True))
    if not scores:
        return pd.DataFrame()
    return pd.concat(scores, axis=0).groupby(level=0).mean()


def load_data() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    factors_dict = cache.get_many(
        FACTOR_NAMES,
        DATA_START,
        DATA_END,
        ffill_days=3,
        return_format="dict",
    )
    for name in FACTOR_NAMES:
        if name not in factors_dict:
            print(f"  WARN: missing factor {name}")
    str_panel = compute_str(factors_dict)
    factors_dict["str_score"] = str_panel

    ohlcv = cache.load_market_panel(DATA_START, DATA_END, columns=["close"])
    close_panel = ohlcv.get("close", pd.DataFrame())
    daily_ret = cache.daily_returns(DATA_START, DATA_END)

    common_symbols = close_panel.columns.intersection(daily_ret.columns)
    close_panel = close_panel[common_symbols]
    daily_ret = daily_ret[common_symbols]

    return factors_dict, daily_ret, close_panel


def compute_ls_daily_returns(
    score_panel: pd.DataFrame,
    daily_ret: pd.DataFrame,
) -> pd.Series:
    ls = []
    idx = []
    for dt in score_panel.index:
        if dt not in daily_ret.index:
            continue
        scores = score_panel.loc[dt].dropna()
        ret = daily_ret.loc[dt]
        common = scores.index.intersection(ret.index)
        if len(common) < 20:
            continue
        scores = scores[common]
        ret = ret[common]
        n = max(int(len(scores) * TOP_BOT_PCT), 1)
        top = scores.nlargest(n).index
        bot = scores.nsmallest(n).index
        ls.append(float(ret[top].mean() - ret[bot].mean()))
        idx.append(dt)
    return pd.Series(ls, index=idx, name="long_short")


def compute_rank_scores(
    factors: dict[str, pd.DataFrame],
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    all_dates = sorted(set.intersection(*[set(f.index) for f in factors.values()]))
    scores_by_date = {}
    for dt in all_dates:
        factor_vals = {}
        valid_stocks = None
        for name, panel in factors.items():
            if dt not in panel.index:
                continue
            vals = panel.loc[dt].dropna()
            if len(vals) < 100:
                continue
            if valid_stocks is None:
                valid_stocks = set(vals.index)
            else:
                valid_stocks &= set(vals.index)
            factor_vals[name] = vals
        if valid_stocks is None or len(valid_stocks) < 50:
            continue
        stocks = sorted(valid_stocks)
        combined = pd.Series(0.0, index=stocks)
        total_w = 0.0
        for name, vals in factor_vals.items():
            w = weights.get(name, 1.0) if weights else 1.0
            r = vals[stocks].rank(pct=True)
            combined += w * r
            total_w += w
        if total_w > 0:
            combined /= total_w
        scores_by_date[dt] = combined
    return pd.DataFrame(scores_by_date).T


def summary_stats(returns: pd.Series, annual_factor: float = 252) -> dict:
    ret = returns.dropna()
    if len(ret) < 5:
        return {
            "sharpe": 0,
            "ann_ret": 0,
            "std": 0,
            "max_dd": 0,
            "n_days": len(ret),
            "total_return": 0,
        }
    ann_ret = float(ret.mean() * annual_factor)
    std = float(ret.std() * np.sqrt(annual_factor))
    sharpe = ann_ret / std if std > 1e-10 else 0.0
    cum = (1 + ret).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    return {
        "sharpe": round(sharpe, 4),
        "ann_ret": round(ann_ret, 6),
        "std": round(std, 6),
        "max_dd": round(float(dd.min()), 6),
        "n_days": len(ret),
        "total_return": round(float(cum.iloc[-1] - 1), 6),
    }


def main():
    print("=" * 60)
    print("f06: 逆波动率融合 (Inverse Vol Weighting)")
    print("=" * 60)

    t = time.time()
    factors, daily_ret, _close = load_data()
    print(f"\n[数据] 加载完成 ({time.time() - t:.1f}s)")
    print(f"  因子: {sorted(factors.keys())}")
    print(f"  日收益: {daily_ret.shape}")

    all_dates = sorted(
        set.intersection(
            *[set(f.index) for f in factors.values()],
            set(daily_ret.index),
        )
    )
    print(f"  共 {len(all_dates)} 交易日")

    # ── Monthly rebalance schedule ──
    all_months = sorted(set((d.year, d.month) for d in all_dates))
    rebalance_dates: list[pd.Timestamp] = []
    for y, m in all_months:
        month_dates = [d for d in all_dates if d.year == y and d.month == m]
        if month_dates:
            rebalance_dates.append(month_dates[-1])

    # Day after each rebalance → use for scoring
    score_dates: list[pd.Timestamp] = []
    for _i, rd in enumerate(rebalance_dates):
        future = [d for d in all_dates if d > rd]
        if future:
            score_dates.append(future[0])
    score_dates = [d for d in score_dates if d < all_dates[-1]]

    print(f"\n[调仓] {len(score_dates)} 个月度调仓点")

    # ── Pre-compute factor LS daily returns for training ──
    # For each factor, compute daily Long-Short returns over full history
    factor_ls: dict[str, pd.Series] = {}
    for name in sorted(factors.keys()):
        panel = factors[name]
        ls = compute_ls_daily_returns(panel, daily_ret)
        factor_ls[name] = ls

    # ── Roll: for each score_date, train on past 60d to get weights ──
    ls_inv_vol_total: pd.Series = pd.Series(dtype=float)
    weight_history: list[dict] = []

    for si, sd in enumerate(score_dates):
        train_end = sd
        train_start_candidate = sd - pd.Timedelta(days=120)
        train_dates = [d for d in all_dates if train_start_candidate <= d < train_end][
            -TRAIN_WINDOW:
        ]

        # Inverse vol: compute weights from past 60d LS std of each factor
        train_stds = {}
        for name, ls_series in factor_ls.items():
            ls_in_window = ls_series[ls_series.index.isin(train_dates)]
            if len(ls_in_window) >= 10:
                train_stds[name] = float(ls_in_window.std())

        if len(train_stds) >= 2:
            inv_vols = {n: 1.0 / max(s, 1e-10) for n, s in train_stds.items()}
            total = sum(inv_vols.values())
            weights = {n: v / total for n, v in inv_vols.items()}
        else:
            weights = {n: 1.0 / len(factors) for n in factors}

        weight_history.append(
            {
                "date": str(sd.date()),
                **{n: round(w, 4) for n, w in sorted(weights.items())},
            }
        )

        # ── Inverse-vol scores (month by month) ──
        month_dates = [d for d in all_dates if sd <= d]
        if si + 1 < len(score_dates):
            month_dates = [d for d in month_dates if d < score_dates[si + 1]]
        if not month_dates:
            continue
        month_factors = {
            n: p.loc[month_dates]
            for n, p in factors.items()
            if any(d in p.index for d in month_dates)
        }
        scores_inv = compute_rank_scores(month_factors, weights)
        ls_inv_month = compute_ls_daily_returns(scores_inv, daily_ret)
        ls_inv_vol_total = pd.concat([ls_inv_vol_total, ls_inv_month])

        best_factor = max(weights, key=weights.get)
        print(
            f"  [{si:2d}] {sd.date()!s}  best={best_factor}:{weights[best_factor]:.3f}  "
            f"worst={min(weights, key=weights.get)}:{min(weights.values()):.3f}"
        )

    equal_scores = compute_rank_scores(factors)
    ls_equal = compute_ls_daily_returns(equal_scores, daily_ret)

    stats_equal = summary_stats(ls_equal)
    stats_inv = summary_stats(ls_inv_vol_total)

    # ── Report ──
    print(f"\n{'=' * 60}")
    print("绩效对比 (Long-Short 30%)")
    print(f"{'=' * 60}")
    result = {
        "inverse_vol": {
            "strategy": "逆波动率融合",
            **stats_inv,
        },
        "equal_weight": {
            "strategy": "等权 baseline",
            **stats_equal,
        },
    }
    df = pd.DataFrame(result).T
    print(
        df[["sharpe", "ann_ret", "std", "max_dd", "total_return", "n_days"]].to_string()
    )

    inv_sharpe = round(stats_inv["sharpe"], 4)
    eq_sharpe = round(stats_equal["sharpe"], 4)
    inv_mdd = round(stats_inv["max_dd"], 4)
    eq_mdd = round(stats_equal["max_dd"], 4)
    delta_s = inv_sharpe - eq_sharpe
    delta_m = inv_mdd - eq_mdd

    if inv_sharpe > eq_sharpe and inv_mdd > eq_mdd:
        verdict = "双向改善 — 稳健方案 (Sharpe↑ MDD↓)"
    elif inv_sharpe > eq_sharpe:
        verdict = "Sharpe 提升但 MDD 恶化 — 需谨慎"
    elif inv_sharpe < eq_sharpe:
        verdict = "未跑赢等权 — 逆波动率在此因子集无效"
    else:
        verdict = "绩效接近，无显著差异"

    result["verdict"] = verdict
    result["delta"] = {"sharpe": delta_s, "max_dd": delta_m}

    with (OUT / "result.json").open("w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    with (OUT / "report.md").open("w") as f:
        f.write("# f06: 逆波动率融合\n\n")
        f.write(f"运行时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"## 结论\n\n**{verdict}**\n\n")
        f.write(
            f"- Sharpe: 逆波动率 {inv_sharpe} vs 等权 {eq_sharpe} (Δ {delta_s:+.4f})\n"
        )
        f.write(
            f"- MDD:    逆波动率 {inv_mdd:.2%} vs 等权 {eq_mdd:.2%} (Δ {delta_m:+.4f})\n\n"
        )
        f.write(f"## 绩效对比 (Long-Short {int(TOP_BOT_PCT * 100)}%)\n\n")
        f.write("| 指标 | 逆波动率 | 等权 |\n|---|---|---|\n")
        for k in ["sharpe", "ann_ret", "std", "max_dd", "total_return", "n_days"]:
            a = result["inverse_vol"].get(k, "")
            b = result["equal_weight"].get(k, "")
            f.write(f"| **{k}** | {a} | {b} |\n")
        f.write("\n## 权重历史\n\n")
        wh = pd.DataFrame(weight_history)
        f.write(wh.to_string())
        f.write("\n\n## 因子\n\n")
        f.write(", ".join(sorted(factors.keys())))
        f.write("\n\n## 方案对比（概念）\n\n")
        f.write("| 方案 | 权重公式 | 难度 | 稳健性 |\n|---|---|---|---|\n")
        f.write("| 逆波动率 | 1/σ_i | 极简 | 高（忽略相关性） |\n")
        f.write("| 风险平价 | diag(Σ)^-1 | 中 | 较高（仅用对角线） |\n")
        f.write("| 最小方差 | 1/(Σ·1) | 高 | 低（需协方差矩阵逆） |\n")

    ls_inv_vol_total.name = "inverse_vol"
    ls_equal.name = "equal"
    ls_df = pd.concat([ls_inv_vol_total, ls_equal], axis=1)
    ls_df.to_csv(OUT / "ls_returns.csv")
    pd.DataFrame(weight_history).to_csv(OUT / "weight_history.csv", index=False)

    print(f"\n[输出] {OUT}/")
    print(f"    耗时: {time.time() - t0:.1f}s")

    print(
        f"\n[结论] 逆波动率 vs 等权: Sharpe {delta_s:+.4f}, MDD {delta_m:+.4f} — {verdict}"
    )

    print("\n[MDD 对比]")
    print(f"  等权 baseline: {eq_mdd:.2%}")
    print(f"  逆波动率:      {inv_mdd:.2%}")

    # Compare to min-variance / risk-parity conceptually
    print("\n[方案对比]")
    print("  最小方差:   权重 ∝ 1/Σ·1  (需要协方差矩阵逆，不稳定 N>252)")
    print(f"  风险平价:   权重 ∝ diag(Σ)^{-1} (使每因子风险贡献相等)")
    print("  逆波动率:   权重 ∝ 1/σ_i (忽略相关性，最简启发式)")
    print(
        f"  逆波动率 MDD {inv_mdd:.2%} vs 等权 {eq_mdd:.2%} — "
        f"{'优于' if inv_mdd > eq_mdd else '劣于' if inv_mdd < eq_mdd else '持平'}等权"
        f" ({'双向改善' if inv_sharpe > eq_sharpe and inv_mdd > eq_mdd else '单向改善' if inv_sharpe > eq_sharpe else '劣化'})"
    )


if __name__ == "__main__":
    main()
