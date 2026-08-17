"""评估数据不变性因子（Level 1-3）在近期市场的收益空间（2024-01 ~ 2026-07）"""

from pathlib import Path

import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core.factor_cache import FactorCache

OUT = Path("data_cache/temp/research/invariant_factor_returns_20260707.md")
OUT.parent.mkdir(parents=True, exist_ok=True)

cache = FactorCache()
eval = FactorEval()
start, end = "2024-01-01", "2026-07-01"

l1_names = [
    "delta_roe",
    "delta_roa1",
    "delta_margin",
    "leverage",
    "debt_to_asset_ratio",
    "market_leverage",
    "debt_to_equity_ratio",
    "accrual",
    "defense_accrual_proxy",
    "gross_profitability",
    "leverage_quality",
]
l2_names = [
    "pe_ratio",
    "pb_ratio",
    "volatility_20",
    "volatility_60",
    "atr_norm",
    "cmf_20",
]
l3_names = [
    "bias_5",
    "bias_10",
    "bias_20",
    "bias_60",
    "reversal_10",
    "momentum_10",
    "momentum",
]

candidate_names = l1_names + l2_names + l3_names
l1_set, l2_set, l3_set = set(l1_names), set(l2_names), set(l3_names)

avail = cache.availability(candidate_names, start, end)
skip = [n for n in candidate_names if avail[n]["coverage"] < 0.05]
available = [n for n in candidate_names if n not in skip]

ohlcv = cache.load_market_panel(start, end)
close = ohlcv["close"]
returns = close.pct_change().shift(-1).iloc[:-1]


def _aligned(name: str, rets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    f = cache.get(name, start, end, ohlcv_fallback=False)
    if f.empty:
        return None
    common_symbols = f.columns.intersection(rets.columns)
    if len(common_symbols) < 50:
        return None
    f = f[common_symbols]
    ra = rets[common_symbols]
    common_dates = f.index.intersection(ra.index)
    f = f.loc[common_dates]
    ra = ra.loc[common_dates]
    if len(common_dates) < 20:
        return None
    f = f.dropna(how="all").dropna(axis=1, how="all")
    if f.empty or f.shape[1] < 50:
        return None
    ra = ra.loc[f.index, f.columns]
    return f, ra


results = []
for name in available:
    aligned = _aligned(name, returns)
    if aligned is None:
        continue
    f, ra = aligned
    ic_series = eval.ic(f, ra, min_stocks=30).dropna()
    if len(ic_series) < 10:
        continue
    ic_sum = eval.ic_summary(ic_series)
    grp = eval.group_returns(f, ra, n_groups=5)
    spread = (
        float(grp.iloc[-1]["mean"] - grp.iloc[0]["mean"]) if not grp.empty else None
    )
    ic_sr = eval.ir(ic_series, window=60).dropna()
    ir_latest = float(ic_sr.iloc[-1]) if len(ic_sr) > 0 else None
    results.append(
        {
            "name": name,
            "level": "L1" if name in l1_set else ("L2" if name in l2_set else "L3"),
            "ic_mean": ic_sum["mean_ic"],
            "ic_std": ic_sum.get("std_ic", ic_sum.get("ic_std", 0)),
            "ir": ic_sum["ir"],
            "t_stat": ic_sum["t_stat"],
            "p_value": ic_sum.get("p_value", None),
            "spread": spread,
            "n_ic_dates": len(ic_series),
            "coverage": avail[name].get("coverage", 0),
        }
    )

df = pd.DataFrame(results)
df = df.sort_values("ic_mean", ascending=False)

lines = []
lines.append("# 数据不变性因子近期收益空间评估 (2024-01 ~ 2026-07)")
lines.append("")
lines.append("- **评估日期**: 2026-07-07")
lines.append(f"- **时间窗口**: {start} ~ {end}")
lines.append("- **股票范围**: 全市场（自动过滤 nan）")
lines.append("- **因子日收益关系**: 截面 rank IC (Spearman) + 日频分组等权收益")
lines.append("- **评估工具**: `FactorCache` + `FactorEval`")
lines.append("")

lines.append("---")
lines.append("## 总体结果")
lines.append("")
lines.append(
    f"共评估 {len(df)} 个因子（L1: {len([r for r in results if r['level'] == 'L1'])}, "
    f"L2: {len([r for r in results if r['level'] == 'L2'])}, "
    f"L3: {len([r for r in results if r['level'] == 'L3'])}）。"
)
lines.append("")

sig = df[df["ic_mean"].abs() > 0.02]
lines.append(f"- **|IC|>0.02 显著**: {len(sig)} 个 → {', '.join(sig['name'].tolist())}")
ir_sig = df[(df["ir"].abs() > 0.3) & (df["ic_mean"].abs() > 0.02)]
lines.append(
    f"- **IR>0.3 且 |IC|>0.02**: {len(ir_sig)} 个 → {', '.join(ir_sig['name'].tolist())}"
)
lines.append("")

lines.append("---")
lines.append("## 各因子 IC/IR/分组收益")
lines.append("")

lines.append(
    "| 层级 | 因子名 | IC_mean | IR | t_stat | spread(5-1) | 日覆盖 | 数据覆盖 |"
)
lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
for _, r in df.iterrows():
    lines.append(
        f"| {r['level']} | {r['name']:35s} | {r['ic_mean']:+.5f} | {r['ir']:.3f} | "
        f"{r['t_stat']:+.3f} | {r['spread']:+.5f} | {r['n_ic_dates']} | {r['coverage']:.2f} |"
    )

lines.append("")
lines.append("---")
lines.append("## 分层分析")
lines.append("")


def level_analysis(level_name, level_set, df):
    lines = []
    sub = df[df["name"].isin(level_set)]
    lines.append(f"### {level_name}")
    lines.append("")
    for _, r in sub.iterrows():
        f = cache.get(r["name"], start, end, ohlcv_fallback=False)
        if f.empty:
            continue
        ra = returns[f.columns.intersection(returns.columns)]
        cd = f.index.intersection(ra.index)
        f = f.loc[cd].dropna(how="all").dropna(axis=1, how="all")
        ra = ra.loc[f.index, f.columns]
        grp = eval.group_returns(f, ra, n_groups=5)
        if grp.empty:
            continue
        lines.append(f"**{r['name']}**: IC={r['ic_mean']:+.5f}, IR={r['ir']:.3f}")
        lines.append("")
        lines.append("| 分组 | 日均收益 | 年化夏普 | 累计 |")
        lines.append("|:---:|:---:|:---:|:---:|")
        for _, g in grp.iterrows():
            cum_str = (
                f"+{g['cum_return'] * 100:.1f}%"
                if g["cum_return"] >= 0
                else f"{g['cum_return'] * 100:.1f}%"
            )
            lines.append(
                f"| G{g['group'] + 1} | {g['mean']:+.5f} | {g['sharpe']:.3f} | {cum_str} |"
            )
        lines.append("")
    return "\n".join(lines)


l1_available = [
    r["name"] for r in results if r["level"] == "L1" and r["n_ic_dates"] > 10
]
l2_available = [
    r["name"] for r in results if r["level"] == "L2" and r["n_ic_dates"] > 10
]
l3_available = [
    r["name"] for r in results if r["level"] == "L3" and r["n_ic_dates"] > 10
]

for r in results:
    if r["level"] != "L1" or r["n_ic_dates"] < 10:
        continue
    aligned = _aligned(r["name"], returns)
    if aligned is None:
        continue
    f_al, ra_al = aligned
    grp = eval.group_returns(f_al, ra_al, n_groups=5)
    if grp.empty:
        continue
    lines.append(f"### L1 — {r['name']}")
    lines.append("")
    lines.append(
        f"**IC_mean**: {r['ic_mean']:+.5f} | **IR**: {r['ir']:.3f} | **t**: {r['t_stat']:+.3f}"
    )
    lines.append("")
    lines.append("| 分组 | 日均收益 | 年化夏普 | 区间累计 |")
    lines.append("|:---:|:---:|:---:|:---:|")
    for _, g in grp.iterrows():
        cum_str = f"{g['cum_return'] * 100:+.2f}%"
        lines.append(
            f"| G{g['group'] + 1} | {g['mean']:+.5f} | {g['sharpe']:.3f} | {cum_str} |"
        )
    lines.append("")

for r in results:
    if r["level"] != "L2" or r["n_ic_dates"] < 10:
        continue
    aligned = _aligned(r["name"], returns)
    if aligned is None:
        continue
    f_al, ra_al = aligned
    grp = eval.group_returns(f_al, ra_al, n_groups=5)
    if grp.empty:
        continue
    lines.append(f"### L2 — {r['name']}")
    lines.append("")
    lines.append(
        f"**IC_mean**: {r['ic_mean']:+.5f} | **IR**: {r['ir']:.3f} | **t**: {r['t_stat']:+.3f}"
    )
    lines.append("")
    lines.append("| 分组 | 日均收益 | 年化夏普 | 区间累计 |")
    lines.append("|:---:|:---:|:---:|:---:|")
    for _, g in grp.iterrows():
        cum_str = f"{g['cum_return'] * 100:+.2f}%"
        lines.append(
            f"| G{g['group'] + 1} | {g['mean']:+.5f} | {g['sharpe']:.3f} | {cum_str} |"
        )
    lines.append("")

for r in results:
    if r["level"] != "L3" or r["n_ic_dates"] < 10:
        continue
    aligned = _aligned(r["name"], returns)
    if aligned is None:
        continue
    f_al, ra_al = aligned
    grp = eval.group_returns(f_al, ra_al, n_groups=5)
    if grp.empty:
        continue
    lines.append(f"### L3 — {r['name']}")
    lines.append("")
    lines.append(
        f"**IC_mean**: {r['ic_mean']:+.5f} | **IR**: {r['ir']:.3f} | **t**: {r['t_stat']:+.3f}"
    )
    lines.append("")
    lines.append("| 分组 | 日均收益 | 年化夏普 | 区间累计 |")
    lines.append("|:---:|:---:|:---:|:---:|")
    for _, g in grp.iterrows():
        cum_str = f"{g['cum_return'] * 100:+.2f}%"
        lines.append(
            f"| G{g['group'] + 1} | {g['mean']:+.5f} | {g['sharpe']:.3f} | {cum_str} |"
        )
    lines.append("")

lines.append("---")
lines.append("## 结论")
lines.append("")

# 对比文档中的历史结论
strong = df[df["ic_mean"].abs() > 0.02].sort_values("ic_mean", ascending=False)
weak = df[df["ic_mean"].abs() <= 0.02]

lines.append("### 仍有收益空间的因子")
lines.append("")
for _, r in strong.iterrows():
    lines.append(
        f"- **{r['name']}**: IC={r['ic_mean']:+.5f}, IR={r['ir']:.3f}, spread={r['spread']:+.5f}"
    )
lines.append("")

lines.append("### 已磨平/不显著的因子")
lines.append("")
for _, r in weak.iterrows():
    lines.append(
        f"- **{r['name']}**: IC={r['ic_mean']:+.5f}, IR={r['ir']:.3f}, spread={r['spread']:+.5f}"
    )
lines.append("")

lines.append("### 与历史结论的对比")
lines.append("")
lines.append("参考 `alpha_autopsy_complete.md` §三 时效分层 和 §四 衰减诊断：")
lines.append("")
lines.append("| 因子 | 历史判断 | 近期结果 | 一致性 |")
lines.append("|:---|:---|:---|:---:|")
for _, r in df.iterrows():
    name = r["name"]
    if name in ["pe_ratio", "pb_ratio"]:
        hist = "§四: 价值存活（但痛苦），衰减 ~26%"
    elif name in ["volatility_20", "volatility_60", "atr_norm"]:
        hist = "§四: 低波最稳健，衰减 ~20%；§三: 中长周期有效"
    elif name in ["bias_5", "bias_10", "bias_20", "bias_60"]:
        hist = "§六: 均值回复 (BIAS)，行为常数（极慢衰减）"
    elif name in ["reversal_10", "momentum_10"]:
        hist = "§四: 短期反转有条件存活（衰减~50%）；动量衰减~40%"
    elif name in ["leverage", "debt_to_asset_ratio"]:
        hist = "§六: 高杠杆→高风险（会计恒等式，100%不变）"
    elif "accrual" in name or "delta" in name:
        hist = "§四: 应计异象衰减~58%，因零售主导衰减较慢"
    else:
        hist = "—"
    if abs(r["ic_mean"]) > 0.02:
        consist = "✅ 一致，仍有信号"
    elif abs(r["ic_mean"]) > 0.01:
        consist = "🟡 减弱，方向尚存"
    else:
        consist = "🔴 已磨平"
    lines.append(
        f"| {name} | {hist} | IC={r['ic_mean']:+.5f}, IR={r['ir']:.3f} | {consist} |"
    )

lines.append("")
lines.append("### 剩余空间估算")
lines.append("")
for _, r in df.iterrows():
    abs_ic = abs(r["ic_mean"])
    if abs_ic > 0.02:
        remain = f"尚存 {abs_ic * 100:.2f}% 日均IC，可继续使用"
    elif abs_ic > 0.01:
        remain = f"仅存 {abs_ic * 100:.2f}% 日均IC，建议正交化后使用"
    else:
        remain = f"IC仅 {abs_ic * 100:.2f}%，已无实用空间"
    lines.append(f"- **{r['name']}**: {remain}")

OUT.write_text("\n".join(lines))
print(f"Report written to {OUT}")
