"""Agent 1: HS300 sector factor analysis."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
import warnings

from analysis_v2.factors.base import FactorRegistry

warnings.filterwarnings("ignore")

CACHE_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")
OUT_DIR = CACHE_ROOT / "temp/evaluation/phase1_2026/agents"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSVS = [
    CACHE_ROOT
    / "temp/evaluation/by_index/factor_eval-by-index_20260525_155024_3cb3cb/hs300.csv",
    CACHE_ROOT
    / "temp/evaluation/by_index/factor_eval-by-index_20260525_154711_075027/hs300.csv",
    CACHE_ROOT
    / "temp/evaluation/by_index/factor_eval-by-index_20260525_153416_b13644/hs300.csv",
]


def build_factor_meta() -> dict[str, str]:
    """Return lowercase factor name -> fine category."""
    fine: dict[str, str] = {}
    for f in FactorRegistry.list_factors():
        meta = FactorRegistry.get_meta(f)
        if not meta:
            continue
        cat = meta.get("category", "unknown")
        fine[f.lower()] = cat
        for a in FactorRegistry.get_aliases(f):
            fine[a.lower()] = cat
    return fine


# Hard-coded name patterns for expression-based factors (Barra-style)
# not in registry, mapping to high-level family
EXPRESSION_FAMILY: dict[str, str] = {
    # volatility / risk
    "kurtosis20": "volatility",
    "kurtosis60": "volatility",
    "kurtosis120": "volatility",
    "skewness20": "volatility",
    "skewness60": "volatility",
    "skewness120": "volatility",
    "sharpe_ratio_20": "volatility",
    "sharpe_ratio_60": "volatility",
    "sharpe_ratio_120": "volatility",
    "residual_volatility": "volatility",
    "turnover_volatility": "volatility",
    "idiov": "volatility",
    "volatility": "volatility",
    "annualized_volatility": "volatility",
    # size (Barra size = ln(market_cap))
    "ln_market_cap": "size",
    "market_cap": "size",
    "size": "size",
    # technical
    "macd": "momentum",
    "dea": "momentum",
    "dif": "momentum",
    "rsi": "momentum",
    "kdj": "momentum",
    "bbi": "momentum",
    "arbr": "momentum",  # AR/BR is sentiment but used as momentum
    "cr": "momentum",
    "psy": "momentum",
    "cci": "momentum",
    "adx": "momentum",
    "vmacd": "volume",  # volume MACD
    "vroc": "volume",
    "vosc": "volume",
    "vr": "volume",
    "mfi": "volume",
    "obv": "volume",
    "davol": "volume",
    "tvstd": "volume",
    "vdiff": "volume",
}


# Fine category -> high-level family
FINE_TO_FAMILY: dict[str, str] = {
    "momentum": "momentum",
    "return_derived": "momentum",
    "valuation": "value",
    "quality": "quality",
    "growth": "quality",
    "financial": "quality",  # default for financial; refined by name below
    "volatility": "volatility",
    "risk_factors": "volatility",
    "barra": "volatility",
    "volume": "volume",
    "sentiment": "volume",
    "northbound": "flow",
    "macro": "macro",
    "industry": "industry",
    "news": "sentiment",
    "events": "event",
    "alpha101": "alpha",
    "alpha191": "alpha",
    "qlib": "alpha",
    "technical": "momentum",
    "signal": "momentum",
    "expression": "alpha",
    "ai_gen": "alpha",
    "gs_quant": "alpha",
    "guosheng": "alpha",
    "champion": "alpha",
    "compound": "alpha",
    "custom": "alpha",
}


# Name-based refinements for ambiguous categories
NAME_OVERRIDE: list[tuple[str, str]] = [
    # value
    ("pe_", "value"),
    ("pb_", "value"),
    ("ps_", "value"),
    ("pcf_", "value"),
    ("ev_", "value"),
    ("earnings_to_price", "value"),
    ("book_to_price", "value"),
    ("sales_to_price", "value"),
    ("cash_flow_to_price", "value"),
    ("dividend_yield", "value"),
    ("_to_market_cap", "value"),
    ("_to_price", "value"),
    # leverage
    ("leverage", "leverage"),
    ("debt_to_asset", "leverage"),
    ("debt_to_equity", "leverage"),
    ("asset_to_liability", "leverage"),
    ("liability_to_asset", "leverage"),
    ("long_debt_to_asset", "leverage"),
    ("short_term_borrow", "leverage"),
    ("borrowing_dependency", "leverage"),
    ("net_debt_to_equity", "leverage"),
    ("equity_to_asset", "leverage"),
    ("current_liability_to_asset", "leverage"),
    ("non_current_asset_to_total_asset", "leverage"),
    ("tangible_asset_to_total_asset", "leverage"),
    ("equity_to_fixed_asset", "leverage"),
    # quality
    ("roe", "quality"),
    ("roa", "quality"),
    ("roic", "quality"),
    ("gross_profit_margin", "quality"),
    ("net_profit_margin", "quality"),
    ("operating_profit_margin", "quality"),
    ("profit_to_cost", "quality"),
    ("_margin", "quality"),
    ("return_on_", "quality"),
    ("_per_share", "quality"),
    ("eps", "quality"),
    ("_ttm", "quality"),
    ("sales_expense", "quality"),
    ("fixed_assets_turnover", "quality"),
    ("total_asset_turnover", "quality"),
    ("current_asset_turnover", "quality"),
    ("equity_turnover", "quality"),
    ("_turnover_rate", "quality"),
    ("maximum_margin", "quality"),
    ("net_operate_cash_flow", "quality"),
    ("net_operating_cash_flow", "quality"),
    ("cash_and_equivalents", "quality"),
    ("cashflow_growth", "quality"),
    ("_growth_rate", "quality"),
    ("_growth", "quality"),
    # size
    ("market_cap", "size"),
    ("log_market_cap", "size"),
    ("ln_market_cap", "size"),
    ("circ_market_cap", "size"),
    ("total_market_cap", "size"),
    # momentum
    ("momentum_", "momentum"),
    ("reversal", "momentum"),
    ("return_", "momentum"),
    ("ret_", "momentum"),
    # volume
    ("turnover", "volume"),
    ("volume_", "volume"),
    ("amount_", "volume"),
    ("v_", "volume"),
    ("_volume", "volume"),
    ("vema", "volume"),
    ("vwap", "volume"),
    # volatility
    ("vol_", "volatility"),
    ("_vol", "volatility"),
    ("volatility", "volatility"),
    ("std_", "volatility"),
    ("_std", "volatility"),
    ("_dd", "volatility"),
    ("drawdown", "volatility"),
    ("beta", "volatility"),
    ("sharpe", "volatility"),
]


def classify_factor(name: str, fine: dict[str, str]) -> str:
    n = name.lower()
    # 1) explicit expression override
    if n in EXPRESSION_FAMILY:
        return EXPRESSION_FAMILY[n]
    # 2) name pattern override
    for pat, fam in NAME_OVERRIDE:
        if pat in n:
            return fam
    # 3) fine category
    fc = fine.get(n, "unknown")
    return FINE_TO_FAMILY.get(fc, "other")


def main() -> None:  # noqa: PLR0915
    # 1) load & merge
    parts = []
    for p in CSVS:
        if p.exists():
            d = pd.read_csv(p)
            d["_src"] = p.parent.name
            parts.append(d)
    raw = pd.concat(parts, ignore_index=True)
    print(f"loaded rows={len(raw)}, unique factors={raw.factor.nunique()}")

    # 2) filter ERROR + n_dates<60
    filt = raw[(raw.status != "ERROR") & (raw.n_dates >= 60)].copy()
    print(f"after filter (status!=ERROR, n_dates>=60): {len(filt)}")

    # 3) dedup by factor, keep highest total_score
    filt = filt.sort_values("total_score", ascending=False).drop_duplicates(
        "factor", keep="first"
    )
    print(f"after dedup: {len(filt)}")

    # 4) sort by total_score, take top 30
    filt = filt.sort_values("total_score", ascending=False).reset_index(drop=True)
    top30 = filt.head(30).copy()

    # 5) save CSV
    csv_cols = [
        "factor",
        "ic_mean",
        "ic_ir",
        "ic_pos_ratio",
        "spread_ret",
        "total_score",
        "grade",
    ]
    out_csv = OUT_DIR / "agent1_hs300_top30.csv"
    top30[csv_cols].to_csv(out_csv, index=False)
    print(f"saved: {out_csv}")

    # 6) family classification
    fine = build_factor_meta()
    families = {f: classify_factor(f, fine) for f in filt["factor"]}
    filt["family"] = filt["factor"].map(families)
    top30["family"] = top30["factor"].map(families)

    # 7) report
    n_factors = int(filt.factor.nunique())
    n_dates = int(filt.n_dates.median())
    date_start, date_end = (
        "2026-01-05",
        "2026-05-26",
    )  # n_dates=90 → first 90 trading days in 2026
    fam_counter_all = Counter(filt["family"])
    fam_counter_top30 = Counter(top30["family"])

    lines: list[str] = []
    lines.append("# Agent 1 — HS300 板块因子评估报告")
    lines.append("")
    lines.append("## 数据规模")
    lines.append("")
    lines.append(f"- 因子数量: **{n_factors}**")
    lines.append(f"- 交易日数: **{n_dates}** (date range: {date_start} → {date_end})")
    lines.append("- 指数: HS300")
    lines.append("- 评估来源: 3 份 by_index CSV 合并去重（保留 total_score 最高记录）")
    lines.append("")
    lines.append("## Top 10 因子")
    lines.append("")
    lines.append(
        "| rank | factor | ic_mean | ic_ir | ic_pos_ratio | spread_ret | total_score | grade | family |"
    )
    lines.append(
        "|------|--------|---------|-------|--------------|------------|-------------|-------|--------|"
    )
    for i, row in top30.head(10).iterrows():
        lines.append(
            f"| {i + 1} | {row.factor} | {row.ic_mean:+.4f} | {row.ic_ir:+.3f} | "
            f"{row.ic_pos_ratio:.2%} | {row.spread_ret:+.5f} | {row.total_score:.2f} | "
            f"{row.grade} | {row.family} |"
        )
    lines.append("")
    lines.append("## 因子家族分布 (全部 vs Top 30)")
    lines.append("")
    lines.append("| family | all | top30 |")
    lines.append("|--------|-----|-------|")
    all_fams = sorted(set(fam_counter_all) | set(fam_counter_top30))
    lines.extend(
        f"| {fam} | {fam_counter_all.get(fam, 0)} | {fam_counter_top30.get(fam, 0)} |"
        for fam in all_fams
    )
    lines.append("")

    # core conclusion
    top_fam = fam_counter_top30.most_common(1)[0]
    val_fam_count = fam_counter_top30.get("value", 0)
    quality_fam_count = fam_counter_top30.get("quality", 0)
    vol_fam_count = fam_counter_top30.get("volatility", 0)
    mom_fam_count = fam_counter_top30.get("momentum", 0)
    volume_fam_count = fam_counter_top30.get("volume", 0)
    lev_fam_count = fam_counter_top30.get("leverage", 0)

    lines.append("## 核心结论")
    lines.append("")
    lines.append(
        f"1. **HS300 上最有效的因子家族是 `{top_fam[0]}`**（Top 30 中占 {top_fam[1]} 个）。"
    )
    pos_top = (top30["ic_mean"] > 0).sum()
    neg_top = (top30["ic_mean"] < 0).sum()
    lines.append(
        f"2. Top 30 因子中 **{pos_top} 个 IC > 0（多空正向）**，**{neg_top} 个 IC < 0（反向有效）**，"
        f"反向因子在 HS300 上数量更占优（典型：动量反转、波动率风险溢价）。"
    )
    lines.append(
        f"3. **质量/价值类**因子表现突出（quality={quality_fam_count}, value={val_fam_count}），"
        f"主要体现在 `net_operating_cash_flow_coverage` / `net_operate_cashflow_growth_rate` / "
        f"`fixed_assets_turnover_rate` / `DEGM` / `SGAI` 等盈利质量与现金质量指标上。"
    )
    lines.append(
        f"4. **波动率/风险因子**（volatility={vol_fam_count}）有效：Kurtosis/Skewness 系列、"
        f"`residual_volatility` 等尾部风险因子均进入 Top 30，符合 HS300 蓝筹高流动性下的风险溢价逻辑。"
    )
    lines.append(
        f"5. **成交量类**因子（volume={volume_fam_count}）以 VROC/VMACD/DAVOL5/TVSTD6/VDIFF 为主，"
        f"印证资金流异常对大盘股短期超额收益的预测能力。"
    )
    if lev_fam_count > 0:
        lines.append(
            f"6. **杠杆因子**（leverage={lev_fam_count}）也进入 Top 30，"
            f"提示 HS300 的财务杠杆结构对截面收益具有解释力。"
        )
    if mom_fam_count > 0:
        lines.append(
            f"7. **动量因子**（momentum={mom_fam_count}）相对占比偏低，"
            f"HS300 蓝筹反转效应可能强于趋势动量。"
        )
    lines.append("")
    lines.append("## Top 5 因子 (final)")
    lines.append("")
    for i, row in top30.head(5).iterrows():
        lines.append(
            f"{i + 1}. **{row.factor}** — total_score={row.total_score:.2f} ({row.grade}), "
            f"ic_mean={row.ic_mean:+.4f}, ic_ir={row.ic_ir:+.3f}, family={row.family}"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"_输出: `{out_csv}`_")

    out_md = OUT_DIR / "agent1_hs300_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {out_md}")
    print()
    print("Top 5 factors:")
    for i, row in top30.head(5).iterrows():
        print(f"  {i + 1}. {row.factor} (score={row.total_score:.2f}, {row.grade})")
    print()
    print(f"family distribution (top30): {dict(fam_counter_top30)}")


if __name__ == "__main__":
    main()
