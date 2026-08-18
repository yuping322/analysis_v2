#!/usr/bin/env python3
"""
维度映射扩展脚本
================
基于已有 computed-not-mapped 因子，将 13 维度从 34 个代理扩展为完整映射。

1. 读取 factor_status.csv + factor_ic_30d_full.csv
2. 用语义规则将 152 个未映射因子分类到 13 维度
3. 生成扩展后的维度覆盖报告
4. 生成 docs/ 可用的映射表

输出:
  data_cache/temp/evaluation/market_analysis/factor_audit/dimension_coverage_r3.csv
  data_cache/temp/evaluation/market_analysis/factor_audit/factor_dimension_mapping_full.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

OUT_DIR = Path("data_cache/temp/evaluation/market_analysis/factor_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 精确映射表（按实际因子名）
SPECIAL_MAP: dict[str, str] = {
    # ── Defense (低波+价值+质量) ──
    "residual_volatility": "Defense",
    "book_to_price_ratio": "Defense",
    "roe_ttm": "Defense",
    "beta": "Defense",
    "raw_beta": "Defense",
    "roe_pct": "Defense",
    "roa_ttm": "Defense",
    "roic_ttm": "Defense",
    "historical_sigma": "Defense",
    "daily_standard_deviation": "Defense",
    # ── Alpha (动量) ──
    "momentum": "Alpha",
    "ROC60": "Alpha",
    "ROC120": "Alpha",
    "cumulative_range": "Alpha",
    "relative_strength": "Alpha",
    "sharpe_ratio_20": "Alpha",
    "sharpe_ratio_60": "Alpha",
    "sharpe_ratio_120": "Alpha",
    "fifty_two_week_close_rank": "Alpha",
    "Price1M": "Alpha",
    "Price3M": "Alpha",
    "Price1Y": "Alpha",
    "Rank1M": "Alpha",
    "future_return_1d": "Alpha",
    # ── SMB (小盘) ──
    "size": "SMB",
    "market_cap": "SMB",
    "circulating_market_cap": "SMB",
    "natural_log_of_market_cap": "SMB",
    "cube_of_size": "SMB",
    "non_linear_size": "SMB",
    "price_no_fq": "SMB",
    "net_asset_per_share": "SMB",
    # ── Theme (短线题材) ──
    "turnover_volatility": "Theme",
    "average_share_turnover_quarterly": "Theme",
    "money_flow_20": "Theme",
    "AR": "Theme",
    "BR": "Theme",
    "ARBR": "Theme",
    "VR": "Theme",
    "WVAD": "Theme",
    "MAWVAD": "Theme",
    "share_turnover_monthly": "Theme",
    # ── Growth (成长性) ──
    "growth": "Growth",
    "earnings_growth": "Growth",
    "sales_growth": "Growth",
    "net_profit_ttm": "Growth",
    "operating_profit_ttm": "Growth",
    "total_profit_ttm": "Growth",
    "np_parent_company_owners_ttm": "Growth",
    "operating_revenue_ttm": "Growth",
    "total_operating_revenue_ttm": "Growth",
    "operating_revenue_per_share": "Growth",
    "operating_revenue_per_share_ttm": "Growth",
    "total_operating_revenue_per_share": "Growth",
    "total_operating_revenue_per_share_ttm": "Growth",
    "retained_earnings": "Growth",
    "retained_earnings_per_share": "Growth",
    "retained_profit_per_share": "Growth",
    "sales_to_price_ratio": "Growth",
    "cash_earnings_to_price_ratio": "Growth",
    "earnings_to_price_ratio": "Growth",
    "PEG": "Growth",
    "capital_reserve_fund_per_share": "Growth",
    "surplus_reserve_fund_per_share": "Growth",
    "capitalization": "Growth",
    "financing_cash_growth_rate": "Growth",
    "np_parent_company_owners_growth_rate": "Growth",
    "operating_revenue_growth_rate": "Growth",
    "net_profit_growth_rate": "Growth",
    "net_asset_growth_rate": "Growth",
    "total_asset_growth_rate": "Growth",
    "operating_profit_growth_rate": "Growth",
    "total_profit_growth_rate": "Growth",
    # ── Leverage (杠杆) ──
    "leverage": "Leverage",
    "debt_to_asset_ratio": "Leverage",
    "debt_to_tangible_equity_ratio": "Leverage",
    "long_debt_to_asset_ratio": "Leverage",
    "long_term_debt_to_asset_ratio": "Leverage",
    "long_term_debt_ratio": "Leverage",
    "book_leverage": "Leverage",
    "market_leverage": "Leverage",
    "MLEV": "Leverage",
    "debt_to_equity_ratio": "Leverage",
    "financial_liability": "Leverage",
    "financial_liability_ratio": "Leverage",
    "interest_carry_current_liability": "Leverage",
    "interest_free_current_liability": "Leverage",
    "net_debt": "Leverage",
    "net_interest_expense": "Leverage",
    "net_working_capital": "Leverage",
    "equity_ratio": "Leverage",
    "equity_to_asset_ratio": "Leverage",
    "equity_to_fixed_asset_ratio": "Leverage",
    "current_liab_ratio": "Leverage",
    "operating_liability": "Leverage",
    "non_current_asset_ratio": "Leverage",
    "fixed_asset_ratio": "Leverage",
    "intangible_asset_ratio": "Leverage",
    "long_debt_to_working_capital_ratio": "Leverage",
    "financial_assets": "Leverage",
    "operating_assets": "Leverage",
    # ── Accounting (会计质量) ──
    "ACCA": "Accounting",
    "gross_profit_ttm": "Accounting",
    "profit_margin_ttm": "Accounting",
    "net_profit_margin_pct": "Accounting",
    "operating_profit_to_operating_revenue": "Accounting",
    "net_profit_to_total_operate_revenue_ttm": "Accounting",
    "operating_profit_to_total_profit": "Accounting",
    "total_profit_to_cost_ratio": "Accounting",
    "operating_cost_to_operating_revenue_ratio": "Accounting",
    "sale_expense_to_operating_revenue": "Accounting",
    "operating_tax_to_operating_revenue_ratio_ttm": "Accounting",
    "DSRI": "Accounting",
    "GMI": "Accounting",
    "SGAI": "Accounting",
    "SGI": "Accounting",
    "LVGI": "Accounting",
    "DEGM": "Accounting",
    "margin_stability": "Accounting",
    "ROAEBITTTM": "Accounting",
    "gross_income_ratio": "Accounting",
    "gross_income_ratio_ttm": "Accounting",
    "net_profit_ratio": "Accounting",
    "operating_profit_ratio": "Accounting",
    "admin_expense_rate": "Accounting",
    "adjusted_profit_to_total_profit": "Accounting",
    "financial_expense_rate": "Accounting",
    "roe_ttm_8y": "Accounting",
    "DEGM_8y": "Accounting",
    "net_non_operating_income_to_total_profit": "Accounting",
    "invest_income_associates_to_total_profit": "Accounting",
    "maximum_margin": "Accounting",
    "eps_ttm": "Accounting",
    "EBIT": "Accounting",
    "EBITDA": "Accounting",
    "earnings_yield": "Accounting",
    "roa_ttm_8y": "Accounting",
    "rnoa_ttm": "Accounting",
    "roa_pct": "Accounting",
    "roa_ttm_eop": "Accounting",
    "non_recurring_gain_loss": "Accounting",
    "asset_impairment_loss_ttm": "Accounting",
    "value_change_profit_ttm": "Accounting",
    # ── Activity (交易活跃) ──
    "average_share_turnover_annual": "Activity",
    "VOL5": "Activity",
    "VOL10": "Activity",
    "VOL20": "Activity",
    "VOL60": "Activity",
    "VOL120": "Activity",
    "VOL240": "Activity",
    "VSTD10": "Activity",
    "VSTD20": "Activity",
    "DAVOL5": "Activity",
    "DAVOL10": "Activity",
    "DAVOL20": "Activity",
    "TVSTD6": "Activity",
    "TVSTD20": "Activity",
    "TVMA6": "Activity",
    "TVMA20": "Activity",
    "VEMA5": "Activity",
    "VEMA10": "Activity",
    "MFI14": "Activity",
    "single_day_VPT": "Activity",
    "single_day_VPT_6": "Activity",
    "single_day_VPT_12": "Activity",
    "Volume1M": "Activity",
    # ── Oscillator (技术摆动) ──
    "BBIC": "Oscillator",
    "MACDC": "Oscillator",
    "ROC20": "Oscillator",
    "MAC5": "Oscillator",
    "MAC10": "Oscillator",
    "MAC20": "Oscillator",
    "MAC60": "Oscillator",
    "MAC120": "Oscillator",
    "EMA5": "Oscillator",
    "VROC6": "Oscillator",
    "VROC12": "Oscillator",
    "VMACD": "Oscillator",
    "VDIFF": "Oscillator",
    "VDEA": "Oscillator",
    "VOSC": "Oscillator",
    "ATR6": "Oscillator",
    "ATR14": "Oscillator",
    "bear_power": "Oscillator",
    "bull_power": "Oscillator",
    "PSY": "Oscillator",
    "TRIX5": "Oscillator",
    "TRIX10": "Oscillator",
    "PLRC6": "Oscillator",
    "PLRC12": "Oscillator",
    "PLRC24": "Oscillator",
    "arron_up_25": "Oscillator",
    "arron_down_25": "Oscillator",
    "CR20": "Oscillator",
    "MASS": "Oscillator",
    "Kurtosis20": "Oscillator",
    "Kurtosis60": "Oscillator",
    "Kurtosis120": "Oscillator",
    "Variance20": "Oscillator",
    "Variance60": "Oscillator",
    "Variance120": "Oscillator",
    "Skewness20": "Oscillator",
    "Skewness60": "Oscillator",
    "Skewness120": "Oscillator",
    "EMAC10": "Oscillator",
    "EMAC12": "Oscillator",
    "EMAC20": "Oscillator",
    "EMAC26": "Oscillator",
    "EMAC120": "Oscillator",
    "CCI10": "Oscillator",
    "boll_up": "Oscillator",
    "boll_down": "Oscillator",
    "BIAS5": "Oscillator",
    "BIAS10": "Oscillator",
    "BIAS20": "Oscillator",
    "BIAS60": "Oscillator",
    "CCI15": "Oscillator",
    "CCI20": "Oscillator",
    "CCI88": "Oscillator",
    "ROC6": "Oscillator",
    "ROC12": "Oscillator",
    "VEMA12": "Oscillator",
    "VEMA26": "Oscillator",
    # ── Liquidity (流动性偿债) ──
    "current_ratio": "Liquidity",
    "quick_ratio": "Liquidity",
    "super_quick_ratio": "Liquidity",
    "cfo_to_ev": "Liquidity",
    "amihud_illiquidity": "Liquidity",
    "illiq": "Liquidity",
    "liquidity": "Liquidity",
    "liquidity_barra": "Liquidity",
    # ── Efficiency (运营效率) ──
    "asset_turnover_ttm": "Efficiency",
    "accounts_payable_turnover_rate": "Efficiency",
    "accounts_payable_turnover_days": "Efficiency",
    "account_receivable_turnover": "Efficiency",
    "account_receivable_turnover_rate": "Efficiency",
    "account_receivable_turnover_days": "Efficiency",
    "inventory_turnover": "Efficiency",
    "inventory_turnover_days": "Efficiency",
    "inventory_turnover_rate": "Efficiency",
    "total_asset_turnover": "Efficiency",
    "total_asset_turnover_rate": "Efficiency",
    "current_asset_turnover_rate": "Efficiency",
    "fixed_assets_turnover_rate": "Efficiency",
    "operating_cycle": "Efficiency",
    "OperatingCycle": "Efficiency",
    "equity_turnover_rate": "Efficiency",
    "total_operating_cost_ttm": "Efficiency",
    "total_operating_cost_per_share": "Efficiency",
    "operating_profit_per_share": "Efficiency",
    "operating_profit_per_share_ttm": "Efficiency",
    "debt_to_assets": "Efficiency",
    # ── CashFlow (现金流) ──
    "net_operating_cash_flow_coverage": "CashFlow",
    "net_operate_cash_flow_to_asset": "CashFlow",
    "net_operate_cash_flow_to_total_liability": "CashFlow",
    "net_operate_cash_flow_to_net_debt": "CashFlow",
    "net_operate_cash_flow_to_operate_income": "CashFlow",
    "net_operate_cash_flow_to_total_current_liability": "CashFlow",
    "net_invest_cash_flow_ttm": "CashFlow",
    "net_finance_cash_flow_ttm": "CashFlow",
    "cash_rate_of_sales": "CashFlow",
    "cash_to_current_liability": "CashFlow",
    "goods_sale_and_service_render_cash_ttm": "CashFlow",
    "goods_service_cash_to_operating_revenue_ttm": "CashFlow",
    "financial_expense_ttm": "CashFlow",
    "sale_expense_ttm": "CashFlow",
    "administration_expense_ttm": "CashFlow",
    "operating_cost_ttm": "CashFlow",
    "operatenetincome": "CashFlow",
    "non_operating_net_profit_ttm": "CashFlow",
    "cash_and_equivalents_per_share": "CashFlow",
    "cashflow_per_share_ttm": "CashFlow",
    "cash_flow_to_price_ratio": "CashFlow",
    "net_operate_cash_flow_ttm": "CashFlow",
    "net_operate_cash_flow_per_share": "CashFlow",
    "net_operate_cashflow_growth_rate": "CashFlow",
    "ocf_to_op_profit": "CashFlow",
    "ocf_to_revenue": "CashFlow",
    "OperateNetIncome": "CashFlow",
    # ── Analyst (分析师) ──
    "long_term_predicted_earnings_growth": "Analyst",
    "short_term_predicted_earnings_growth": "Analyst",
    "predicted_earnings_to_price_ratio": "Analyst",
}


def main():
    """Main classification routine."""
    # ── Load data ──
    status = pd.read_csv(
        OUT_DIR / "factor_status.csv",
    )
    ic = pd.read_csv(OUT_DIR / "factor_ic_30d_full.csv")

    # Merge
    merged = status.merge(ic, on="因子", how="left")

    # ── 1. Classify ALL computed factors ──
    computed = merged[merged["在数据中"] == True].copy()
    computed["维度"] = computed["因子"].map(SPECIAL_MAP)

    # ── 2. Validation ──
    unclassified = computed[computed["维度"].isna()]
    print("\n=== 分类结果 ===")
    print(f"总计算因子: {len(computed)}")
    print(f"已分类: {computed['维度'].notna().sum()}")
    print(f"未分类: {len(unclassified)}")

    if len(unclassified) > 0:
        print(f"\n未分类因子 ({len(unclassified)} 个):")
        for _, row in unclassified.iterrows():
            print(f"  {row['因子']:50s} cat={row['分类']}")

    # ── 3. Per-dimension stats ──
    print("\n=== 各维度因子分布 ===")
    dim_order = [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "Growth",
        "Leverage",
        "Accounting",
        "Activity",
        "Oscillator",
        "Liquidity",
        "Efficiency",
        "CashFlow",
        "Analyst",
    ]

    classified = computed[computed["维度"].notna()].copy()
    dim_counts = classified["维度"].value_counts()
    for dim in dim_order:
        count = dim_counts.get(dim, 0)
        dim_factors = classified[classified["维度"] == dim]
        sig = (
            dim_factors[dim_factors["t统计量"].abs() > 1.5].shape[0]
            if "t统计量" in dim_factors.columns
            else 0
        )
        sig2 = (
            dim_factors[dim_factors["t统计量"].abs() > 2.0].shape[0]
            if "t统计量" in dim_factors.columns
            else 0
        )
        print(f"  {dim:15s}: {count:3d} factors (|t|>1.5: {sig:2d}, |t|>2: {sig2:2d})")
    total_classified = classified["维度"].notna().sum()
    print(
        f"  总分类: {total_classified}/{len(computed)} ({total_classified * 100 // len(computed)}%)"
    )

    # ── 4. Generate expanded mapping table ──
    old_map = pd.read_csv(OUT_DIR / "factor_dimension_mapping.csv")

    new_rows = []
    for dim in dim_order:
        dim_factors = classified[classified["维度"] == dim]
        old_factors = old_map[old_map["维度"] == dim]["因子"].tolist()
        old_set = set(old_factors)
        candidates = dim_factors[~dim_factors["因子"].isin(old_set)].copy()

        if "t统计量" in candidates.columns:
            candidates = candidates.sort_values("t统计量", ascending=False)

        new_rows.append(
            {
                "维度": dim,
                "旧因子数": len(old_factors),
                "扩展因子数": len(candidates),
                "候选扩展": ", ".join(candidates.head(10)["因子"].tolist()),
                "推荐扩展数": min(len(candidates), 10),
            }
        )

    expansion_report = pd.DataFrame(new_rows)
    print("\n=== 维度扩展概览 ===")
    for _, row in expansion_report.iterrows():
        print(
            f"  {row['维度']:15s}: {row['旧因子数']}→{row['旧因子数'] + row['推荐扩展数']:2d} (+{row['推荐扩展数']})"
        )

    # ── 5. Save results ──
    classified_out = classified[
        ["因子", "分类", "维度", "IC均值", "ICIR", "t统计量", "正IC天数占比"]
    ].copy()
    classified_out = classified_out.sort_values(
        ["维度", "t统计量"], ascending=[True, False]
    )
    classified_out.to_csv(OUT_DIR / "factor_full_classification.csv", index=False)
    print("\n完整分类表: factor_full_classification.csv")

    # Dimension coverage R3
    old_counts = old_map["维度"].value_counts()
    coverage_rows = []
    for dim in dim_order:
        old_n = old_counts.get(dim, 0)
        new_n = dim_counts.get(dim, 0)
        sig_n = classified[
            (classified["维度"] == dim) & (classified["t统计量"].abs() > 1.5)
        ].shape[0]
        coverage_rows.append(
            {
                "维度": dim,
                "旧代理因子": old_n,
                "扩展可用因子": new_n,
                "显著因子(|t|>1.5)": sig_n,
                "提升倍数": f"{new_n / old_n:.1f}x" if old_n > 0 else "N/A",
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(OUT_DIR / "dimension_coverage_r3.csv", index=False)

    # Full mapping table
    mapping_rows = []
    for dim in dim_order:
        dim_factors = classified[classified["维度"] == dim].sort_values(
            "t统计量", ascending=False
        )
        for _, row in dim_factors.iterrows():
            mapping_rows.append(
                {
                    "维度": dim,
                    "因子": row["因子"],
                    "分类": row["分类"],
                    "IC均值%": round(row.get("IC均值", 0), 4)
                    if pd.notna(row.get("IC均值"))
                    else "",
                    "t统计量": round(row.get("t统计量", 0), 3)
                    if pd.notna(row.get("t统计量"))
                    else "",
                }
            )
    mapping_full = pd.DataFrame(mapping_rows)
    mapping_full.to_csv(OUT_DIR / "factor_dimension_mapping_full.csv", index=False)
    print("完整映射表: factor_dimension_mapping_full.csv")

    # ── 6. Summary ──
    print(f"\n{'=' * 60}")
    print("维度覆盖提升汇总")
    print(f"{'=' * 60}")
    total_old = sum(row["旧因子数"] for row in new_rows)
    total_new = sum(row["旧因子数"] + row["推荐扩展数"] for row in new_rows)
    print(f"总映射因子: {total_old} → {total_new} (+{total_new - total_old})")
    print(
        f"可用因子池: {len(computed)} → 分类后可用: {classified['维度'].notna().sum()}"
    )

    # ── 7. Alpha101 report ──
    alpha101_status = status[status["分类"] == "alpha101"]
    print(f"\n{'=' * 60}")
    print("Alpha101 可计算性分析")
    print(f"{'=' * 60}")
    print(f"注册: {len(alpha101_status)} 因子")
    print("已计算: 0 (全部未计算)")
    print("阻碍: 单个因子 compute() 通过 DataSource 逐只股票获取数据 (10s+ / 因子)")
    print(
        "建议: 编写独立脚本，从 factors_all CSV 直接读 OHLCV 数据，避免 DataSource 开销"
    )

    # System issues found
    print(f"\n{'=' * 60}")
    print("系统问题清单")
    print(f"{'=' * 60}")
    print("1. 数据源连接: factor_batch pipeline 的 DataSource 报 TProtocolException")
    print("   → 外部数据源（可能是 tushare/akshare）不可用")
    print("   → 影响: alpha101/alpha191 等 batch pipeline 依赖的因子无法计算")
    print(
        "2. 历史数据缺失: merged_daily_alpha.csv 中 7/13 维度有 47% NaN (1338/2837 天)"
    )
    print("   → 影响: 历史回测只能覆盖 2022 年后的数据")
    print("3. Git log 显示近期大量 'dr' 提交 (删除冗余) — 可能修复了旧 bug")
    print("4. 6 维 α 系统已有多年的连续日度数据，但 13 维需要统一数据源")


if __name__ == "__main__":
    main()
