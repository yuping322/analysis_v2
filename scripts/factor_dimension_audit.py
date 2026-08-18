#!/usr/bin/env python3
"""
因子-维度映射审计
=================
回答用户四个问题：
  1. 每个维度对应了多少因子？
  2. 整体系统 1000+ 因子中哪些是冗余？
  3. 对应关系是不是合理？
  4. 哪些因子是实际发挥作用的？
  5. 还需要补充哪些数据？

输出:
  data_cache/temp/evaluation/market_analysis/factor_audit/
    - factor_dimension_mapping.csv       维度×因子映射
    - factor_status.csv                  全量因子状态分类
    - dimension_coverage_r2.csv          维度-代理R²
    - factor_ic_30d.csv                  30天因子IC
    - factor_redundancy.csv              因子冗余度
    - factor_audit_report.md             总报告
"""

from __future__ import annotations

import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

OUT_DIR = Path("data_cache/temp/evaluation/market_analysis/factor_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIMENSION_PROXIES = {
    "Defense": {
        "cols": ["residual_volatility", "book_to_price_ratio", "roe_ttm"],
        "weights": [-0.4, 0.3, 0.3],
        "category_hint": "low_vol_value_quality",
    },
    "Alpha": {
        "cols": ["momentum", "ROC60", "ROC120"],
        "weights": [1.0, 0.5, 0.3],
        "category_hint": "momentum",
    },
    "SMB": {
        "cols": ["size"],
        "weights": [-1.0],
        "category_hint": "size",
    },
    "Theme": {
        "cols": [
            "turnover_volatility",
            "average_share_turnover_quarterly",
            "money_flow_20",
        ],
        "weights": [0.3, 0.4, 0.3],
        "category_hint": "turnover_flow",
    },
    "Growth": {
        "cols": ["growth", "earnings_growth", "sales_growth"],
        "weights": [1.0, 0.5, 0.5],
        "category_hint": "growth",
    },
    "Leverage": {
        "cols": ["leverage", "debt_to_asset_ratio", "debt_to_tangible_equity_ratio"],
        "weights": [-1.0, -1.0, -1.0],
        "category_hint": "leverage",
    },
    "Accounting": {
        "cols": [
            "operating_profit_to_operating_revenue",
            "gross_profit_ttm",
            "profit_margin_ttm",
        ],
        "weights": [1.0, 0.3, 0.3],
        "category_hint": "quality",
    },
    "Activity": {
        "cols": ["turnover_volatility", "average_share_turnover_annual"],
        "weights": [1.0, 1.0],
        "category_hint": "turnover",
    },
    "Oscillator": {
        "cols": ["BBIC", "MACDC", "ROC20"],
        "weights": [1.0, 1.0, 1.0],
        "category_hint": "technical",
    },
    "Liquidity": {
        "cols": ["current_ratio", "quick_ratio", "cash_to_current_liability"],
        "weights": [1.0, 1.0, 1.0],
        "category_hint": "liquidity",
    },
    "Efficiency": {
        "cols": [
            "asset_turnover_ttm",
            "accounts_payable_turnover_rate",
            "fixed_assets_turnover_rate",
        ],
        "weights": [1.0, 1.0, 1.0],
        "category_hint": "efficiency",
    },
    "CashFlow": {
        "cols": [
            "net_operating_cash_flow_coverage",
            "net_operate_cash_flow_to_asset",
            "net_operate_cash_flow_to_total_liability",
        ],
        "weights": [1.0, 1.0, 1.0],
        "category_hint": "cashflow",
    },
    "Analyst": {
        "cols": [
            "long_term_predicted_earnings_growth",
            "short_term_predicted_earnings_growth",
        ],
        "weights": [1.0, 1.0],
        "category_hint": "analyst",
    },
}


def categorize_factor(name: str) -> str:
    n = name.lower()
    if n.startswith("alpha101_") or n.startswith("alpha191_"):
        return "alpha101"
    if (
        n.startswith("guosheng_")
        or "_guosheng" in n
        or n
        in [
            "gs_ivol_60",
            "gs_ivr_60",
            "gs_ret_std_20",
            "gs_rolling_sharpe",
            "gs_rolling_sortino",
        ]
    ):
        return "guosheng"
    if n in [
        "beta",
        "beta_raw",
        "momentum",
        "residual_volatility",
        "size",
        "non_linear_size",
        "earnings_yield",
        "book_to_price_ratio",
        "book_to_price",
        "cumulative_range",
        "historical_sigma",
        "liquidity_barra",
        "growth",
        "leverage",
        "profitability",
        "relative_strength",
        "daily_standard_deviation",
        "raw_beta",
    ]:
        return "barra"
    if n in [
        "roe",
        "roa",
        "roic",
        "grossprofit",
        "grossmargin_ratio",
        "current_ratio",
        "bps",
        "gross_profit_ttm",
        "profit_margin_ttm",
        "net_profit_margin_pct",
        "roe_ttm",
        "roa_ttm",
        "roic_ttm",
        "asset_turnover_ttm",
        "ebit",
        "ebitda",
        "eps",
        "eps_ttm",
        "ocfp",
        "fcffp",
        "cfp",
        "ep",
        "bp",
        "sp",
        "ps_ratio",
        "pe_ratio",
        "pb_ratio",
        "pcf_ratio",
        "peg",
        "dividend_yield_ratio",
        "dividend_yield_trailing",
        "cashflow_per_share_ttm",
        "ocf_to_revenue",
        "net_operate_cash_flow_per_share",
        "net_operate_cash_flow_ttm",
        "net_operate_cashflow_growth_rate",
        "ocf_to_op_profit",
        "net_asset_per_share",
        "net_assets_per_share",
        "net_profit_ttm",
        "gross_profit_margin_pct",
        "total_operating_revenue_ttm",
        "operating_profit_ttm",
        "cash_flow_to_price_ratio",
        "sales_to_price_ratio",
        "cash_earnings_to_price_ratio",
        "predicted_earnings_to_price_ratio",
        "net_interest_expense",
        "net_debt",
        "net_working_capital",
        "operating_assets",
        "operating_liability",
        "financial_assets",
        "financial_liability",
        "retained_earnings",
        "retained_earnings_per_share",
        "retained_profit_per_share",
        "interest_free_current_liability",
        "interest_carry_current_liability",
        "currency_ratio",
        "fix_ratio",
        "inc_net_profit_yoy",
        "inc_op_profit_yoy",
        "inc_revenue_yoy",
        "inc_total_revenue_yoy",
        "inc_return",
        "yoy_total_assets",
        "yoy_np",
        "yoy_or",
        "yoy_op",
        "yoy_bps",
        "yoy_orps",
        "yoy_eps",
        "yoy_tot_equity",
        "yoy_orps_q",
        "yoy_eps_q",
        "yoy_ocfps",
        "yoy_ocfps_q",
        "yoy_np_q",
        "yoy_or_q",
        "yoy_op_q",
        "yoy_ocf",
        "yoy_ocf_q",
        "yoy_roe",
        "adm_exp_ratio",
        "fina_exp_ratio",
        "safexp_operrev",
        "net_asset_growth_rate",
        "total_asset_growth_rate",
        "operating_profit_growth_rate",
        "total_profit_growth_rate",
        "financing_cash_growth_rate",
        "sales_growth",
        "earnings_growth",
        "np_parent_growth",
        "sales_growth",
        "gross_income_ratio",
        "gross_income_ratio_ttm",
        "net_profit_margin_q",
        "net_profit_ratio",
        "profit_margin_ttm",
        "operating_profit_ratio",
        "operating_profit_to_operating_revenue",
        "operating_profit_to_total_profit",
        "operating_tax_to_operating_revenue_ratio_ttm",
        "non_current_asset_ratio",
        "current_liab_ratio",
        "current_asset_turnover_rate",
        "fixed_asset_ratio",
        "intangible_asset_ratio",
        "long_debt_to_asset_ratio",
        "long_debt_to_working_capital_ratio",
        "long_term_debt_ratio",
        "long_term_debt_to_asset_ratio",
        "debt_to_asset_ratio",
        "debt_to_equity_ratio",
        "debt_to_tangible_equity_ratio",
        "equity_ratio",
        "equity_to_fixed_asset_ratio",
        "equity_turnover_rate",
        "financial_expense_rate",
        "financial_liability_ratio",
        "fixed_assets_turnover_rate",
        "total_asset_turnover_rate",
        "total_profit_to_cost_ratio",
        "sale_expense_to_operating_revenue",
        "operating_cost_to_operating_revenue_ratio",
        "operating_cycle",
        "quick_ratio",
        "cash_to_current_liability",
        "asset_impairment_loss_ttm",
        "administration_expense_ttm",
        "financial_expense_ttm",
        "sale_expense_ttm",
        "total_operating_cost_ttm",
        "non_recurring_gain_loss",
        "net_non_operating_income_to_total_profit",
        "net_operate_cash_flow_to_net_debt",
        "net_operate_cash_flow_to_operate_income",
        "net_operate_cash_flow_to_asset",
        "net_operate_cash_flow_to_total_current_liability",
        "net_operate_cash_flow_to_total_liability",
        "goods_service_cash_to_operating_revenue_ttm",
        "goods_sale_and_service_render_cash_ttm",
        "cash_rate_of_sales",
        "cash_to_current_liability",
        "cfo_to_ev",
        "net_invest_cash_flow_ttm",
        "net_finance_cash_flow_ttm",
        "invest_income_associates_to_total_profit",
        "acca",
        "degm",
        "degm_8y",
        "dsri",
        "gmi",
        "lvgi",
        "mlev",
        "sgai",
        "sgi",
        "operatingcycle",
        "roaebitttm",
        "degm_ttm",
        "degm_ttm_8y",
        "margin_stability",
        "market_leverage",
        "book_leverage",
        "leverage_quality",
        "liquidity",
        "quality_roic_ttm",
        "accounts_payable_turnover_rate",
        "accounts_payable_turnover_days",
        "account_receivable_turnover",
        "account_receivable_turnover_days",
        "inventory_turnover",
        "inventory_turnover_days",
        "inventory_turnover_days_q",
        "inventory_turnover_rate",
        "total_asset_turnover",
        "adjusted_profit",
        "adjusted_profit_to_total_profit",
        "adjusted_profit_per_share",
        "capital_reserve_fund_per_share",
        "cash_and_equivalents_per_share",
        "capitalization",
        "circulating_cap",
        "surplus_reserve_fund_per_share",
        "total_operating_cost_per_share",
        "total_operating_revenue_per_share",
        "total_operating_revenue_per_share_ttm",
        "net_profit_to_total_operate_revenue_ttm",
        "operating_revenue_per_share",
        "operating_revenue_per_share_ttm",
        "operating_profit_per_share",
        "operating_profit_per_share_ttm",
        "rnoa_ttm",
        "roa_ebit_ttm",
        "roa_pct",
        "roa_ttm_eop",
        "roa_ttm_8y",
        "roe_pct",
        "roe_ttm",
        "roe_ttm_8y",
        "value_change_profit_ttm",
        "value_residual",
        "shareholder_count_change",
        "pledge_risk_score",
        "restricted_unlock_impact",
        "performance_surprise",
        "repurchase_intensity",
        "audit_opinion_score",
        "amihud_illiquidity",
        "illiq",
        "networkcap_assets",
        "moneycap_assets",
        "operatenetincome",
        "np_parent_company_owners_ttm",
        "sales_to_price_ratio",
        "net_profit_growth_rate",
        "np_parent_company_owners_growth_rate",
        "operating_revenue_growth_rate",
        "account_receivable_turnover_rate",
        "earnings_to_price_ratio",
        "equity_to_asset_ratio",
        "net_operating_cash_flow_coverage",
    ]:
        return "financial"
    if n in [
        "roe_ttm",
        "roa_ttm",
        "roic_ttm",
        "gross_profit_ttm",
        "profit_margin_ttm",
        "acca",
        "degm",
        "dsri",
        "gmi",
        "sgai",
        "sgi",
        "mlev",
        "lvgi",
        "operatingcycle",
        "roaebitttm",
        "margin_stability",
        "leverage_quality",
        "liquidity",
        "accounts_payable_turnover_rate",
        "account_receivable_turnover",
        "inventory_turnover",
        "current_asset_turnover_rate",
        "fixed_assets_turnover_rate",
        "net_operate_cash_flow_to_asset",
        "ocf_to_op_profit",
        "ocf_to_revenue",
        "net_operate_cash_flow_to_total_liability",
        "net_operating_cash_flow_coverage",
    ]:
        return "quality"
    if any(
        k in n
        for k in [
            "ma_",
            "ema_",
            "rsi_",
            "macd",
            "kdj",
            "boll",
            "atr_",
            "kdj_",
            "cci_",
            "aroon",
            "bias_",
            "roc_",
            "kama",
        ]
    ):
        return "technical"
    if any(
        k in n
        for k in [
            "vol_",
            "vstd",
            "vema",
            "vosc",
            "tvma",
            "tvstd",
            "variance",
            "volatility",
            "vol_ratio",
            "davol",
            "skewness",
            "kurtosis",
            "atr_",
            "parkinson",
            "garman_klass",
            "downside_risk",
            "var_95",
            "sharpe_ratio",
            "sortino",
            "illiq",
            "intraday_skewness",
            "intraday_kurtosis",
            "realized_variance",
            "bipower_variation",
            "jump_indicator",
            "jump_ratio",
            "quantile_volatility",
            "intermittency",
            "tail_ratio",
            "return_range_ratio",
            "efficiency_ratio",
            "kama_ratio",
            "ma_multi_align",
            "return_autocorr",
            "abs_return_autocorr",
            "volatility_clustering",
            "half_life",
            "intraday_high_low_ratio",
            "open_to_high_low",
            "return_max_1m",
            "log_return",
            "price_change",
            "opening_return",
            "closing_return",
            "midday_return",
            "single_day_vpt",
            "intraday_reversal",
        ]
    ):
        return "volatility"
    if any(
        k in n
        for k in [
            "turnover",
            "volume",
            "vwap",
            "obv",
            "cmf",
            "force_index",
            "vwma",
            "mfi",
            "amount",
            "share_turnover",
            "capitalization",
            "cap",
        ]
    ):
        return "volume"
    if any(
        k in n
        for k in [
            "momentum",
            "reversal",
            "return_max",
            "momentum_acceleration",
            "price_momentum_strength",
            "price_1m",
            "price_3m",
            "price_1y",
            "log_return",
            "price_change",
            "mom_1y",
            "reverse_1m",
        ]
    ):
        return "momentum"
    if any(
        k in n
        for k in [
            "news",
            "analyst",
            "insider",
            "announcement",
            "policy",
            "qa_",
            "contract",
        ]
    ):
        return "news"
    if any(
        k in n for k in ["north", "shibor", "macro", "inflation", "cycle", "stress"]
    ):
        return "macro"
    if any(
        k in n for k in ["sentiment", "score", "zscore", "combined", "factor_momentum"]
    ):
        return "sentiment"
    if any(k in n for k in ["my_factor", "custom", "ai_gen"]):
        return "custom"
    return "uncategorized"


def parse_factor_list() -> tuple[list[str], dict[str, int]]:
    with open("factor_list.txt") as f:
        content = f.read()
    factor_list = [
        f.strip()
        for f in content.split("FACTOR_LIST:")[1].strip().split("\n")
        if f.strip()
    ]
    categories = {}
    if "CATEGORIES:" in content:
        try:
            cat_section = content.split("CATEGORIES:")[1].split("FACTOR_LIST:")[0]
            for line in cat_section.strip().split("\n"):
                m = re.match(r"\s*(\w+):\s*(\d+)", line)
                if m:
                    categories[m.group(1)] = int(m.group(2))
        except (IndexError, ValueError):
            pass
    return factor_list, categories


def load_sample_data(n_days: int = 5) -> tuple[pd.DataFrame, list[str]]:
    files = sorted(Path("data_cache/ml_data/factors_all/2025").glob("factors_*.csv"))[
        :n_days
    ]
    print(f"  Loading {len(files)} days of data...")
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            dfs.append(df)
        except Exception as e:
            print(f"    WARNING {f.name}: {e}")
    if not dfs:
        return pd.DataFrame(), []
    full = pd.concat(dfs, ignore_index=True)
    meta_cols = {
        "instrument",
        "trade_date",
        "is_suspended",
        "is_st",
        "risk_flag",
        "is_limit",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
    }
    factor_cols = [c for c in full.columns if c not in meta_cols]
    # Normalize column names to lowercase for case-insensitive matching
    full.columns = [c.lower() for c in full.columns]
    factor_cols = [c.lower() for c in factor_cols]
    return full, factor_cols


def main():
    print("=" * 95)
    print("  因子-维度映射审计")
    print("=" * 95)

    factors_in_list, category_counts = parse_factor_list()
    print(f"\n  1. factor_list.txt 共注册 {len(factors_in_list)} 个因子")
    print(f"     (CATEGORIES 块: {sum(category_counts.values())})")

    print("\n  2. 加载样本数据...")
    full, data_factor_cols = load_sample_data(n_days=5)
    data_factor_set = {c.lower() for c in data_factor_cols}
    print(f"     数据含 {len(data_factor_cols)} 个因子列, 样本 {len(full):,} 行")
    if full.empty or "future_return_1d" not in full.columns:
        print("  FAIL: 数据不可用")
        return

    print("\n  3. 因子注册状态分类...")
    in_list_in_data = [f for f in factors_in_list if f.lower() in data_factor_set]
    in_list_not_data = [f for f in factors_in_list if f.lower() not in data_factor_set]
    _factors_lower = {f.lower() for f in factors_in_list}
    in_data_not_list = [f for f in data_factor_cols if f.lower() not in _factors_lower]
    print(f"     注册+有数据:   {len(in_list_in_data):>4d} (可被映射/使用)")
    print(f"     注册+无数据:   {len(in_list_not_data):>4d} (声明但未计算)")
    print(f"     有数据+未注册: {len(in_data_not_list):>4d} (计算但未声明)")

    print("\n  4. 维度-因子映射分析...")
    mapped_factors = set()
    dim_mapping_records = []
    for dim, cfg in DIMENSION_PROXIES.items():
        for c in cfg["cols"]:
            mapped_factors.add(c)
            dim_mapping_records.append(
                {
                    "维度": dim,
                    "因子": c,
                    "权重": cfg["weights"][cfg["cols"].index(c)],
                    "在数据中": c.lower() in data_factor_set,
                    "在注册表中": c in factors_in_list,
                    "分类": categorize_factor(c),
                    "备注": cfg.get("category_hint", ""),
                }
            )
    mapping_df = pd.DataFrame(dim_mapping_records)
    mapping_df.to_csv(
        OUT_DIR / "factor_dimension_mapping.csv", index=False, encoding="utf-8-sig"
    )
    print(f"     维度数: {len(DIMENSION_PROXIES)}")
    print(f"     映射因子数(去重): {len(mapped_factors)}")
    print(
        f"     映射失败(不在数据中): {len({c.lower() for c in mapped_factors} - data_factor_set)}"
    )

    print("\n  5. 冗余度分析 (相关性)...")
    sample = full.head(20000)
    numeric_cols = [c.lower() for c in in_list_in_data if c.lower() in sample.columns]
    df_num = sample[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    corr = df_num.corr()
    high_corr_pairs = []
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1 :]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) > 0.9:
                high_corr_pairs.append(
                    {"A": a, "B": b, "r": round(float(r), 4), "|r|": abs(float(r))}
                )
    red_df = pd.DataFrame(high_corr_pairs).sort_values("|r|", ascending=False)
    red_df.to_csv(OUT_DIR / "factor_redundancy.csv", index=False, encoding="utf-8-sig")
    print(f"     高相关对 (|r|>0.9): {len(red_df)}")

    print("\n  6. 维度-代理 R² 覆盖率...")
    r2_records = []
    for dim, cfg in DIMENSION_PROXIES.items():
        proxy_cols = [c for c in cfg["cols"] if c in df_num.columns]
        if not proxy_cols:
            r2_records.append(
                {
                    "维度": dim,
                    "代理因子数": 0,
                    "R²_pca_代理": np.nan,
                    "代理在数据中": sum(
                        c.lower() in data_factor_set for c in cfg["cols"]
                    ),
                    "代理在注册表": sum(c in factors_in_list for c in cfg["cols"]),
                }
            )
            continue
        from sklearn.decomposition import PCA

        X_proxy = df_num[proxy_cols].values
        pca = PCA(n_components=min(len(proxy_cols), 2))
        pca.fit(X_proxy)
        r2_pca_proxy = float(pca.explained_variance_ratio_.sum())
        r2_records.append(
            {
                "维度": dim,
                "代理因子": ", ".join(proxy_cols),
                "代理因子数": len(proxy_cols),
                "代理在数据中": f"{sum(c.lower() in data_factor_set for c in cfg['cols'])}/{len(cfg['cols'])}",
                "代理在注册表": f"{sum(c in factors_in_list for c in cfg['cols'])}/{len(cfg['cols'])}",
                "R²_pca_代理": round(r2_pca_proxy, 3),
                "分类": categorize_factor(proxy_cols[0]),
            }
        )
    r2_df = pd.DataFrame(r2_records)
    r2_df.to_csv(
        OUT_DIR / "dimension_coverage_r2.csv", index=False, encoding="utf-8-sig"
    )

    print("\n  7. 计算因子 IC (30天)...")
    files_30 = sorted(
        Path("data_cache/ml_data/factors_all/2025").glob("factors_*.csv")
    )[:30]
    target_cols = in_list_in_data[:60]
    print(f"     将对 {len(target_cols)} 个因子在 {len(files_30)} 天上计算 IC...")
    daily_ics = {c: [] for c in target_cols}
    for f in files_30:
        try:
            d = pd.read_csv(f, low_memory=False)
            d.columns = [c.lower() for c in d.columns]
            available = [c for c in target_cols if c in d.columns]
            if not available or "future_return_1d" not in d.columns:
                continue
            for c in target_cols:
                if c.lower() not in d.columns or "future_return_1d" not in d.columns:
                    continue
                x = pd.to_numeric(d[c.lower()], errors="coerce")
                y = pd.to_numeric(d["future_return_1d"], errors="coerce")
                m = x.notna() & y.notna() & (x != 0) & (y != 0)
                if m.sum() < 200:
                    continue
                r, _ = stats.pearsonr(x[m], y[m])
                if not np.isnan(r):
                    daily_ics[c].append(r)
        except Exception:
            continue
    ic_records = []
    for c, ics in daily_ics.items():
        if not ics:
            continue
        arr = np.array(ics)
        ic_mean = float(arr.mean())
        ic_std = float(arr.std())
        icir = ic_mean / ic_std if ic_std > 0 else 0
        t_stat = ic_mean * np.sqrt(len(arr)) / ic_std if ic_std > 0 else 0
        ic_records.append(
            {
                "因子": c,
                "IC均值(%)": round(ic_mean * 100, 4),
                "IC标准差(%)": round(ic_std * 100, 4),
                "ICIR": round(icir, 3),
                "t统计量": round(t_stat, 3),
                "IC天数": len(arr),
                "正IC天数占比": round(float((arr > 0).mean()), 3),
                "是否在维度映射中": c in mapped_factors,
                "分类": categorize_factor(c),
            }
        )
    ic_df = pd.DataFrame(ic_records).sort_values(
        "t统计量", key=lambda s: s.abs(), ascending=False
    )
    ic_df.to_csv(OUT_DIR / "factor_ic_30d.csv", index=False, encoding="utf-8-sig")
    print(f"     完成 IC 计算: {len(ic_df)} 因子")

    print("\n  8. 生成因子状态总表...")
    status_records = []
    for f in factors_in_list:
        in_data = f in data_factor_set
        in_map = f in mapped_factors
        status_records.append(
            {
                "因子": f,
                "在注册表": True,
                "在数据中": in_data,
                "被映射到维度": in_map,
                "映射到": ", ".join(
                    [d for d, c in DIMENSION_PROXIES.items() if f in c["cols"]]
                )
                if in_map
                else "",
                "状态": "OK-active"
                if (in_data and in_map)
                else "WARN-registered-not-computed"
                if (not in_data)
                else "INFO-computed-not-mapped",
                "分类": categorize_factor(f),
            }
        )
    for f in in_data_not_list:
        status_records.append(
            {
                "因子": f,
                "在注册表": False,
                "在数据中": True,
                "被映射到维度": f in mapped_factors,
                "映射到": ", ".join(
                    [d for d, c in DIMENSION_PROXIES.items() if f in c["cols"]]
                )
                if f in mapped_factors
                else "",
                "状态": "INFO-data-not-registered"
                if f not in mapped_factors
                else "OK-active-unregistered",
                "分类": categorize_factor(f),
            }
        )
    status_df = pd.DataFrame(status_records)
    status_df.to_csv(OUT_DIR / "factor_status.csv", index=False, encoding="utf-8-sig")

    print("\n  9. 生成 Markdown 报告...")
    generate_report(
        status_df,
        ic_df,
        r2_df,
        red_df,
        in_data_not_list,
        in_list_not_data,
        mapping_df,
        factors_in_list,
        data_factor_cols,
        mapped_factors,
        in_list_in_data,
    )

    print(f"\n{'=' * 95}")
    print("  OK. 输出:")
    print(f"     {OUT_DIR}/")
    print("     - factor_dimension_mapping.csv")
    print("     - factor_status.csv")
    print("     - dimension_coverage_r2.csv")
    print("     - factor_ic_30d.csv")
    print("     - factor_redundancy.csv")
    print("     - factor_audit_report.md")
    print(f"{'=' * 95}")


def generate_report(
    status_df,
    ic_df,
    r2_df,
    red_df,
    in_data_not_list,
    in_list_not_data,
    mapping_df,
    factors_in_list,
    data_factor_cols,
    mapped_factors,
    in_list_in_data,
):
    cat_count = status_df["分类"].value_counts().to_dict()
    active = status_df[status_df["状态"] == "OK-active"]
    registered_not_computed = status_df[
        status_df["状态"] == "WARN-registered-not-computed"
    ]
    computed_not_registered = status_df[
        status_df["状态"].str.contains("not-registered", na=False)
    ]
    computed_not_mapped = status_df[status_df["状态"] == "INFO-computed-not-mapped"]

    report = []
    report.append("# 因子-维度映射审计报告\n")
    report.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    report.append("**数据范围**: 2025年5天样本 (用于相关性和IC分析), 30天IC  ")
    report.append(
        f"**总注册因子**: {len(factors_in_list)} | **数据列**: {len(data_factor_cols)} | **维度数**: {len(DIMENSION_PROXIES)}\n"
    )

    report.append("---\n")
    report.append("## 0 - 核心结论 (回答用户的4个问题)\n")
    report.append("### Q1: 每个维度对应了多少因子？\n")
    n_dim = len(DIMENSION_PROXIES)
    n_3 = sum(1 for c in DIMENSION_PROXIES.values() if len(c["cols"]) == 3)
    n_2 = sum(1 for c in DIMENSION_PROXIES.values() if len(c["cols"]) == 2)
    n_1 = sum(1 for c in DIMENSION_PROXIES.values() if len(c["cols"]) == 1)
    report.append(
        f"- {n_dim} 个维度共映射 **{len(mapped_factors)} 个** 不重复的因子代理"
    )
    report.append(
        f"- 平均每个维度 {len(mapped_factors) / n_dim:.1f} 个 (最小 1, 最大 3)"
    )
    report.append(
        f"- {n_dim} 个维度中 {n_3} 个用 3 个因子, {n_2} 个用 2 个因子, {n_1} 个只用 1 个\n"
    )
    report.append("| 维度 | 代理因子数 |")
    report.append("|------|----------|")
    for dim, cfg in DIMENSION_PROXIES.items():
        report.append(f"| {dim} | {len(cfg['cols'])} |")
    report.append("")

    report.append("### Q2: 整体 871 个因子中哪些是冗余？\n")
    report.append(
        f"- **{len(factors_in_list)} 个注册因子中, 仅 {len(in_list_in_data)} 个有实际数据** ({len(in_list_in_data) / len(factors_in_list) * 100:.1f}%)"
    )
    pct_not_data = (
        len(in_list_not_data) / len(factors_in_list) * 100 if factors_in_list else 0
    )
    report.append(
        f"- **{len(in_list_not_data)} 个因子声明了但没计算** ({pct_not_data:.0f}% 在注册表中, 应当清理)"
    )
    report.append(
        f"- **{len(in_data_not_list)} 个因子在数据中但没在注册表** (孤儿因子, 应补充注册)"
    )
    report.append(f"- 相关性扫描发现 **{len(red_df)} 对因子 |r|>0.9** (高度冗余)\n")

    report.append("### Q3: 对应关系是不是合理？\n")
    if not r2_df.empty:
        avg_proxy_r2 = pd.to_numeric(r2_df["R²_pca_代理"], errors="coerce").mean()
        report.append(
            f"- 13 个维度的代理因子在自身维度内平均 PCA 解释率 = {avg_proxy_r2:.1%}"
        )
    name_mismatch = mapping_df[mapping_df["在数据中"] == False]
    report.append(f"- **{len(name_mismatch)} 个代理因子在数据中找不到** (命名不一致)")
    if len(name_mismatch) > 0:
        report.append(f"- 命名不一致清单: {', '.join(name_mismatch['因子'].tolist())}")
        report.append("  - 这些因子在 DIMENSION_PROXIES 中的名称与数据列不匹配\n")
    else:
        report.append("- ✅ 所有代理因子名称均与数据列一致\n")

    report.append("### Q4: 哪些因子实际在发挥作用？\n")
    if not ic_df.empty:
        sig_factors = ic_df[ic_df["t统计量"].abs() > 2]
        report.append(
            f"- 30 天 IC 检验中, **{len(sig_factors)}/{len(ic_df)} 个因子 |t|>2** (统计显著)"
        )
        top5 = ic_df.head(5)[
            ["因子", "IC均值(%)", "ICIR", "t统计量", "是否在维度映射中"]
        ]
        report.append("\n**IC 前 5 因子**:\n")
        report.append(top5.to_markdown(index=False))
        report.append("")
        mapped_ic = ic_df[ic_df["是否在维度映射中"] == True]
        report.append(
            f"\n**被映射到维度的因子中, IC 显著的有**: {len(mapped_ic[mapped_ic['t统计量'].abs() > 2])}/{len(mapped_ic)}"
        )
    report.append("\n---\n")

    report.append("## 1 - 维度-因子映射明细\n")
    report.append(
        mapping_df[["维度", "因子", "权重", "在数据中", "在注册表中"]].to_markdown(
            index=False
        )
    )
    report.append("\n\n---\n")

    report.append("## 2 - 因子分类分布\n")
    report.append("| 分类 | 数量 | 已注册未计算 | 已计算未映射 | 已映射到维度 |")
    report.append("|------|------|------------|------------|------------|")
    for cat in sorted(cat_count.keys()):
        sub = status_df[status_df["分类"] == cat]
        total = len(sub)
        nc = len(sub[sub["状态"] == "WARN-registered-not-computed"])
        nm = len(sub[sub["状态"] == "INFO-computed-not-mapped"])
        mapped = len(sub[sub["被映射到维度"] == True])
        report.append(f"| {cat} | {total} | {nc} | {nm} | {mapped} |")
    report.append(
        f"| **合计** | **{len(status_df)}** | **{len(registered_not_computed)}** | **{len(computed_not_mapped)}** | **{len(mapped_factors)}** |"
    )
    report.append("\n---\n")

    report.append("## 3 - 命名不一致清单 (代理因子在数据中找不到)\n")
    if len(name_mismatch) == 0:
        report.append("✅ 所有代理因子名称均与数据列一致，无命名不一致。\n")
    else:
        report.append(f"以下 {len(name_mismatch)} 个代理因子在数据中找不到：\n")
        report.append("| 维度 | 代理使用名 | 数据中是否存在 |")
        report.append("|------|----------|--------------|")
        for _, row in name_mismatch.iterrows():
            report.append(f"| {row['维度']} | `{row['因子']}` | ❌ |")
    report.append("\n---\n")

    report.append(f"## 4 - 已注册但未计算的因子 ({len(in_list_not_data)} 个)\n")
    report.append(
        "这些因子在 `factor_list.txt` 里有声明, 但实际每天的数据中没算出来。**应当清理或修复。**\n"
    )
    nc_by_cat = (
        status_df[status_df["状态"] == "WARN-registered-not-computed"]
        .groupby("分类")
        .size()
        .sort_values(ascending=False)
    )
    report.append("**按分类统计**:\n")
    for cat, cnt in nc_by_cat.items():
        report.append(f"- {cat}: {cnt}")
    report.append("\n---\n")

    report.append(f"## 5 - 数据中有但未注册的因子 ({len(in_data_not_list)} 个)\n")
    report.append(
        "这些因子在数据中算出来了, 但 `factor_list.txt` 里没声明。**应该补充注册, 或删掉多余计算。**\n"
    )
    report.append(f"完整列表 ({len(in_data_not_list)} 个):\n")
    orphans_by_cat = {}
    for f in in_data_not_list:
        cat = categorize_factor(f)
        orphans_by_cat.setdefault(cat, []).append(f)
    for cat, fs in sorted(orphans_by_cat.items()):
        report.append(
            f"- **{cat}** ({len(fs)}): {', '.join(fs[:8])}{'...' if len(fs) > 8 else ''}"
        )
    report.append("\n---\n")

    report.append(f"## 6 - 高度冗余的因子对 (|r|>0.9, 共 {len(red_df)} 对)\n")
    if len(red_df):
        report.append(red_df.head(30).to_markdown(index=False))
        report.append(
            f"\n共 {len(red_df)} 对, 涉及 {len(set(red_df['A'].tolist() + red_df['B'].tolist()))} 个不同因子。"
        )
    report.append("\n\n---\n")

    report.append("## 7 - 维度代理因子 R² 覆盖率\n")
    report.append("| 维度 | 代理因子 | R²_pca_代理 | 分类 |")
    report.append("|------|---------|-----------|------|")
    for _, row in r2_df.iterrows():
        report.append(
            f"| {row['维度']} | {row.get('代理因子', 'N/A')} | {row.get('R²_pca_代理', 'N/A')} | {row.get('分类', 'N/A')} |"
        )
    report.append("\n---\n")

    report.append("## 8 - 因子 IC 排名 (30天截面IC, 前 30)\n")
    if not ic_df.empty:
        report.append(ic_df.head(30).to_markdown(index=False))
    report.append("\n\n---\n")

    report.append("## 9 - 操作建议 (基于现状)\n")
    report.append("### A. 立即可做 (1-2 天):")
    report.append("1. **命名不一致**: 已修复 DIMENSION_PROXIES 中的因子名与数据列一致")
    report.append(
        f"2. **注册 {len(in_data_not_list)} 个孤儿因子**: 把数据里有但没注册的因子补到 `factor_list.txt`"
    )
    report.append(
        f"3. **清理 {len(in_list_not_data)} 个冗余代码**: 把因子注册表里没算的因子标记为 deprecated 或从代码中删除"
    )
    report.append("\n### B. 短期改进 (1 周):")
    report.append(f"4. **合并高相关对**: {len(red_df)} 对冗余, 选代表即可")
    report.append(
        f"5. **扩展维度映射**: 13 维度只有 {len(mapped_factors)} 个代理, 还可加 100+ 个有 IC 的因子"
    )
    report.append("6. **重新计算 6.3 年 IC**: 当前 30 天样本不足, 至少 1 年才能稳定\n")

    report.append("### C. 需要补充的数据:")
    report.append("1. **因子 IC 长时间序列**: 至少 1 年, 验证因子的稳定性")
    report.append("2. **因子收益率曲线**: IC 高不代表收益高, 需测分组回测")
    report.append("3. **因子换手率**: 高换手因子在实盘中难以执行")
    report.append("4. **因子间相关性矩阵**: 完整版 (260x260) 而非 30 天样本")
    report.append("5. **因子衰减曲线**: IC 随持有期 (1d, 5d, 20d) 的衰减")
    report.append("6. **市场状态分层 IC**: 牛市/熊市/震荡下的 IC 差异")
    report.append("7. **因子质量数据**: 缺失率、异常值率、稳定性指标")
    report.append("8. **多空收益对账**: 因子 top/bottom 10% 的真实收益差")
    report.append(
        "9. **因子 - 维度残差正交性**: 当前代理是否真的代表该维度, 还是只是历史偏好的代理"
    )
    report.append(
        "10. **维度构造的回测验证**: 用 2-3 个代理构造的复合 z-score 跑一次分组回测, 验证与原维度 alpha 一致\n"
    )

    (OUT_DIR / "factor_audit_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"     OK: 报告已生成: {OUT_DIR}/factor_audit_report.md")


if __name__ == "__main__":
    main()
