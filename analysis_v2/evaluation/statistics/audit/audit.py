"""因子审计 — 验证注册、别名、parquet 状态和对齐"""

from __future__ import annotations

import logging
import os

import pandas as pd

from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.factors.base import FactorRegistry

logger = logging.getLogger(__name__)


KEY_FACTORS = [
    "BIAS5",
    "BIAS10",
    "BIAS20",
    "BIAS60",
    "ROC6",
    "ROC12",
    "ROC20",
    "ROC60",
    "ROC120",
    "CCI10",
    "CCI15",
    "CCI20",
    "CCI88",
    "ATR14",
    "ATR6",
    "ATR14_raw",
    "ATR6_raw",
    "MAC5",
    "MAC10",
    "MAC20",
    "MAC60",
    "MAC120",
    "MACDC",
    "MASS",
    "PSY",
    "VR",
    "TRIX5",
    "TRIX10",
    "AR",
    "BR",
    "ARBR",
    "PLRC6",
    "PLRC12",
    "PLRC24",
    "single_day_VPT",
    "single_day_VPT_6",
    "single_day_VPT_12",
    "arron_up_25",
    "arron_down_25",
    "bear_power",
    "bull_power",
    "money_flow_20",
    "fifty_two_week_close_rank",
    "historical_sigma",
    "momentum",
    "cumulative_range",
    "CR20",
    "VOL5",
    "VOL10",
    "VOL20",
    "VOL60",
    "VOL120",
    "VOL240",
    "DAVOL5",
    "DAVOL10",
    "DAVOL20",
    "VROC6",
    "VROC12",
    "VSTD10",
    "VSTD20",
    "VEMA5",
    "VEMA10",
    "VEMA12",
    "VEMA26",
    "VOSC",
    "TVMA6",
    "TVMA20",
    "TVSTD6",
    "TVSTD20",
    "Volume1M",
    "Rank1M",
    "Price1M",
    "Price3M",
    "Price1Y",
    "Variance20",
    "Variance60",
    "Variance120",
    "Skewness20",
    "Skewness60",
    "Skewness120",
    "Kurtosis20",
    "Kurtosis60",
    "Kurtosis120",
    "sharpe_ratio_20",
    "sharpe_ratio_60",
    "sharpe_ratio_120",
    "boll_up",
    "boll_down",
    "BBIC",
    "WVAD",
    "MAWVAD",
    "VDEA",
    "VDIFF",
    "VMACD",
    "average_share_turnover_annual",
    "share_turnover_monthly",
    "turnover_volatility",
    "roe_ttm",
    "roa_ttm",
    "roic_ttm",
    "quick_ratio",
    "current_ratio",
    "super_quick_ratio",
    "long_debt_to_asset_ratio",
    "long_debt_to_working_capital_ratio",
    "cash_earnings_to_price_ratio",
    "net_operate_cash_flow_to_total_liability",
    "net_operate_cash_flow_to_total_current_liability",
    "net_operate_cash_flow_to_net_debt",
    "net_operating_cash_flow_coverage",
    "inventory_turnover_rate",
    "asset_turnover_ttm",
    "operating_profit_to_operating_revenue",
    "operating_profit_to_total_profit",
    "total_operating_revenue_per_share",
    "total_operating_revenue_per_share_ttm",
    "total_operating_cost_ttm",
    "operating_cost_to_operating_revenue_ratio",
    "net_profit_to_total_operate_revenue_ttm",
    "total_profit_to_cost_ratio",
    "sales_to_price_ratio",
    "total_asset_growth_rate",
    "operating_profit_growth_rate",
    "sales_growth",
    "non_current_asset_ratio",
    "sale_expense_to_operating_revenue",
    "average_share_turnover_quarterly",
    "beta_raw",
    "relative_strength",
    "maximum_margin",
    "beta",
    "residual_volatility",
    "market_cap",
    "circulating_market_cap",
    "natural_log_of_market_cap",
    "size",
    "cube_of_size",
    "non_linear_size",
    "earnings_yield",
    "book_to_price",
    "cash_flow_to_price_ratio",
    "cfo_to_ev",
    "PEG",
    "DSRI",
    "GMI",
    "SGAI",
    "SGI",
    "LVGI",
    "DEGM",
    "ACCA",
    "EBIT",
    "EBITDA",
]

KEY_ALIASES = [
    "book_to_price_ratio",
    "earnings_to_price_ratio",
    "PEG",
    "MLEV",
    "MFI14",
    "roe_ttm",
    "roa_ttm",
    "roic_ttm",
    "beta_raw",
    "relative_strength",
    "maximum_margin",
    "market_cap",
    "size",
    "growth",
    "momentum",
    "liquidity",
    "leverage",
]

ALL_FINANCIAL_RISK_FACTORS = [
    "cash_earnings_to_price_ratio",
    "cash_rate_of_sales",
    "cashflow_per_share_ttm",
    "cfo_to_ev",
    "goods_sale_and_service_render_cash_ttm",
    "goods_service_cash_to_operating_revenue_ttm",
    "net_operate_cash_flow_to_asset",
    "net_operate_cash_flow_to_net_debt",
    "net_operate_cash_flow_to_total_current_liability",
    "net_operate_cash_flow_to_total_liability",
    "net_operate_cash_flow_ttm",
    "net_operating_cash_flow_coverage",
    "net_operate_cashflow_growth_rate",
    "net_operate_cash_flow_per_share",
    "super_quick_ratio",
    "total_operating_cost_ttm",
    "asset_turnover_ttm",
    "roe_ttm",
    "roa_ttm",
    "roic_ttm",
    "quick_ratio",
    "current_ratio",
    "long_debt_to_asset_ratio",
    "long_debt_to_working_capital_ratio",
    "inventory_turnover_rate",
    "non_current_asset_ratio",
    "operating_profit_to_total_profit",
    "total_asset_growth_rate",
    "total_operating_revenue_per_share",
    "total_operating_revenue_per_share_ttm",
    "operating_cost_to_operating_revenue_ratio",
    "net_profit_to_total_operate_revenue_ttm",
    "total_profit_to_cost_ratio",
    "sales_to_price_ratio",
    "administration_expense_ttm",
    "admin_expense_rate",
    "financial_expense_ttm",
    "financial_expense_rate",
    "sale_expense_ttm",
    "sale_expense_to_operating_revenue",
    "operating_cost_ttm",
    "gross_profit_ttm",
    "operating_profit_ttm",
    "operating_revenue_ttm",
    "total_operating_revenue_ttm",
    "total_profit_ttm",
    "net_profit_ttm",
    "profit_margin_ttm",
    "non_operating_net_profit_ttm",
    "asset_impairment_loss_ttm",
    "value_change_profit_ttm",
    "net_interest_expense",
    "operating_profit_to_operating_revenue",
    "operating_profit_growth_rate",
    "sales_growth",
    "total_profit_growth_rate",
    "net_profit_growth_rate",
    "operating_revenue_growth_rate",
    "net_operating_cash_flow_coverage",
    "interest_carry_current_liability",
    "interest_free_current_liability",
    "operating_liability",
    "accounts_payable_turnover_days",
    "accounts_payable_turnover_rate",
    "equity_turnover_rate",
    "fixed_assets_turnover_rate",
    "current_asset_turnover_rate",
    "inventory_turnover_days",
    "surplus_reserve_fund_per_share",
    "capital_reserve_fund_per_share",
    "retained_profit_per_share",
    "retained_earnings_per_share",
    "net_asset_per_share",
    "operating_profit_per_share",
    "operating_profit_per_share_ttm",
    "operating_revenue_per_share",
    "operating_revenue_per_share_ttm",
    "eps_ttm",
    "np_parent_company_owners_ttm",
    "non_recurring_gain_loss",
    "adjusted_profit_to_total_profit",
    "invest_income_associates_to_total_profit",
    "net_operating_cash_flow_coverage",
    "net_finance_cash_flow_ttm",
    "net_invest_cash_flow_ttm",
    "financing_cash_growth_rate",
    "net_debt",
    "net_working_capital",
    "financial_assets",
    "financial_liability",
    "operating_assets",
    "intangible_asset_ratio",
    "retained_earnings",
    "debt_to_equity_ratio",
    "debt_to_tangible_equity_ratio",
    "equity_to_fixed_asset_ratio",
    "fixed_asset_ratio",
    "cash_to_current_liability",
    "cash_and_equivalents_per_share",
    "beta_raw",
    "relative_strength",
    "maximum_margin",
    "roe_ttm_8y",
    "roa_ttm_8y",
    "margin_stability",
    "DEGM",
    "DEGM_8y",
    "predicted_earnings_to_price_ratio",
    "short_term_predicted_earnings_growth",
    "long_term_predicted_earnings_growth",
]


def verify_factors_registered():
    _import_factors()
    found = 0
    missing = 0
    missing_names = []
    for f in KEY_FACTORS:
        try:
            FactorRegistry.get(f)
            found += 1
        except ValueError:
            missing += 1
            missing_names.append(f)
    return found, missing, missing_names


def verify_commercial_aliases():
    _import_factors()
    ok = 0
    fail = 0
    fail_names = []
    for alias in KEY_ALIASES:
        try:
            fac = FactorRegistry.get(alias)
            if fac is not None:
                ok += 1
            else:
                fail += 1
                fail_names.append(alias)
        except ValueError:
            fail += 1
            fail_names.append(alias)
    return ok, fail, fail_names


def _import_factors():
    import analysis_v2.factors
    import analysis_v2.factors.commercial.commercial_aliases
    import analysis_v2.factors.commercial.financial_ratios
    import analysis_v2.factors.commercial.financial_ratios_extra
    import analysis_v2.factors.commercial.risk_extra  # noqa: F401


def check_parquet_status(date_str: str):
    store = FactorStore(CACHE_DIR / "factors")
    if not store.exists(date_str, "factors"):
        return None, None, None

    df = store.read(date_str, "factors")
    cols = set(df.columns) - {"date", "symbol"}

    date_file = date_str.replace("-", "")
    comm_csv = f"data_cache/ml_data/factors/{date_str[:4]}/factors_{date_file}.csv"
    if not os.path.exists(comm_csv):
        return len(cols), None, None

    comm_df = pd.read_csv(comm_csv)
    comm_cols = set(comm_df.columns) - {
        "instrument",
        "trade_date",
        "symbol",
        "is_suspended",
        "is_st",
        "risk_flag",
        "future_return_1d",
        "label",
    }

    matched = len(comm_cols & cols)
    missing_from_ours = len(comm_cols - cols)
    return len(cols), matched, missing_from_ours


def check_financial_risk_registration():
    _import_factors()
    reg = 0
    not_reg = 0
    not_reg_names = []
    for f in ALL_FINANCIAL_RISK_FACTORS:
        try:
            FactorRegistry.get(f)
            reg += 1
        except ValueError:
            not_reg += 1
            not_reg_names.append(f)
    return reg, not_reg, not_reg_names


def run_audit(date_str: str = "2026-04-29"):
    _import_factors()
    results = {}

    found, missing, missing_names = verify_factors_registered()
    results["key_factors"] = {
        "found": found,
        "missing": missing,
        "missing_names": missing_names,
    }

    ok, fail, fail_names = verify_commercial_aliases()
    results["aliases"] = {"ok": ok, "fail": fail, "fail_names": fail_names}

    total_cols, matched, missing_from_ours = check_parquet_status(date_str)
    results["parquet"] = {
        "total_cols": total_cols,
        "matched": matched,
        "missing_from_ours": missing_from_ours,
    }

    reg, not_reg, not_reg_names = check_financial_risk_registration()
    results["financial_risk"] = {
        "registered": reg,
        "not_registered": not_reg,
        "not_registered_names": not_reg_names,
    }

    return results
