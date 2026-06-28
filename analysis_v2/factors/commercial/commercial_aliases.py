"""注册商业源因子别名 — 将商业名映射到已有的我方因子名

这些别名使得 FactorRegistry 能通过商业名查找我方因子，
无需修改每个因子的定义文件。

用法: 在 pipeline 启动时 import 本文件即可触发注册。
"""

import logging

logger = logging.getLogger(__name__)

# 商业名 → 我方因子名映射
# 用于 FactorRegistry 别名（individual 路径）
# 注意: batch 路径的别名在 computer.py 的 _ALIAS_MAP 中定义
COMMERCIAL_ALIASES = {
    # ── Barra / Style 因子 ──
    "book_to_price_ratio": "book_to_price",
    "earnings_to_price_ratio": "earnings_yield",
    "equity_to_asset_ratio": "equity_ratio",
    "daily_standard_deviation": "historical_sigma",
    "debt_to_assets": "debt_to_asset_ratio",
    # ── 成长类因子 ──
    "operating_revenue_growth_rate": "revenue_growth",
    "sales_growth": "revenue_growth",
    "np_parent_company_owners_growth_rate": "np_parent_growth",
    # ── 财务因子 ──
    "asset_turnover_ttm": "total_asset_turnover_rate",
    "operating_profit_to_operating_revenue": "operating_profit_to_operating_revenue",
    "operating_profit_to_total_profit": "operating_profit_to_total_profit",
    "sale_expense_to_operating_revenue": "sale_expense_to_operating_revenue",
    "operating_profit_growth_rate": "operating_profit_growth_rate",
    "quick_ratio": "quick_ratio",
    "operating_tax_to_operating_revenue_ratio_ttm": "operating_tax_to_operating_revenue_ratio_ttm",
    "net_operate_cash_flow_to_asset": "net_operate_cash_flow_to_asset",
    "net_operate_cash_flow_to_net_debt": "net_operate_cash_flow_to_net_debt",
    "net_operate_cash_flow_to_total_liability": "net_operate_cash_flow_to_total_liability",
    "net_operate_cash_flow_to_total_current_liability": "net_operate_cash_flow_to_total_current_liability",
    "net_operating_cash_flow_coverage": "net_operating_cash_flow_coverage",
    "inventory_turnover_rate": "inventory_turnover_rate",
    "non_current_asset_ratio": "non_current_asset_ratio",
    "long_debt_to_asset_ratio": "long_debt_to_asset_ratio",
    "long_debt_to_working_capital_ratio": "long_debt_to_working_capital_ratio",
    "total_profit_to_cost_ratio": "total_profit_to_cost_ratio",
    "sale_expense_ttm": "sale_expense_ttm",
    "surplus_reserve_fund_per_share": "surplus_reserve_fund_per_share",
    "retained_profit_per_share": "retained_profit_per_share",
    "non_recurring_gain_loss": "non_recurring_gain_loss",
    "inventory_turnover_days": "inventory_turnover_days",
    "net_operate_cashflow_growth_rate": "net_operate_cashflow_growth_rate",
    "equity_turnover_rate": "equity_turnover_rate",
    "fixed_assets_turnover_rate": "fixed_assets_turnover_rate",
    "current_asset_turnover_rate": "current_asset_turnover_rate",
    "goods_service_cash_to_operating_revenue_ttm": "goods_service_cash_to_operating_revenue_ttm",
    "goods_sale_and_service_render_cash_ttm": "goods_sale_and_service_render_cash_ttm",
    "net_profit_to_total_operate_revenue_ttm": "profit_margin_ttm",
    # ── TA-Lib 因子 ──
    "MFI14": "talib_MFI_14",
    # ── 非对称映射 (commercial名 ≠ our名) ──
    "net_operate_cash_flow_to_operate_income": "ocf_to_op_profit",
    # ── 对称映射 (同一名称, 确保查找可用) ──
    "ACCA": "ACCA",
    "EBIT": "ebit",
    "EBITDA": "ebitda",
    "accounts_payable_turnover_days": "accounts_payable_turnover_days",
    "accounts_payable_turnover_rate": "accounts_payable_turnover_rate",
    "cash_rate_of_sales": "goods_service_cash_to_operating_revenue_ttm",
    "cashflow_per_share_ttm": "cashflow_per_share_ttm",
    "cfo_to_ev": "cfo_to_ev",
    "DEGM": "degm_ttm",
    "DEGM_8y": "degm_ttm_8y",
    "financing_cash_growth_rate": "financing_cash_growth_rate",
    "interest_carry_current_liability": "interest_carry_current_liability",
    "interest_free_current_liability": "interest_free_current_liability",
    "long_term_predicted_earnings_growth": "long_term_predicted_earnings_growth",
    "margin_stability": "margin_stability",
    "net_finance_cash_flow_ttm": "net_finance_cash_flow_ttm",
    "net_invest_cash_flow_ttm": "net_invest_cash_flow_ttm",
    "net_operate_cash_flow_per_share": "net_operate_cash_flow_per_share",
    "net_operate_cash_flow_ttm": "net_operate_cash_flow_ttm",
    "operating_liability": "operating_liability",
    "predicted_earnings_to_price_ratio": "predicted_earnings_to_price_ratio",
    "roa_ttm_8y": "roa_ttm_8y",
    "roe_ttm_8y": "roe_ttm_8y",
    "short_term_predicted_earnings_growth": "short_term_predicted_earnings_growth",
    "total_operating_cost_ttm": "total_operating_cost_ttm",
    "super_quick_ratio": "super_quick_ratio",
    "relative_strength": "relative_strength",
    "beta_raw": "beta_raw",
    "maximum_margin": "maximum_margin",
    # ── 拼写差异别名 ──
    "arron_up_25": "aroon_up_25",
    "arron_down_25": "aroon_down_25",
    # ── 新增: 之前缺失的别名 ──
    "NCFP": "ocfp",
    "PEG": "PEG",
    "MLEV": "MLEV",
    "liquidity": "liquidity_barra",
    "growth": "growth",
    "book_leverage": "debt_to_asset_ratio",
    "leverage": "leverage",  # Barra CNE6 公式: total_liabilities / total_assets
    "market_leverage": "market_leverage",
    "momentum": "momentum",
    "size": "size",
    "cube_of_size": "cube_of_size",
    "non_linear_size": "non_linear_size",
    "natural_log_of_market_cap": "natural_log_of_market_cap",
    "market_cap": "market_cap",
    "circulating_market_cap": "circulating_market_cap",
    "sales_to_price_ratio": "sales_to_price_ratio",
    "cash_earnings_to_price_ratio": "cash_earnings_to_price_ratio",
    "profit_margin_ttm": "profit_margin_ttm",
    "net_profit_ratio": "net_profit_ratio",
    "operating_profit_ratio": "operating_profit_ratio",
    "gross_income_ratio": "gross_income_ratio",
    "gross_profit_ttm": "gross_profit_ttm",
    "total_profit_ttm": "total_profit_ttm",
    "net_profit_ttm": "net_profit_ttm",
    "operating_profit_ttm": "operating_profit_ttm",
    "operating_revenue_ttm": "operating_revenue_ttm",
    "total_operating_revenue_ttm": "total_operating_revenue_ttm",
    "operating_cost_ttm": "operating_cost_ttm",
    "administration_expense_ttm": "administration_expense_ttm",
    "admin_expense_rate": "admin_expense_rate",
    "financial_expense_ttm": "financial_expense_ttm",
    "financial_expense_rate": "financial_expense_rate",
    "total_profit_growth_rate": "total_profit_growth_rate",
    "net_profit_growth_rate": "earnings_growth",
    "total_asset_growth_rate": "total_asset_growth_rate",
    "np_parent_company_owners_ttm": "np_parent_company_owners_ttm",
    "net_debt": "net_debt",
    "net_working_capital": "net_working_capital",
    "financial_assets": "financial_assets",
    "financial_liability": "financial_liability",
    "operating_assets": "operating_assets",
    "intangible_asset_ratio": "intangible_asset_ratio",
    "retained_earnings": "retained_earnings",
    "cash_to_current_liability": "cash_to_current_liability",
    "cash_and_equivalents_per_share": "cash_and_equivalents_per_share",
    "net_asset_per_share": "net_asset_per_share",
    "capital_reserve_fund_per_share": "capital_reserve_fund_per_share",
    "retained_earnings_per_share": "retained_earnings_per_share",
    "operating_profit_per_share": "operating_profit_per_share",
    "operating_profit_per_share_ttm": "operating_profit_per_share_ttm",
    "operating_revenue_per_share": "operating_revenue_per_share",
    "operating_revenue_per_share_ttm": "operating_revenue_per_share_ttm",
    "eps_ttm": "eps_ttm",
    "fixed_asset_ratio": "fixed_asset_ratio",
    "debt_to_equity_ratio": "debt_to_equity_ratio",
    "debt_to_tangible_equity_ratio": "debt_to_tangible_equity_ratio",
    "equity_to_fixed_asset_ratio": "equity_to_fixed_asset_ratio",
    "adjusted_profit_to_total_profit": "adjusted_profit_to_total_profit",
    "invest_income_associates_to_total_profit": "invest_income_associates_to_total_profit",
    "non_operating_net_profit_ttm": "non_operating_net_profit_ttm",
    "value_change_profit_ttm": "value_change_profit_ttm",
    "net_interest_expense": "net_interest_expense",
    "roe_ttm": "roe_ttm",
    "roa_ttm": "roa_ttm",
    "roic_ttm": "roic_ttm",
    "current_ratio": "current_ratio",
    "cash_flow_to_price_ratio": "cash_flow_to_price_ratio",
    "account_receivable_turnover_rate": "account_receivable_turnover",
    "account_receivable_turnover_days": "account_receivable_turnover_days",
    "total_operating_revenue_per_share": "total_operating_revenue_per_share",
    "total_operating_revenue_per_share_ttm": "total_operating_revenue_per_share_ttm",
    "operating_cost_to_operating_revenue_ratio": "operating_cost_to_operating_revenue_ratio",
    # ── 补充：策略集命名差异映射 ──
    "inc_net_profit_yoy": "earnings_growth",
    "inc_revenue_yoy": "revenue_growth",
    "inc_total_revenue_yoy": "revenue_growth",
    "inc_operation_profit_yoy": "inc_op_profit_yoy",
    "gross_profit_margin_pct": "gross_income_ratio",
    "net_profit_margin_pct": "profit_margin_ttm",
    "net_assets_per_share": "net_asset_per_share",
    "moneycap_assets": "cash_to_current_liability",
    "fina_exp_ratio": "financial_expense_rate",
    "networkcap_assets": "non_current_asset_ratio",
    "total_asset_turnover": "total_asset_turnover_rate",
    "peg_ratio": "PEG",
    "natural_log_market_cap": "natural_log_of_market_cap",
    "residual_vol": "residual_volatility",
    "share_turnover_monthly": "average_share_turnover_annual",
}


def register_commercial_aliases():
    """在 FactorRegistry 中注册商业源别名"""
    from analysis_v2.factors.base import FactorRegistry

    count = 0
    for comm_name, our_name in COMMERCIAL_ALIASES.items():
        try:
            factor = FactorRegistry.get(our_name)
            if factor is not None:
                with FactorRegistry._lock:
                    FactorRegistry._register_alias_locked(comm_name.lower(), our_name)
                count += 1
                logger.debug("Alias: %s → %s", comm_name, our_name)
            else:
                logger.warning(
                    "Cannot register alias %s → %s: factor not found",
                    comm_name,
                    our_name,
                )
        except Exception as e:
            logger.warning(
                "Failed to register alias %s → %s: %s", comm_name, our_name, e
            )

    logger.info("Registered %d commercial aliases", count)
    return count
