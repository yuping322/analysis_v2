"""补齐财务/风险因子 — 走 FactorRegistry individual path 计算并合并到 parquet"""
from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import List, Optional

import numpy as np
import pandas as pd

from ..core.cache import FactorStore
from ..core.config import CACHE_DIR
from ..factors.base import FactorRegistry

logger = logging.getLogger(__name__)

GROUPS = {
    "cashflow": [
        "cash_earnings_to_price_ratio", "cash_rate_of_sales",
        "cashflow_per_share_ttm", "cfo_to_ev",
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
    ],
    "balance_sheet": [
        "super_quick_ratio", "total_operating_cost_ttm",
        "asset_turnover_ttm", "roe_ttm", "roa_ttm", "roic_ttm",
        "quick_ratio", "current_ratio",
        "long_debt_to_asset_ratio", "long_debt_to_working_capital_ratio",
        "inventory_turnover_rate",
        "non_current_asset_ratio", "operating_profit_to_total_profit",
        "total_asset_growth_rate",
        "total_operating_revenue_per_share",
        "total_operating_revenue_per_share_ttm",
        "operating_cost_to_operating_revenue_ratio",
        "net_profit_to_total_operate_revenue_ttm",
        "total_profit_to_cost_ratio", "sales_to_price_ratio",
        "administration_expense_ttm", "admin_expense_rate",
        "financial_expense_ttm", "financial_expense_rate",
        "sale_expense_ttm", "sale_expense_to_operating_revenue",
        "operating_cost_ttm", "gross_profit_ttm",
        "operating_profit_ttm", "operating_revenue_ttm",
        "total_operating_revenue_ttm", "total_profit_ttm",
        "net_profit_ttm", "profit_margin_ttm",
        "non_operating_net_profit_ttm", "asset_impairment_loss_ttm",
        "value_change_profit_ttm", "net_interest_expense",
        "operating_profit_to_operating_revenue",
        "operating_profit_growth_rate", "sales_growth",
        "total_profit_growth_rate", "net_profit_growth_rate",
        "operating_revenue_growth_rate",
        "net_operating_cash_flow_coverage",
        "interest_carry_current_liability",
        "interest_free_current_liability",
        "operating_liability",
        "accounts_payable_turnover_days", "accounts_payable_turnover_rate",
        "equity_turnover_rate", "fixed_assets_turnover_rate",
        "current_asset_turnover_rate", "inventory_turnover_days",
        "surplus_reserve_fund_per_share", "capital_reserve_fund_per_share",
        "retained_profit_per_share", "retained_earnings_per_share",
        "net_asset_per_share", "operating_profit_per_share",
        "operating_profit_per_share_ttm",
        "operating_revenue_per_share",
        "operating_revenue_per_share_ttm",
        "eps_ttm", "np_parent_company_owners_ttm",
        "non_recurring_gain_loss", "adjusted_profit_to_total_profit",
        "invest_income_associates_to_total_profit",
        "net_operating_cash_flow_coverage",
        "net_finance_cash_flow_ttm", "net_invest_cash_flow_ttm",
        "financing_cash_growth_rate",
        "net_debt", "net_working_capital",
        "financial_assets", "financial_liability",
        "operating_assets",
        "intangible_asset_ratio",
        "retained_earnings", "debt_to_equity_ratio",
        "debt_to_tangible_equity_ratio",
        "equity_to_fixed_asset_ratio", "fixed_asset_ratio",
        "cash_to_current_liability", "cash_and_equivalents_per_share",
    ],
    "risk": ["raw_beta", "relative_strength", "maximum_margin"],
    "long_term": ["roe_ttm_8y", "roa_ttm_8y", "margin_stability", "DEGM", "DEGM_8y"],
    "analyst": [
        "predicted_earnings_to_price_ratio",
        "short_term_predicted_earnings_growth",
        "long_term_predicted_earnings_growth",
    ],
}

ALL_FACTORS = [f for group in GROUPS.values() for f in group]


def get_dates_for_month(year_month: str) -> List[str]:
    store = FactorStore(CACHE_DIR / "factors")
    existing = store.list_dates()
    return sorted(d for d in existing if d.startswith(year_month))


def _ensure_factors_registered():
    import analysis_v2.factors  # noqa: F401
    import analysis_v2.factors.commercial.financial_ratios  # noqa: F401
    import analysis_v2.factors.commercial.financial_ratios_extra  # noqa: F401
    import analysis_v2.factors.commercial.risk_extra  # noqa: F401


def _compute_factor(fac, symbols, date_str):
    try:
        df = fac.compute_batch(symbols, end_date=date_str)
        if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
            valid = sum(1 for c in df.columns if pd.notna(df.iloc[-1].get(c)))
            return fac.name, df, valid
        return fac.name, None, 0
    except Exception as e:
        logger.debug("Factor %s error: %s", fac.name, e)
        return fac.name, None, -1


def _flatten_results(results, date_str, symbols, factor_names):
    rows = {}
    for factor_name in factor_names:
        if factor_name not in results:
            continue
        df = results[factor_name]
        if df is None or df.empty:
            continue
        last = df.iloc[-1] if len(df) > 1 else df.iloc[0]
        for sym in df.columns:
            key = (date_str, sym)
            if key not in rows:
                rows[key] = {"date": date_str, "symbol": sym}
            rows[key][factor_name] = last.get(sym, np.nan)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(list(rows.values()))


def complete_date(date_str: str, workers: int = 2, dry_run: bool = False):
    from ..factor_compute.data import init_data_source
    from ..factor_compute.runner import get_commercial_symbols

    t0 = time.time()
    logger.info("Date: %s", date_str)

    init_data_source(str(CACHE_DIR / "market_data"))
    store = FactorStore(CACHE_DIR / "factors")

    existing = store.read(date_str, "factors")
    existing_cols = set(existing.columns) - {"date", "symbol"}
    to_compute = []
    for f in ALL_FACTORS:
        if f not in existing_cols:
            to_compute.append(f)
        elif existing[f].isna().all():
            to_compute.append(f)

    if not to_compute:
        logger.info("All %d factors already have data. Nothing to do.", len(ALL_FACTORS))
        return 0, 0, 0

    logger.info("Factors to compute: %d/%d", len(to_compute), len(ALL_FACTORS))

    valid_factors = []
    for f in to_compute:
        try:
            FactorRegistry.get(f)
            valid_factors.append(f)
        except ValueError:
            logger.warning("SKIP (not registered): %s", f)
    logger.info("Registered factors: %d", len(valid_factors))

    symbols = get_commercial_symbols()
    logger.info("Symbols: %d", len(symbols))

    if dry_run:
        logger.info("[DRY RUN] Would compute %d factors for %d symbols", len(valid_factors), len(symbols))
        return len(valid_factors), 0, 0

    all_results = {}
    n_error = 0
    n_empty = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {}
        for name in valid_factors:
            fac = FactorRegistry.get(name)
            f = ex.submit(_compute_factor, fac, symbols, date_str)
            futures[f] = name

        for f in concurrent.futures.as_completed(futures):
            name, df, valid = f.result()
            elapsed = time.time() - t0
            if valid > 0:
                all_results[name] = df
                logger.info("[%5.0fs] %s: %d/%d valid", elapsed, name, valid, len(symbols))
            elif valid == -1:
                n_error += 1
                logger.warning("[%5.0fs] %s: ERROR", elapsed, name)
            else:
                n_empty += 1
                logger.info("[%5.0fs] %s: empty result", elapsed, name)

    logger.info("Flattening %d factor results...", len(all_results))
    flat = _flatten_results(all_results, date_str, symbols, valid_factors)

    if flat.empty:
        logger.warning("No results to merge")
        return 0, n_error, n_empty

    store.merge_and_write(date_str, flat, meta={"note": "financial_risk_completion"})
    elapsed = time.time() - t0

    new_df = store.read(date_str, "factors")
    ok = sum(1 for c in ALL_FACTORS if c in new_df.columns and new_df[c].notna().any())
    still_nan = sum(1 for c in ALL_FACTORS if c in new_df.columns and new_df[c].isna().all())
    missing = sum(1 for c in ALL_FACTORS if c not in new_df.columns)
    logger.info("Date %s: %d ok, %d still-nan, %d missing (%ds)", date_str, ok, still_nan, missing, elapsed)
    return ok, n_error, n_empty


def run_complete_financial(
    dates: List[str],
    workers: int = 2,
    dry_run: bool = False,
):
    _ensure_factors_registered()
    total_ok = 0
    total_error = 0
    total_empty = 0
    t_start = time.time()

    for date_str in dates:
        ok, n_err, n_empty = complete_date(date_str, workers=workers, dry_run=dry_run)
        total_ok += ok
        total_error += n_err
        total_empty += n_empty

    total_elapsed = time.time() - t_start
    logger.info("Summary: %d dates processed, valid: %d, errors: %d, empty: %d, time: %ds",
                len(dates), total_ok, total_error, total_empty, total_elapsed)
    return {"dates": len(dates), "ok": total_ok, "errors": total_error, "empty": total_empty}
