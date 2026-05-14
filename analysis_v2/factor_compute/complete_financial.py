"""补齐财务/风险因子 — 走 FactorRegistry individual path 计算并合并到 parquet"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

from ..core.cache import FactorStore
from ..core.config import ALL_SYMBOLS_FILE, CACHE_DIR, LOOKBACK_DAYS
from ..factors.base import FactorRegistry

logger = logging.getLogger(__name__)

GROUPS = {
    "cashflow": [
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
    ],
    "balance_sheet": [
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


def get_dates_for_month(year_month: str) -> list[str]:
    store = FactorStore(CACHE_DIR / "factors")
    existing = store.list_dates()
    return sorted(d for d in existing if d.startswith(year_month))


def _ensure_factors_registered():
    import analysis_v2.factors
    import analysis_v2.factors.commercial.financial_ratios
    import analysis_v2.factors.commercial.financial_ratios_extra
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
        if f not in existing_cols or existing[f].isna().all():
            to_compute.append(f)

    if not to_compute:
        logger.info(
            "All %d factors already have data. Nothing to do.", len(ALL_FACTORS)
        )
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
        logger.info(
            "[DRY RUN] Would compute %d factors for %d symbols",
            len(valid_factors),
            len(symbols),
        )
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
                logger.info(
                    "[%5.0fs] %s: %d/%d valid", elapsed, name, valid, len(symbols)
                )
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
    still_nan = sum(
        1 for c in ALL_FACTORS if c in new_df.columns and new_df[c].isna().all()
    )
    missing = sum(1 for c in ALL_FACTORS if c not in new_df.columns)
    logger.info(
        "Date %s: %d ok, %d still-nan, %d missing (%ds)",
        date_str,
        ok,
        still_nan,
        missing,
        elapsed,
    )
    return ok, n_error, n_empty


def run_complete_financial(
    dates: list[str],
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
    logger.info(
        "Summary: %d dates processed, valid: %d, errors: %d, empty: %d, time: %ds",
        len(dates),
        total_ok,
        total_error,
        total_empty,
        total_elapsed,
    )
    return {
        "dates": len(dates),
        "ok": total_ok,
        "errors": total_error,
        "empty": total_empty,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Financial factor backfill — check missing cols in existing parquet
# ══════════════════════════════════════════════════════════════════════════════


def _detect_financial_factors() -> list[str]:
    """Return list of financial factor names by keyword matching."""
    from ..factors.base import FactorRegistry as _FR

    keywords = [
        "_ttm",
        "_growth",
        "_growth_rate",
        "_yoy",
        "_margin",
        "_ratio",
        "_turnover",
        "eps_",
        "ebit",
        "ebitda",
        "profit_margin",
        "gross_income",
        "cash_rate",
        "_per_share",
        "roe_ttm",
        "roa_ttm",
        "roic_ttm",
        "operating_",
        "sale_expense",
        "admin_",
        "np_parent_company_owners",
        "total_profit",
        "operating_profit_ttm",
        "operating_cost",
        "financial_assets",
        "interest_",
        "goods_service",
        "goods_sale",
        "value_change",
        "asset_impairment",
        "net_invest_cash",
        "net_finance_cash",
        "net_operate_cash",
        "net_working",
        "non_operating",
        "administration_expense",
        "retained_profit",
        "surplus_reserve",
        "capital_reserve",
        "cash_and_equivalents",
        "fixed_asset_ratio",
        "intangible_asset_ratio",
        "non_current_asset_ratio",
        "account_receivable",
        "accounts_payable",
        "inventory_turnover",
        "current_ratio",
        "quick_ratio",
        "super_quick_ratio",
        "debt_to_",
        "equity_to_",
        "sales_to_",
        "cash_flow_to_",
        "cfo_to_",
        "earnings_to_",
        "book_to_",
        "earnings_yield",
        "long_debt",
        "long_term_debt",
        "adjusted_profit",
        "non_recurring",
        "net_debt",
        "financial_liability",
        "book_leverage",
        "market_leverage",
        "DEGM",
        "DSRI",
        "GMI",
        "LVGI",
        "MLEV",
        "SGI",
        "SGAI",
    ]
    skip = {"macd", "kdj", "boll", "adx", "atr"}
    result = sorted(
        set(
            f
            for f in _FR.list_factors()
            if any(kw in f.lower() for kw in keywords)
            and _FR.get(f) is not None
            and _FR.get(f).category != "intraday"
        )
        - skip
    )
    return result


def _check_missing_factor_cols(date: str, factor_set: set) -> list[str]:
    """Return factors that are missing or all-NaN in the existing parquet."""
    from ..core.config import CACHE_DIR as _CF

    fp = _CF / "factors" / date[:4] / date / "factors.parquet"
    if not fp.exists():
        return list(factor_set)
    try:
        import pyarrow.parquet as pq

        existing_cols = set(pq.read_schema(str(fp)).names)
    except Exception:
        return list(factor_set)

    missing = factor_set - existing_cols
    if missing:
        return list(missing)

    df = pd.read_parquet(fp, columns=list(factor_set & existing_cols))
    all_nan = [c for c in df.columns if df[c].notna().sum() == 0]
    return all_nan


def backfill_missing_financial(
    date_filter: str | None = None,
    dry_run: bool = False,
    lookback_days: int | None = None,
) -> dict:
    """Backfill financial factors that are missing or all-NaN in cached parquets.

    Parameters
    ----------
    date_filter : str, optional
        Specific date to process (YYYY-MM-DD). Auto-detect all if None.
    dry_run : bool
        If True, only print what would be done.
    lookback_days : int
        Lookback days for batch computation.

    Returns
    -------
    dict with keys: ok, skip, fail
    """
    if lookback_days is None:
        lookback_days = LOOKBACK_DAYS
    from ..core.config import CACHE_DIR as _CF
    from ..data.abstract_data_source import DataSourceContext as _DSC
    from ..data.session_cache import SessionDataSource as _SDS
    from ..factor_compute.data import init_data_source as _init_ds

    base_ds = _init_ds()
    with open(ALL_SYMBOLS_FILE) as f:
        symbols = sorted(line.strip() for line in f if line.strip())

    fin_factors = _detect_financial_factors()
    fin_set = set(fin_factors)
    logger.info("Financial factors: %d", len(fin_set))

    if date_filter:
        dates_list = [date_filter]
    else:
        factor_dir = _CF / "factors"
        dates_list = sorted(
            d
            for d in os.listdir(factor_dir)
            if (factor_dir / d[:4] / d / "factors.parquet").exists()
        )

    # Use the last date in the date list as the session end_date
    session_end = dates_list[-1] if dates_list else datetime.now().strftime("%Y-%m-%d")
    session = _SDS(base_ds, symbols, end_date=session_end)
    _DSC.set_data_source(session)

    logger.info("Dates to process: %d", len(dates_list))

    if dry_run:
        for d in dates_list[:10]:
            missing = _check_missing_factor_cols(d, fin_set)
            logger.info("  %s: %d factors to compute", d, len(missing))
        return {"ok": 0, "skip": len(dates_list), "fail": 0}

    ok = skip = fail = 0
    for idx, date in enumerate(dates_list):
        try:
            missing = _check_missing_factor_cols(date, fin_set)
            if not missing:
                skip += 1
                continue

            results = FactorRegistry.compute_factors_batch(
                names=missing,
                symbols=symbols,
                end_date=date,
                count=lookback_days,
            )
            from ..factor_compute.computer import FactorComputer as _FC

            computer = _FC(postprocess={})
            merged = computer._merge_results(results, date, symbols)

            if merged.empty:
                skip += 1
                continue

            store = FactorStore(_CF / "factors")
            store.merge_and_write(
                date, merged, {"factor_count": len(merged.columns) - 2}
            )
            ok += 1
            logger.info(
                "[%d/%d] %s: OK %d factors",
                idx + 1,
                len(dates_list),
                date,
                len(missing),
            )
        except Exception as e:
            fail += 1
            logger.warning("[%d/%d] %s: FAILED %s", idx + 1, len(dates_list), date, e)

    logger.info("Done: %d ok, %d skip, %d fail", ok, skip, fail)
    return {"ok": ok, "skip": skip, "fail": fail}


# ══════════════════════════════════════════════════════════════════════════════
# Vectorized financial factor computation — per-stock TTM/growth/ratio
# ══════════════════════════════════════════════════════════════════════════════


def _safe_divide(a, b):
    from ..core.utils import safe_divide as _sd

    return _sd(a, b)


def _ttm_sum(series):
    from ..core.utils import calc_ttm

    return calc_ttm(series)


def _try_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return df[c].astype(float)
    return None


def _compute_stock_financial_factors(sym, session) -> dict:
    """Compute all financial TTM/growth/ratio factors for one stock."""
    result = {}

    inc = session.get_financial(sym, "income", "quarterly")
    bal = session.get_financial(sym, "balance", "quarterly")
    cf = session.get_financial(sym, "cashflow", "quarterly")

    if inc is None or inc.empty:
        return result

    rev = _try_col(
        inc, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"]
    )
    op_rev = _try_col(inc, ["operating_revenue", "营业收入"])
    total_rev = _try_col(inc, ["total_revenue", "营业总收入"])
    op_cost = _try_col(inc, ["operating_cost", "营业成本"])
    net_profit = _try_col(inc, ["net_profit", "净利润"])
    total_profit = _try_col(inc, ["total_profit", "利润总额"])
    op_profit = _try_col(inc, ["operating_profit", "营业利润"])
    np_parent = _try_col(
        inc, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"]
    )
    sale_exp = _try_col(inc, ["sale_expense", "销售费用"])
    admin_exp = _try_col(inc, ["admin_expense", "管理费用"])
    fin_exp = _try_col(inc, ["financial_expense", "财务费用"])
    adj_np = _try_col(inc, ["adjusted_net_profit", "扣除非经常性损益后的净利润"])
    asset_imp = _try_col(inc, ["asset_impairment_loss", "资产减值损失"])
    invest_inc = _try_col(inc, ["invest_income", "投资收益"])
    fair_val = _try_col(inc, ["fair_value_change_income", "公允价值变动收益"])
    operate_ni = _try_col(inc, ["operate_net_income", "经营活动净收益"])

    total_shares_col = _try_col(inc, ["total_shares", "总股本", "期末总股本"])
    if total_shares_col is None or total_shares_col.notna().sum() == 0:
        if bal is not None and not bal.empty:
            total_shares_col = _try_col(bal, ["total_shares", "总股本", "期末总股本"])

    bal_ok = bal is not None and not bal.empty
    total_assets = _try_col(bal, ["total_assets", "资产总计"]) if bal_ok else None
    total_liab = _try_col(bal, ["total_liabilities", "负债合计"]) if bal_ok else None
    total_equity = (
        _try_col(bal, ["total_equity", "股东权益合计", "净资产"]) if bal_ok else None
    )
    cur_assets = _try_col(bal, ["current_assets", "流动资产合计"]) if bal_ok else None
    cur_liab = (
        _try_col(bal, ["current_liabilities", "流动负债合计"]) if bal_ok else None
    )

    def _last(s):
        if s is None or s.empty:
            return np.nan
        v = s.dropna()
        return float(v.iloc[-1]) if len(v) > 0 else np.nan

    def _ttm_last(s):
        if s is None or s.empty:
            return np.nan
        v = _ttm_sum(s).dropna()
        return float(v.iloc[-1]) if len(v) > 0 else np.nan

    def _growth_last(s, min_prev=0.0):
        if s is None or s.empty:
            return np.nan
        is_q1 = s.index.month == 3
        discrete = s.diff()
        discrete[is_q1] = s[is_q1]
        ttm = discrete.rolling(4, min_periods=4).sum()
        prev = ttm.shift(4)
        idx = ttm.dropna().index[-1] if ttm.notna().any() else None
        if idx is None:
            return np.nan
        if pd.notna(prev.loc[idx]) and prev.loc[idx] <= min_prev:
            return np.nan
        res = _safe_divide(ttm - prev, prev.abs()).dropna()
        return float(res.iloc[-1]) if len(res) > 0 else np.nan

    def _ratio_last(a, b):
        if a is None or b is None or a.empty or b.empty:
            return np.nan
        t_a, t_b = _ttm_sum(a), _ttm_sum(b)
        idx = t_a.index.intersection(t_b.index)
        if len(idx) == 0:
            return np.nan
        res = _safe_divide(t_a.loc[idx], t_b.loc[idx]).dropna()
        return float(res.iloc[-1]) if len(res) > 0 else np.nan

    # TTM
    if op_rev is not None:
        result["operating_revenue_ttm"] = _ttm_last(op_rev)
    if total_rev is not None:
        result["total_operating_revenue_ttm"] = _ttm_last(total_rev)
    if net_profit is not None:
        result["net_profit_ttm"] = _ttm_last(net_profit)
    if op_cost is not None:
        result["operating_cost_ttm"] = _ttm_last(op_cost)
    if op_profit is not None:
        result["operating_profit_ttm"] = _ttm_last(op_profit)
    if total_profit is not None:
        result["total_profit_ttm"] = _ttm_last(total_profit)
    if np_parent is not None:
        result["np_parent_company_owners_ttm"] = _ttm_last(np_parent)
    if sale_exp is not None:
        result["sale_expense_ttm"] = _ttm_last(sale_exp)
    if admin_exp is not None:
        result["administration_expense_ttm"] = _ttm_last(admin_exp)
    if fin_exp is not None:
        result["financial_expense_ttm"] = _ttm_last(fin_exp)
    if op_rev is not None and op_cost is not None:
        result["gross_profit_ttm"] = _ttm_last(op_rev - op_cost)
    if adj_np is not None:
        result["adjusted_profit_ttm"] = _ttm_last(adj_np)
    if asset_imp is not None:
        result["asset_impairment_loss_ttm"] = _ttm_last(asset_imp)
    if invest_inc is not None:
        result["invest_income_ttm"] = _ttm_last(invest_inc)
    if fair_val is not None:
        result["value_change_profit_ttm"] = _ttm_last(fair_val)
    if operate_ni is not None:
        result["OperateNetIncome"] = _ttm_last(operate_ni)

    # EPS TTM
    if np_parent is not None and total_shares_col is not None:
        np_ttm = _ttm_sum(np_parent)
        idx = np_ttm.index.intersection(total_shares_col.index)
        if len(idx) > 0:
            result["eps_ttm"] = _last(
                _safe_divide(np_ttm.loc[idx], total_shares_col.loc[idx])
            )

    # Growth
    if op_rev is not None:
        result["operating_revenue_growth_rate"] = _growth_last(op_rev)
        result["revenue_growth"] = _growth_last(op_rev)
    if np_parent is not None:
        result["net_profit_growth_rate"] = _growth_last(np_parent)
        result["np_parent_growth"] = _growth_last(np_parent)
    if total_profit is not None:
        result["total_profit_growth_rate"] = _growth_last(total_profit)
    if op_profit is not None:
        result["operating_profit_growth_rate"] = _growth_last(op_profit)

    # Ratios
    if rev is not None and net_profit is not None:
        result["profit_margin_ttm"] = _ratio_last(net_profit, rev)
    if rev is not None and op_cost is not None:
        result["gross_income_ratio"] = _ratio_last(rev - op_cost, rev) * 100
        result["operating_cost_to_operating_revenue_ratio"] = _ratio_last(op_cost, rev)
    if total_equity is not None and total_assets is not None:
        result["equity_to_asset_ratio"] = _ratio_last(total_equity, total_assets)
    if total_liab is not None and total_assets is not None:
        result["debt_to_asset_ratio"] = _ratio_last(total_liab, total_assets)
    if total_liab is not None and total_equity is not None:
        result["debt_to_equity_ratio"] = _ratio_last(total_liab, total_equity)
    if cur_assets is not None and cur_liab is not None:
        result["current_ratio"] = _ratio_last(cur_assets, cur_liab)
    if total_shares_col is not None:
        if np_parent is not None:
            result["operating_profit_per_share_ttm"] = _ratio_last(
                np_parent, total_shares_col
            )

    return result


def run_vectorized_financial(
    date: str,
    all_dates: bool = False,
    dry_run: bool = False,
) -> dict:
    """Compute financial factors using vectorized per-stock approach.

    Preloads all financial data into memory via SessionDataSource, then
    iterates stocks computing TTM/growth/ratio factors.

    Parameters
    ----------
    date : str
        Single date to process (YYYY-MM-DD), or starting date if all_dates=True.
    all_dates : bool
        Process all dates in factor cache.
    dry_run : bool
        Preview only.

    Returns
    -------
    dict with keys: dates_processed, symbols_with_data, total_factors, total_values
    """
    from ..core.cache import FactorStore as _FStore
    from ..core.config import CACHE_DIR as _CF
    from ..data.abstract_data_source import DataSourceContext as _DSC
    from ..data.session_cache import SessionDataSource as _SDS
    from ..factor_compute.data import init_data_source as _init_ds

    base_ds = _init_ds()
    with open(ALL_SYMBOLS_FILE) as f:
        symbols = [line.strip() for line in f if line.strip()]
    logger.info("Symbols: %d", len(symbols))

    if all_dates:
        dates = []
        for y_dir in sorted((_CF / "factors").iterdir()):
            if y_dir.is_dir() and y_dir.name.startswith("202"):
                for d_dir in sorted(y_dir.iterdir()):
                    if (d_dir / "factors.parquet").exists():
                        dates.append(d_dir.name)
        dates = [d for d in dates if d >= "2026-04-01"]
        # Use latest date for session
        session_date = dates[-1] if dates else datetime.now().strftime("%Y-%m-%d")
    else:
        dates = [date]
        session_date = date

    logger.info("Session date: %s", session_date)
    session = _SDS(base_ds, symbols, end_date=session_date)
    _DSC.set_data_source(session)

    logger.info("Dates: %d", len(dates))

    if dry_run:
        return {
            "dates_processed": len(dates),
            "symbols_with_data": 0,
            "total_factors": 0,
            "total_values": 0,
        }

    store = _FStore(_CF / "factors")
    total_symbols = 0
    total_factors = 0
    total_values = 0

    for idx, dt in enumerate(dates):
        t0 = time.time()
        rows = []
        for sym in symbols:
            try:
                fdict = _compute_stock_financial_factors(sym, session)
                if fdict:
                    fdict["symbol"] = sym
                    fdict["date"] = dt
                    rows.append(fdict)
            except Exception:
                pass

        elapsed = time.time() - t0
        logger.info(
            "[%d/%d] %s: %d/%d symbols (%.0fs)",
            idx + 1,
            len(dates),
            dt,
            len(rows),
            len(symbols),
            elapsed,
        )

        if not rows:
            continue

        new_df = pd.DataFrame(rows)
        n_factors = len([c for c in new_df.columns if c not in ("date", "symbol")])
        n_vals = sum(
            new_df[c].notna().sum()
            for c in new_df.columns
            if c not in ("date", "symbol")
        )

        store.merge_and_write(dt, new_df, {"factor_count": n_factors})

        total_symbols += len(rows)
        total_factors += n_factors
        total_values += n_vals

    return {
        "dates_processed": len(dates),
        "symbols_with_data": total_symbols,
        "total_factors": total_factors,
        "total_values": total_values,
    }
