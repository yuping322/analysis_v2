"""Download all missing data tables.

Strategy:
1. Tushare Pro for financial data (token configured, paid user)
2. AKShare for macro data
3. Dynamic column mapping: tries exact match first, then explicit mapping
4. Writes via StoreManager in standard format

Usage:
    cd /path/to/analysis_v2
    python scripts/debug/download_missing_data.py
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SLEEP = 0.35  # Tushare rate limit
_SAMPLE_STOCKS = 300
_YEARS = list(range(2021, 2027))

# ── Tushare column → Schema column mappings (corrected) ──────────────────
# Key = Tushare API column name, Value = schema column name

TUSHARE_MAPS: dict[str, dict[str, str]] = {
    "fina_indicator": {
        "ts_code": "symbol", "end_date": "report_date",
        "eps": "eps", "bps": "bps", "roe": "roe", "roa": "roa",
        "grossprofit_margin": "grossprofit_margin",
        "netprofit_margin": "netprofit_margin",
        "debt_to_assets": "debt_to_assets",
        "current_ratio": "current_ratio",
        "quick_ratio": "quick_ratio",
        "or_yoy": "or_yoy",
        "op_yoy": "op_yoy",
        "netprofit_yoy": "netprofit_yoy",
        "dt_netprofit_yoy": "netprofit_cut_yoy",
        "equity_yoy": "equity_yoy",
        "assets_yoy": "assets_yoy",
        "ar_turn": "ar_turnover",
        "assets_turn": "assets_turnover",
        "cash_ratio": "cash_ratio",
    },
    "balance_detailed": {
        "ts_code": "symbol", "end_date": "report_date",
        "total_share": "total_shares",
        "cap_rese": "capital_reserve",
        "surplus_rese": "surplus_reserve",
        "undistr_porfit": "undistributed_profit",
        "notes_receiv": "notes_receivable",
        "accounts_receiv": "accounts_receivable",
        "inventories": "inventory",
        "current_assets": "current_assets",
        "fix_assets": "fixed_assets",
        "intan_assets": "intangible_assets",
        "total_nca": "total_non_current_assets",
        "total_assets": "total_assets",
        "taxes_payable": "tax_payable",
        "total_ncl": "total_non_current_liabilities",
        "lt_borr": "long_term_loan",
        "defer_tax_liab": "deferred_tax_liabilities",
        "total_liab": "total_liabilities",
        "defer_tax_assets": "deferred_tax_assets",
        "goodwill": "goodwill",
        "bond_payable": "bonds_payable",
        "total_hldr_eqy_inc_min_int": "total_equity",
        "total_hldr_eqy_exc_min_int": "equity_parent",
        "minority_int": "minority_interest",
        "st_borr": "short_term_loan",
        "acct_payable": "accounts_payable",
        "contract_liab": "contract_liabilities",
        "payroll_payable": "employee_payable",
        "oth_cur_liab": "other_current_liabilities",
        "oth_nca": "other_non_current_assets",
        "oth_ncl": "other_non_current_liabilities",
        "oth_payable": "other_current_liabilities",
    },
    "cashflow_detailed": {
        "ts_code": "symbol", "end_date": "report_date",
        "c_fr_sale_sg": "goods_sale_cash",
        "c_paid_goods_s": "goods_service_cash",
        "c_paid_to_for_empl": "employee_cash",
        "n_cashflow_act": "operating_cf",
        "n_cashflow_inv_act": "investing_cf",
        "n_cash_flows_fnc_act": "financing_cf",
        "n_incr_cash_cash_equ": "net_increase_cash",
        "free_cashflow": "free_cash_flow",
        "credit_impa_loss": "credit_impairment_loss",
        "depr_fa_coga_dpba": "depreciation_amortization",
    },
    "income_detailed": {
        "ts_code": "symbol", "end_date": "report_date",
        "basic_eps": "eps", "diluted_eps": "diluted_eps",
        "total_revenue": "total_revenue",
        "revenue": "operating_revenue",
        "total_cogs": "total_cost",
        "oper_cost": "operating_cost",
        "operate_profit": "operating_profit",
        "n_income": "net_profit",
        "total_profit": "total_profit",
        "n_income_attr_p": "net_profit_parent",
        "minority_gain": "minority_interest",
        "invest_income": "invest_income",
        "fin_exp": "financial_expense",
        "sell_exp": "sale_expense",
        "admin_exp": "admin_expense",
        "rd_exp": "research_expense",
        "non_op_income": "non_operating_income",
        "non_op_expense": "non_operating_expense",
        "income_tax": "income_tax",
        "assets_impair_loss": "asset_impairment_loss",
        "credit_impa_loss": "credit_impairment_loss",
        "ebit": "ebit",
        "ebitda": "ebitda",
        "t_compr_income": "comprehensive_income",
        "compr_inc_attr_p": "comprehensive_income_parent",
    },
    "disclosure_date": {
        "ts_code": "symbol", "end_date": "report_date",
        "ann_date": "disclosure_date",
        "actual_date": "actual_date", "report_type": "report_type",
    },
    "index_daily_basic": {
        "ts_code": "index_code", "trade_date": "date",
        "pe": "pe", "pb": "pb",
        "total_mv": "total_mv", "float_mv": "float_mv",
        "turnover_rate": "turnover_rate",
    },
    "stock_suspend": {
        "ts_code": "symbol", "suspend_date": "date",
        "resume_date": "resume_date", "suspend_reason": "reason",
    },
}

# Tushare API name → table name mapping
TS_API_TABLE: dict[str, str] = {
    "fina_indicator": "fina_indicator",
    "balancesheet": "balance_detailed",
    "cashflow": "cashflow_detailed",
    "income": "income_detailed",
    "suspend": "stock_suspend",
    "index_dailybasic": "index_daily_basic",
    "disclosure_date": "disclosure_date",
}


# ── Utilities ──────────────────────────────────────────────────────────

def _ts_dl(pro, api: str, **kw) -> pd.DataFrame:
    """Download via Tushare with rate limiting."""
    time.sleep(SLEEP)
    fn = getattr(pro, api, None)
    if fn is None:
        return pd.DataFrame()
    try:
        df = fn(**kw)
        return df if df is not None and not df.empty else pd.DataFrame()
    except Exception as e:
        logger.debug("  [%s] %s error: %s", api, api, e)
        return pd.DataFrame()


def auto_map(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Smart column mapping: exact match first, then explicit mapping."""
    mapping = TUSHARE_MAPS.get(table, {})
    result = {}
    # 1) Try explicit mapping (Tushare col → schema col)
    for ts_col, schema_col in mapping.items():
        if ts_col in df.columns:
            result[schema_col] = df[ts_col]
    # 2) For schema cols not yet filled, try exact name match
    schema_cols = set(s for s in mapping.values())
    present = set(result.keys())
    for col in df.columns:
        if col not in mapping and col not in present and col in schema_cols:
            result[col] = df[col]
    return pd.DataFrame(result)


def _write(manager, table: str, df: pd.DataFrame) -> int:
    """Write via StoreManager, auto-partitioning."""
    if df.empty:
        return 0
    from analysis_v2.core.schemas import get_table_schema
    schema = get_table_schema(table)
    if schema is None:
        logger.warning("  No schema for table %s", table)
        return 0
    # Convert date-like string columns (including partition column) to Timestamps
    df = _fix_dates(df)
    pc = schema.partition_by
    if pc not in df.columns:
        logger.warning("  Partition col %s not in df for %s", pc, table)
        return 0
    total = 0
    for pv in df[pc].unique():
        if pd.isna(pv):
            continue
        spv = pv.strftime("%Y-%m-%d") if hasattr(pv, "strftime") else str(pv)
        part = df[df[pc] == pv]
        total += manager.upsert_write(table, part, partition_value=spv)
    return total


def add_missing_cols(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Add schema columns that are missing from the result with None values."""
    from analysis_v2.core.schemas import get_table_schema
    schema = get_table_schema(table)
    if schema is None:
        return df
    for col in schema.schema:
        if col not in df.columns:
            df[col] = None
    return df


# ── Per-Table Downloaders ─────────────────────────────────────────────

def dl_fina_indicator(pro, manager, symbols):
    logger.info("=== fina_indicator (%d symbols, %d years) ===", len(symbols), len(_YEARS))
    all_rows = []
    for i, sym in enumerate(symbols):
        if i % 50 == 0 and i > 0:
            logger.info("  [fina] %d/%d (%d rows)", i, len(symbols), len(all_rows))
        for yr in _YEARS:
            df = _ts_dl(pro, "fina_indicator", ts_code=sym,
                        start_date=f"{yr}0101", end_date=f"{yr}1231")
            if not df.empty:
                m = auto_map(df, "fina_indicator")
                if not m.empty:
                    all_rows.append(m)
    if all_rows:
        final = pd.concat(all_rows, ignore_index=True)
        final = final.drop_duplicates(subset=["symbol", "report_date"], keep="last")
        final["_source"] = "tushare"
        final = add_missing_cols(final, "fina_indicator")
        return _write(manager, "fina_indicator", final)
    return 0


def dl_balance(pro, manager, symbols):
    return _dl_q_fin(pro, manager, symbols, "balance_detailed", "balancesheet")

def dl_cashflow(pro, manager, symbols):
    return _dl_q_fin(pro, manager, symbols, "cashflow_detailed", "cashflow")

def dl_income(pro, manager, symbols):
    return _dl_q_fin(pro, manager, symbols, "income_detailed", "income")


def _dl_q_fin(pro, manager, symbols, table, api):
    logger.info("=== %s (%d symbols, %d years) ===", table, len(symbols), len(_YEARS))
    all_rows = []
    for i, sym in enumerate(symbols):
        if i % 50 == 0 and i > 0:
            logger.info("  [%s] %d/%d (%d rows)", table, i, len(symbols), len(all_rows))
        for yr in _YEARS:
            df = _ts_dl(pro, api, ts_code=sym,
                        start_date=f"{yr}0101", end_date=f"{yr}1231")
            if not df.empty:
                m = auto_map(df, table)
                if not m.empty:
                    all_rows.append(m)
    if all_rows:
        final = pd.concat(all_rows, ignore_index=True)
        final = final.drop_duplicates(keep="last")
        final["_source"] = "tushare"
        final = add_missing_cols(final, table)
        return _write(manager, table, final)
    return 0


def dl_stock_suspend(pro, manager):
    logger.info("=== stock_suspend ===")
    df = _ts_dl(pro, "suspend", start_date="20180101", end_date="20260703")
    if not df.empty:
        m = auto_map(df, "stock_suspend")
        for c in ["suspend_type", "reason"]:
            if c not in m.columns:
                m[c] = None
        m["_source"] = "tushare"
        m = add_missing_cols(m, "stock_suspend")
        return _write(manager, "stock_suspend", m)
    return 0


def dl_index_daily_basic(pro, manager, indices):
    logger.info("=== index_daily_basic ===")
    all_rows = []
    for idx in indices:
        df = _ts_dl(pro, "index_dailybasic",
                     ts_code=idx, start_date="20180101", end_date="20260703")
        if not df.empty:
            m = auto_map(df, "index_daily_basic")
            if not m.empty:
                all_rows.append(m)
    if all_rows:
        final = pd.concat(all_rows, ignore_index=True)
        final = final.drop_duplicates(subset=["index_code", "date"], keep="last")
        final["_source"] = "tushare"
        final = add_missing_cols(final, "index_daily_basic")
        return _write(manager, "index_daily_basic", final)
    return 0


def dl_disclosure_date(pro, manager, symbols):
    logger.info("=== disclosure_date (%d symbols) ===", len(symbols))
    all_rows = []
    for i, sym in enumerate(symbols):
        if i % 50 == 0 and i > 0:
            logger.info("  [disclosure] %d/%d (%d rows)", i, len(symbols), len(all_rows))
        df = _ts_dl(pro, "disclosure_date",
                     ts_code=sym, start_date="20180101", end_date="20260703")
        if not df.empty:
            m = auto_map(df, "disclosure_date")
            if not m.empty:
                all_rows.append(m)
    if all_rows:
        final = pd.concat(all_rows, ignore_index=True)
        final = final.drop_duplicates(keep="last")
        final["_source"] = "tushare"
        final = add_missing_cols(final, "disclosure_date")
        return _write(manager, "disclosure_date", final)
    return 0


def dl_macro_series(manager):
    """Macro series via AKShare."""
    logger.info("=== macro_series ===")
    import akshare as ak  # type: ignore
    all_rows = []
    for name, fn, indicator in [
        ("M2", ak.macro_china_money_supply, "M2"),
        ("GDP", ak.macro_china_gdp, "GDP"),
        ("CPI", ak.macro_china_cpi_monthly, "CPI"),
    ]:
        time.sleep(1)
        try:
            df = fn()
            if not df.empty:
                logger.info("  [macro] %s: %d rows", name, len(df))
                for _, row in df.iterrows():
                    d = str(row.iloc[0])
                    v = row.iloc[1]
                    try:
                        v = float(v)
                    except (ValueError, TypeError):
                        continue
                    all_rows.append({"date": d, "indicator": indicator, "value": v})
        except Exception as e:
            logger.warning("  [macro] %s error: %s", name, e)
    if all_rows:
        result = pd.DataFrame(all_rows).dropna()
        result["_source"] = "akshare"
        return _write(manager, "macro_series", result)
    return 0


# ── Remaining Tables (hard ones, separate scripts) ────────────────────

def dl_top10_float_shareholders(pro, manager, symbols):
    """Download top10 float shareholders from Tushare."""
    logger.info("=== top10_float_shareholders ===")
    all_rows = []
    for i, sym in enumerate(symbols):
        if i % 100 == 0 and i > 0:
            logger.info("  [top10] %d/%d (%d rows)", i, len(symbols), len(all_rows))
        df = _ts_dl(pro, "top10_floatholders", ts_code=sym, start_date="20210101", end_date="20260703")
        if not df.empty:
            # Tushare columns: ts_code, end_date, holder_name, hold_amount, hold_ratio
            rename = {"ts_code": "symbol", "end_date": "report_date",
                      "holder_name": "shareholder_name", "hold_amount": "holding_shares",
                      "hold_ratio": "holding_ratio"}
            m = df.rename(columns=rename)
            keep = [c for c in rename.values() if c in m.columns]
            if keep:
                m = m[keep]
                m["rank"] = range(1, len(m) + 1)
                m["change"] = None
                all_rows.append(m)
    if all_rows:
        final = pd.concat(all_rows, ignore_index=True)
        final = final.drop_duplicates(keep="last")
        return _write(manager, "top10_float_shareholders", final)
    return 0


# ── Main ──────────────────────────────────────────────────────────────

def main():
    from analysis_v2.core.schemas import TABLES
    from analysis_v2.core.store.manager import StoreManager
    from analysis_v2.core.symbols import get_commercial_symbols
    from analysis_v2.core.config import INDICES

    BASE = os.path.join(PROJECT_ROOT, "data_cache", "market_data")
    manager = StoreManager(BASE, table_registry=TABLES)
    symbols = get_commercial_symbols()[:_SAMPLE_STOCKS]
    indices = INDICES
    logger.info("Loaded %d symbols, %d indices", len(symbols), len(indices))

    pro = None
    try:
        import tushare as ts
        from analysis_v2.core.config import TUSHARE_TOKEN
        pro = ts.pro_api(TUSHARE_TOKEN)
        logger.info("Tushare ready")
    except Exception as e:
        logger.warning("Tushare init failed: %s", e)

    results = {}
    if pro:
        results["fina_indicator"] = dl_fina_indicator(pro, manager, symbols)
        results["stock_suspend"] = dl_stock_suspend(pro, manager)
        results["index_daily_basic"] = dl_index_daily_basic(pro, manager, indices)
        results["balance_detailed"] = dl_balance(pro, manager, symbols)
        results["cashflow_detailed"] = dl_cashflow(pro, manager, symbols)
        results["income_detailed"] = dl_income(pro, manager, symbols)
        results["disclosure_date"] = dl_disclosure_date(pro, manager, symbols)
        results["top10_float_shareholders"] = dl_top10_float_shareholders(pro, manager, symbols)
    results["dividend_detail"] = dl_dividend_detail(pro, manager, symbols)

    results["macro_series"] = dl_macro_series(manager)

    logger.info("\n" + "=" * 60)
    logger.info("DOWNLOAD RESULTS")
    logger.info("=" * 60)
    ok = sum(1 for v in results.values() if v and v > 0)
    logger.info("Tables with data: %d/%d", ok, len(results))
    for t, n in sorted(results.items()):
        logger.info("  %s %s (%d rows)", "✅" if n else "⚠️", t, n)

    logger.info("\nNOT attempted (need separate work):")
    for t in ["call_auction", "concept_member", "convert_bond_hist",
              "index_minute", "index_spot",
              "interactive_qa", "news_flash", "news_sources",
              "policy_news", "stock_hot_rank", "stock_news",
              "stock_pledge_detail"]:
        logger.info("  ⚠️ %s", t)

    logger.info("\nFINAL AUDIT...")
    from analysis_v2.core.schemas import list_tables
    reg = set(list_tables())
    on_disk = set()
    import os as _os
    for freq in _os.listdir(BASE):
        fp = _os.path.join(BASE, freq)
        if not _os.path.isdir(fp) or freq.startswith("_"):
            continue
        for entry in _os.listdir(fp):
            tp = _os.path.join(fp, entry)
            if _os.path.isdir(tp) and not entry.startswith("_"):
                on_disk.add(entry)
    still_missing = sorted(reg - on_disk)
    logger.info("Remaining missing: %d of %d registered", len(still_missing), len(reg))
    if still_missing:
        for t in still_missing:
            logger.info("  ❌ %s", t)
    else:
        logger.info("✅ ALL REGISTERED TABLES HAVE DATA!")

    logger.info("Done.")


def _fix_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date-like string columns to datetime."""
    for col in df.columns:
        if col in ("report_date", "date", "ex_date", "announce_date",
                    "pub_date", "fetch_date", "trade_date", "end_date"):
            if df[col].dtype == object:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        elif col.endswith("_date") or col.endswith("_time"):
            if df[col].dtype == object:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def dl_dividend_detail(pro, manager, symbols):
    """Download dividend details from Tushare."""
    logger.info("=== dividend_detail (%d symbols) ===", len(symbols))
    all_rows = []
    for i, sym in enumerate(symbols):
        if i % 100 == 0 and i > 0:
            logger.info("  [dividend] %d/%d (%d rows)", i, len(symbols), len(all_rows))
        df = _ts_dl(pro, "dividend", ts_code=sym, start_date="20180101", end_date="20260703")
        if not df.empty:
            rename = {"ts_code": "symbol", "end_date": "ex_date",
                      "cash_div": "cash_div", "stk_div": "stock_div",
                      "stk_bo_rate": "transfer_div",
                      "record_date": "record_date"}
            m = df.rename(columns=rename)
            keep = [c for c in ["symbol", "ex_date", "record_date",
                                "cash_div", "stock_div", "transfer_div"]
                    if c in m.columns]
            if keep:
                m = m[keep]
                m["bonus_distribution"] = None
                m["div_describe"] = None
                m["_source"] = "tushare"
                all_rows.append(m)
    if all_rows:
        final = pd.concat(all_rows, ignore_index=True)
        final = final.drop_duplicates(keep="last")
        final = _fix_dates(final)
        final = add_missing_cols(final, "dividend_detail")
        return _write(manager, "dividend_detail", final)
    return 0



if __name__ == "__main__":
    main()

