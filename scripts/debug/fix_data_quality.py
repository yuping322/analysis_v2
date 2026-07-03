#!/usr/bin/env python3
"""
fix_data_quality.py — 统一数据质量修复脚本 (v2)

发现的问题:
1. stock_info: 3 个分区重复 (12826 行，但只有 6413 唯一)，老分区缺后缀/list_date
2. industry: 2 个分区，使用小写 .sh/.sz，很多股票缺失
3. financial_balance: 仅 24/49 列(49%)
4. financial_cashflow: 仅 10/22 列(45%)
5. finance_indicators: 仅 19/31 列(61%)

修复策略:
  Phase 1 — stock_info: 合并分区，补全后缀+list_date，去重
  Phase 2 — industry:   合并分区，统一 .SH/.SZ 大写，补缺失股票
  Phase 3 — financial_balance: 从 tushare 补缺失列 (balancesheet)
  Phase 4 — financial_cashflow: 从 tushare 补缺失列 (cashflow)
  Phase 5 — finance_indicators: 从 tushare 补缺失列 (fina_indicator)
  Phase 6 — 全部验证

用法:
  python scripts/debug/fix_data_quality.py --phases 1,2     # 只跑 Phase 1&2
  python scripts/debug/fix_data_quality.py --all            # 跑全部
  python scripts/debug/fix_data_quality.py --validate       # 仅验证
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, date
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR, TUSHARE_TOKEN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("data_fix")

# Tushare
import tushare as ts
ts.set_token(TUSHARE_TOKEN)
_pro = ts.pro_api(timeout=30)

# ── Column maps (tushare column → storage schema column) ──────────────
# These only include columns NOT already present in existing data

FINANCIAL_BALANCE_MAP: dict[str, str] = {
    # Balance sheet columns from tushare that our schema needs
    "total_cur_assets": "total_current_assets",
    "total_nca": "total_non_current_assets",
    "total_cur_liab": "total_current_liabilities",
    "total_ncl": "total_non_current_liabilities",
    "notes_receiv": "notes_receivable",
    "accounts_receiv": "accounts_receivable",
    "prepayment": "prepayments",
    "acct_payable": "accounts_payable",
    "adv_receipts": "advance_receipts",
    "contract_assets": "contract_assets",
    "contract_liab": "contract_liabilities",
    "goodwill": "goodwill",
    "defer_tax_assets": "deferred_tax_assets",
    "defer_tax_liab": "deferred_tax_liabilities",
    "oth_cur_assets": "other_current_assets",
    "oth_nca": "other_non_current_assets",
    "oth_cur_liab": "other_current_liabilities",
    "oth_ncl": "other_non_current_liabilities",
    "lt_eqt_invest": "long_term_equity_investment",
    "invest_real_estate": "investment_property",
    "minority_int": "minority_interest",
    "payroll_payable": "employee_benefits_payable",
    "taxes_payable": "tax_payable",
    "int_payable": "interest_payable",
    "div_payable": "dividend_payable",
    "right_of_use_assets": "right_of_use_assets",
    "lease_assets_right_of_use": "right_of_use_assets",
    "operating_lease_liabilities": "operating_lease_liabilities",
    "cap_rese": "capital_reserve",
    "surplus_rese": "surplus_reserve",
    "undistr_porfit": "undistributed_profit",
    "total_share": "total_shares",
}

FINANCIAL_CASHFLOW_MAP: dict[str, str] = {
    "c_fr_sale_sg": "goods_sale_cash",
    "c_paid_goods_s": "goods_service_cash",
    "c_paid_to_for_empl": "employee_cash",
    "c_paid_for_taxes": "tax_cash",
    "c_recp_borrow": "borrow_cash",
    "c_paid_amt_borr": "repay_debt_cash",
    "c_pay_dist_dpcp_int_exp": "dividend_interest_cash",
    "c_disp_withdrwl_invest": "invest_disposal_cash",
    "c_recp_return_invest": "invest_income_cash",
    "free_cashflow": "free_cash_flow",
    "c_paid_acq_const_fiolta": "capex",
    "amort_intang_assets": "depreciation_amortization",
}

FINANCE_INDICATORS_MAP: dict[str, str] = {
    "dt_eps": "diluted_eps",
    "grossprofit_margin": "gross_profit_margin",
    "netprofit_margin": "net_profit_margin",
    "ebit": "ebit",
    "ebitda": "ebitda",
    "or_yoy": "operating_revenue_yoy",
    "tr_yoy": "operating_revenue_yoy",
    "assets_turn": "total_asset_turnover",
    "equity_yoy": "equity_multiplier",
    "op_yoy": "operating_profit_yoy",
    "netprofit_yoy": "net_profit_yoy",
    "dt_netprofit_yoy": "net_profit_cut_yoy",
}

# ── helpers ──────────────────────────────────────────────────────

def _has_dot(s: str) -> bool:
    """Check if a symbol string contains a dot separator (e.g. '.SH')."""
    return "." in str(s)


def _symbol_suffix(s: str) -> str:
    """Extract suffix from symbol like '000001.SZ' → 'SZ'."""
    if not _has_dot(s):
        return ""
    return s.rsplit(".", 1)[1]


def _to_storage_symbol(ts_code: str) -> str:
    """Convert '000001.SZ' → '000001.sz' (lowercase for storage)."""
    if not ts_code or "." not in ts_code:
        return ts_code
    code, suffix = ts_code.rsplit(".", 1)
    return f"{code}.{suffix.lower()}"


def _ts_code_to_bare(ts_code: str) -> str:
    """'000001.SZ' → '000001'"""
    return ts_code.split(".")[0] if "." in ts_code else ts_code


def _bare_to_storage(bare: str) -> str:
    """'000001' → '000001.sz' based on code prefix rules."""
    bare = bare.strip()
    if "." in bare:
        return _to_storage_symbol(bare)
    if bare.startswith("6"):
        return f"{bare}.sh"
    elif bare.startswith(("0", "3")):
        return f"{bare}.sz"
    elif bare.startswith(("4", "8")):
        return f"{bare}.bj"
    return bare


def _normalize_suffix_upper(symbol: str) -> str:
    """Normalize symbol suffix to UPPERCASE. '000001.sz' → '000001.SZ'"""
    if not _has_dot(symbol):
        return symbol
    bare, sfx = symbol.rsplit(".", 1)
    return f"{bare}.{sfx.upper()}"


def _delete_and_write(df: pd.DataFrame, base_dir: Path, partition_col: str) -> None:
    """Delete existing directory tree and write DataFrame as partitioned parquet."""
    import shutil
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_to_dataset(
        table,
        root_path=str(base_dir),
        partition_cols=[partition_col],
    )
    logger.info("    Wrote %d rows to %s", len(df), base_dir)


def _load_partitioned(base_dir: Path) -> pd.DataFrame | None:
    """Load all parquet data under a directory as a DataFrame."""
    if not base_dir.exists():
        return None
    try:
        dataset = ds.dataset(str(base_dir), format="parquet")
        return dataset.to_table().to_pandas()
    except Exception as e:
        logger.warning("  Could not load %s: %s", base_dir, e)
        return None


def _to_date(val) -> date | None:
    """Convert various date representations to date."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, date | datetime):
        return val if isinstance(val, date) else val.date()
    s = str(val).replace("-", "").replace(":", "").replace(" ", "")
    if len(s) >= 8:
        try:
            return datetime.strptime(s[:8], "%Y%m%d").date()
        except ValueError:
            return None
    return None


# ═══════════════════════════════════════════════════════════════════
# Phase 1: stock_info — consolidate partitions, fix suffixes, fill list_date
# ═══════════════════════════════════════════════════════════════════

def phase1_fix_stock_info() -> bool:
    """
    1. Load all partitions from stock_info
    2. Deduplicate by symbol (keep the best row: has suffix + has list_date)
    3. Fix missing suffixes using code prefix rules + tushare lookup
    4. Fill missing list_date from tushare
    5. Write a single clean partition
    """
    logger.info("=" * 60)
    logger.info("Phase 1: Fix stock_info (consolidate + suffix + list_date)")
    logger.info("=" * 60)

    info_dir = MARKET_DATA_DIR / "meta" / "stock_info"

    raw = _load_partitioned(info_dir)
    if raw is None:
        logger.error("  No existing stock_info found!")
        return False

    logger.info("  Raw dataset: %d rows (across all partitions)", len(raw))

    # Deduplicate by symbol: keep best quality row
    raw["_quality"] = 0
    raw.loc[raw["list_date"].notna(), "_quality"] += 1
    raw.loc[raw["symbol"].apply(_has_dot), "_quality"] += 2
    raw = raw.sort_values("_quality", ascending=False).drop_duplicates(
        subset=["symbol"], keep="first"
    )
    raw = raw.drop(columns=["_quality"])
    logger.info("  After dedup: %d rows", len(raw))

    # Download tushare stock_basic (listed + delisted) for suffix + list_date
    dfs: list[pd.DataFrame] = []
    for status in ("L", "D"):
        try:
            df = _pro.stock_basic(list_status=status)
            if df is not None and not df.empty:
                dfs.append(df)
                logger.info("  tushare stock_basic(status=%s): %d rows", status, len(df))
            time.sleep(0.3)
        except Exception as e:
            logger.warning("  stock_basic(%s) failed: %s", status, e)

    if not dfs:
        logger.error("  Cannot get tushare stock_basic data!")
        return False

    ts_df = pd.concat(dfs, ignore_index=True)
    ts_df["bare_code"] = ts_df["ts_code"].apply(_ts_code_to_bare)
    ts_df["storage_symbol"] = ts_df["ts_code"].apply(_to_storage_symbol)

    date_lookup: dict[str, date] = {}
    sym_lookup: dict[str, str] = {}
    for _, row in ts_df.iterrows():
        bc = row["bare_code"]
        if bc not in date_lookup and pd.notna(row.get("list_date")):
            date_lookup[bc] = _to_date(row["list_date"])
        if bc not in sym_lookup:
            sym_lookup[bc] = row["storage_symbol"]

    # Fix symbols: extract bare code, map to storage symbol
    bare_codes = raw["symbol"].apply(
        lambda x: _ts_code_to_bare(x) if _has_dot(x) else str(x).strip()
    )
    raw["symbol"] = bare_codes.map(sym_lookup).fillna(
        bare_codes.apply(_bare_to_storage)
    )

    # Fix list_date
    raw["list_date"] = bare_codes.map(date_lookup).fillna(raw["list_date"])

    null_list = raw["list_date"].isna().sum()
    with_sfx = raw["symbol"].apply(_has_dot).sum()
    logger.info("  After fix: %d rows, %d with suffix, %d null list_date",
                len(raw), with_sfx, null_list)

    # Write consolidated data
    today_str = datetime.now().strftime("%Y-%m-%d")
    raw["fetch_date"] = today_str
    _delete_and_write(raw, info_dir, "fetch_date")
    return True


# ═══════════════════════════════════════════════════════════════════
# Phase 2: industry — consolidate partitions, uppercase, fill missing
# ═══════════════════════════════════════════════════════════════════

def phase2_fix_industry() -> bool:
    """
    1. Load all partitions, dedup by symbol (keep best row)
    2. Convert all suffixes to UPPERCASE (.sh/.sz → .SH/.SZ)
    3. Fill missing industry from tushare stock_basic
    4. Write single clean partition
    """
    logger.info("=" * 60)
    logger.info("Phase 2: Fix industry (consolidate + uppercase + fill gaps)")
    logger.info("=" * 60)

    ind_dir = MARKET_DATA_DIR / "meta" / "industry"
    raw = _load_partitioned(ind_dir)
    if raw is None:
        logger.error("  No industry data found!")
        return False

    logger.info("  Raw dataset: %d rows", len(raw))

    # Normalize all symbols to UPPERCASE suffix
    raw["symbol"] = raw["symbol"].apply(_normalize_suffix_upper)

    # Dedup: for each symbol, keep row with most non-null values, then latest fetch_date
    raw["_nn"] = raw.notna().sum(axis=1)
    sort_cols = ["_nn"]
    if "fetch_date" in raw.columns:
        sort_cols.append("fetch_date")
    raw = raw.sort_values(sort_cols, ascending=False).drop_duplicates(
        subset=["symbol"], keep="first"
    )
    raw = raw.drop(columns=["_nn"])
    logger.info("  After dedup: %d rows", len(raw))

    lower = raw["symbol"].apply(
        lambda s: _has_dot(s) and _symbol_suffix(s).islower()
    ).sum()
    upper = raw["symbol"].apply(
        lambda s: _has_dot(s) and _symbol_suffix(s).isupper()
    ).sum()
    logger.info("  Symbols: %d lowercase suffix, %d UPPERCASE suffix", lower, upper)

    # Get symbols from stock_daily
    daily_dir = MARKET_DATA_DIR / "daily" / "stock_daily"
    if daily_dir.exists():
        daily_ds = ds.dataset(str(daily_dir), format="parquet")
        daily_syms = set(pc.unique(
            daily_ds.to_table(columns=["symbol"]).column("symbol")
        ).to_pylist())
    else:
        daily_syms = set(raw["symbol"].unique())

    existing_syms = set(raw["symbol"].unique())
    missing = daily_syms - existing_syms
    logger.info("  stock_daily: %d symbols | industry: %d | missing: %d",
                len(daily_syms), len(existing_syms), len(missing))

    # Download tushare for missing stocks
    if missing:
        try:
            sb = _pro.stock_basic(list_status="L")
            if sb is not None and not sb.empty:
                sb["storage_symbol"] = sb["ts_code"].apply(_to_storage_symbol)
                # Normalize to UPPERCASE
                sb["storage_symbol"] = sb["storage_symbol"].apply(_normalize_suffix_upper)
                sb_ind = sb[["storage_symbol", "industry"]].dropna()
                sb_ind.columns = ["symbol", "industry_l1"]
                sb_ind["industry_l2"] = ""
                sb_ind["industry_l3"] = ""
                sb_ind["source"] = "tushare"

                new_rows = sb_ind[sb_ind["symbol"].isin(missing)]
                if len(new_rows) > 0:
                    logger.info("  Added %d rows from tushare", len(new_rows))
                    raw = pd.concat([raw, new_rows], ignore_index=True)
        except Exception as e:
            logger.warning("  tushare download failed: %s", e)

    # Final dedup after additions
    raw = raw.drop_duplicates(subset=["symbol"], keep="first")

    today_str = datetime.now().strftime("%Y-%m-%d")
    raw["fetch_date"] = today_str
    _delete_and_write(raw, ind_dir, "fetch_date")
    return True


# ═══════════════════════════════════════════════════════════════════
# Phase 3-5: Financial data backfill from tushare
# ═══════════════════════════════════════════════════════════════════

def _download_one_stock(
    ts_code: str,
    api_name: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame | None:
    """Download financial data for one stock."""
    try:
        if api_name == "balancesheet":
            df = _pro.balancesheet(ts_code=ts_code, start_date=start_date, end_date=end_date)
        elif api_name == "cashflow":
            df = _pro.cashflow(ts_code=ts_code, start_date=start_date, end_date=end_date)
        elif api_name == "fina_indicator":
            df = _pro.fina_indicator(ts_code=ts_code, start_date=start_date, end_date=end_date)
        else:
            return None
        time.sleep(0.12)
        return df
    except Exception:
        return None


def _download_financial_batch(
    api_name: str,
    ts_codes: list[str],
    col_map: dict[str, str],
    start_date: str = "20210101",
    end_date: str = "20260630",
    max_workers: int = 4,
) -> pd.DataFrame:
    """Download from tushare using thread pool, map columns."""
    logger.info("  Downloading %s for %d stocks (%s to %s) with %d workers...",
                api_name, len(ts_codes), start_date, end_date, max_workers)

    all_dfs: list[pd.DataFrame] = []
    done = 0
    errors = 0
    dl_func = partial(_download_one_stock, api_name=api_name,
                      start_date=start_date, end_date=end_date)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(dl_func, tc): tc for tc in ts_codes}
        for future in as_completed(futures):
            done += 1
            if done % 500 == 0:
                logger.info("    Progress: %d/%d (errors: %d)", done, len(ts_codes), errors)
            result = future.result()
            if result is not None and not result.empty:
                all_dfs.append(result)
            elif result is None:
                errors += 1

    if not all_dfs:
        logger.warning("  No data downloaded!")
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    logger.info("  Downloaded %d rows total (%d errors)", len(combined), errors)

    # Map columns
    combined["symbol"] = combined["ts_code"].apply(_to_storage_symbol)

    result = pd.DataFrame()
    result["symbol"] = combined["symbol"]

    if api_name in ("balancesheet", "cashflow"):
        result["report_type"] = "quarterly"

    if "end_date" in combined.columns:
        result["report_date"] = pd.to_datetime(combined["end_date"]).dt.date
    else:
        result["report_date"] = pd.NaT

    for ts_col, storage_col in col_map.items():
        if ts_col not in combined.columns:
            continue
        combined[ts_col] = pd.to_numeric(combined[ts_col], errors="coerce")
        result[storage_col] = combined[ts_col]

    result = result.dropna(subset=["report_date"])
    result["report_date"] = pd.to_datetime(result["report_date"])
    return result


def _backfill_financial_table(
    table_name: str,
    col_map: dict[str, str],
    api_name: str,
    start_date: str = "20210101",
    end_date: str = "20260630",
) -> bool:
    """Generic backfill: download missing columns from tushare, merge with existing."""
    from analysis_v2.core.schemas.quarterly import (
        FINANCIAL_BALANCE, FINANCIAL_CASHFLOW, FINANCE_INDICATORS,
    )
    schema_map = {
        "financial_balance": FINANCIAL_BALANCE,
        "financial_cashflow": FINANCIAL_CASHFLOW,
        "finance_indicators": FINANCE_INDICATORS,
    }
    schema = schema_map[table_name]
    expected_cols = set(schema.schema.keys())

    table_dir = MARKET_DATA_DIR / "quarterly" / table_name
    existing = _load_partitioned(table_dir)

    stored_cols = set(existing.columns) if existing is not None else set()
    missing_storage = sorted(expected_cols - stored_cols)

    logger.info("  %s: %d rows, %d/%d cols present",
                table_name,
                len(existing) if existing is not None else 0,
                len(stored_cols & expected_cols),
                len(expected_cols))

    if not missing_storage:
        logger.info("  All schema columns already present!")
        return True

    logger.info("  Missing columns (%d): %s", len(missing_storage), missing_storage)

    # Get stock list
    sb = _pro.stock_basic(list_status="L")
    if sb is None or sb.empty:
        logger.error("  Cannot get stock list!")
        return False

    ts_codes = sb["ts_code"].tolist()
    logger.info("  Stock count: %d", len(ts_codes))

    # Download new data
    new_data = _download_financial_batch(
        api_name=api_name,
        ts_codes=ts_codes,
        col_map=col_map,
        start_date=start_date,
        end_date=end_date,
    )

    if new_data.empty:
        logger.warning("  No new data, skipping merge")
        return True

    # Merge with existing
    if existing is not None:
        merge_keys = ["symbol", "report_date"]
        if "report_type" in existing.columns and "report_type" in new_data.columns:
            merge_keys.append("report_type")
        elif "report_type" in existing.columns and "report_type" not in new_data.columns:
            new_data["report_type"] = "quarterly"
            merge_keys.append("report_type")

        merged = existing.merge(
            new_data, on=merge_keys, how="outer", suffixes=("_old", "_new"),
        )

        # Fill base columns: _new wins, fallback to _old
        all_base = set(
            c.rsplit("_", 1)[0] for c in merged.columns
            if str(c).endswith(("_old", "_new"))
            and str(c)[:-4] in merged.columns
        )
        for c in all_base:
            old_c = f"{c}_old"
            new_c = f"{c}_new"
            if old_c in merged.columns and new_c in merged.columns:
                merged[c] = merged[new_c].fillna(merged[old_c])
                merged = merged.drop(columns=[old_c, new_c])

        result = merged
        logger.info("  Merged: %d rows", len(result))
    else:
        # Ensure report_type exists
        if "report_type" not in new_data.columns:
            new_data["report_type"] = "quarterly"
        result = new_data

    _delete_and_write(result, table_dir, "report_date")
    return True


def phase3_financial_balance() -> bool:
    logger.info("=" * 60)
    logger.info("Phase 3: Backfill financial_balance")
    logger.info("=" * 60)
    return _backfill_financial_table(
        table_name="financial_balance",
        col_map=FINANCIAL_BALANCE_MAP,
        api_name="balancesheet",
    )


def phase4_financial_cashflow() -> bool:
    logger.info("=" * 60)
    logger.info("Phase 4: Backfill financial_cashflow")
    logger.info("=" * 60)
    return _backfill_financial_table(
        table_name="financial_cashflow",
        col_map=FINANCIAL_CASHFLOW_MAP,
        api_name="cashflow",
    )


def phase5_finance_indicators() -> bool:
    logger.info("=" * 60)
    logger.info("Phase 5: Backfill finance_indicators")
    logger.info("=" * 60)
    return _backfill_financial_table(
        table_name="finance_indicators",
        col_map=FINANCE_INDICATORS_MAP,
        api_name="fina_indicator",
    )


# ═══════════════════════════════════════════════════════════════════
# Phase 6: Validation
# ═══════════════════════════════════════════════════════════════════

def phase6_validate() -> bool:
    logger.info("=" * 60)
    logger.info("Phase 6: Full Validation")
    logger.info("=" * 60)

    all_ok = True

    # 1. stock_info
    logger.info("--- stock_info ---")
    info_dir = MARKET_DATA_DIR / "meta" / "stock_info"
    existing = _load_partitioned(info_dir)
    if existing is not None:
        null_list = existing["list_date"].isna().sum()
        with_sfx = existing["symbol"].apply(_has_dot).sum()
        unique_syms = existing["symbol"].nunique()
        total = len(existing)
        logger.info("  %d rows (%d unique), %d with suffix, %d null list_date",
                    total, unique_syms, with_sfx, null_list)
        if null_list > 0:
            logger.warning("  ISSUE: %d rows still have null list_date!", null_list)
            all_ok = False
        if total != unique_syms:
            logger.warning("  ISSUE: %d duplicate symbols!", total - unique_syms)
            all_ok = False
    else:
        logger.warning("  MISSING")
        all_ok = False

    # 2. industry
    logger.info("--- industry ---")
    ind_dir = MARKET_DATA_DIR / "meta" / "industry"
    ind = _load_partitioned(ind_dir)
    if ind is not None:
        lower = ind["symbol"].apply(lambda s: _has_dot(s) and _symbol_suffix(s).islower()).sum()
        upper = ind["symbol"].apply(lambda s: _has_dot(s) and _symbol_suffix(s).isupper()).sum()
        unique_syms = ind["symbol"].nunique()
        dups = len(ind) - unique_syms

        daily_dir = MARKET_DATA_DIR / "daily" / "stock_daily"
        if daily_dir.exists():
            daily_ds = ds.dataset(str(daily_dir), format="parquet")
            daily_syms = set(pc.unique(
                daily_ds.to_table(columns=["symbol"]).column("symbol")
            ).to_pylist())
            missing_from_ind = len(daily_syms - set(ind["symbol"].unique()))
        else:
            missing_from_ind = 0

        logger.info("  %d rows (%d unique), lower=%d, UPPER=%d",
                    len(ind), unique_syms, lower, upper)
        logger.info("  Missing from industry (vs stock_daily): %d", missing_from_ind)

        if lower > 0:
            logger.warning("  ISSUE: %d rows have lowercase suffix!", lower)
            all_ok = False
        if dups > 0:
            logger.warning("  ISSUE: %d duplicate symbols!", dups)
            all_ok = False
        if missing_from_ind > 0:
            logger.warning("  ISSUE: %d symbols in stock_daily not in industry!", missing_from_ind)
            all_ok = False
    else:
        logger.warning("  MISSING")
        all_ok = False

    # 3-5. Financial tables
    from analysis_v2.core.schemas.quarterly import (
        FINANCIAL_BALANCE, FINANCIAL_CASHFLOW, FINANCE_INDICATORS,
    )
    for tbl_name, tbl_schema, tbl_dir in [
        ("financial_balance", FINANCIAL_BALANCE, MARKET_DATA_DIR / "quarterly" / "financial_balance"),
        ("financial_cashflow", FINANCIAL_CASHFLOW, MARKET_DATA_DIR / "quarterly" / "financial_cashflow"),
        ("finance_indicators", FINANCE_INDICATORS, MARKET_DATA_DIR / "quarterly" / "finance_indicators"),
    ]:
        logger.info("--- %s ---", tbl_name)
        try:
            dataset = ds.dataset(str(tbl_dir), format="parquet")
            rows = dataset.count_rows()
            actual = set(dataset.schema.names)
            expected = set(tbl_schema.schema.keys())
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            pct = len(actual & expected) / len(expected) * 100

            logger.info("  %d rows, %d/%d cols (%.0f%%), missing %d",
                        rows, len(actual & expected), len(expected), pct, len(missing))
            if missing:
                logger.info("  Missing columns: %s", missing)
                all_ok = False
            if extra:
                logger.info("  Extra columns (not in schema): %s", extra)
        except Exception as e:
            logger.warning("  ERROR: %s", e)
            all_ok = False

    if all_ok:
        logger.info("")
        logger.info("✓ ALL CHECKS PASSED")
    else:
        logger.warning("")
        logger.warning("✗ SOME CHECKS FAILED — see above")

    return all_ok


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Fix data quality issues")
    parser.add_argument("--phases", type=str, default=None,
                        help="Comma-separated phases to run, e.g. '1,2,3'")
    parser.add_argument("--all", action="store_true", help="Run all phases")
    parser.add_argument("--validate", action="store_true", help="Only validate")
    args = parser.parse_args()

    phase_funcs = {
        1: phase1_fix_stock_info,
        2: phase2_fix_industry,
        3: phase3_financial_balance,
        4: phase4_financial_cashflow,
        5: phase5_finance_indicators,
        6: phase6_validate,
    }

    if args.validate:
        phases = {6: phase6_validate}
    elif args.phases:
        phases = {}
        for p in args.phases.split(","):
            p = int(p.strip())
            phases[p] = phase_funcs[p]
    elif args.all:
        phases = phase_funcs
    else:
        parser.print_help()
        return

    logger.info("Starting data quality fix — phases: %s", list(phases.keys()))
    t0 = time.time()

    for num, func in sorted(phases.items()):
        logger.info("")
        ok = func()
        status = "OK" if ok else "WARN"
        logger.info("  Phase %d: %s [%.1fs]", num, status, time.time() - t0)

    logger.info("")
    logger.info("=" * 60)
    logger.info("Done! Total: %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
