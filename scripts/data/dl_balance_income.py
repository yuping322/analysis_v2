"""批量回填 balance + income 缺失字段 — 直接 akshare + 并发"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_bi")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import akshare as ak
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

BASE = Path(__file__).resolve().parents[2]

ak.stock_balance_sheet_by_report_em(symbol='SH600000')
ak.stock_profit_sheet_by_report_em(symbol='SH600000')

normalizer = DataNormalizer()
fetcher = DataFetcher()

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]
logger.info(f"Total symbols: {len(all_symbols)}")

BALANCE_MAP = {
    "TOTAL_ASSETS": "total_assets",
    "TOTAL_CURRENT_ASSETS": "total_current_assets",
    "TOTAL_NONCURRENT_ASSETS": "total_non_current_assets",
    "TOTAL_LIABILITIES": "total_liabilities",
    "TOTAL_CURRENT_LIAB": "current_liabilities",
    "TOTAL_CURRENT_LIABILITIES": "current_liabilities",
    "TOTAL_NONCURRENT_LIAB": "total_non_current_liabilities",
    "TOTAL_EQUITY": "total_equity",
    "TOTAL_PARENT_EQUITY": "equity_parent",
    "PARENT_EQUITY_BALANCE": "equity_parent",
    "CURRENT_ASSET_BALANCE": "current_assets",
    "MONETARYFUNDS": "cash_equivalents",
    "NOTE_RECE": "notes_receivable",
    "ACCOUNTS_RECE": "accounts_receivable",
    "INVENTORY": "inventory",
    "PREPAYMENT": "prepayments",
    "FIXED_ASSET": "fixed_assets",
    "CIP": "construction_in_progress",
    "INTANGIBLE_ASSET": "intangible_assets",
    "LONG_LOAN": "long_term_debt",
    "SHORT_LOAN": "short_term_loan",
    "BOND_PAYABLE": "bonds_payable",
    "SHARE_CAPITAL": "total_shares",
    "CAPITAL_RESERVE": "capital_reserve",
    "SURPLUS_RESERVE": "surplus_reserve",
    "UNASSIGN_RPOFIT": "undistributed_profit",
    "OTHER_EQUITY_TOOL": "other_equity_instruments",
    "TOTAL_NONCURRENT_LIAB": "non_current_liabilities",
}
BALANCE_STANDARD = list(BALANCE_MAP.values())

INCOME_MAP = {
    "TOTAL_OPERATE_INCOME": "total_revenue",
    "OPERATE_INCOME": "operating_revenue",
    "TOTAL_OPERATE_COST": "total_operating_cost",
    "OPERATE_COST": "operating_cost",
    "SALE_EXPENSE": "sale_expense",
    "MANAGE_EXPENSE": "admin_expense",
    "FINANCE_EXPENSE": "financial_expense",
    "RESEARCH_EXPENSE": "research_expense",
    "OPERATE_PROFIT": "operating_profit",
    "TOTAL_PROFIT": "total_profit",
    "INCOME_TAX": "income_tax_expense",
    "NETPROFIT": "net_profit",
    "PARENT_NETPROFIT": "net_profit_parent",
    "DEDUCT_PARENT_NETPROFIT": "adjusted_net_profit",
    "MINORITY_INTEREST": "minority_interest",
    "BASIC_EPS": "eps",
    "DILUTED_EPS": "diluted_eps",
    "ASSET_IMPAIRMENT_LOSS": "asset_impairment_loss",
    "INVEST_INCOME": "invest_income",
    "NONBUSINESS_INCOME": "non_operating_income",
    "NONBUSINESS_EXPENSE": "non_operating_expense",
    "INTEREST_EXPENSE": "interest_expense",
    "INTEREST_INCOME": "interest_income",
    "FAIRVALUE_CHANGE_INCOME": "fair_value_change_income",
}
INCOME_STANDARD = list(INCOME_MAP.values())

def fetch_one(sym, table_name, api_fn, field_map, standard_cols):
    try:
        norm_sym = sym.split(".")[0] if "." in sym else sym
        em_symbol = f"SH{norm_sym}" if norm_sym.startswith("6") else f"SZ{norm_sym}"
        raw = api_fn(symbol=em_symbol)
        if raw is None or raw.empty:
            return None
        if "REPORT_DATE" in raw.columns:
            raw = raw.rename(columns={"REPORT_DATE": "date"})
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
            raw = raw.set_index("date")
        elif "REPORT_DATE_NAME" in raw.columns:
            raw = raw.rename(columns={"REPORT_DATE_NAME": "date"})
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
            raw = raw.set_index("date")
        new_cols = {v: raw[k] for k, v in field_map.items() if k in raw.columns}
        if new_cols:
            raw = pd.concat([raw, pd.DataFrame(new_cols, index=raw.index)], axis=1)
        keep = [c for c in standard_cols if c in raw.columns]
        if not keep:
            return None
        raw = raw[keep]
        if raw.empty:
            return None
        raw = raw.reset_index()
        df = normalizer.normalize(table_name, raw, {"symbol": sym})
        if df.empty:
            return None
        schema_def = get_table_schema(table_name)
        for col, dtype in schema_def.schema.items():
            if col not in df.columns:
                continue
            if dtype in ("float64", "float32"):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            elif dtype in ("date", "timestamp", "datetime"):
                df[col] = pd.to_datetime(df[col], errors="coerce")
        if "report_type" in df.columns and df["report_type"].isna().all():
            df["report_type"] = "quarterly"
        return df
    except Exception as e:
        logger.debug(f"  {sym}: {e}")
        return None

BATCH_SIZE = 300
MAX_WORKERS = 12

for table_name, api_fn, field_map, standard_cols in [
    ("financial_balance", ak.stock_balance_sheet_by_report_em, BALANCE_MAP, BALANCE_STANDARD),
    ("financial_income", ak.stock_profit_sheet_by_report_em, INCOME_MAP, INCOME_STANDARD),
]:
    logger.info(f"\n{'='*60}")
    logger.info(f"Downloading {table_name} ({len(all_symbols)} symbols)...")
    t0 = time.time()
    all_rows = []
    done = 0

    for batch_start in range(0, len(all_symbols), BATCH_SIZE):
        batch = all_symbols[batch_start:batch_start + BATCH_SIZE]
        logger.info(f"  Batch {batch_start//BATCH_SIZE+1}: {len(batch)} symbols, {MAX_WORKERS} workers...")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(fetch_one, sym, table_name, api_fn, field_map, standard_cols): sym for sym in batch}
            for f in as_completed(futures):
                sym = futures[f]
                try:
                    result = f.result()
                    if result is not None and not result.empty:
                        all_rows.append(result)
                except Exception as e:
                    logger.debug(f"  {sym}: {e}")
                done += 1
                if done % 50 == 0:
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed > 0 else 0
                    logger.info(f"    [{done}/{len(all_symbols)}] {sum(len(r) for r in all_rows)} rows, {elapsed:.0f}s ({rate:.1f} sym/s)")

    if not all_rows:
        logger.warning(f"{table_name}: NO DATA")
        continue

    combined = pd.concat(all_rows, ignore_index=True)
    schema = get_table_schema(table_name)
    combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
    keep_cols = [c for c in schema.schema.keys() if c in combined.columns]
    combined = combined[keep_cols]
    if "report_date" in combined.columns:
        combined["report_date"] = pd.to_datetime(combined["report_date"], errors="coerce")
    if "report_type" in combined.columns and combined["report_type"].isna().all():
        combined["report_type"] = "quarterly"
    for col in combined.columns:
        if col in ("report_date", "announce_date"):
            continue
        dt = combined[col].dtype
        if dt == object and col not in ("symbol", "report_type"):
            try:
                combined[col] = pd.to_numeric(combined[col], errors="coerce").astype("float64")
            except Exception:
                pass
    try:
        fetcher._upsert_write(table_name, combined)
        logger.info(f"{table_name}: WRITTEN — {len(combined)} rows, {combined['symbol'].nunique()} symbols, {time.time()-t0:.0f}s")
    except Exception as e:
        logger.error(f"{table_name}: upsert failed: {e}")
        out = BASE / f"data_cache/market_data/quarterly/{table_name}/data.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(out)
        logger.info(f"{table_name}: saved to {out}")

logger.info("ALL DONE")
