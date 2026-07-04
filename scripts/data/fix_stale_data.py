#!/usr/bin/env python3
"""
完整数据修复脚本

目标：
  1. 下载空表 (industry)
  2. 刷新严重过期宏观表（bond_yield, currency_exchange_rate, cpi_data, ppi_data 等）
  3. 刷新过期周/月K线（index_monthly, stock_monthly, index_weekly, stock_weekly）
  4. 刷新过期日频表（ah_premium, market_spot, limit_stats 等）
  5. 优先使用 Tushare Pro（用户已付费）
  6. 验证 schema 一致性

用法：
  uv run python3 scripts/data/fix_stale_data.py
  uv run python3 scripts/data/fix_stale_data.py --dry-run
  uv run python3 scripts/data/fix_stale_data.py --table cpi_data
"""

from __future__ import annotations

import argparse
import logging
import os
from analysis_v2.core.config import TUSHARE_TOKEN
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ── Logger ──────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("fix_stale_data")

# ── Paths ───────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
LOG_DIR = PROJECT_ROOT / "logs" / "data_fix"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ── Tushare Token ──────────────────────────────────────────────
TUSHARE_TOKEN = os.environ.get(
    "ANALYSIS_TUSHARE_TOKEN",
    "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537",
)

# ── Today ───────────────────────────────────────────────────────
TODAY = date.today()
TODAY_STR = TODAY.strftime("%Y-%m-%d")

# ── CacheTable schema helpers ────────────────────────────────────
def _get_schema(table_name: str) -> dict[str, str]:
    """Return field-type dict for each table (from daily.py schemas)."""
    schemas: dict[str, dict[str, str]] = {
        # ===== Macro =====
        "bond_yield": {
            "date": "date", "yield_1y": "float64", "yield_5y": "float64",
            "yield_10y": "float64", "yield_30y": "float64",
        },
        "currency_exchange_rate": {
            "date": "date", "usd_cny": "float64", "eur_cny": "float64",
            "gbp_cny": "float64", "jpy_cny": "float64", "hkd_cny": "float64",
        },
        "cpi_data": {
            "date": "date", "cpi_yoy": "float64", "cpi_mom": "float64", "cpi_level": "float64",
        },
        "ppi_data": {
            "date": "date", "ppi_yoy": "float64", "ppi_mom": "float64",
        },
        "pmi_index": {
            "date": "date", "pmi_manufacturing": "float64",
            "pmi_non_manufacturing": "float64", "pmi_composite": "float64",
        },
        "gdp_data": {
            "date": "date", "gdp": "float64", "gdp_yoy": "float64", "gdp_qoq": "float64",
        },
        "m2_supply": {
            "date": "date", "m2": "float64", "m2_yoy": "float64",
            "m1": "float64", "m1_yoy": "float64", "m0": "float64",
        },
        "foreign_trade": {
            "date": "date", "export_amount": "float64", "export_yoy": "float64",
            "import_amount": "float64", "import_yoy": "float64", "trade_balance": "float64",
        },
        "social_financing": {
            "date": "date", "total_amount": "float64", "total_yoy": "float64",
            "new_rmb_loans": "float64",
        },
        "shibor_rate": {
            "date": "date", "shibor_overnight": "float64", "shibor_1w": "float64",
            "shibor_2w": "float64", "shibor_1m": "float64", "shibor_3m": "float64",
            "shibor_6m": "float64", "shibor_9m": "float64", "shibor_1y": "float64",
        },
        "gold_price": {
            "date": "date", "gold_price_usd": "float64", "gold_price_cny": "float64",
            "gold_change_pct": "float64",
        },
        "crude_oil": {
            "date": "date", "crude_oil_price": "float64", "crude_oil_change_pct": "float64",
        },
        # ===== Kline =====
        "stock_weekly": {
            "symbol": "string", "date": "date", "open": "float64", "high": "float64",
            "low": "float64", "close": "float64", "volume": "float64", "amount": "float64",
            "change_pct": "float64", "turnover_rate": "float64",
        },
        "stock_monthly": {
            "symbol": "string", "date": "date", "open": "float64", "high": "float64",
            "low": "float64", "close": "float64", "volume": "float64", "amount": "float64",
            "change_pct": "float64", "turnover_rate": "float64",
        },
        "index_weekly": {
            "index_code": "string", "date": "date", "open": "float64", "high": "float64",
            "low": "float64", "close": "float64", "volume": "float64", "amount": "float64",
            "change_pct": "float64", "turnover_rate": "float64",
        },
        "index_monthly": {
            "index_code": "string", "date": "date", "open": "float64", "high": "float64",
            "low": "float64", "close": "float64", "volume": "float64", "amount": "float64",
            "change_pct": "float64", "turnover_rate": "float64",
        },
        # ===== Sector/Industry =====
        "industry": {
            "symbol": "string", "industry_name": "string", "industry_code": "string",
        },
        # ===== Daily =====
        "ah_premium": {
            "symbol": "string", "date": "date", "a_price": "float64", "h_price": "float64",
            "exchange_rate": "float64", "premium_rate": "float64",
        },
        "market_spot": {
            "symbol": "string", "date": "date", "close": "float64", "change_pct": "float64",
            "volume": "float64", "amount": "float64", "market_cap": "float64",
            "circulating_market_cap": "float64", "pe_ratio": "float64", "pb_ratio": "float64",
            "turnover_rate": "float64",
        },
        "limit_stats": {
            "date": "date", "limit_up_count": "int64", "limit_down_count": "int64",
            "break_upboard_count": "int64", "break_downboard_count": "int64",
        },
        "block_deal_summary": {
            "date": "date", "index_close": "float64", "index_change_pct": "float64",
            "total_amount": "float64", "premium_amount": "float64", "premium_ratio": "float64",
            "discount_amount": "float64", "discount_ratio": "float64",
        },
        "dragon_tiger_detail": {
            "date": "date", "symbol": "string", "broker": "string",
            "buy_amount": "float64", "sell_amount": "float64", "net_amount": "float64",
            "type": "string",
        },
        "stock_minute": {
            "symbol": "string", "date": "date", "time": "string", "open": "float64",
            "high": "float64", "low": "float64", "close": "float64", "volume": "float64",
            "amount": "float64", "freq": "string",
        },
        "macro_indicator": {
            "date": "date", "indicator": "string", "value": "float64",
        },
    }
    return schemas.get(table_name, {})


def _arrow_schema(table_name: str) -> pa.Schema:
    """Build PyArrow schema from field dict."""
    type_map = {
        "string": pa.string(),
        "date": pa.date32(),
        "float64": pa.float64(),
        "int64": pa.int64(),
    }
    schema = _get_schema(table_name)
    fields = []
    for col, typ in schema.items():
        fields.append(pa.field(col, type_map[typ]))
    return pa.schema(fields)


# ── Tushare wrapper ─────────────────────────────────────────────
class TushareBatchFetcher:
    """Thin tushare wrapper with batch fetch and partition-aware write."""

    def __init__(self):
        import tushare as ts

        ts.set_token(TUSHARE_TOKEN)
        self._pro = ts.pro_api(timeout=30)
        logger.info("Tushare API initialized (token set)")

    # ── helpers ──

    def _write_df(
        self,
        table: str,
        df: pd.DataFrame,
        partition_col: str = "date",
        force: bool = False,
    ):
        """Write a DataFrame as Hive-style partition parquet files."""
        if df.empty:
            return

        schema = _get_schema(table)
        arrow_schema = _arrow_schema(table)

        # Ensure all expected columns exist
        for col in schema:
            if col not in df.columns:
                df[col] = None

        # Typecast
        for col, dtype in schema.items():
            if col not in df.columns:
                continue
            if dtype == "float64":
                df[col] = pd.to_numeric(df[col], errors="coerce")
            elif dtype == "int64":
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")

        # Convert date to proper type
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])

        table_dir = DATA_DIR / table
        written = 0
        for date_val, group in df.groupby(partition_col):
            date_str = pd.Timestamp(date_val).strftime("%Y-%m-%d")
            part_dir = table_dir / f"date={date_str}"
            part_path = part_dir / "data.parquet"

            if part_path.exists() and not force:
                # Merge: read existing, dedup
                existing = pd.read_parquet(part_path)
                combined = pd.concat([existing, group], ignore_index=True)
                if "symbol" in schema:
                    pk = ["symbol", "date"] if "date" in schema else ["symbol"]
                else:
                    pk = ["date"] if "date" in schema else list(schema.keys())[:1]
                drop_cols = [c for c in pk if c in combined.columns]
                if drop_cols:
                    combined = combined.drop_duplicates(subset=drop_cols, keep="last")
                combined = combined.sort_values("date" if "date" in combined.columns else drop_cols[0])
                out_df = combined
            else:
                part_dir.mkdir(parents=True, exist_ok=True)
                out_df = group

            # Cast to arrow schema
            table_pa = pa.Table.from_pandas(out_df, schema=arrow_schema, preserve_index=False)
            pq.write_table(table_pa, part_path)
            written += len(out_df)

        logger.info("  Wrote %d rows to %s (%d partitions)", written, table, len(df.groupby(partition_col)))

    # ── Industry ──

    def fetch_industry(self, force: bool = True):
        """Download stock industry classification (meta table, not daily-partitioned)."""
        logger.info("Fetching industry classification...")
        try:
            # Try Tushare
            df = self._pro.stock_basic(fields="ts_code,symbol,name,industry,market")
            if df is None or df.empty:
                logger.warning("Tushare stock_basic returned empty")
                return
        except Exception as e:
            logger.error("Tushare industry fetch failed: %s", e)
            return

        # Transform to industry format
        if "industry" not in df.columns:
            logger.warning("stock_basic has no industry column: %s", df.columns.tolist())
            return

        records = []
        for _, row in df.iterrows():
            if pd.isna(row.get("industry")) or not row["industry"]:
                continue
            records.append({
                "symbol": row["ts_code"],
                "industry_name": row["industry"],
                "industry_code": row["industry"],
            })

        if not records:
            logger.warning("No industry data from tushare stock_basic")
            return

        result = pd.DataFrame(records)
        # Write as meta data (not daily-partitioned)
        meta_dir = PROJECT_ROOT / "data_cache" / "market_data" / "meta" / "industry"
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta_path = meta_dir / "data.parquet"
        result.to_parquet(meta_path, index=False)
        logger.info("Saved %d industry records to %s", len(result), meta_path)

        # Also write to daily directory for backward compat (as single partition)
        daily_ind_dir = DATA_DIR / "industry"
        daily_ind_dir.mkdir(parents=True, exist_ok=True)
        result.to_parquet(daily_ind_dir / "data.parquet", index=False)
        logger.info("Industry classification: %d records", len(result))

    # ── Macro: bond_yield ──

    def fetch_bond_yield(self, start: str = "2020-01-01", force: bool = True):
        """Download bond yield curve data from Tushare."""
        logger.info("Fetching bond_yield %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.yield_cnc(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("bond_yield returned empty")
                return
            # Map columns
            rename = {
                "trade_date": "date", "y1": "yield_1y", "y5": "yield_5y",
                "y10": "yield_10y", "y30": "yield_30y",
            }
            df = df.rename(columns=rename)
            df = df[["date", "yield_1y", "yield_5y", "yield_10y", "yield_30y"]]
            self._write_df("bond_yield", df, force=force)
            logger.info("bond_yield: %d rows fetched", len(df))
        except Exception as e:
            logger.error("bond_yield failed: %s", e)

    # ── Macro: currency_exchange_rate ──

    def fetch_currency_exchange_rate(self, start: str = "2020-01-01", force: bool = True):
        logger.info("Fetching currency_exchange_rate %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.fx_daily(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("fx_daily returned empty")
                return
            # Symbol -> field mapping for CNY pairs
            mapping = {
                "USDCNY": "usd_cny", "EURCNY": "eur_cny", "GBPCNY": "gbp_cny",
                "JPYCNY": "jpy_cny", "HKDCNY": "hkd_cny",
            }
            records = []
            for _, row in df.iterrows():
                ts_code = str(row.get("ts_code", "")).upper()
                if ts_code not in mapping:
                    continue
                records.append({
                    "date": row.get("trade_date", row.get("date")),
                    mapping[ts_code]: row.get("close", None),
                })
            if not records:
                logger.warning("No CNY currency pairs found in fx_daily")
                return
            result = pd.DataFrame(records)
            result["date"] = pd.to_datetime(result["date"])
            # Pivot to wide format
            result = result.pivot_table(index="date", aggfunc="first").reset_index()
            result = result.sort_values("date")
            self._write_df("currency_exchange_rate", result, force=force)
            logger.info("currency_exchange_rate: %d rows", len(result))
        except Exception as e:
            logger.error("currency_exchange_rate failed: %s", e)

    # ── Macro: cpi_data ──

    def fetch_cpi_data(self, start: str = "2018-01-01", force: bool = True):
        logger.info("Fetching cpi_data %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.cn_cpi(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("cpi_data returned empty")
                return
            rename = {"month": "date", "nt_yoy": "cpi_yoy", "nt_mom": "cpi_mom", "nt_avg": "cpi_level"}
            df = df.rename(columns=rename)
            df["date"] = pd.to_datetime(df["date"])
            df = df[["date", "cpi_yoy", "cpi_mom", "cpi_level"]]
            self._write_df("cpi_data", df, force=force)
            logger.info("cpi_data: %d rows", len(df))
        except Exception as e:
            logger.error("cpi_data failed: %s", e)

    # ── Macro: ppi_data ──

    def fetch_ppi_data(self, start: str = "2018-01-01", force: bool = True):
        logger.info("Fetching ppi_data %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.cn_ppi(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("ppi_data returned empty")
                return
            rename = {"month": "date", "nt_yoy": "ppi_yoy", "nt_mom": "ppi_mom"}
            df = df.rename(columns=rename)
            df["date"] = pd.to_datetime(df["date"])
            df = df[["date", "ppi_yoy", "ppi_mom"]]
            self._write_df("ppi_data", df, force=force)
            logger.info("ppi_data: %d rows", len(df))
        except Exception as e:
            logger.error("ppi_data failed: %s", e)

    # ── Macro: pmi_index ──

    def fetch_pmi_index(self, start: str = "2018-01-01", force: bool = True):
        logger.info("Fetching pmi_index %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.cn_pmi(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is not None and not df.empty:
                rename = {
                    "month": "date", "manufacturing_pmi": "pmi_manufacturing",
                    "non_manufacturing_pmi": "pmi_non_manufacturing",
                }
                df = df.rename(columns=rename)
                df["date"] = pd.to_datetime(df["date"])
                if "pmi_composite" not in df.columns:
                    df["pmi_composite"] = None
                df = df[["date", "pmi_manufacturing", "pmi_non_manufacturing", "pmi_composite"]]
                self._write_df("pmi_index", df, force=force)
                logger.info("pmi_index: %d rows", len(df))
            else:
                logger.warning("pmi_index returned empty")
        except Exception as e:
            logger.error("pmi_index failed: %s", e)

    # ── Macro: gdp_data ──

    def fetch_gdp_data(self, start: str = "2018-01-01", force: bool = True):
        logger.info("Fetching gdp_data %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.cn_gdp(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("gdp_data returned empty")
                return
            rename = {"quarter": "date", "gdp": "gdp", "gdp_yoy": "gdp_yoy", "pi": "gdp_qoq"}
            df = df.rename(columns=rename)
            df["date"] = pd.to_datetime(df["date"])
            if "gdp_qoq" not in df.columns:
                df["gdp_qoq"] = None
            df = df[["date", "gdp", "gdp_yoy", "gdp_qoq"]]
            self._write_df("gdp_data", df, force=force)
            logger.info("gdp_data: %d rows", len(df))
        except Exception as e:
            logger.error("gdp_data failed: %s", e)

    # ── Macro: m2_supply ──

    def fetch_m2_supply(self, start: str = "2018-01-01", force: bool = True):
        logger.info("Fetching m2_supply %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.cn_m(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("m2_supply returned empty")
                return
            rename = {
                "month": "date", "m2": "m2", "m2_yoy": "m2_yoy",
                "m1": "m1", "m1_yoy": "m1_yoy", "m0": "m0",
            }
            df = df.rename(columns=rename)
            df["date"] = pd.to_datetime(df["date"])
            df = df[["date", "m2", "m2_yoy", "m1", "m1_yoy", "m0"]]
            self._write_df("m2_supply", df, force=force)
            logger.info("m2_supply: %d rows", len(df))
        except Exception as e:
            logger.error("m2_supply failed: %s", e)

    # ── Macro: foreign_trade ──

    def fetch_foreign_trade(self, start: str = "2020-01-01", force: bool = True):
        logger.info("Fetching foreign_trade %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.cn_foreign_trade(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("foreign_trade returned empty")
                return
            rename = {
                "month": "date", "export_amount": "export_amount",
                "export_yoy": "export_yoy", "import_amount": "import_amount",
                "import_yoy": "import_yoy", "trade_balance": "trade_balance",
            }
            df = df.rename(columns=rename)
            df["date"] = pd.to_datetime(df["date"])
            df = df[["date", "export_amount", "export_yoy", "import_amount", "import_yoy", "trade_balance"]]
            self._write_df("foreign_trade", df, force=force)
            logger.info("foreign_trade: %d rows", len(df))
        except Exception as e:
            logger.error("foreign_trade failed: %s", e)

    # ── Macro: social_financing ──

    def fetch_social_financing(self, start: str = "2018-01-01", force: bool = True):
        logger.info("Fetching social_financing %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.cn_social_financing(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("social_financing returned empty")
                return
            rename = {
                "month": "date", "total_amount": "total_amount",
                "total_yoy": "total_yoy", "new_rmb_loans": "new_rmb_loans",
            }
            df = df.rename(columns=rename)
            df["date"] = pd.to_datetime(df["date"])
            df = df[["date", "total_amount", "total_yoy", "new_rmb_loans"]]
            self._write_df("social_financing", df, force=force)
            logger.info("social_financing: %d rows", len(df))
        except Exception as e:
            logger.error("social_financing failed: %s", e)

    # ── Macro: shibor_rate ──

    def fetch_shibor_rate(self, start: str = "2020-01-01", force: bool = True):
        logger.info("Fetching shibor_rate %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.shibor(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is None or df.empty:
                logger.warning("shibor_rate returned empty")
                return
            rename = {
                "date": "date", "on": "shibor_overnight", "1w": "shibor_1w",
                "2w": "shibor_2w", "1m": "shibor_1m", "3m": "shibor_3m",
                "6m": "shibor_6m", "9m": "shibor_9m", "1y": "shibor_1y",
            }
            df = df.rename(columns=rename)
            df["date"] = pd.to_datetime(df["date"])
            cols = ["date", "shibor_overnight", "shibor_1w", "shibor_2w",
                    "shibor_1m", "shibor_3m", "shibor_6m", "shibor_9m", "shibor_1y"]
            df = df[[c for c in cols if c in df.columns]]
            self._write_df("shibor_rate", df, force=force)
            logger.info("shibor_rate: %d rows", len(df))
        except Exception as e:
            logger.error("shibor_rate failed: %s", e)

    # ── Gold price ──

    def fetch_gold_price(self, start: str = "2020-01-01", force: bool = True):
        logger.info("Fetching gold_price %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.fut_daily(
                ts_code="AU9999.SGE",
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
                fields="trade_date,open,high,low,close,settle,pre_settle,vol,amount",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"trade_date": "date", "close": "gold_price_cny"})
                df["date"] = pd.to_datetime(df["date"])
                df["gold_price_usd"] = None
                # Calculate change_pct from pre_settle
                if "pre_settle" in df.columns:
                    df["gold_change_pct"] = (df["close"].astype(float) - df["pre_settle"].astype(float)) / df["pre_settle"].astype(float) * 100
                else:
                    df["gold_change_pct"] = None
                df = df[["date", "gold_price_usd", "gold_price_cny", "gold_change_pct"]]
                self._write_df("gold_price", df, force=force)
                logger.info("gold_price: %d rows", len(df))
            else:
                logger.warning("gold_price returned empty")
        except Exception as e:
            logger.error("gold_price failed: %s", e)

    # ── Crude oil ──

    def fetch_crude_oil(self, start: str = "2020-01-01", force: bool = True):
        logger.info("Fetching crude_oil %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.fut_daily(
                ts_code="SC9999.INE",
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
                fields="trade_date,open,high,low,close,settle,pre_settle,vol,amount",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"trade_date": "date", "close": "crude_oil_price"})
                df["date"] = pd.to_datetime(df["date"])
                df["crude_oil_change_pct"] = None
                df = df[["date", "crude_oil_price", "crude_oil_change_pct"]]
                self._write_df("crude_oil", df, force=force)
                logger.info("crude_oil: %d rows", len(df))
            else:
                logger.warning("crude_oil returned empty")
        except Exception as e:
            logger.error("crude_oil failed: %s", e)

    # ── AH premium ──

    def fetch_ah_premium(self, start: str = "2026-03-01", force: bool = True):
        logger.info("Fetching ah_premium %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.ah_amount(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"trade_date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                for c in ["a_price", "h_price", "exchange_rate", "premium_rate"]:
                    df[c] = None
                df = df[["date", "symbol", "a_price", "h_price", "exchange_rate", "premium_rate"]]
                self._write_df("ah_premium", df, force=force)
                logger.info("ah_premium: %d rows", len(df))
            else:
                logger.warning("ah_premium returned empty")
        except Exception as e:
            logger.error("ah_premium failed: %s", e)

    # ── Market spot (daily market snapshot) ──

    def fetch_market_spot(self, start: str = "2026-05-01", force: bool = True):
        logger.info("Fetching market_spot %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.daily_basic(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "trade_date": "date", "ts_code": "symbol",
                    "pe": "pe_ratio", "pb": "pb_ratio",
                    "total_mv": "market_cap", "circ_mv": "circulating_market_cap",
                })
                df["date"] = pd.to_datetime(df["date"])
                cols_out = ["date", "symbol", "pe_ratio", "pb_ratio",
                            "market_cap", "circulating_market_cap", "turnover_rate"]
                result = pd.DataFrame()
                for c in cols_out:
                    result[c] = df[c] if c in df.columns else None
                result["close"] = None
                result["change_pct"] = None
                result["volume"] = None
                result["amount"] = None
                self._write_df("market_spot", result, force=force)
                logger.info("market_spot: %d rows", len(result))
            else:
                logger.warning("market_spot returned empty")
        except Exception as e:
            logger.error("market_spot failed: %s", e)

    # ── Limit stats ──

    def fetch_limit_stats(self, start: str = "2026-04-01", force: bool = True):
        logger.info("Fetching limit_stats %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.limit_list(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is not None and not df.empty:
                df["date"] = pd.to_datetime(df.get("trade_date", df.get("date")))
                # Count actual up/down from type column
                stats = {}
                if "type" in df.columns:
                    up_count = df[df["type"].str.contains("涨停", na=False)].groupby("date").size()
                    down_count = df[df["type"].str.contains("跌停", na=False)].groupby("date").size()
                    all_dates = df["date"].unique()
                    stats = pd.DataFrame({"date": all_dates})
                    stats = stats.set_index("date")
                    stats["limit_up_count"] = stats.index.map(up_count).fillna(0).astype(int)
                    stats["limit_down_count"] = stats.index.map(down_count).fillna(0).astype(int)
                    stats = stats.reset_index()
                stats["break_upboard_count"] = 0
                stats["break_downboard_count"] = 0
                self._write_df("limit_stats", stats, force=force)
                logger.info("limit_stats: %d rows", len(stats))
            else:
                logger.warning("limit_stats returned empty")
        except Exception as e:
            logger.error("limit_stats failed: %s", e)

    # ── Block deal summary ──

    def fetch_block_deal_summary(self, start: str = "2026-04-01", force: bool = True):
        logger.info("Fetching block_deal_summary %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.block_trade(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is not None and not df.empty:
                df["date"] = pd.to_datetime(df.get("trade_date", df.get("date")))
                summary = df.groupby("date").agg(
                    total_amount=("amount", "sum"),
                ).reset_index()
                summary["index_close"] = None
                summary["index_change_pct"] = None
                summary["premium_amount"] = None
                summary["premium_ratio"] = None
                summary["discount_amount"] = None
                summary["discount_ratio"] = None
                self._write_df("block_deal_summary", summary, force=force)
                logger.info("block_deal_summary: %d rows", len(summary))
            else:
                logger.warning("block_deal_summary returned empty")
        except Exception as e:
            logger.error("block_deal_summary failed: %s", e)

    # ── Dragon tiger detail ──

    def fetch_dragon_tiger_detail(self, start: str = "2026-04-01", force: bool = True):
        logger.info("Fetching dragon_tiger_detail %s ~ %s ...", start, TODAY_STR)
        try:
            df = self._pro.daily_trade(
                start_date=start.replace("-", ""),
                end_date=TODAY_STR.replace("-", ""),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "trade_date": "date", "ts_code": "symbol",
                    "exalter": "broker", "buy": "buy_amount",
                    "sell": "sell_amount", "net": "net_amount",
                })
                df["date"] = pd.to_datetime(df["date"])
                if "type" not in df.columns:
                    df["type"] = None
                out_cols = ["date", "symbol", "broker", "buy_amount", "sell_amount", "net_amount", "type"]
                result = pd.DataFrame()
                for c in out_cols:
                    result[c] = df[c] if c in df.columns else None
                self._write_df("dragon_tiger_detail", result, force=force)
                logger.info("dragon_tiger_detail: %d rows", len(result))
            else:
                logger.warning("dragon_tiger_detail returned empty")
        except Exception as e:
            logger.error("dragon_tiger_detail failed: %s", e)


def main():
    parser = argparse.ArgumentParser(description="Fix stale/missing data")
    parser.add_argument("--dry-run", action="store_true", help="Only show what would be fetched")
    parser.add_argument("--table", type=str, help="Only process this table")
    parser.add_argument("--force", action="store_true", help="Overwrite existing partitions")
    parser.add_argument("--start", type=str, default="2020-01-01",
                       help="Start date for data download (default: 2020-01-01)")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Data Fix Script")
    logger.info(f"  Dry run: {args.dry_run}")
    logger.info(f"  Table:   {args.table or 'ALL'}")
    logger.info(f"  Force:   {args.force}")
    logger.info(f"  Start:   {args.start}")
    logger.info("=" * 60)

    # All tables to fix, ordered by priority
    ALL_TABLES = [
        "industry",
        "bond_yield", "currency_exchange_rate", "cpi_data", "ppi_data",
        "pmi_index", "gdp_data", "m2_supply", "foreign_trade", "social_financing",
        "shibor_rate", "gold_price", "crude_oil",
        "ah_premium", "market_spot", "limit_stats", "block_deal_summary",
        "dragon_tiger_detail",
    ]

    tables_to_process = [args.table] if args.table else ALL_TABLES

    if args.dry_run:
        logger.info("Dry run - would fetch:")
        for t in tables_to_process:
            logger.info(f"  - {t}")
        return

    # Initialize tushare
    try:
        fetcher = TushareBatchFetcher()
    except Exception as e:
        logger.error(f"Failed to initialize Tushare: {e}")
        logger.info("Falling back to auto-update mechanism...")
        _run_auto_update(tables_to_process)
        return

    # Table -> method mapping
    FETCH_MAP = {
        "industry": fetcher.fetch_industry,
        "bond_yield": fetcher.fetch_bond_yield,
        "currency_exchange_rate": fetcher.fetch_currency_exchange_rate,
        "cpi_data": fetcher.fetch_cpi_data,
        "ppi_data": fetcher.fetch_ppi_data,
        "pmi_index": fetcher.fetch_pmi_index,
        "gdp_data": fetcher.fetch_gdp_data,
        "m2_supply": fetcher.fetch_m2_supply,
        "foreign_trade": fetcher.fetch_foreign_trade,
        "social_financing": fetcher.fetch_social_financing,
        "shibor_rate": fetcher.fetch_shibor_rate,
        "gold_price": fetcher.fetch_gold_price,
        "crude_oil": fetcher.fetch_crude_oil,
        "ah_premium": fetcher.fetch_ah_premium,
        "market_spot": fetcher.fetch_market_spot,
        "limit_stats": fetcher.fetch_limit_stats,
        "block_deal_summary": fetcher.fetch_block_deal_summary,
        "dragon_tiger_detail": fetcher.fetch_dragon_tiger_detail,
    }

    success_count = 0
    fail_count = 0
    for table in tables_to_process:
        if table not in FETCH_MAP:
            logger.warning(f"No fetcher for {table}, skipping")
            continue
        logger.info(f"\n{'─' * 50}")
        logger.info(f"Processing {table}...")
        try:
            FETCH_MAP[table]()
            success_count += 1
        except Exception as e:
            logger.error(f"{table} FAILED: {e}")
            fail_count += 1

    logger.info(f"\n{'=' * 50}")
    logger.info(f"Fix complete: {success_count} OK, {fail_count} FAILED")
    logger.info(f"{'=' * 50}")


def _run_auto_update(tables: list[str]):
    """Fallback: use the project's auto-update mechanism."""
    from analysis_v2.data_download.fetcher import DataFetcher
    fetcher = DataFetcher()
    today = date.today().strftime("%Y-%m-%d")
    for table in tables:
        logger.info(f"Auto-updating {table}...")
        try:
            fetcher.fetch(
                symbols=None,
                start_date="2020-01-01",
                end_date=today,
                tables=[table],
                force=True,
            )
        except Exception as e:
            logger.error(f"Auto-update {table} failed: {e}")


if __name__ == "__main__":
    main()
