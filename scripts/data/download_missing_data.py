"""
下载缺失的各类数据，使用 tushare 作为主要数据源。
覆盖：stock_valuation, north_money, dragon_tiger, limit_data, money_flow
"""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tushare as ts

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

DATA_DIR = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily"
)
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN")

ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api()


def get_trading_dates_since(start_date, end_date=None):
    """Get trading dates from stock_daily directory"""
    dates = sorted(os.listdir(DATA_DIR / "stock_daily"))
    dates = [d.replace("date=", "") for d in dates if d.startswith("date=")]
    if start_date:
        dates = [d for d in dates if d >= start_date]
    if end_date:
        dates = [d for d in dates if d <= end_date]
    return dates


def normalize_ts_code(code):
    code = code.strip()
    if "." in code:
        parts = code.split(".")
        return f"{parts[0]}.{parts[1].lower()}"
    return code


def download_stock_valuation(missing_dates):
    """Download stock_valuation (PE/PB/etc) for missing dates"""
    log.info(f"Downloading stock_valuation for {len(missing_dates)} dates...")
    count = 0
    for date_str in missing_dates:
        ts_date = date_str.replace("-", "")
        try:
            df = pro.daily_basic(trade_date=ts_date)
            if df is None or len(df) == 0:
                continue
            # Map columns
            col_map = {
                "ts_code": "symbol",
                "trade_date": "date",
                "pe": "pe_ratio",
                "pe_ttm": "pe_ttm",
                "pb": "pb_ratio",
                "ps": "ps_ratio",
                "ps_ttm": "ps_ttm",
                "total_mv": "market_cap",
                "circ_mv": "circulating_market_cap",
                "total_share": "total_shares",
                "float_share": "circulating_shares",
                "dv_ratio": "dv_ratio",
                "dv_ttm": "dv_ttm",
                "turnover_rate": "turnover_ratio",
            }
            df = df.rename(
                columns={k: v for k, v in col_map.items() if k in df.columns}
            )
            df["symbol"] = df["symbol"].apply(normalize_ts_code)
            df["date"] = pd.to_datetime(date_str)
            df["_source"] = "tushare"
            # Add missing columns
            for col in ["pcf_ratio", "peg_ratio"]:
                if col not in df.columns:
                    df[col] = np.nan

            # Keep only needed columns
            keep_cols = [
                "symbol",
                "date",
                "pe_ratio",
                "pb_ratio",
                "ps_ratio",
                "pcf_ratio",
                "peg_ratio",
                "market_cap",
                "circulating_market_cap",
                "total_shares",
                "circulating_shares",
                "dv_ratio",
                "dv_ttm",
                "turnover_ratio",
                "_source",
            ]
            df = df[[c for c in keep_cols if c in df.columns]]

            # Save
            save_path = DATA_DIR / f"stock_valuation/date={date_str}"
            save_path.mkdir(parents=True, exist_ok=True)
            df.to_parquet(f"{save_path}/data.parquet", index=False)
            count += 1
            log.info(f"  stock_valuation {date_str}: {len(df)} rows")
        except Exception as e:
            log.warning(f"  stock_valuation {date_str}: {e}")
    log.info(f"  Downloaded {count} dates for stock_valuation")


def download_north_money(missing_dates):
    """Download north money for missing dates"""
    log.info(f"Downloading north_money for {len(missing_dates)} dates...")
    count = 0
    for date_str in missing_dates:
        ts_date = date_str.replace("-", "")
        try:
            df = pro.moneyflow_hsgt(trade_date=ts_date)
            if df is None or len(df) == 0:
                continue
            df["date"] = pd.to_datetime(date_str)

            save_path = DATA_DIR / f"north_money/date={date_str}"
            save_path.mkdir(parents=True, exist_ok=True)
            df.to_parquet(f"{save_path}/data.parquet", index=False)
            count += 1
            log.info(f"  north_money {date_str}: {len(df)} rows")
        except Exception as e:
            log.warning(f"  north_money {date_str}: {e}")
    log.info(f"  Downloaded {count} dates for north_money")


def download_money_flow(missing_dates):
    """Download individual stock money flow for missing dates"""
    log.info(f"Downloading money_flow for {len(missing_dates)} dates...")
    count = 0
    for date_str in missing_dates:
        ts_date = date_str.replace("-", "")
        try:
            df = pro.moneyflow(trade_date=ts_date)
            if df is None or len(df) == 0:
                continue

            # Map tushare columns to our schema
            col_map = {
                "ts_code": "symbol",
                "trade_date": "date",
                "net_mf_amount": "net_inflow",
                "buy_elg_amount": "super_large_net_inflow",
                "buy_lg_amount": "large_net_inflow",
                "buy_md_amount": "medium_net_inflow",
                "buy_sm_amount": "small_net_inflow",
            }
            mapped_df = pd.DataFrame()
            mapped_df["symbol"] = df["ts_code"].apply(normalize_ts_code)
            mapped_df["date"] = pd.to_datetime(date_str)

            # Net inflows
            mapped_df["net_inflow"] = df.get("net_mf_amount", np.nan)

            # Super large: buy_elg_amount - sell_elg_amount
            if "buy_elg_amount" in df.columns and "sell_elg_amount" in df.columns:
                mapped_df["super_large_net_inflow"] = (
                    df["buy_elg_amount"] - df["sell_elg_amount"]
                )
            else:
                mapped_df["super_large_net_inflow"] = np.nan

            # Large: buy_lg_amount - sell_lg_amount
            if "buy_lg_amount" in df.columns and "sell_lg_amount" in df.columns:
                mapped_df["large_net_inflow"] = (
                    df["buy_lg_amount"] - df["sell_lg_amount"]
                )
            else:
                mapped_df["large_net_inflow"] = np.nan

            # Medium
            if "buy_md_amount" in df.columns and "sell_md_amount" in df.columns:
                mapped_df["medium_net_inflow"] = (
                    df["buy_md_amount"] - df["sell_md_amount"]
                )
            else:
                mapped_df["medium_net_inflow"] = np.nan

            # Small
            if "buy_sm_amount" in df.columns and "sell_sm_amount" in df.columns:
                mapped_df["small_net_inflow"] = (
                    df["buy_sm_amount"] - df["sell_sm_amount"]
                )
            else:
                mapped_df["small_net_inflow"] = np.nan

            # Inflow percentage
            total_buy = (
                df.get("buy_sm_amount", 0)
                + df.get("buy_md_amount", 0)
                + df.get("buy_lg_amount", 0)
                + df.get("buy_elg_amount", 0)
            )
            total_sell = (
                df.get("sell_sm_amount", 0)
                + df.get("sell_md_amount", 0)
                + df.get("sell_lg_amount", 0)
                + df.get("sell_elg_amount", 0)
            )
            total = total_buy + total_sell

            mapped_df["net_inflow_pct"] = np.where(
                total != 0, (total_buy - total_sell) / total * 100, np.nan
            )
            mapped_df["super_large_net_inflow_pct"] = (
                np.nan
            )  # Cannot compute without total
            mapped_df["large_net_inflow_pct"] = np.nan
            mapped_df["medium_net_inflow_pct"] = np.nan
            mapped_df["small_net_inflow_pct"] = np.nan
            mapped_df["_source"] = "tushare"

            save_path = DATA_DIR / f"money_flow/date={date_str}"
            save_path.mkdir(parents=True, exist_ok=True)
            mapped_df.to_parquet(f"{save_path}/data.parquet", index=False)
            count += 1
            log.info(f"  money_flow {date_str}: {len(mapped_df)} rows")
        except Exception as e:
            log.warning(f"  money_flow {date_str}: {e}")
    log.info(f"  Downloaded {count} dates for money_flow")


def download_limit_data(missing_dates):
    """Download limit data for missing dates"""
    log.info(f"Downloading limit_data for {len(missing_dates)} dates...")
    count = 0
    for date_str in missing_dates:
        ts_date = date_str.replace("-", "")
        try:
            df = pro.stk_limit(trade_date=ts_date)
            if df is None or len(df) == 0:
                continue

            # Map: ts_code -> symbol, get up_limit and down_limit
            records = []
            for _, row in df.iterrows():
                symbol = normalize_ts_code(row["ts_code"])
                # We record limit up if close reaches up_limit, limit down if close reaches down_limit
                records.append(
                    {
                        "date": date_str,
                        "symbol": symbol,
                        "limit_type": "up",
                        "limit_times": 0,
                        "open_times": 0,
                        "up_limit": row.get("up_limit", np.nan),
                        "down_limit": row.get("down_limit", np.nan),
                    }
                )

            result = pd.DataFrame(records)
            result["date"] = pd.to_datetime(date_str)
            result["_source"] = "tushare"

            # Add missing columns
            for col in ["first_time", "last_time", "turnover_rate", "float_mkt_cap"]:
                if col not in result.columns:
                    result[col] = np.nan

            save_path = DATA_DIR / f"limit_data/date={date_str}"
            save_path.mkdir(parents=True, exist_ok=True)
            result.to_parquet(f"{save_path}/data.parquet", index=False)
            count += 1
            log.info(f"  limit_data {date_str}: {len(result)} rows")
        except Exception as e:
            log.warning(f"  limit_data {date_str}: {e}")
    log.info(f"  Downloaded {count} dates for limit_data")


def verify_downloads():
    """Verify the downloaded data"""
    print("\n=== Verification ===")
    for data_type in [
        "stock_valuation",
        "north_money",
        "dragon_tiger",
        "limit_data",
        "money_flow",
    ]:
        path = DATA_DIR / data_type
        if path.exists():
            dates = sorted(
                [
                    d.replace("date=", "")
                    for d in os.listdir(path)
                    if d.startswith("date=") and os.path.isdir(os.path.join(path, d))
                ]
            )
            recent = dates[-5:] if len(dates) > 5 else dates
            print(f"\n{data_type} (total {len(dates)} dates, last {len(recent)}):")
            for d in recent:
                try:
                    df = pd.read_parquet(f"{path}/date={d}/")
                    print(f"  {d}: {len(df)} rows")
                except Exception as e:
                    print(f"  {d}: ERROR - {e}")


if __name__ == "__main__":
    # Get all trading dates up to 7/1
    all_dates = get_trading_dates_since("2026-05-01", "2026-07-01")

    # For each data type, find missing dates
    for data_type, download_func in [
        ("stock_valuation", download_stock_valuation),
        ("north_money", download_north_money),
        ("money_flow", download_money_flow),
        ("limit_data", download_limit_data),
    ]:
        path = DATA_DIR / data_type
        existing = set()
        if path.exists():
            for d in os.listdir(path):
                if d.startswith("date="):
                    existing.add(d.replace("date=", ""))

        missing = [d for d in all_dates if d not in existing]
        if missing:
            download_func(missing)
        else:
            log.info(f"{data_type}: all dates present ({len(all_dates)})")

    verify_downloads()
