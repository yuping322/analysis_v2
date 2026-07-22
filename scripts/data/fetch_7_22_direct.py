"""Direct fetch 2026-07-22 daily data via Tushare pro API, bypasses CLI multiprocessing crash."""
import logging, sys, traceback, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.schemas import TABLES
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.data.akshare_adapter import AKShareDataSource

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fetch_722")
TARGET = "2026-07-22"
TS_DATE = "20260722"


def main():
    mgr = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    ts = TushareDataSource()
    ts._ensure_pro()
    pro = ts._pro

    # 1) stock_daily via pro.daily(trade_date=...)
    log.info("=== stock_daily via pro.daily(trade_date) ===")
    for adj in ["qfq", "hfq", ""]:
        try:
            df = pro.daily(trade_date=TS_DATE)
            if df is None or df.empty:
                log.warning("  adj=%s -> empty", adj); continue
            df = df.rename(columns={"trade_date": "date", "vol": "volume"})
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["symbol"] = df["ts_code"]
            # adjust col
            if adj == "":
                df["adjust"] = "none"
            else:
                df["adjust"] = adj
            # Apply adjustment if not "none"
            if adj in ("qfq", "hfq"):
                adj_df = pro.adj_factor(trade_date=TS_DATE)
                if adj_df is not None and not adj_df.empty:
                    base = adj_df.set_index("ts_code")["adj_factor"]
                    for c in ["open", "high", "low", "close"]:
                        if c in df.columns:
                            df[c] = df[c] * df["ts_code"].map(base).fillna(1.0)
            keep = ["symbol", "date", "open", "high", "low", "close", "pre_close",
                    "change", "pct_chg", "volume", "amount", "adjust"]
            keep = [c for c in keep if c in df.columns]
            sub = df[keep].copy()
            mgr.upsert_write("stock_daily", sub, partition_value=TARGET)
            log.info("  adj=%s -> wrote %d rows", adj, len(sub))
        except Exception as e:
            log.error("  stock_daily adj=%s failed: %s", adj, e)

    # 2) daily_basic via pro.daily_basic(trade_date=...)
    log.info("=== daily_basic via pro.daily_basic(trade_date) ===")
    try:
        df = pro.daily_basic(trade_date=TS_DATE)
        if df is not None and not df.empty:
            df = df.rename(columns={"trade_date": "date"})
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["symbol"] = df["ts_code"]
            df["_source"] = "tushare"
            mgr.upsert_write("daily_basic", df, partition_value=TARGET)
            log.info("  -> wrote %d rows", len(df))
        else:
            log.warning("  daily_basic returned empty")
    except Exception as e:
        log.error("  daily_basic failed: %s", e)

    # 3) stock_valuation derived from daily_basic (cols are already in right shape)
    log.info("=== stock_valuation (rename from daily_basic) ===")
    try:
        p = f"data_cache/market_data/daily/daily_basic/date={TARGET}/data.parquet"
        df = pd.read_parquet(p)
        df = df.reset_index() if df.index.name == "date" else df
        col_map = {
            "pe": "pe_ratio", "pe_ttm": "pe_ttm",
            "pb": "pb_ratio", "ps": "ps_ratio", "ps_ttm": "ps_ttm",
            "total_share": "total_shares", "free_share": "circulating_shares",
            "total_mv": "market_cap", "circ_mv": "circulating_market_cap",
        }
        rename = {k: v for k, v in col_map.items() if k in df.columns}
        df = df.rename(columns=rename)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        mgr.upsert_write("stock_valuation", df, partition_value=TARGET)
        log.info("  -> wrote %d rows, cols=%d", len(df), df.shape[1])
    except Exception as e:
        log.error("  stock_valuation failed: %s", e)

    # 4) adj_factor
    log.info("=== adj_factor via pro.adj_factor(trade_date) ===")
    try:
        df = pro.adj_factor(trade_date=TS_DATE)
        if df is not None and not df.empty:
            df = df.rename(columns={"trade_date": "date"})
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["symbol"] = df["ts_code"]
            mgr.upsert_write("adj_factor", df, partition_value=TARGET)
            log.info("  -> wrote %d rows", len(df))
        else:
            log.warning("  adj_factor returned empty")
    except Exception as e:
        log.error("  adj_factor failed: %s", e)

    # 5) index_daily via pro.index_daily(trade_date=...)
    log.info("=== index_daily via pro.index_daily(trade_date) ===")
    try:
        df = pro.index_daily(trade_date=TS_DATE)
        if df is not None and not df.empty:
            df = df.rename(columns={"trade_date": "date", "vol": "volume"})
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["symbol"] = df["ts_code"]
            mgr.upsert_write("index_daily", df, partition_value=TARGET)
            log.info("  -> wrote %d rows", len(df))
        else:
            log.warning("  index_daily returned empty")
    except Exception as e:
        log.error("  index_daily failed: %s", e)


if __name__ == "__main__":
    main()
