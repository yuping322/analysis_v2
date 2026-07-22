"""补 fund_nav 7-04~7-22 + index_weight 7-03~7-22 + dragon_tiger 7-22。
绕开 daily sync 多进程崩溃，直接调数据源。
"""
import logging, sys
from pathlib import Path
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.schemas import TABLES
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.data.akshare_adapter import AKShareDataSource

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("catchup")


def fetch_one_index_weight(ts, idx_code, date):
    try:
        df = ts.get_index_weight(idx_code, date=date)
        if df is None or df.empty: return None
        df["date"] = date
        return df
    except Exception as e:
        return None


def main():
    mgr = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    ts = TushareDataSource()
    ak = AKShareDataSource()
    ts._ensure_pro()

    # 1) index_weight 7-03 ~ 7-22
    log.info("=== index_weight catchup 7-03 ~ 7-22 ===")
    dates_iw = []
    cur = pd.Timestamp("2026-07-03")
    end = pd.Timestamp("2026-07-22")
    while cur <= end:
        if cur.weekday() < 5:
            dates_iw.append(cur.strftime("%Y-%m-%d"))
        cur += pd.Timedelta(days=1)
    
    # Major indices
    indices = ["000300.SH", "000905.SH", "000852.SH", "399006.SZ"]
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = []
        for d in dates_iw:
            for idx in indices:
                futs.append(ex.submit(fetch_one_index_weight, ts, idx, d.replace("-", "")))
        n_ok = 0
        for n, fut in enumerate(as_completed(futs), 1):
            df = fut.result()
            if df is not None and not df.empty:
                try:
                    mgr.upsert_write("index_weight", df, partition_value=df["date"].iloc[0])
                    n_ok += 1
                except Exception as e:
                    log.debug("  write %s failed: %s", df["date"].iloc[0] if "date" in df.columns else "?", e)
        log.info("  index_weight: %d writes", n_ok)
    
    # 2) fund_nav 7-04 ~ 7-22 (only key fund codes)
    log.info("=== fund_nav catchup 7-04 ~ 7-22 ===")
    # Read from existing 7-03 to get sample fund codes
    sample = pd.read_parquet("data_cache/market_data/daily/fund_nav/date=2026-07-03/data.parquet")
    fund_codes = sample["symbol"].unique().tolist() if "symbol" in sample.columns else sample.iloc[:, 0].unique().tolist()
    log.info("  %d fund codes from 7-03", len(fund_codes))
    
    dates_fn = []
    cur = pd.Timestamp("2026-07-04")
    while cur <= end:
        if cur.weekday() < 5:
            dates_fn.append(cur.strftime("%Y-%m-%d"))
        cur += pd.Timedelta(days=1)
    
    # Single fund fetch via AKShare
    def fetch_fund_day(d):
        try:
            df = ak.get_fund_nav(symbol=None, start_date=d, end_date=d)
            if df is None or df.empty: return None
            df["date"] = d
            return df
        except Exception as e:
            return None
    
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_fund_day, d): d for d in dates_fn}
        n_ok = 0
        for fut in as_completed(futs):
            df = fut.result()
            if df is not None and not df.empty:
                try:
                    mgr.upsert_write("fund_nav", df, partition_value=futs[fut])
                    n_ok += 1
                except Exception as e:
                    log.debug("  write failed: %s", e)
        log.info("  fund_nav: %d/%d dates written", n_ok, len(dates_fn))


if __name__ == "__main__":
    main()
