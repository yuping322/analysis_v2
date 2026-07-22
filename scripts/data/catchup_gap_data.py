"""补 fund_nav 7-04~7-22。

index_weight 7-03~7-22 Tushare/AKShare 都没数据 (中证指数月度更新, 截至 2026-06-30),
跳过 - 等月底数据释放再补。

绕开 daily sync 多进程崩溃，直接调数据源。
"""
import logging, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.schemas import TABLES
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.data.tushare_adapter import TushareDataSource

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("catchup")


def fetch_fund_one(ts, code: str, start: str, end: str) -> pd.DataFrame:
    """Tushare pro.fund_nav 单基金 + 日期范围，返回带 date 列的 DataFrame。"""
    try:
        df = ts._pro.fund_nav(ts_code=code, start_date=start, end_date=end)
        if df is None or df.empty:
            return pd.DataFrame()
        # normalize: nav_date -> date
        if "nav_date" in df.columns:
            df = df.rename(columns={"nav_date": "date"})
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["fund_code"] = df["ts_code"]
        df["_source"] = "tushare"
        keep = ["fund_code", "date", "nav", "acc_nav", "daily_return", "_source"]
        keep = [c for c in keep if c in df.columns]
        return df[keep]
    except Exception as e:
        log.debug("fund_nav %s failed: %s", code, e)
        return pd.DataFrame()


def main() -> int:
    mgr = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    ts = TushareDataSource()
    ts._ensure_pro()

    log.info("=== index_weight: skip (Tushare only has up to 2026-06-30) ===")

    # 1) fund_nav 7-04 ~ 7-22 (per-fund fetch via Tushare)
    log.info("=== fund_nav catchup 7-04 ~ 7-22 ===")
    sample = pd.read_parquet("data_cache/market_data/daily/fund_nav/date=2026-07-03/data.parquet")
    fund_codes = sample["fund_code"].unique().tolist()
    log.info("  %d fund codes from 7-03: %s", len(fund_codes), fund_codes)

    start = "20260704"
    end = "20260722"

    # 按 fund 抓 (一次 API 调用返回一个 fund 的全部区间)
    for code in fund_codes:
        df = fetch_fund_one(ts, code, start, end)
        if df.empty:
            log.warning("  %s -> empty", code)
            continue
        # 按日期分区写入
        n_ok = 0
        for d, sub in df.groupby("date"):
            try:
                mgr.upsert_write("fund_nav", sub, partition_value=d)
                n_ok += 1
            except Exception as e:
                log.warning("  write %s %s failed: %s", code, d, e)
        log.info("  %s -> %d dates written", code, n_ok)

    return 0


if __name__ == "__main__":
    sys.exit(main())
