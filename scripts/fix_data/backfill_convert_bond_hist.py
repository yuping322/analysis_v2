"""convert_bond_hist 回填：补 2015-07-01 ~ 2026-07-22。

通过 Tushare cb_daily 接口按日期段批量拉取。
"""

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CACHE_DIR = Path("data_cache/market_data/daily/convert_bond_hist")
START = date(2015, 7, 1)
END = date(2026, 7, 22)
CHUNK_DAYS = 60  # cb_daily 单次拉一个日期段最长可到 60 天
SLEEP = 0.20


def main() -> None:
    import tushare as ts

    pro = ts.pro_api()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cur = START
    n_written = 0
    n_rows = 0
    _t0 = time.time()
    while cur <= END:
        end = min(cur + timedelta(days=CHUNK_DAYS), END)
        sd = cur.strftime("%Y%m%d")
        ed = end.strftime("%Y%m%d")

        try:
            df = pro.cb_daily(start_date=sd, end_date=ed)
        except Exception as exc:
            print(f"  {sd}-{ed}: ERR {exc}", flush=True)
            time.sleep(3)
            cur = end + timedelta(days=1)
            continue

        if df is None or df.empty:
            cur = end + timedelta(days=1)
            time.sleep(SLEEP)
            continue

        # 按 trade_date 分组写每分区
        df = df.rename(columns={"trade_date": "date"})
        df["date"] = pd.to_datetime(df["date"])
        df["_source"] = "tushare"
        for dt, grp in df.groupby("date"):
            pv = pd.Timestamp(dt).strftime("%Y-%m-%d")
            part_dir = CACHE_DIR / f"date={pv}"
            part_dir.mkdir(parents=True, exist_ok=True)
            for stale in part_dir.glob("*.parquet"):
                if stale.name != "data.parquet":
                    stale.unlink()
            table = pa.Table.from_pandas(grp, preserve_index=False)
            pq.write_table(table, part_dir / "data.parquet")
            n_rows += len(grp)
            n_written += 1
        cur = end + timedelta(days=1)
        if (cur - START).days % 365 == 0 or cur > END:
            elapsed = time.time() - _t0
            print(
                f"  {sd}-{ed}: wrote {n_written} partitions, "
                f"{n_rows:,} rows [{elapsed:.0f}s]",
                flush=True,
            )
        time.sleep(SLEEP)

    print(
        f"\nDone: wrote {n_written} partitions, {n_rows:,} rows "
        f"[{time.time() - _t0:.0f}s]",
        flush=True,
    )


if __name__ == "__main__":
    main()
