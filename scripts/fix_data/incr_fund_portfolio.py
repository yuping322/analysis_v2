"""增量 fund_portfolio 回填：仅处理 2025-09-30 之后的季度，跳过已写入的旧分区。"""

import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path("data_cache/market_data/daily")
TARGET = BASE / "fund_portfolio"

QUARTERS = ["20251231", "20260331", "20260630"]
PAGE = 5000


def main() -> None:
    import tushare as ts

    pro = ts.pro_api()
    TARGET.mkdir(parents=True, exist_ok=True)

    total = 0
    _t0 = time.time()
    for period in QUARTERS:
        print(f"[{period}] start", flush=True)
        try:
            offset = 0
            period_rows = []
            while True:
                df = pro.fund_portfolio(period=period, limit=PAGE, offset=offset)
                if df is None or df.empty:
                    break
                period_rows.append(df)
                offset += len(df)
                if offset % (PAGE * 20) == 0:  # 每 20 页打一次
                    print(
                        f"[{period}] offset={offset:,} pages={offset // PAGE} "
                        f"[{time.time() - _t0:.0f}s]",
                        flush=True,
                    )
                if len(df) < PAGE:
                    break
                time.sleep(0.3)

            if not period_rows:
                print(f"[{period}] empty")
                continue

            combined = pd.concat(period_rows, ignore_index=True)
            combined = combined.rename(
                columns={
                    "ts_code": "fund_code",
                    "end_date": "date",
                    "symbol": "symbol",
                    "mkv": "hold_amount",
                    "amount": "hold_ratio",
                    "stk_mkv_ratio": "hold_shares",
                }
            )
            combined["date"] = pd.to_datetime(combined["date"])
            combined["_source"] = "tushare"

            for dt, grp in combined.groupby("date"):
                pv = pd.Timestamp(dt).strftime("%Y-%m-%d")
                part_dir = TARGET / f"date={pv}"
                part_dir.mkdir(parents=True, exist_ok=True)
                for stale in part_dir.glob("*.parquet"):
                    if stale.name != "data.parquet":
                        stale.unlink()
                table = pa.Table.from_pandas(grp, preserve_index=False)
                pq.write_table(table, part_dir / "data.parquet")
                total += len(grp)

            elapsed = time.time() - _t0
            print(
                f"[{period}] wrote {len(combined):,} rows "
                f"(total so far: {total:,}) [{elapsed:.0f}s]",
                flush=True,
            )

        except Exception as exc:
            print(f"[{period}] ERROR {exc}", flush=True)
            time.sleep(2)

    print(
        f"\nDone. total written: {total:,} rows [{time.time() - _t0:.0f}s]", flush=True
    )


if __name__ == "__main__":
    main()
