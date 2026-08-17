"""重写 fund_portfolio 表：用 period API 按季度重下所有基金持仓。
自动备份旧分区，写完后验证。
"""

import shutil
import signal
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path("data_cache/market_data/daily")
TARGET = BASE / "fund_portfolio"
BACKUP = Path("data_cache/_data_legacy/fund_portfolio_bak")

# 起始季度
QUARTERS = []
for y in range(2010, 2027):
    for _q_label, period_end in [
        ("Q1", "0331"),
        ("Q2", "0630"),
        ("Q3", "0930"),
        ("Q4", "1231"),
    ]:
        pd_str = f"{y}{period_end}"
        if pd_str < "20100101" or pd_str > "20260630":
            continue
        QUARTERS.append(pd_str)


def main():
    import tushare as ts

    pro = ts.pro_api()

    # Backup existing data
    if TARGET.exists():
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        if BACKUP.exists():
            shutil.rmtree(BACKUP)
        shutil.move(str(TARGET), str(BACKUP))
        print(f"backed up old data to {BACKUP}")
    TARGET.mkdir(parents=True, exist_ok=True)

    total = 0
    for period in QUARTERS:
        try:
            offset = 0
            period_rows = []
            while True:
                signal.setitimer(signal.ITIMER_REAL, 90)
                try:
                    df = pro.fund_portfolio(period=period, limit=5000, offset=offset)
                except _ApiTimeout as e:
                    print(f"  {period}: timeout at offset={offset}: {e}")
                    break
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if df is None or df.empty:
                    break
                period_rows.append(df)
                offset += len(df)
                if len(df) < 5000:
                    break
                time.sleep(0.3)  # rate limit

            if not period_rows:
                print(f"  {period}: empty")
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

            # Write per date partition
            for dt, grp in combined.groupby("date"):
                pv = pd.Timestamp(dt).strftime("%Y-%m-%d")
                part_dir = TARGET / f"date={pv}"
                part_dir.mkdir(parents=True, exist_ok=True)
                table = pa.Table.from_pandas(grp, preserve_index=False)
                pq.write_table(table, part_dir / "data.parquet")
                total += len(grp)

            elapsed = time.time() - _t0
            print(
                f"  {period}: {len(combined):,} rows (total so far: {total:,}) [{elapsed:.0f}s]"
            )

        except Exception as e:
            print(f"  {period}: ERROR {e}")
            time.sleep(2)

    print(f"\ntotal written: {total:,} rows")

    # Verify
    import duckdb

    con = duckdb.connect()
    r = con.execute(f"""
        SELECT count(*) total,
               count(CASE WHEN hold_ratio IS NULL THEN 1 END) null_ratio,
               count(CASE WHEN hold_shares IS NULL THEN 1 END) null_shares
        FROM read_parquet('{TARGET}/**/*.parquet', hive_partitioning=true)
    """).fetchone()
    print(f"verify: total={r[0]:,}, null_ratio={r[1]:,}, null_shares={r[2]:,}")


_t0 = time.time()


class _ApiTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    msg = "Tushare fund_portfolio request timed out"
    raise _ApiTimeout(msg)


signal.signal(signal.SIGALRM, _timeout_handler)

if __name__ == "__main__":
    main()
