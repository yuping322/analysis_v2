"""dragon_tiger 历史回填：补 2013-01-04 ~ 2021-07-20。

绕开 AutoDataSource（其将 dragon_tiger 路由到 eastmoney，eastmoney
老数据为空）。直调 Tushare pro.top_list() 拉历史龙虎榜数据。
"""

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CACHE_DIR = Path("data_cache/market_data/daily/dragon_tiger")
START = date(2013, 1, 4)
END = date(2021, 7, 20)
SLEEP = 0.20


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5


def main() -> None:
    import tushare as ts

    pro = ts.pro_api()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cur = START
    n_hit = 0
    n_empty = 0
    n_skip = 0
    n_err = 0
    _t0 = time.time()
    while cur <= END:
        ds = cur.strftime("%Y-%m-%d")
        sd = cur.strftime("%Y%m%d")
        if not is_trading_day(cur):
            cur += timedelta(days=1)
            continue
        part = CACHE_DIR / f"date={ds}"
        if part.exists() and any(part.glob("*.parquet")):
            n_skip += 1
            cur += timedelta(days=1)
            continue
        try:
            df = pro.top_list(trade_date=sd)
            if df is None or df.empty:
                n_empty += 1
            else:
                if "trade_date" in df.columns:
                    df = df.rename(
                        columns={
                            "trade_date": "date",
                            "ts_code": "symbol",
                            "pct_chg": "change_pct",
                            "buy": "buy_amount",
                            "sell": "sell_amount",
                        }
                    )
                df["date"] = pd.to_datetime(df["date"])
                df["_source"] = "tushare"
                table = pa.Table.from_pandas(df, preserve_index=False)
                part.mkdir(parents=True, exist_ok=True)
                for stale in part.glob("*.parquet"):
                    if stale.name != "data.parquet":
                        stale.unlink()
                pq.write_table(table, part / "data.parquet")
                n_hit += 1
        except Exception as exc:
            n_err += 1
            print(f"  {ds}: ERR {exc}", flush=True)
            if n_err > 50:
                print("Too many errors, stopping.", flush=True)
                break
            time.sleep(5)
            continue

        if (cur - START).days % 200 == 0:
            elapsed = time.time() - _t0
            print(
                f"  {ds} hit={n_hit} skip={n_skip} "
                f"empty={n_empty} err={n_err} [{elapsed:.0f}s]",
                flush=True,
            )
        time.sleep(SLEEP)
        cur += timedelta(days=1)

    print(
        f"\nDone: hit={n_hit} skip={n_skip} empty={n_empty} err={n_err} "
        f"[{time.time() - _t0:.0f}s]",
        flush=True,
    )


if __name__ == "__main__":
    main()
