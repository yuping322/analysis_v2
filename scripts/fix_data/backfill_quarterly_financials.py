"""补 financial_cashflow + financial_income 季频数据 (2012 ~ 2026Q2)。

- 5 并发（避免触发 Tushare 500/min 限流）
- 限流/网络错误自动 retry 退避
- 跳过已写入的 symbol（按年份检测）
"""

import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


CACHE_ROOT = Path("data_cache/quarterly")
START_DATE = "20120101"
END_DATE = "20261231"
SYMBOLS_CON = "data_cache/market_data/daily/stock_daily/**/*.parquet"
MAX_WORKERS = 5
RATE_LIMIT_PAUSE = 30  # Tushare 限流：暂停 30s 再继续


def get_all_symbols() -> list[str]:
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT DISTINCT symbol FROM read_parquet('{SYMBOLS_CON}',
            hive_partitioning=true)
        WHERE symbol IS NOT NULL
        ORDER BY symbol
        """
    ).fetchdf()
    return df["symbol"].tolist()


def get_done_symbols(table_dir: Path) -> set[str]:
    """读已存在的 partition 文件，提取所有 symbol。"""
    if not table_dir.exists():
        return set()
    con = duckdb.connect()
    try:
        df = con.execute(
            f"SELECT DISTINCT symbol FROM read_parquet('"
            f"{table_dir}/**/*.parquet', hive_partitioning=true)"
        ).fetchdf()
        return set(df["symbol"].tolist())
    except Exception:
        return set()


def fetch_one(pro_factory, ts_code: str, table: str, max_retry: int = 3) -> pd.DataFrame:
    """单股拉取，限流时自动退避 retry。"""
    for attempt in range(max_retry):
        try:
            pro = pro_factory()
            fn = {"cashflow": pro.cashflow, "income": pro.income}[table]
            df = fn(ts_code=ts_code, start_date=START_DATE, end_date=END_DATE)
            if df is None or df.empty:
                return pd.DataFrame()
            if table == "cashflow":
                rename = {
                    "ts_code": "symbol",
                    "end_date": "report_date",
                    "n_cashflow_act": "operating_cf",
                    "n_cash_flows_oper_act": "operating_cf",
                }
            else:
                rename = {
                    "ts_code": "symbol",
                    "end_date": "report_date",
                    "n_income_attr_p": "net_profit_parent",
                    "netprofit_parent": "net_profit_parent",
                    "basic_eps": "eps",
                    "diluted_eps": "diluted_eps",
                }
            keep = {k: v for k, v in rename.items() if k in df.columns}
            df = df.rename(columns=keep)
            if "report_type" not in df.columns:
                df["report_type"] = "quarterly"
            df["report_type"] = df["report_type"].fillna("quarterly")
            if "report_date" in df.columns:
                df["report_date"] = pd.to_datetime(df["report_date"])
            return df
        except Exception as exc:
            msg = str(exc)
            if "频率超限" in msg or "rate limit" in msg.lower():
                # 全局限流：等 30s
                time.sleep(RATE_LIMIT_PAUSE)
                continue
            if "timeout" in msg.lower() or "Connection" in msg:
                # 网络抖动：指数退避
                time.sleep(2 ** attempt)
                continue
            if attempt == max_retry - 1:
                raise
            time.sleep(1)
    return pd.DataFrame()


def write_partition(df: pd.DataFrame, table_dir: Path) -> int:
    if df.empty:
        return 0
    n = 0
    for (yr, qtr), grp in df.groupby(
        [df["report_date"].dt.year, df["report_date"].dt.quarter]
    ):
        part_dir = table_dir / f"year={yr}" / f"quarter={qtr}"
        part_dir.mkdir(parents=True, exist_ok=True)
        for stale in part_dir.glob("*.parquet"):
            if stale.name != "data.parquet":
                stale.unlink()
        grp_clean = grp.dropna(axis=1, how="all")
        table = pa.Table.from_pandas(grp_clean, preserve_index=False)
        pq.write_table(table, part_dir / "data.parquet")
        n += len(grp_clean)
    return n


def main() -> None:
    import tushare as ts
    pro_api = ts.pro_api

    symbols = get_all_symbols()
    print(f"[main] {len(symbols)} symbols", flush=True)

    for table in ("cashflow", "income"):
        print(f"\n[{table}] start", flush=True)
        table_dir = CACHE_ROOT / f"financial_{table}"
        table_dir.mkdir(parents=True, exist_ok=True)
        done = get_done_symbols(table_dir)
        todo = [s for s in symbols if s not in done]
        print(f"[{table}] {len(done)} already done, {len(todo)} to do", flush=True)

        t0 = time.time()
        n_done = 0
        n_rows = 0
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {
                ex.submit(fetch_one, pro_api, sym, table): sym
                for sym in todo
            }
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    df = fut.result()
                except Exception as exc:
                    print(f"  {sym}: FINAL ERR {exc}", flush=True)
                    continue
                if df.empty:
                    n_done += 1
                    continue
                n_rows += write_partition(df, table_dir)
                n_done += 1
                if n_done % 100 == 0:
                    print(
                        f"  [{table}] {n_done}/{len(todo)} "
                        f"rows={n_rows:,} [{time.time()-t0:.0f}s]",
                        flush=True,
                    )
        print(
            f"[{table}] done: {n_done}/{len(todo)} "
            f"rows={n_rows:,} [{time.time()-t0:.0f}s]",
            flush=True,
        )


if __name__ == "__main__":
    main()
