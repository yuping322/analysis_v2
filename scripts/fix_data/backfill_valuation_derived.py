"""一次性回填 stock_valuation 衍生列 + stock_daily.turnover_rate。
策略：
1. DuckDB 读全表 + 计算 + 一次性 COPY 写新 parquet 到临时目录
2. 替换原 partition 目录
3. 跑 ~3分钟（1200万行×3表的瓶颈）
"""

import shutil
import time
from pathlib import Path

import duckdb

MARKET = "data_cache/market_data/daily"
TMP = "data_cache/_data_legacy/derived_tmp"
Path(TMP).mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
MARKET_ABS = str(Path(MARKET).resolve())
con.execute(f"SET file_search_path = '{MARKET}'")
ABSPATH = str(Path().resolve()) + "/"


def elapsed(t0):
    return f"{time.time() - t0:.1f}s"


def _staging(name):
    """Clean staging dir."""
    p = Path(TMP) / name
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    return str(p)


def main():
    t0 = time.time()

    # ════════════════════════════════════════════════════════
    # STAGE 1: stock_valuation (total_shares, circulating_shares, turnover_ratio)
    # ════════════════════════════════════════════════════════
    print("[1/3] Computing new stock_valuation table...")
    staging_v = _staging("stock_valuation")

    # Use COALESCE: existing value if present, else compute from market_cap/close (total_shares)
    # or volume/total_shares (turnover_ratio). self-join via subquery then COALESCE
    staging_v_data = f"{staging_v}/data"
    con.execute(f"""
        COPY (
            SELECT
                v.symbol,
                v.date::DATE date,
                v.pe_ratio, v.pb_ratio, v.ps_ratio, v.pcf_ratio, v.peg_ratio,
                v.market_cap, v.circulating_market_cap,
                COALESCE(v.total_shares,
                    CASE WHEN v.market_cap > 0 AND cl.close > 0
                         THEN ROUND(v.market_cap * 10000.0 / cl.close, 2) END
                ) AS total_shares,
                COALESCE(v.circulating_shares,
                    CASE WHEN v.circulating_market_cap > 0 AND cl.close > 0
                         THEN ROUND(v.circulating_market_cap * 10000.0 / cl.close, 2) END
                ) AS circulating_shares,
                v.dv_ratio, v.dv_ttm,
                COALESCE(v.turnover_ratio,
                    CASE WHEN v.market_cap > 0 AND cl.close > 0
                              AND cl.volume > 0
                              AND COALESCE(v.total_shares,
                                     CASE WHEN v.market_cap > 0 AND cl.close > 0
                                          THEN v.market_cap * 10000.0 / cl.close END) > 0
                         THEN ROUND(cl.volume / COALESCE(v.total_shares,
                                     CASE WHEN v.market_cap > 0 AND cl.close > 0
                                          THEN v.market_cap * 10000.0 / cl.close END) * 100, 4)
                    END
                ) AS turnover_ratio,
                v._source
            FROM read_parquet('stock_valuation/**/*.parquet', hive_partitioning=true) v
            LEFT JOIN read_parquet('stock_daily/**/*.parquet', hive_partitioning=true) cl
                ON v.symbol = cl.symbol AND v.date = cl.date
        ) TO '{staging_v_data}' (FORMAT PARQUET, PARTITION_BY (date), OVERWRITE_OR_IGNORE);
    """)
    print(f"    done ({elapsed(t0)})")

    # Verify (DuckDB writes to staging_v_data/date=*/data_*.parquet)
    vpath = f"{ABSPATH}{staging_v_data}"
    n, ts_null, cs_null, tr_null = con.execute(f"""
        SELECT count(*),
               count(CASE WHEN total_shares IS NULL THEN 1 END),
               count(CASE WHEN circulating_shares IS NULL THEN 1 END),
               count(CASE WHEN turnover_ratio IS NULL THEN 1 END)
        FROM read_parquet('{vpath}/**/*.parquet', hive_partitioning=true)
    """).fetchone()
    print(
        f"    {n:,} rows, nulls: total_shares={ts_null:,}, circ_shares={cs_null:,}, turnover_ratio={tr_null:,}"
    )

    # ════════════════════════════════════════════════════════
    # STAGE 2: stock_daily.turnover_rate (using new stock_valuation.total_shares)
    # ════════════════════════════════════════════════════════
    print("\n[2/3] Computing new stock_daily.turnover_rate...")
    staging_d = _staging("stock_daily")
    staging_d_data = f"{staging_d}/data"

    con.execute(f"""
        COPY (
            SELECT
                cl.symbol,
                cl.date::DATE date,
                cl.open, cl.high, cl.low, cl.close, cl.pre_close,
                cl.change, cl.change_pct, cl.amplitude,
                cl.volume, cl.amount,
                COALESCE(cl.turnover_rate,
                    CASE WHEN v.total_shares > 0 AND cl.volume > 0
                         THEN ROUND(cl.volume / v.total_shares * 100, 4)
                    END
                ) AS turnover_rate,
                cl.adjust, cl._source
            FROM read_parquet('stock_daily/**/*.parquet', hive_partitioning=true) cl
            LEFT JOIN read_parquet('stock_valuation/**/*.parquet', hive_partitioning=true) v
                ON cl.symbol = v.symbol AND cl.date = v.date
        ) TO '{staging_d_data}' (FORMAT PARQUET, PARTITION_BY (date), OVERWRITE_OR_IGNORE);
    """)
    print(f"    done ({elapsed(t0)})")

    n_d, tr_null_d = con.execute(f"""
        SELECT count(*), count(CASE WHEN turnover_rate IS NULL THEN 1 END)
        FROM read_parquet('{ABSPATH}{staging_d_data}/**/*.parquet', hive_partitioning=true)
    """).fetchone()
    print(f"    {n_d:,} rows, turnover_rate nulls: {tr_null_d:,}")

    # ════════════════════════════════════════════════════════
    # STAGE 3: Swap staging → production
    # ════════════════════════════════════════════════════════
    print("\n[3/3] Swapping staging → production...")
    backup_v = Path(f"{MARKET}/stock_valuation_bak")
    backup_d = Path(f"{MARKET}/stock_daily_bak")
    if backup_v.exists():
        shutil.rmtree(backup_v)
    if backup_d.exists():
        shutil.rmtree(backup_d)

    Path(f"{MARKET}/stock_valuation").rename(backup_v)
    Path(f"{MARKET}/stock_daily").rename(backup_d)
    Path(staging_v_data).rename(f"{MARKET}/stock_valuation")
    Path(staging_d_data).rename(f"{MARKET}/stock_daily")

    # Clean backups after verification
    shutil.rmtree(backup_v)
    shutil.rmtree(backup_d)
    print(f"    done ({elapsed(t0)})")

    # Final verify
    print("\n[final verify]")
    for tbl in ["stock_valuation", "stock_daily"]:
        r = con.execute(f"""
            SELECT count(*) total
            FROM read_parquet('{tbl}/**/*.parquet', hive_partitioning=true)
        """).fetchone()
        print(f"  {tbl}: {r[0]:,} rows")

    print(f"\ntotal time: {elapsed(t0)}")


if __name__ == "__main__":
    main()
