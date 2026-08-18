"""P1 数据修复：三大任务合并
1. peg_ratio 推导 (pe_ttm + net_profit_yoy → PEG)
2. turnover_rate 再降 (daily_basic.turnover_rate_f 补充)
3. ps_ratio + pcf_ratio 补缺 (daily_basic 数据填充 stock_valuation)

策略：
- DuckDB staging + swap，业务逻辑简洁
- 不交叉 JOIN，分步执行
"""

import shutil
import time
from pathlib import Path

import duckdb

MARKET = "data_cache/market_data/daily"
TMP = "data_cache/_data_legacy/p1_fix_tmp"
Path(TMP).mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute(f"SET file_search_path = '{MARKET}'")
ABSPATH = str(Path().resolve()) + "/"


def elapsed(t0):
    return f"{time.time() - t0:.1f}s"


def _staging(name):
    p = Path(TMP) / name
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    return str(p)


def main():
    t0 = time.time()

    # ══════════════════════════════════════════════════
    # STAGE 1: stock_valuation — peg_ratio + ps_ratio + pcf_ratio
    # ══════════════════════════════════════════════════
    # peg_ratio: pe / (abs(net_profit_yoy)/100)  using latest quarterly report
    # ps_ratio: daily_basic.ps_ttm
    # pcf_ratio: daily_basic.pcf_ttm
    print("[1/3] Computing stock_valuation (peg/ps/pcf)...")
    staging_v = _staging("stock_valuation")
    staging_v_data = f"{staging_v}/data"

    con.execute(f"""
        COPY (
            WITH val AS (
                SELECT symbol, date::DATE date,
                       pe_ratio, pb_ratio, ps_ratio, pcf_ratio, peg_ratio,
                       market_cap, circulating_market_cap,
                       total_shares, circulating_shares,
                       dv_ratio, dv_ttm, turnover_ratio, _source
                FROM read_parquet('stock_valuation/**/*.parquet', hive_partitioning=true)
            ),
            fi AS (
                -- Compute net_profit_yoy from financial_income (LAG 4 quarters)
                SELECT symbol, report_date::DATE report_date,
                       (net_profit_parent - LAG(net_profit_parent, 4)
                            OVER (PARTITION BY symbol ORDER BY report_date))
                       / NULLIF(ABS(LAG(net_profit_parent, 4)
                            OVER (PARTITION BY symbol ORDER BY report_date)), 0) * 100
                       AS net_profit_yoy
                FROM read_parquet('../quarterly/financial_income/**/*.parquet', hive_partitioning=true)
                WHERE report_type = 'quarterly'
            ),
            fi_noy AS (
                SELECT symbol, report_date, net_profit_yoy
                FROM fi
                WHERE net_profit_yoy IS NOT NULL
            ),
            fi_ranges AS (
                SELECT symbol, report_date, net_profit_yoy,
                       COALESCE(LEAD(report_date) OVER (PARTITION BY symbol ORDER BY report_date),
                                '9999-12-31'::DATE) AS next_report_date
                FROM fi_noy
            ),
            db AS (
                SELECT symbol, date::DATE date, ps_ttm, pcf_ttm
                FROM read_parquet('daily_basic/**/*.parquet', hive_partitioning=true, union_by_name=True)
            )
            SELECT
                v.symbol, v.date,
                v.pe_ratio, v.pb_ratio,
                COALESCE(v.ps_ratio, db.ps_ttm) AS ps_ratio,
                COALESCE(v.pcf_ratio, db.pcf_ttm) AS pcf_ratio,
                COALESCE(v.peg_ratio,
                    CASE WHEN v.pe_ratio > 0 AND fr.net_profit_yoy IS NOT NULL AND ABS(fr.net_profit_yoy) > 0
                         THEN ROUND(v.pe_ratio / (ABS(fr.net_profit_yoy) / 100.0), 4)
                    END
                ) AS peg_ratio,
                v.market_cap, v.circulating_market_cap,
                v.total_shares, v.circulating_shares,
                v.dv_ratio, v.dv_ttm, v.turnover_ratio,
                v._source
            FROM val v
            LEFT JOIN db ON v.symbol = db.symbol AND v.date = db.date
            LEFT JOIN fi_ranges fr ON v.symbol = fr.symbol
                AND v.date >= fr.report_date
                AND v.date < fr.next_report_date
        ) TO '{staging_v_data}' (FORMAT PARQUET, PARTITION_BY (date), OVERWRITE_OR_IGNORE);
    """)
    print(f"    done ({elapsed(t0)})")

    vpath = f"{ABSPATH}{staging_v_data}"
    n, it, tr, tt = con.execute(f"""
        SELECT count(*),
               count(CASE WHEN ps_ratio IS NULL THEN 1 END),
               count(CASE WHEN pcf_ratio IS NULL THEN 1 END),
               count(CASE WHEN peg_ratio IS NULL THEN 1 END)
        FROM read_parquet('{vpath}/**/*.parquet', hive_partitioning=true)
    """).fetchone()
    print(f"    {n:,} rows, nulls: ps_ratio={it:,}, pcf_ratio={tr:,}, peg_ratio={tt:,}")

    # ══════════════════════════════════════════════════
    # STAGE 2: stock_daily.turnover_rate — daily_basic.turnover_rate_f 补充
    # ══════════════════════════════════════════════════
    print("\n[2/3] Computing stock_daily.turnover_rate...")
    staging_d = _staging("stock_daily")
    staging_d_data = f"{staging_d}/data"

    con.execute(f"""
        COPY (
            SELECT
                cl.symbol, cl.date::DATE date,
                cl.open, cl.high, cl.low, cl.close, cl.pre_close,
                cl.change, cl.change_pct, cl.amplitude,
                cl.volume, cl.amount,
                COALESCE(cl.turnover_rate, db.turnover_rate_f) AS turnover_rate,
                cl.adjust, cl._source
            FROM read_parquet('stock_daily/**/*.parquet', hive_partitioning=true, union_by_name=True) cl
            LEFT JOIN read_parquet('daily_basic/**/*.parquet', hive_partitioning=true, union_by_name=True) db
                ON cl.symbol = db.symbol AND cl.date = db.date
        ) TO '{staging_d_data}' (FORMAT PARQUET, PARTITION_BY (date), OVERWRITE_OR_IGNORE);
    """)
    print(f"    done ({elapsed(t0)})")

    dpath = f"{ABSPATH}{staging_d_data}"
    nd, tr_null = con.execute(f"""
        SELECT count(*), count(CASE WHEN turnover_rate IS NULL THEN 1 END)
        FROM read_parquet('{dpath}/**/*.parquet', hive_partitioning=true)
    """).fetchone()
    print(
        f"    {nd:,} rows, turnover_rate nulls: {tr_null:,} ({tr_null / nd * 100:.1f}%)"
    )

    # ══════════════════════════════════════════════════
    # STAGE 3: Swap staging → production
    # ══════════════════════════════════════════════════
    print("\n[3/3] Swapping staging → production...")
    backup_v = Path(f"{MARKET}/stock_valuation_bak2")
    backup_d = Path(f"{MARKET}/stock_daily_bak2")
    if backup_v.exists():
        shutil.rmtree(backup_v)
    if backup_d.exists():
        shutil.rmtree(backup_d)

    Path(f"{MARKET}/stock_valuation").rename(backup_v)
    Path(f"{MARKET}/stock_daily").rename(backup_d)
    Path(staging_v_data).rename(f"{MARKET}/stock_valuation")
    Path(staging_d_data).rename(f"{MARKET}/stock_daily")

    shutil.rmtree(backup_v)
    shutil.rmtree(backup_d)
    print(f"    done ({elapsed(t0)})")

    # Final verify
    print("\n[final verify]")
    for tbl in ["stock_valuation", "stock_daily"]:
        r = con.execute(f"""
            SELECT count(*) total FROM read_parquet('{tbl}/**/*.parquet', hive_partitioning=true)
        """).fetchone()
        print(f"  {tbl}: {r[0]:,} rows")

    # Final detailed check
    n, ps, pcf, peg = con.execute("""
        SELECT count(*),
               count(CASE WHEN ps_ratio IS NULL THEN 1 END),
               count(CASE WHEN pcf_ratio IS NULL THEN 1 END),
               count(CASE WHEN peg_ratio IS NULL THEN 1 END)
        FROM read_parquet('stock_valuation/**/*.parquet', hive_partitioning=true)
    """).fetchone()
    nd2, tr = con.execute("""
        SELECT count(*),
               count(CASE WHEN turnover_rate IS NULL THEN 1 END)
        FROM read_parquet('stock_daily/**/*.parquet', hive_partitioning=true, union_by_name=True)
    """).fetchone()
    print(f"\n  stock_valuation: {n:,} rows")
    print(f"    ps_ratio:   {ps / n * 100:.1f}% null (before 34%)")
    print(f"    pcf_ratio:  {pcf / n * 100:.1f}% null (before 66%)")
    print(f"    peg_ratio:  {peg / n * 100:.1f}% null (before 100%)")
    print(f"  stock_daily: {nd2:,} rows")
    print(f"    turnover_rate: {tr / nd2 * 100:.1f}% null (before 25.6%)")

    print(f"\ntotal time: {elapsed(t0)}")


if __name__ == "__main__":
    main()
