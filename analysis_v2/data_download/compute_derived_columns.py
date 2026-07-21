"""DuckDB 批量计算衍生列（post-sync hook）

同步完 `daily` plan 后调用，一次性计算：
1. stock_valuation.ps_ratio ← daily_basic.ps_ttm
2. stock_valuation.pcf_ratio ← daily_basic.pcf_ttm
3. stock_valuation.peg_ratio ← financial_income LAG(4) 算 yoy → PEG
4. stock_daily.turnover_rate ← daily_basic.turnover_rate_f 补充

用法（CLI 独立跑）:
  uv run python -m analysis_v2.data_download.compute_derived_columns

用法（管道内）:
  from analysis_v2.data_download.compute_derived_columns import run
  run()
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)

MARKET = "data_cache/market_data/daily"
TMP = "data_cache/_data_legacy/derived_tmp"


def _elapsed(t0: float) -> str:
    return f"{time.time() - t0:.1f}s"


def _staging(name: str, tmp: str) -> str:
    p = Path(tmp) / name
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    return str(p)


def run() -> bool:
    t0 = time.time()
    Path(TMP).mkdir(parents=True, exist_ok=True)

    old_search = f"SET file_search_path = '{MARKET}'"
    con = duckdb.connect()
    con.execute(old_search)
    abspath = str(Path.cwd()) + "/"

    # Stage 1: stock_valuation
    staging_v = _staging("stock_valuation", TMP)
    staging_v_data = f"{staging_v}/data"

    logger.info("Computing stock_valuation derived columns (ps/pcf/peg)...")
    path = f"'{staging_v_data}'"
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
                FROM fi WHERE net_profit_yoy IS NOT NULL
            ),
            fi_ranges AS (
                SELECT symbol, report_date, net_profit_yoy,
                       COALESCE(LEAD(report_date) OVER (PARTITION BY symbol ORDER BY report_date),
                                '9999-12-31'::DATE) AS next_report_date
                FROM fi_noy
            ),
            db AS (
                SELECT symbol, date::DATE date, ps_ttm, pcf_ttm, turnover_rate
                FROM read_parquet('daily_basic/**/*.parquet', hive_partitioning=true, union_by_name=true)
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
                v.dv_ratio, v.dv_ttm,
                COALESCE(v.turnover_ratio, db.turnover_rate) AS turnover_ratio,
                v._source
            FROM val v
            LEFT JOIN db ON LOWER(v.symbol) = LOWER(db.symbol) AND v.date = db.date
            LEFT JOIN fi_ranges fr ON v.symbol = fr.symbol
                AND v.date >= fr.report_date
                AND v.date < fr.next_report_date
        ) TO {path} (FORMAT PARQUET, PARTITION_BY (date), OVERWRITE_OR_IGNORE);
    """)
    logger.info("  stock_valuation done (%s)", _elapsed(t0))

    vpath = f"{abspath}{staging_v_data}"
    n_v, ps_n, pcf_n, peg_n, tr_n = con.execute(f"""
        SELECT count(*),
               count(CASE WHEN ps_ratio   IS NULL THEN 1 END),
               count(CASE WHEN pcf_ratio  IS NULL THEN 1 END),
               count(CASE WHEN peg_ratio  IS NULL THEN 1 END),
               count(CASE WHEN turnover_ratio IS NULL THEN 1 END)
        FROM read_parquet('{vpath}/**/*.parquet', hive_partitioning=true)
    """).fetchone()
    logger.info("  sv: %s rows, ps=%s pcf=%s peg=%s tr=%s nulls",
                f"{n_v:,}", f"{ps_n:,}", f"{pcf_n:,}", f"{peg_n:,}", f"{tr_n:,}")

    # Stage 2: stock_daily.turnover_rate ← daily_basic.turnover_rate_f
    staging_d = _staging("stock_daily", TMP)
    staging_d_data = f"{staging_d}/data"
    dpath = f"'{staging_d_data}'"

    logger.info("Computing stock_daily.turnover_rate...")
    con.execute(f"""
        COPY (
            SELECT
                cl.symbol, cl.date::DATE date,
                cl.open, cl.high, cl.low, cl.close, cl.pre_close,
                CASE WHEN cl.amplitude IS NULL AND cl.pre_close IS NOT NULL AND cl.pre_close != 0
                     THEN ROUND((cl.high - cl.low) / cl.pre_close * 100, 2)
                     ELSE cl.amplitude
                END AS amplitude,
                cl.volume, cl.amount,
                COALESCE(cl.turnover_rate, db.turnover_rate_f) AS turnover_rate,
                cl.adjust, cl._source
            FROM read_parquet('stock_daily/**/*.parquet', hive_partitioning=true, union_by_name=true) cl
            LEFT JOIN read_parquet('daily_basic/**/*.parquet', hive_partitioning=true, union_by_name=true) db
                ON LOWER(cl.symbol) = LOWER(db.symbol) AND cl.date = db.date
        ) TO {dpath} (FORMAT PARQUET, PARTITION_BY (date), OVERWRITE_OR_IGNORE);
    """)
    logger.info("  stock_daily done (%s)", _elapsed(t0))

    dp = f"{abspath}{staging_d_data}"
    n_d, tr_n = con.execute(f"""
        SELECT count(*), count(CASE WHEN turnover_rate IS NULL THEN 1 END)
        FROM read_parquet('{dp}/**/*.parquet', hive_partitioning=true)
    """).fetchone()
    logger.info("  sd: %s rows, turnover_rate=%s nulls", f"{n_d:,}", f"{tr_n:,}")

    # Stage 3: Swap
    logger.info("Swapping staging to production...")
    bk_v = Path(f"{MARKET}/stock_valuation_bak2")
    bk_d = Path(f"{MARKET}/stock_daily_bak2")
    if bk_v.exists():
        shutil.rmtree(bk_v)
    if bk_d.exists():
        shutil.rmtree(bk_d)

    Path(f"{MARKET}/stock_valuation").rename(bk_v)
    Path(f"{MARKET}/stock_daily").rename(bk_d)
    Path(staging_v_data).rename(f"{MARKET}/stock_valuation")
    Path(staging_d_data).rename(f"{MARKET}/stock_daily")
    shutil.rmtree(bk_v)
    shutil.rmtree(bk_d)

    logger.info("Swap done (%s)", _elapsed(t0))
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run()
