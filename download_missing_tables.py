"""批量补充缺失数据（Tushare 数据源）"""
import os
import sys
import logging
from datetime import datetime

os.environ["ANALYSIS_DEFAULT_DATA_SOURCE"] = "tushare"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("download_missing")

from analysis_v2.data import _ensure_initialized
_ensure_initialized()

from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.core.schemas import get_table_schema
from analysis_v2.core.config import ALL_SYMBOLS_FILE

def fetch_table(fetcher, table, symbols, start, end, workers=4):
    logger.info("--- %s [%s ~ %s] ---", table, start, end)
    try:
        fetcher.fetch(
            symbols=symbols,
            start_date=start,
            end_date=end,
            tables=[table],
            force=True,
            max_workers=workers,
        )
        return True
    except Exception as e:
        logger.error("%s failed: %s", table, e)
        return False

def main():
    fetcher = DataFetcher()
    today = datetime.now().strftime("%Y-%m-%d")

    if ALL_SYMBOLS_FILE.exists():
        symbols = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()][:100]
    else:
        symbols = ["000001.SZ", "000002.SZ", "600000.SH"]

    logger.info("Symbols: %d", len(symbols))

    # ── 1. 非 per-symbol 日频表（一次调用，非常快）──
    fast_tables = [
        ("shibor_rate", "2020-01-01", today),
        ("gold_price", "2020-01-01", today),
        ("crude_oil", "2020-01-01", today),
        ("currency_exchange_rate", "2020-01-01", today),
        ("limit_stats", "2023-01-01", today),
    ]
    logger.info("=" * 60)
    logger.info("Phase 1: Fast daily tables (non-symbol)")
    logger.info("=" * 60)
    for table, start, end in fast_tables:
        fetch_table(fetcher, table, symbols, start, end, workers=1)

    # ── 2. 涨跌停池（按日期，不需要 symbol）──
    logger.info("=" * 60)
    logger.info("Phase 2: Limit up/down pool (by date)")
    logger.info("=" * 60)
    for table in ("limit_up_pool", "limit_down_pool", "limit_data"):
        fetch_table(fetcher, table, symbols, "2026-04-01", today, workers=2)

    # ── 3. 业绩预告/快报（per-symbol，但 fast）──
    logger.info("=" * 60)
    logger.info("Phase 3: Event tables")
    logger.info("=" * 60)
    for table in ("performance_forecast", "performance_express", "top10_float_shareholders"):
        fetch_table(fetcher, table, symbols, "2024-01-01", today, workers=4)

    # ── 4. ETF / 基金 / 可转债 → 列表获取 ──
    logger.info("=" * 60)
    logger.info("Phase 4: Fund/ETF/ConvertBond meta")
    logger.info("=" * 60)
    for table in ("etf_list", "lof_list", "convert_bond_list"):
        fetch_table(fetcher, table, symbols, today, today, workers=1)

    # ── 5. ETF/基金/可转债 历史数据（per-symbol）──
    logger.info("=" * 60)
    logger.info("Phase 5: Fund/ETF/ConvertBond history")
    logger.info("=" * 60)
    for table in ("etf_hist", "fund_nav", "convert_bond_hist", "fund_portfolio"):
        fetch_table(fetcher, table, symbols, "2024-01-01", today, workers=4)

    # ── 6. 更名历史 ──
    logger.info("=" * 60)
    logger.info("Phase 6: Name history")
    logger.info("=" * 60)
    fetch_table(fetcher, "name_history", symbols, "2023-01-01", today, workers=4)

    # ── 7. 集合竞价（per-symbol）──
    logger.info("=" * 60)
    logger.info("Phase 7: Call auction")
    logger.info("=" * 60)
    fetch_table(fetcher, "call_auction", symbols[:50], "2026-04-01", today, workers=4)

    # ── 8. 独立宏观（按日期的补充）──
    logger.info("=" * 60)
    logger.info("Phase 8: Macro indicators (tushare API may need permissions)")
    logger.info("=" * 60)
    for table in ("cpi_data", "ppi_data", "pmi_index", "gdp_data", "m2_supply",
                  "foreign_trade", "social_financing", "macro_series"):
        fetch_table(fetcher, table, symbols, "2024-01-01", today, workers=1)

    logger.info("=" * 60)
    logger.info("ALL DONE!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
