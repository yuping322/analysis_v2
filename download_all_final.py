"""最终修复批处理：下载所有之前缺失的表"""
import os
from datetime import datetime

from analysis_v2.core import config
config.DEFAULT_DATA_SOURCE = "tushare"

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("download_final")

from analysis_v2.data import _ensure_initialized, DataSourceContext
_ensure_initialized()

from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.core.schemas import list_tables, get_table_schema
from analysis_v2.core.config import ALL_SYMBOLS_FILE

def fetch_table(fetcher, table, symbols, start, end, workers=2):
    logger.info(">>> %s [%s ~ %s] symbols=%d workers=%d", table, start, end, len(symbols), workers)
    try:
        fetcher.fetch(symbols=symbols, start_date=start, end_date=end, tables=[table], force=True, max_workers=workers)
        return True
    except Exception as e:
        logger.error("!!! %s failed: %s", table, e)
        return False

def main():
    fetcher = DataFetcher()
    ds = DataSourceContext.get_data_source()
    logger.info("DataSource: %s", type(ds).__name__)
    today = datetime.now().strftime("%Y-%m-%d")

    if ALL_SYMBOLS_FILE.exists():
        symbols = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()]
    else:
        symbols = ["000001.SZ", "000002.SZ", "600000.SH"]

    logger.info("Symbols: %d", len(symbols))

    # ─── Batch 1: Weekly/Monthly Kline (per-symbol, fast via pro.weekly/monthly) ───
    logger.info("=" * 60)
    logger.info("Batch 1: Weekly/Monthly Kline")
    logger.info("=" * 60)
    for t in ("stock_weekly", "stock_monthly", "index_weekly", "index_monthly"):
        fetch_table(fetcher, t, symbols[:500], "2020-01-01", today, workers=2)

    # ─── Batch 2: adj_factor / daily_basic / index_weight (per-symbol) ───
    logger.info("=" * 60)
    logger.info("Batch 2: adj_factor / daily_basic / index_weight")
    logger.info("=" * 60)
    for t in ("adj_factor", "daily_basic"):
        fetch_table(fetcher, t, symbols[:500], "2020-01-01", today, workers=2)
    fetch_table(fetcher, "index_weight", symbols[:100], "2026-01-01", today, workers=1)

    # ─── Batch 3: limit_up_pool / limit_down_pool (date-based handlers fixed) ───
    logger.info("=" * 60)
    logger.info("Batch 3: limit_up_pool / limit_down_pool")
    logger.info("=" * 60)
    for t in ("limit_up_pool", "limit_down_pool"):
        fetch_table(fetcher, t, symbols, "2026-01-01", today, workers=1)

    # ─── Batch 4: call_auction (date+symbol) ───
    logger.info("=" * 60)
    logger.info("Batch 4: call_auction")
    logger.info("=" * 60)
    fetch_table(fetcher, "call_auction", symbols[:200], "2026-04-01", today, workers=1)

    # ─── Batch 5: etf/lof/convert_bond lists (fixed handlers) ───
    logger.info("=" * 60)
    logger.info("Batch 5: ETF/LOF/ConvertBond lists")
    logger.info("=" * 60)
    for t in ("etf_list", "lof_list", "convert_bond_list"):
        fetch_table(fetcher, t, symbols, today, today, workers=1)

    # ─── Batch 6: etf_hist / fund_nav / convert_bond_hist / fund_portfolio ───
    logger.info("=" * 60)
    logger.info("Batch 6: ETF/Fund/ConvertBond history (per-symbol, slow)")
    logger.info("=" * 60)
    small = symbols[:300]
    for t in ("etf_hist", "fund_nav", "convert_bond_hist", "fund_portfolio"):
        fetch_table(fetcher, t, small, "2024-01-01", today, workers=1)

    # ─── Batch 7: name_history (fixed normalizer) ───
    logger.info("=" * 60)
    logger.info("Batch 7: name_history")
    logger.info("=" * 60)
    fetch_table(fetcher, "name_history", symbols[:500], "2024-01-01", today, workers=2)

    # ─── Batch 8: audit_opinion / disclosure_date / dividend_plan / management_holdings / revenue_composition / share_structure ───
    logger.info("=" * 60)
    logger.info("Batch 8: Event/Corporate tables")
    logger.info("=" * 60)
    for t in ("audit_opinion", "disclosure_date", "dividend_plan",
              "management_holdings", "revenue_composition", "share_structure"):
        fetch_table(fetcher, t, symbols[:500], "2024-01-01", today, workers=2)

    # ─── Batch 9: block_deal_summary (now implemented) ───
    logger.info("=" * 60)
    logger.info("Batch 9: block_deal_summary")
    logger.info("=" * 60)
    fetch_table(fetcher, "block_deal_summary", symbols, "2026-04-01", today, workers=1)

    # ─── Batch 10: index_spot (now implemented) ───
    logger.info("=" * 60)
    logger.info("Batch 10: index_spot")
    logger.info("=" * 60)
    fetch_table(fetcher, "index_spot", symbols, today, today, workers=1)

    # ─── Batch 11: top10_float_shareholders ───
    logger.info("=" * 60)
    logger.info("Batch 11: top10_float_shareholders")
    logger.info("=" * 60)
    fetch_table(fetcher, "top10_float_shareholders", symbols[:500], "2024-01-01", today, workers=2)

    # ─── Batch 12: macro tables that may have API issues (try anyway) ───
    logger.info("=" * 60)
    logger.info("Batch 12: Macro tables")
    logger.info("=" * 60)
    for t in ("cpi_data", "ppi_data", "pmi_index", "gdp_data", "m2_supply",
              "foreign_trade", "social_financing", "shibor_rate",
              "gold_price", "crude_oil", "currency_exchange_rate", "macro_series"):
        fetch_table(fetcher, t, symbols, "2024-01-01", today, workers=1)

    logger.info("=" * 60)
    logger.info("=== ALL DONE ===")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
