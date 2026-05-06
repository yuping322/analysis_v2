"""
用 lixinger 批量填充缺失表

使用方法:
    python scripts/data/run_lixinger_fill_missing.py

支持的表:
    block_trade        | 大宗交易          | per-symbol (ThreadPoolExecutor)
    ah_premium         | AH股溢价         | per-symbol
    equity_pledge      | 股权质押          | per-symbol
    restricted_release | 限售股解禁        | global
    shareholder_changes| 股东增减持        | per-symbol
    goodwill           | 商誉             | batch (100 stockCodes/call)
    top_shareholders   | 十大股东          | per-symbol
    institution_holdings| 机构持仓         | per-symbol
    st_history         | ST股票历史        | global
    concept_member     | 概念板块成分      | per-concept (reads from concept_list)
"""
import sys, os, time, logging, json
from pathlib import Path

PROJECT = str(Path(__file__).resolve().parents[2])
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("lixinger_fill")

# 设置 lixinger token
TOKEN = os.getenv("ANALYSIS_LIXINGER_TOKEN") or os.getenv("LIXINGER_TOKEN")
if not TOKEN:
    logger.error("请设置 LIXINGER_TOKEN 环境变量")
    sys.exit(1)

from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.lixinger_adapter import LixingerDataSource
from analysis_v2.data.router import AutoDataSource

# 强制使用 lixinger 作为数据源
lixinger_ds = LixingerDataSource()
if not lixinger_ds.is_available():
    logger.error("Lixinger token 无效，请检查环境变量")
    sys.exit(1)

DataSourceContext.set_data_source(lixinger_ds)
fetcher = DataFetcher()

with open("all_symbols.txt") as f:
    all_symbols = [line.strip() for line in f if line.strip()]
logger.info(f"Loaded {len(all_symbols)} symbols")

BATCH_SIZE = 500
TOTAL = len(all_symbols)


def fetch_per_symbol(table: str, method_name: str, symbols: list[str], desc: str):
    """per-symbol 分批获取"""
    logger.info(f"\n=== {desc} ({table}) ===")
    start = time.time()
    total_rows = 0
    for batch_idx in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[batch_idx:batch_idx + BATCH_SIZE]
        t0 = time.time()
        fetcher.fetch(symbols=batch, tables=[table], force=True)
        elapsed = time.time() - t0
        logger.info(f"  batch {batch_idx//BATCH_SIZE+1}/{(len(symbols)+BATCH_SIZE-1)//BATCH_SIZE}: {elapsed:.1f}s")
    logger.info(f"  {desc} done in {time.time()-start:.1f}s")


# ============================================================
# 1. block_trade — 大宗交易 (per-symbol)
# ============================================================
fetch_per_symbol("block_trade", "get_block_deal", all_symbols, "大宗交易")

# ============================================================
# 2. ah_premium — AH股溢价 (per-symbol)
# ============================================================
fetch_per_symbol("ah_premium", "get_ah_premium", all_symbols, "AH股溢价")

# ============================================================
# 3. equity_pledge — 股权质押 (per-symbol)
# ============================================================
fetch_per_symbol("equity_pledge", "get_equity_pledge", all_symbols, "股权质押")

# ============================================================
# 4. restricted_release — 限售股解禁 (global, 全量一次)
# ============================================================
logger.info("\n=== 限售股解禁 (restricted_release) ===")
t0 = time.time()
fetcher.fetch(tables=["restricted_release"], force=True)
logger.info(f"  done in {time.time()-t0:.1f}s")

# ============================================================
# 5. shareholder_changes — 股东增减持 (per-symbol)
# ============================================================
fetch_per_symbol("shareholder_changes", "get_shareholder_changes", all_symbols, "股东增减持")

# ============================================================
# 6. goodwill — 商誉 (BATCH: lixinger支持stockCodes数组)
# ============================================================
logger.info("\n=== 商誉 (goodwill) ===")
t0 = time.time()
# 用 fetcher 的 fetch 方法会逐symbol调用, 用lixinger的batch方法更快
# 直接调用 lixinger adapter 的批量版本
goodwill_batch_size = 100
total_rows = 0
for i in range(0, len(all_symbols), goodwill_batch_size):
    batch = all_symbols[i:i + goodwill_batch_size]
    try:
        raw = lixinger_ds.get_goodwill_data(batch)
        if raw is not None and not raw.empty:
            from analysis_v2.data_fetch.normalizers import DataNormalizer
            from analysis_v2.data_fetch.schemas import get_table_schema
            normalizer = DataNormalizer()
            df = normalizer.normalize("goodwill", raw)
            fetcher._upsert_write("goodwill", df)
            total_rows += len(df)
    except Exception as e:
        logger.warning(f"  goodwill batch {i//goodwill_batch_size+1} failed: {e}")
logger.info(f"  done in {time.time()-t0:.1f}s, stored {total_rows} rows")

# ============================================================
# 7. top_shareholders — 十大股东 (per-symbol)
# ============================================================
fetch_per_symbol("top_shareholders", "get_top_shareholders", all_symbols, "十大股东")

# ============================================================
# 8. institution_holdings — 机构持仓 (per-symbol)
# ============================================================
fetch_per_symbol("institution_holdings", "get_institution_holdings", all_symbols, "机构持仓")

# ============================================================
# 9. st_history — ST股票 (global)
# ============================================================
logger.info("\n=== ST股票 (st_history) ===")
t0 = time.time()
fetcher.fetch(tables=["st_history"], force=True)
logger.info(f"  done in {time.time()-t0:.1f}s")

# ============================================================
# 10. concept_member — 概念板块成分 (per concept)
# ============================================================
logger.info("\n=== 概念板块成分 (concept_member) ===")
t0 = time.time()
fetcher.fetch(tables=["concept_member"], force=True)
logger.info(f"  done in {time.time()-t0:.1f}s")

logger.info("\n=== ALL DONE ===")
