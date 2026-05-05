"""
快速下载历史日线数据 — 不合并，直接保存为独立文件
每只股票保存为 temp_dl/{symbol}.parquet，断点续传
"""
import sys, os, time, logging

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

OUTPUT_DIR = "data_cache/temp_dl"
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_fast")

with open("all_symbols.txt") as f:
    all_symbols = [line.strip() for line in f if line.strip()]
all_symbols = [s for s in all_symbols if not s.startswith("920")]
logger.info("Loaded %d symbols (filtered BJ 920xxx)", len(all_symbols))

# Monkey-patch: remove mootdx from priority
import analysis_v2.data.router as router
router._METHOD_PRIORITY["get_stock_daily"] = [
    s for s in router._METHOD_PRIORITY["get_stock_daily"] if s != "mootdx"
]

from analysis_v2.data_fetch.config import DEFAULT_ADJUST
from analysis_v2.data.router import init_auto_data_source
init_auto_data_source()
from analysis_v2.data.abstract_data_source import DataSourceContext
ds = DataSourceContext.get_data_source()

END = "2026-05-06"
total = len(all_symbols)
done = sum(1 for s in all_symbols if os.path.exists(os.path.join(OUTPUT_DIR, f"{s}.parquet")))
logger.info("Resume: %d/%d already done", done, total)

start_time = time.time()
succeeded = done

for i, sym in enumerate(all_symbols):
    out = os.path.join(OUTPUT_DIR, f"{sym}.parquet")
    if os.path.exists(out):
        continue
    try:
        df = ds.get_stock_daily(sym, end_date=END, count=3000, adjust=DEFAULT_ADJUST)
        if df is not None and not df.empty:
            df = df.reset_index()
            df["symbol"] = sym
            df.to_parquet(out, index=False)
            succeeded += 1
    except Exception:
        logger.debug("Failed: %s", sym)

    if (i + 1) % 200 == 0:
        elapsed = time.time() - start_time
        rate = (i + 1) / elapsed if elapsed > 0 else 0
        eta = (total - i - 1) / rate if rate > 0 else 0
        logger.info("Progress: %d/%d done (%d new), %.1f sym/s, ETA %.0f min",
                    i + 1, total, succeeded - done, rate, eta / 60)

elapsed = time.time() - start_time
logger.info("=== ALL DONE in %.1fs (%.1f min) ===", elapsed, elapsed / 60)
logger.info("Success: %d/%d symbols", succeeded, total)

failed = [s for s in all_symbols if not os.path.exists(os.path.join(OUTPUT_DIR, f"{s}.parquet"))]
if failed:
    logger.info("Failed (%d): %s", len(failed), " ".join(failed))
