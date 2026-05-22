"""补齐行情数据 - 使用 baostock 批量下载（推荐）"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── 1. 从已有数据中获取全部 symbol 列表 ──
ref = pd.read_parquet("data_cache/market_data/daily/stock_daily/date=2026-05-15/data.parquet")
all_symbols = sorted(ref["symbol"].unique())
logger.info("Total symbols: %d", len(all_symbols))

# 构建 symbol → code 映射 (000001.SZ → 000001)
code_set = set(s.split(".")[0] for s in all_symbols)
logger.info("Total codes: %d", len(code_set))

# ── 2. 逐日下载 ──
base = Path("data_cache/market_data/daily/stock_daily")
dates = ["2026-05-18", "2026-05-19", "2026-05-20", "2026-05-21", "2026-05-22"]

import baostock as bs
lg = bs.login()
assert lg.error_code == "0", f"login failed: {lg.error_msg}"
logger.info("baostock logged in")

try:
    for date_str in dates:
        part_dir = base / f"date={date_str}"
        parquet_path = part_dir / "data.parquet"
        if parquet_path.exists() and parquet_path.stat().st_size > 1000:
            logger.info("%s: skip", date_str)
            continue

        date_compact = date_str.replace("-", "")
        logger.info("Downloading %s via baostock...", date_str)
        t0 = time.time()

        all_rows = []
        codes_list = sorted(code_set)
        batch_size = 500
        for i in range(0, len(codes_list), batch_size):
            batch = codes_list[i:i + batch_size]
            for code in batch:
                try:
                    rs = bs.query_history_k_data_plus(
                        code=f"sz.{code}" if code.startswith("0") or code.startswith("3") else f"sh.{code}",
                        fields="date,open,high,low,close,preclose,volume,amount,pctChg",
                        start_date=date_compact,
                        end_date=date_compact,
                        frequency="d",
                        adjustflag="2",  # qfq
                    )
                    rows = []
                    while rs.next():
                        rows.append(rs.get_row_data())
                    if rows and rows[0][0] != "":
                        r = rows[0]
                        all_rows.append({
                            "symbol": f"{code}.{'SZ' if code.startswith(('0','3')) else 'SH'}",
                            "date": pd.Timestamp(date_str),
                            "open": float(r[1]) if r[1] else None,
                            "high": float(r[2]) if r[2] else None,
                            "low": float(r[3]) if r[3] else None,
                            "close": float(r[4]) if r[4] else None,
                            "pre_close": float(r[5]) if r[5] else None,
                            "volume": float(r[6]) if r[6] else None,
                            "amount": float(r[7]) if r[7] else None,
                            "pct_change": float(r[8]) if r[8] else None,
                            "adjust": "qfq",
                        })
                except Exception as e:
                    logger.debug("%s: %s", code, e)

            if (i // batch_size) % 2 == 0:
                logger.info("  progress: %d/%d codes, %d rows so far",
                          min(i + batch_size, len(codes_list)), len(codes_list), len(all_rows))

        if not all_rows:
            logger.warning("%s: no data", date_str)
            continue

        result = pd.DataFrame(all_rows)
        result["change"] = None
        result["pct_change"] = result.get("pct_change")
        keep = ["symbol", "date", "open", "high", "low", "close", "pre_close",
                "change", "pct_change", "volume", "amount", "adjust"]
        keep = [c for c in keep if c in result.columns]

        part_dir.mkdir(parents=True, exist_ok=True)
        result[keep].to_parquet(parquet_path, index=False)
        elapsed = time.time() - t0
        logger.info("%s: saved %d rows in %.1fs", date_str, len(result), elapsed)
finally:
    bs.logout()

logger.info("Done")
