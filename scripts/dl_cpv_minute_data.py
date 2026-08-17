#!/usr/bin/env python3
"""Download CSI 500 1-min bar data for CPV factor evaluation.

Source: akshare -> stock_zh_a_hist_min_em  Freq: 1min
Range: 2024-01-01 ~ 2025-12-31  Output: data_cache/cpv_minute/{symbol}.parquet
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = PROJECT_ROOT / "data_cache" / "cpv_minute"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("dl_cpv_minute")


def _normalize(symbol: str) -> str:
    s = str(symbol).strip()
    for sfx in (".SZ", ".SH", ".XSHE", ".XSHG", ".BJ"):
        if sfx in s:
            s = s[: s.index(sfx)]
    return s


def download_one_stock(
    code: str,
    period: str = "1",
    start: str = "20240101",
    end: str = "20251231",
    max_retries: int = 3,
) -> pd.DataFrame | None:
    """Download 1-min bar data via akshare, monthly chunks."""
    months = pd.date_range(start=start, end=end, freq="MS")
    if len(months) == 0:
        months = pd.DatetimeIndex([pd.Timestamp(start)])

    all_chunks = []
    for m in months:
        ms = m.strftime("%Y%m%d")
        me = (m + pd.DateOffset(months=1) - pd.DateOffset(days=1)).strftime("%Y%m%d")
        me = min(me, end)

        for attempt in range(max_retries):
            try:
                df = ak.stock_zh_a_hist_min_em(
                    symbol=code, period=period, start_date=ms, end_date=me, adjust=""
                )
                if df is not None and not df.empty:
                    all_chunks.append(df)
                break
            except Exception as e:
                wait = (attempt + 1) * 2
                if attempt < max_retries - 1:
                    time.sleep(wait)
                else:
                    logger.warning("%s chunk %s FAILED: %s", code, ms, e)
        time.sleep(0.3)

    if not all_chunks:
        return None

    df = pd.concat(all_chunks, ignore_index=True)
    # standardise column names
    cols_cn = df.columns.tolist()
    col_map = {}
    for c in cols_cn:
        cl = c.strip()
        if "\u65f6\u95f4" in cl:
            col_map[c] = "date"
        elif "\u5f00" in cl:
            col_map[c] = "open"
        elif "\u6536" in cl:
            col_map[c] = "close"
        elif "\u6700\u9ad8" in cl:
            col_map[c] = "high"
        elif "\u6700\u4f4e" in cl:
            col_map[c] = "low"
        elif "\u6210\u4ea4\u91cf" in cl:
            col_map[c] = "volume"
        elif "\u6210\u4ea4\u989d" in cl:
            col_map[c] = "amount"
    df = df.rename(columns=col_map)

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df.index = pd.DatetimeIndex(df.index)

    for col in ["open", "close", "high", "low", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = df["volume"] * 100
    suffix = ".SH" if code.startswith("6") else ".SZ"
    df["symbol"] = f"{code}{suffix}"
    return df


def get_csi500_symbols() -> list[str]:
    sys.path.insert(0, str(PROJECT_ROOT / "analysis_v2"))
    try:
        from analysis_v2.core.symbols import get_stock_pool

        syms = get_stock_pool("ZZ500")
        if syms:
            logger.info("Got %d CSI 500 constituents", len(syms))
            return syms
    except Exception as e:
        logger.warning("get_stock_pool failed: %s", e)

    logger.warning("Using fallback list (30 stocks)")
    return [
        "000009.SZ",
        "000021.SZ",
        "000050.SZ",
        "000062.SZ",
        "000100.SZ",
        "000155.SZ",
        "000400.SZ",
        "000401.SZ",
        "000423.SZ",
        "000425.SZ",
        "000513.SZ",
        "000528.SZ",
        "000537.SZ",
        "000538.SZ",
        "000547.SZ",
        "000550.SZ",
        "000559.SZ",
        "000563.SZ",
        "000581.SZ",
        "000591.SZ",
        "000598.SZ",
        "000600.SZ",
        "000617.SZ",
        "000623.SZ",
        "000625.SZ",
        "000627.SZ",
        "000629.SZ",
        "000630.SZ",
        "000636.SZ",
        "000650.SZ",
    ]


def main():
    parser = argparse.ArgumentParser(description="Download 1-min data for CPV eval")
    parser.add_argument("--pool", default="ZZ500")
    parser.add_argument("--freq", default="1min", choices=["1min", "5min", "15min"])
    parser.add_argument("--start", default="20240101")
    parser.add_argument("--end", default="20251231")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    DATA_CACHE.mkdir(parents=True, exist_ok=True)

    symbols = get_csi500_symbols() if args.pool == "ZZ500" else []
    if args.limit > 0:
        symbols = symbols[: args.limit]

    freq_map = {"1min": "1", "5min": "5", "15min": "15", "30min": "30", "60min": "60"}
    period = freq_map.get(args.freq, "1")

    todo = [s for s in symbols if not (DATA_CACHE / f"{s}.parquet").exists()]
    logger.info(
        "Total: %d, to download: %d, cached: %d",
        len(symbols),
        len(todo),
        len(symbols) - len(todo),
    )

    if not todo:
        logger.info("All symbols already cached.")
        return

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(
                download_one_stock, _normalize(s), period, args.start, args.end
            ): s
            for s in todo
        }
        with tqdm(total=len(futures), desc="Downloading", unit="stock") as pbar:
            for fut in as_completed(futures):
                sym = futures[fut]
                try:
                    df = fut.result()
                    if df is not None and not df.empty:
                        out_path = DATA_CACHE / f"{sym}.parquet"
                        df.to_parquet(out_path, compression="snappy")
                        ok += 1
                    else:
                        fail += 1
                        logger.warning("%s: EMPTY", sym)
                except Exception as e:
                    fail += 1
                    logger.error("%s: %s", sym, e)
                pbar.set_postfix({"ok": ok, "fail": fail})
                pbar.update(1)

    logger.info("Done: %d ok, %d failed", ok, fail)
    files = sorted(DATA_CACHE.glob("*.parquet"))
    logger.info("Cache dir: %s (%d files)", DATA_CACHE, len(files))


if __name__ == "__main__":
    main()
