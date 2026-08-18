#!/usr/bin/env python3
"""
Download full A-share stock daily data for 2014-2019 via Tencent API,
write to stock_daily Hive partition format (code.exchange), then
optionally run factor_batch per year and export to CSV.

Usage:
  python3 scripts/download_stock_10y.py                        # dry-run: show plan
  python3 scripts/download_stock_10y.py --download             # download stock data
  python3 scripts/download_stock_10y.py --download --workers 16
  python3 scripts/download_stock_10y.py --factors              # run factor_batch
  python3 scripts/download_stock_10y.py --all                  # full pipeline

Output:
  data_cache/market_data/daily/stock_daily/date=YYYY-MM-DD/data.parquet
  data_cache/factors/YYYY/ (from factor_batch)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd

# ── Config ──
STOCK_LIST_FILE = Path("data_cache/ml_data/factors/commercial_symbols.txt")
STOCK_DAILY_DIR = Path("data_cache/market_data/daily/stock_daily")
YEARS = list(range(2014, 2020))  # 2014-2019
ADJUST_TYPE = "hfq"  # backward-adjusted: positive prices, consistent returns
MAX_WORKERS = 16


def _to_code_dot_ex(sym: str) -> str:
    """Convert any symbol format to '000001.sz' / '600519.sh' format (matching post-2020 data)."""
    # Already correct: 000001.sz
    if type(sym) is str and len(sym.split(".")) == 2 and sym[0].isdigit():
        code, ex = sym.split(".")
        return f"{code.zfill(6)}.{ex.lower()}"
    # Already correct with uppercase: 000001.SZ
    if type(sym) is str and len(sym.split(".")) == 2:
        code, ex = sym.split(".")
        return f"{code.zfill(6)}.{ex.lower()}"
    # sz000001 or sh600519 format
    sym_str = str(sym).strip()
    if sym_str[:2].lower() in ("sz", "sh", "bj"):
        ex = sym_str[:2].lower()
        code = sym_str[2:].zfill(6)
        return f"{code}.{ex}"
    # Pure number: 000001
    if sym_str.isdigit():
        code = sym_str.zfill(6)
        ex = (
            "sz"
            if code.startswith(("0", "3"))
            else "sh"
            if code.startswith("6")
            else "bj"
        )
        return f"{code}.{ex}"
    return sym_str


def load_symbols() -> list[str]:
    """Load stock symbols from commercial_symbols.txt and normalize to code.ex format."""
    if not STOCK_LIST_FILE.exists():
        print(f"❌ {STOCK_LIST_FILE} not found")
        return []
    symbols = []
    for line in STOCK_LIST_FILE.read_text().strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        symbols.append(_to_code_dot_ex(line))
    return sorted(set(symbols))


def _tencent_symbol(sym: str) -> str:
    """Convert 000001.sz → sz000001 for Tencent API."""
    if "." in sym:
        code, ex = sym.split(".")
        return f"{ex.lower()}{code.zfill(6)}"
    return sym


def download_one_stock(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    """Download one stock's daily data for the given date range."""
    try:
        t10 = _tencent_symbol(symbol)
        df = ak.stock_zh_a_hist_tx(
            symbol=t10, start_date=start, end_date=end, adjust=ADJUST_TYPE
        )
        if df is None or df.empty:
            return None

        # Rename: amount from Tencent is actually volume in lots (手)
        df = df.rename(columns={"amount": "volume_lots"})
        df["symbol"] = symbol  # Already in 000001.sz format
        df["date"] = pd.to_datetime(df["date"])
        for c in ("open", "high", "low", "close"):
            df[c] = df[c].astype(float)

        # Sort by date for correct pre_close
        df = df.sort_values("date")

        # Volume: convert lots to shares
        df["volume"] = df["volume_lots"].fillna(0) * 100.0

        # Amount (monetary): volume * close
        df["amount"] = df["volume"] * df["close"]

        # Pre-close and derived fields
        df["pre_close"] = df["close"].shift(1)
        df["change"] = df["close"] - df["pre_close"]
        df["change_pct"] = np.where(
            df["pre_close"].notna() & (df["pre_close"] != 0),
            df["change"] / df["pre_close"],
            0.0,
        )
        df["amplitude"] = np.where(
            df["pre_close"].notna() & (df["pre_close"] != 0),
            (df["high"] - df["low"]) / df["pre_close"],
            0.0,
        )
        df["turnover_rate"] = 0.0
        df["adjust"] = ADJUST_TYPE
        df["_source"] = "tencent_api"

        cols = [
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "change",
            "change_pct",
            "amplitude",
            "volume",
            "amount",
            "turnover_rate",
            "adjust",
            "_source",
        ]
        # First row has NaN pre_close → fill
        result = df[cols].copy()
        result[["pre_close", "change", "change_pct", "amplitude"]] = result[
            ["pre_close", "change", "change_pct", "amplitude"]
        ].fillna(0.0)
        return result

    except Exception:
        return None


def write_to_partitions(df: pd.DataFrame):
    """Write stock data to Hive partition format with dedup by (symbol, date, adjust)."""
    if df is None or df.empty:
        return
    for (date_val), group_df in df.groupby(df["date"].dt.date):
        partition = f"date={date_val}"
        part_path = STOCK_DAILY_DIR / partition
        part_path.mkdir(parents=True, exist_ok=True)
        fp = part_path / "data.parquet"

        existing = pd.DataFrame()
        if fp.exists():
            try:
                existing = pd.read_parquet(fp)
                # Remove old-format duplicates for the same stock (000001.SZ → 000001.sz)
                existing = existing[
                    existing["symbol"].str.match(r"^\d{6}\.[a-z]{2}$", na=False)
                ]
            except Exception:
                pass

        merged = pd.concat([existing, group_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["symbol", "date", "adjust"])
        merged.to_parquet(fp, index=False)


def download_all(symbols: list[str], workers: int = MAX_WORKERS):
    """Download all stocks in parallel and write to partitions."""
    total = len(symbols)
    print(f"\n{'=' * 60}")
    print(f"  Downloading {total} stocks for {YEARS[0]}-{YEARS[-1]} via Tencent API")
    print(f"  Workers: {workers}, Adjust: {ADJUST_TYPE}")
    print(f"{'=' * 60}")

    start = f"{YEARS[0]}-01-01"
    end = f"{YEARS[-1]}-12-31"
    t0 = time.time()
    all_data: list[pd.DataFrame] = []
    ok = empty = err = 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_to_sym = {ex.submit(download_one_stock, s, start, end): s for s in symbols}
        for i, future in enumerate(as_completed(fut_to_sym)):
            sym = fut_to_sym[future]
            try:
                df = future.result()
                if df is not None and len(df) > 0:
                    all_data.append(df)
                    ok += 1
                else:
                    empty += 1
            except Exception:
                err += 1

            if (i + 1) % 100 == 0 or i == total - 1:
                pct = (i + 1) / total * 100
                print(
                    f"  [{i + 1}/{total}] {pct:.0f}% — {ok} OK, {empty} empty, {err} err — {time.time() - t0:.0f}s"
                )

    # ── Batch write: single-threaded, no race condition ──
    if all_data:
        print(
            f"  Merging {len(all_data)} stock results and writing to partitions...",
            flush=True,
        )
        combined = pd.concat(all_data, ignore_index=True)
        combined["date"] = pd.to_datetime(combined["date"])
        write_to_partitions(combined)

    elapsed = time.time() - t0
    print(
        f"\n  ✅ Done: {ok} OK, {empty} empty, {err} err in {elapsed:.0f}s ({elapsed / 60:.1f}min)"
    )
    return ok, empty, err


def check_status():
    """Check data coverage for target years."""
    from collections import Counter

    cnt = Counter()
    min_n, max_n = float("inf"), 0
    min_d, max_d = "", ""
    if not STOCK_DAILY_DIR.exists():
        return
    for part in sorted(STOCK_DAILY_DIR.iterdir()):
        if not part.name.startswith("date="):
            continue
        year = part.name[5:9]
        if int(year) not in YEARS:
            continue
        fp = part / "data.parquet"
        if fp.exists():
            try:
                df = pd.read_parquet(fp)
                n = len(df)
                cnt[year] += 1
                if n < min_n:
                    min_n, min_d = n, part.name[5:]
                if n > max_n:
                    max_n, max_d = n, part.name[5:]
            except Exception:
                pass
    tot = sum(cnt.values())
    print(f"  Trading days: {tot}")
    for y in sorted(cnt):
        print(f"    {y}: {cnt[y]} days")
    print(f"  Stocks/day: min={min_n} on {min_d}, max={max_n} on {max_d}")


def run_factor_batch():
    """Run factor_batch for each year sequentially."""
    print(f"\n{'=' * 60}\n  Running factor_batch for {YEARS}\n{'=' * 60}")
    for year in YEARS:
        test = STOCK_DAILY_DIR / f"date={year}-01-03"
        if not test.exists():
            print(f"  ⚠️ No data for {year}, skip")
            continue
        print(f"\n  --- {year} ---")
        t0 = time.time()
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "analysis_v2.factor_batch",
                "--start-date",
                f"{year}-01-03",
                "--end-date",
                f"{year}-12-29",
                "--pool",
                "HS300",
                "--workers",
                "4",
                "--chunk-days",
                "30",
            ],
            capture_output=True,
            text=True,
            timeout=7200,
        )
        print(
            f"  [{'OK' if r.returncode == 0 else 'FAIL'}] {year}: {time.time() - t0:.0f}s"
        )
        if r.returncode != 0:
            print(f"  stderr: {r.stderr[-300:]}")


def export_factors():
    """Export factor parquet → CSV for dim_alpha analysis."""
    print(f"\n{'=' * 60}\n  Exporting factors to CSV\n{'=' * 60}")
    for year in YEARS:
        src = Path(f"data_cache/factors/{year}")
        if not src.exists():
            continue
        out = Path(f"data_cache/ml_data/factors/{year}")
        out.mkdir(parents=True, exist_ok=True)
        for date_dir in sorted(src.iterdir()):
            fp = date_dir / "factors.parquet"
            if not fp.exists():
                continue
            try:
                d = pd.read_parquet(fp)
                if len(d) == 0:
                    continue
                ds = date_dir.name.split("=")[-1].replace("-", "")
                d.to_csv(out / f"factors_{ds}.csv", index=False)
            except Exception:
                pass
        nf = len(list(out.glob("*.csv")))
        print(f"  {year}: {nf} CSV -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--factors", action="store_true")
    p.add_argument("--export", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, default=MAX_WORKERS)
    p.add_argument(
        "--symbols", type=int, default=None, help="limit symbols (for testing)"
    )
    args = p.parse_args()

    if not any([args.download, args.factors, args.export, args.all, args.status]):
        symbols = load_symbols()
        print(f"\n{'=' * 60}")
        print("  10-Year Stock Data Pipeline Plan")
        print(f"{'=' * 60}")
        print(f"  Symbols: {len(symbols)} stocks")
        print(f"  Years: {YEARS}")
        est = len(symbols) // args.workers * 10 // 60
        print(f"  Est. download: ~{est} min at {args.workers} workers")
        check_status()
        return

    symbols = load_symbols()
    if args.symbols:
        symbols = symbols[: args.symbols]
        print(f"  🎯 Limit: {len(symbols)} symbols")

    if args.download or args.all:
        download_all(symbols, args.workers)
    if args.status or args.all:
        check_status()
    if args.factors or args.all:
        run_factor_batch()
    if args.export or args.all:
        export_factors()
    print("\n✅ Done")


if __name__ == "__main__":
    main()
