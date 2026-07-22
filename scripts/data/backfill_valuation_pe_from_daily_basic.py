"""从 daily_basic 直接 join 回填 stock_valuation 的 pe_ttm / pb / ps_ttm / turnover_rate。

为何存在
--------
tushare_adapter.get_valuation() 早期版本对 pe_ttm 等字段只写列名不写值（"列名注册但值未填"）。
历史区段 stock_valuation 全部 NaN；daily_basic 同期字段 100% 覆盖。
直接从本地 daily_basic join 即可修复，无需网络/Token。

用法:
    uv run python3 scripts/data/backfill_valuation_pe_from_daily_basic.py \
        --start 2018-01-02 --end 2026-07-22 --workers 8
"""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from analysis_v2.core.config import MARKET_DATA_DIR  # noqa: E402
from analysis_v2.core.schemas import TABLES  # noqa: E402
from analysis_v2.core.store.manager import StoreManager  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("backfill_val_pe")

TABLE_VAL = "stock_valuation"
# 从 daily_basic 派生到 stock_valuation 的列映射
COL_MAP = {
    "pe_ttm": "pe_ttm",                  # daily_basic.pe_ttm → stock_valuation.pe_ttm
    "turnover_rate": "turnover_ratio",   # daily_basic.turnover_rate → stock_valuation.turnover_ratio
}

VAL_DIR = ROOT / "data_cache" / "market_data" / "daily" / "stock_valuation"
BASIC_DIR = ROOT / "data_cache" / "market_data" / "daily" / "daily_basic"


def _read_partition(directory: Path, columns: list[str]) -> pd.DataFrame:
    """读一个 date=<date> 分区的 parquet，列裁剪。"""
    import duckdb
    files = sorted(directory.glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=columns)
    pattern = ",".join(f"'{f}'" for f in files)
    cols_csv = ", ".join(f'"{c}"' for c in columns)
    try:
        return duckdb.sql(
            f"SELECT {cols_csv} FROM read_parquet([{pattern}])"
        ).df()
    except Exception:
        # 某些列在某些文件不存在，duckdb 会抛；fallback 到全列读
        return duckdb.sql(
            f"SELECT * FROM read_parquet([{pattern}])"
        ).df()


def backfill_one_date(date: str, manager: StoreManager) -> tuple[int, dict[str, int]]:
    """单日：读 stock_valuation + daily_basic，按 (symbol, date) join，仅在 val 缺值时填补。

    Returns (rows_total, {dst_col: n_filled}).
    """
    val_dir = VAL_DIR / f"date={date}"
    basic_dir = BASIC_DIR / f"date={date}"
    if not val_dir.exists() or not basic_dir.exists():
        return 0, {}

    val_cols = ["symbol", "date"] + list({c for c in COL_MAP.keys()} | set(COL_MAP.values()))
    val = _read_partition(val_dir, val_cols)
    if val.empty:
        return 0, {}

    basic_cols = ["symbol", "date"] + list(COL_MAP.keys())
    basic = _read_partition(basic_dir, basic_cols)
    if basic.empty:
        return len(val), {}

    val["date"] = pd.to_datetime(val["date"]).dt.strftime("%Y-%m-%d")
    basic["date"] = pd.to_datetime(basic["date"]).dt.strftime("%Y-%m-%d")

    # basic 可能同日同 symbol 重复（早段），按 first 去重
    basic = basic.drop_duplicates(subset=["symbol", "date"], keep="first")

    merged = val.merge(
        basic,
        on=["symbol", "date"],
        how="left",
        suffixes=("", "_basic"),
    )

    filled: dict[str, int] = {}
    for src_col, dst_col in COL_MAP.items():
        basic_col = f"{src_col}_basic"
        if basic_col not in merged.columns or dst_col not in merged.columns:
            continue
        # 仅当 val 的 dst_col 是 NaN 时填补，避免覆盖已有值
        mask = merged[dst_col].isna() & merged[basic_col].notna()
        if mask.any():
            merged.loc[mask, dst_col] = merged.loc[mask, basic_col]
            filled[dst_col] = int(mask.sum())
        if basic_col != dst_col and basic_col in merged.columns:
            merged = merged.drop(columns=[basic_col])

    if filled:
        merged["date"] = pd.to_datetime(merged["date"])
        manager.upsert_write(TABLE_VAL, merged, partition_value=date)

    return len(val), filled


def main() -> int:
    parser = argparse.ArgumentParser(description="backfill pe_ttm/turnover_ratio from daily_basic")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        days = pd.date_range(args.start, args.end, freq="D").strftime("%Y-%m-%d").tolist()
        days = [d for d in days if (VAL_DIR / f"date={d}").exists() and (BASIC_DIR / f"date={d}").exists()]
        log.info("--dry-run: would process %d dates [%s..%s]", len(days), days[0] if days else "-", days[-1] if days else "-")
        return 0

    manager = StoreManager(str(MARKET_DATA_DIR), table_registry=TABLES)

    days = pd.date_range(args.start, args.end, freq="D").strftime("%Y-%m-%d").tolist()
    days = [
        d for d in days
        if (VAL_DIR / f"date={d}").exists() and (BASIC_DIR / f"date={d}").exists()
    ]
    log.info("backfill %d days [%s..%s]", len(days), days[0] if days else "-", days[-1] if days else "-")

    if args.dry_run:
        log.info("--dry-run: would process %d dates", len(days))
        return 0

    total_rows = 0
    total_filled = {k: 0 for k in COL_MAP.values()}
    if args.workers == 1:
        for i, d in enumerate(days, 1):
            rows, filled = backfill_one_date(d, manager)
            total_rows += rows
            for k, v in filled.items():
                total_filled[k] += v
            if filled or i % 50 == 0 or i == len(days):
                log.info("[%d/%d] %s filled=%s", i, len(days), d, filled)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(backfill_one_date, d, manager): d for d in days}
            for n, fut in enumerate(as_completed(futs), 1):
                d = futs[fut]
                rows, filled = fut.result()
                total_rows += rows
                for k, v in filled.items():
                    total_filled[k] += v
                if n % 50 == 0 or filled:
                    log.info("[%d/%d] %s filled=%s", n, len(days), d, filled)

    log.info("DONE: rows=%d, filled=%s", total_rows, total_filled)
    return 0


if __name__ == "__main__":
    sys.exit(main())
