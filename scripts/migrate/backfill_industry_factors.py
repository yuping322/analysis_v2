"""补算 industry dummy 因子（factors_industry.parquet）。

问题：
  factors/2026/<date>/factors_industry.parquet 在 51 个日期完全缺失,
  另有 10 个日期行数仅 200~943 (不足 5500). 行业 dummy 因子只需要
  日历日 + symbol 集合, 不依赖行情回看。

方案：
  - 对每个目标日期, 从 market_data/daily/stock_daily/date=<date>/ 拿当日
    symbols 列表（5500+ 个，全市场）
  - 调用 IndustryDummyFactor.compute_batch() 一次性得到 (1, N) 的 dummy
    dataframe, 长格式后追加其他行业也可以快速生成
  - 合并所有 28 个行业为长格式 (symbol, date, industry_1, industry_2, ...)
  - 写到目标日期的 factors_industry.parquet, 不动 >5000 rows 的现有文件

Usage:
  uv run python3 scripts/migrate/backfill_industry_factors.py \\
      --start 2026-01-05 --end 2026-07-21 --min-rows 5000 [--dry-run]

  --dry-run       只列要补的日期, 不写文件
  --force         覆盖现有文件（默认只补缺失或小于 --min-rows 的）
  --only SMALL    只补 200~943 的小分区
  --only MISSING  只补完全缺失的
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

# 强制 stdout 不缓冲（background 用 nohup 时立即看到进度）
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.storage import StorageDataSource
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.industry import SHENWAN_L1_INDUSTRIES


def _list_market_symbols(date: str) -> list[str]:
    """从 stock_daily 分区读当日全市场 symbols 列表.

    兼容 dual-write 残留: 一个分区可能有多个 parquet 文件，合并所有文件的
    symbols 后去重（避免漏读 break-on-first 模式的 symbol 子集）。
    """
    base = Path(CACHE_DIR) / "market_data" / "daily" / "stock_daily" / f"date={date}"
    if not base.exists():
        return []
    syms: list[str] = []
    for fp in base.glob("*.parquet"):
        try:
            df = pd.read_parquet(fp, columns=["symbol"])
            syms.extend(df["symbol"].tolist())
        except Exception:
            # 单个 parquet 损坏不影响其他文件
            continue
    # 去重保序
    return list(dict.fromkeys(syms))


def _find_industry_factor_classes() -> list[tuple[str, str, object]]:
    """返回 [(industry_key, industry_name, factor_instance), ...]"""
    out = []
    for cn_name, key in SHENWAN_L1_INDUSTRIES.items():
        f = FactorRegistry.get(key)
        if f is None:
            continue
        out.append((key, cn_name, f))
    return out


def _compute_industry_panel(symbols: list[str], date: str) -> pd.DataFrame:
    """长格式 (symbol, date, <industry_key_1>, ..., <industry_key_N>)."""
    # 遍历每个行业 dummy 类，跑 compute_batch(price 1 row × N sym)
    cls_list = _find_industry_factor_classes()
    if not cls_list:
        return pd.DataFrame()

    # 长 df: symbol, date, industry_key, value
    pieces = []
    for key, _cn, f in cls_list:
        try:
            wide = f.compute_batch(symbols=symbols, end_date=date)
        except Exception as e:
            print(f"  WARN: {key} compute_batch fail: {type(e).__name__}: {e}")
            continue
        if wide is None or wide.empty:
            continue
        # wide 是 1 行 N 列; 转 long
        s = wide.iloc[0]
        long_df = pd.DataFrame({
            "symbol": s.index,
            "date": pd.Timestamp(date),
            "industry_key": key,
            "value": s.values,
        })
        pieces.append(long_df)

    if not pieces:
        return pd.DataFrame()

    long_all = pd.concat(pieces, ignore_index=True)
    # 透视回 wide: symbol × industry_key
    wide_out = long_all.pivot_table(
        index=["symbol", "date"], columns="industry_key", values="value"
    ).reset_index()
    wide_out.columns.name = None
    return wide_out


def _existing_rows(partition_dir: Path) -> int:
    f = partition_dir / "factors_industry.parquet"
    if not f.exists():
        return -1
    try:
        return pd.read_parquet(f, columns=["symbol"]).shape[0]
    except Exception:
        return -1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True, help="起始日期 YYYY-MM-DD")
    p.add_argument("--end", required=True, help="结束日期 YYYY-MM-DD")
    p.add_argument("--min-rows", type=int, default=5000,
                   help="行数 >= min-rows 视为正常，跳过；< min-rows 或缺失则补")
    p.add_argument("--force", action="store_true",
                   help="覆盖现有文件（默认只补缺失或 < min-rows）")
    p.add_argument("--dry-run", action="store_true",
                   help="只列待补日期，不写文件")
    p.add_argument("--only", choices=["SMALL", "MISSING"],
                   help="只补一类: SMALL (<min-rows) 或 MISSING (完全无文件)")
    args = p.parse_args()

    root = Path(CACHE_DIR) / "factors" / "2026"
    if not root.exists():
        print(f"ERROR: {root} not found", file=sys.stderr)
        return 1

    s_dt = pd.Timestamp(args.start)
    e_dt = pd.Timestamp(args.end)
    targets: list[tuple[str, str, int]] = []  # (date, reason, current_rows)
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        date_str = d.name
        try:
            dt = pd.Timestamp(date_str)
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        rows = _existing_rows(d)
        if rows < 0:
            reason = "MISSING"
        elif rows < args.min_rows:
            reason = f"SMALL({rows})"
        else:
            # 行数达标，除非显式 --force 否则跳过
            if not args.force:
                continue
            reason = f"FORCE({rows})"
        # --only 过滤是与 reason 一致的前缀判断
        if args.only == "SMALL" and not reason.startswith("SMALL"):
            continue
        if args.only == "MISSING" and reason != "MISSING":
            continue
        if args.only == "ALL_ZERO" and not reason.startswith("FORCE"):
            # ALL_ZERO: rows >= min-rows but banking column is all 0
            # only detectable when --force set; treat any FORCE'd LARGE rows as candidate
            continue
        if args.only == "ALL_ZERO" and not reason.startswith("FORCE"):
            # ALL_ZERO: rows >= min-rows but banking_nz=0; only detectable via --force
            # so ALL_ZERO filter accepts FORCE reasons but skips if rows<min_rows
            continue
        targets.append((date_str, reason, rows))

    if not targets:
        print(f"No targets in [{s_dt.date()} ~ {e_dt.date()}] (min_rows={args.min_rows})")
        return 0

    print(f"=== {len(targets)} 个目标日期 ===")
    for date, reason, _rows in targets:
        print(f"  {date}  {reason}")
    if args.dry_run:
        print("\n[dry-run] 不写文件")
        return 0

    # 设置 DataSourceContext
    DataSourceContext.set_data_source(StorageDataSource())

    t0 = time.time()
    n_ok = 0
    n_fail = 0
    for i, (date, _reason, _r) in enumerate(targets):
        syms = _list_market_symbols(date)
        if not syms:
            print(f"  {date} SKIP: no symbols in stock_daily")
            n_fail += 1
            continue
        try:
            wide = _compute_industry_panel(syms, date)
        except Exception as e:
            print(f"  {date} FAIL: {type(e).__name__}: {e}")
            n_fail += 1
            continue
        if wide.empty:
            print(f"  {date} FAIL: empty result")
            n_fail += 1
            continue

        out_dir = Path(CACHE_DIR) / "factors" / "2026" / date
        out_dir.mkdir(parents=True, exist_ok=True)
        out_fp = out_dir / "factors_industry.parquet"
        # 覆盖前一定备份（不管现有文件多大，先备份再覆盖）
        if out_fp.exists():
            backup = out_dir / "factors_industry.parquet.bak"
            if not backup.exists():
                import shutil  # noqa: PLC0415
                shutil.copy2(out_fp, backup)
        wide.to_parquet(out_fp, index=False)
        n_ok += 1
        elapsed = time.time() - t0
        print(f"  [{i+1}/{len(targets)}] {date}  rows={len(wide)}→{wide.shape[1]-2} industries  "
              f"elapsed={elapsed:.0f}s")

    print(f"\n=== DONE: {n_ok} ok, {n_fail} fail, {time.time() - t0:.0f}s ===")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
