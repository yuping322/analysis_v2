"""从 consolidated_v3 + stock_valuation + daily_basic + industry 重建 factors_all。

factors_all 是 dim_score_cache 等下游唯一期望的输入路径
（data_cache/ml_data/factors_all/{year}/factors_{YYYYMMDD}.parquet）。

consolidated_v3 只有 ~451 列（来自 factors/{date}/*.parquet 合并）。
factors_all 历史上有 ~1097 列（含 raw_daily/prod/alpha101/yoy 等手工拼装的因子组）。

本脚本不重跑 factor-batch（避免 30+ 分钟开销），只补齐 dim build 必需的列：
  - 防御底仓：pe/pb/ps/pcf/peg/market_cap/circulating_market_cap/total_shares/circulating_shares/turnover_ratio/dv_ratio/dv_ttm
  - 短线题材：turnover_rate/volume_ratio/pe_ttm/pb_ttm/ps_ttm/free_share
  - 行业 dummy：~30 个申万一级行业列（来自 industry 表）

输出路径：data_cache/ml_data/factors_all/{year}/factors_{YYYYMMDD}.parquet
格式：symbol, date 主键 + 因子列

用法:
    uv run python3 scripts/data/build_factors_all_v2.py --dry-run
    uv run python3 scripts/data/build_factors_all_v2.py --start 2026-07-04 --end 2026-07-21
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("build_factors_all_v2")

ROOT = Path("data_cache")
V3_DIR = ROOT / "factors" / "consolidated_v3"
OUT_DIR = ROOT / "ml_data" / "factors_all"


def _read_partition(
    table_dir: Path, date_str: str, cols: list[str] | None = None
) -> pd.DataFrame:
    """读 parquet 分区, 保证有 date 列。

    stock_valuation 的 parquet 没有 date 列 (Tushare 接口只回 pub_date,
    早期 backfill 没存), 需要 fallback:
      1. 文件含 date 列 -> 直接用
      2. 文件含 pub_date 列 -> 用 pub_date
      3. 都没有 -> 用 partition 目录名
    """
    p = table_dir / f"date={date_str}" / "data.parquet"
    if not p.exists():
        return pd.DataFrame()
    try:
        import pyarrow.parquet as pq

        schema_names = pq.read_schema(p).names
    except Exception:
        return pd.DataFrame()
    load_cols = set(cols or [])
    # 兜底1: date 字段 (Tushare 接口只回 pub_date / 早期 backfill 缺失)
    if "date" in load_cols and "date" not in schema_names:
        load_cols.discard("date")
        if "pub_date" in schema_names:
            load_cols.add("pub_date")
    # 兜底2: 过滤掉 schema 里不存在的列 (pd.read_parquet 会报 ArrowInvalid)
    load_cols = load_cols & set(schema_names)
    if "symbol" in (cols or []) and "symbol" not in load_cols:
        load_cols.add("symbol")
    try:
        df = pd.read_parquet(p, columns=list(load_cols))
    except Exception:
        return pd.DataFrame()
    if "date" in df.columns and df["date"].notna().any():
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    elif "pub_date" in df.columns and df["pub_date"].notna().any():
        df["date"] = pd.to_datetime(df["pub_date"]).dt.strftime("%Y-%m-%d")
    else:
        # 兜底: 用 partition 目录名 (stock_valuation 早期 backfill 无日期字段时)
        df["date"] = date_str
    return df


def build_one_date(date_str: str, dry_run: bool) -> Path | None:
    """重建单个日期的 factors_all，返回输出路径。"""
    year = date_str[:4]
    src = V3_DIR / year / f"factors_{date_str.replace('-', '')}.parquet"
    if not src.exists():
        logger.warning("missing consolidated_v3 %s", src)
        return None

    base = pd.read_parquet(src)
    if "date" in base.columns:
        base["date"] = pd.to_datetime(base["date"]).dt.strftime("%Y-%m-%d")

    # 1. 合并 stock_valuation
    val = _read_partition(
        ROOT / "market_data" / "daily" / "stock_valuation",
        date_str,
        cols=[
            "symbol",
            "date",
            "pe_ratio",
            "pb_ratio",
            "ps_ratio",
            "pcf_ratio",
            "peg_ratio",
            "market_cap",
            "circulating_market_cap",
            "total_shares",
            "circulating_shares",
            "turnover_ratio",
            "dv_ratio",
            "dv_ttm",
        ],
    )
    if not val.empty and "symbol" in val.columns:
        # 删除 base 中已有的 valuation 列（避免冲突）
        for c in [
            "pe_ratio",
            "pb_ratio",
            "ps_ratio",
            "pcf_ratio",
            "peg_ratio",
            "market_cap",
            "circulating_market_cap",
            "total_shares",
            "circulating_shares",
            "turnover_ratio",
            "dv_ratio",
            "dv_ttm",
        ]:
            if c in base.columns:
                base = base.drop(columns=[c])
        base = base.merge(val, on=["symbol", "date"], how="left")
        logger.info("  merged stock_valuation: +%d cols", len(val.columns) - 2)

    # 2. 合并 daily_basic
    db = _read_partition(
        ROOT / "market_data" / "daily" / "daily_basic",
        date_str,
        cols=[
            "symbol",
            "date",
            "turnover_rate",
            "volume_ratio",
            "pe",
            "pe_ttm",
            "pb",
            "ps",
            "ps_ttm",
            "dv_ttm",
            "total_share",
            "free_share",
            "total_mv",
            "circ_mv",
        ],
    )
    if not db.empty and "symbol" in db.columns:
        for c in [
            "turnover_rate",
            "volume_ratio",
            "pe_ttm",
            "pb",
            "ps",
            "ps_ttm",
            "total_share",
            "free_share",
            "total_mv",
            "circ_mv",
        ]:
            if c in base.columns:
                base = base.drop(columns=[c])
        base = base.merge(db, on=["symbol", "date"], how="left")
        logger.info("  merged daily_basic: +%d cols", len(db.columns) - 2)

    # 3. industry dummy 已在 consolidated_v3 里 (raw_industry_industry 等), 跳过

    out_dir = OUT_DIR / year
    out_path = out_dir / f"factors_{date_str.replace('-', '')}.parquet"

    if dry_run:
        logger.info("DRY: %s shape=%s", out_path.name, base.shape)
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    base.to_parquet(out_path, index=False)
    logger.info("  wrote %s shape=%s", out_path, base.shape)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", required=True, help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="结束日期 YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.start > args.end:
        print("Error: --start > --end")
        return 1

    dates = []
    for src in sorted((V3_DIR / args.start[:4]).glob("factors_*.parquet")):
        ds = src.stem.replace("factors_", "")
        ds_fmt = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
        if args.start <= ds_fmt <= args.end:
            dates.append(ds_fmt)

    if not dates:
        print(f"Error: no consolidated_v3 in [{args.start}, {args.end}]")
        return 1
    print(f"Found {len(dates)} dates: {dates[0]} ~ {dates[-1]}")

    n_ok = 0
    for d in dates:
        try:
            p = build_one_date(d, args.dry_run)
            if p is not None:
                n_ok += 1
        except Exception as e:
            logger.error("failed %s: %s", d, e)

    print(f"\nDone. {n_ok}/{len(dates)} dates written to {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
