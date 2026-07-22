"""Fast-path 修复 factors_talib: 直接使用 panel_utils.compute_talib_factors
   走 vectorized groupby 路径，弥补 factor_batch --skip-batch 慢路径
   漏掉的 symbol 及缺失日期。"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.factor_batch.panel_utils import compute_talib_factors  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger("fix_talib")


def load_panel(start_date: str, end_date: str, lookback_days: int = 260) -> pd.DataFrame:
    """读取行情并包含滚动指标所需的历史预热窗口。

    ``compute_talib_factors`` 按 symbol 做滚动计算；如果只读目标日期，
    MA/RSI/ATR 等指标在目标日会因为没有历史序列而全是 NaN。这里按自然日
    回溯，实际只保留 ``adjust=none`` 行情，随后由调用方过滤输出日期。
    """
    sd_dir = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
    cache: list[pd.DataFrame] = []
    target_start = pd.Timestamp(start_date)
    cur = target_start - pd.Timedelta(days=lookback_days)
    end = pd.Timestamp(end_date)
    while cur <= end:
        d_str = cur.strftime("%Y-%m-%d")
        p = sd_dir / f"date={d_str}" / "data.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df = df[df.adjust == "none"].copy()
            df["date"] = d_str
            cache.append(df)
        cur += pd.Timedelta(days=1)
    if not cache:
        return pd.DataFrame()
    panel = pd.concat(cache, ignore_index=True)
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


def compute_talib_per_date(
    panel: pd.DataFrame, start_date: str, end_date: str
) -> dict[str, pd.DataFrame]:
    """对整个 panel 算 talib，按 date 切分输出 dict。"""
    if panel.empty or len(panel) == 0:
        return {}
    result = compute_talib_factors(panel)
    if result.empty:
        return {}
    grouped: dict[str, pd.DataFrame] = {}
    for dt, sub in result.groupby("date"):
        if start_date <= str(dt) <= end_date:
            grouped[str(dt)] = sub.reset_index(drop=True)
    return grouped


def merge_with_existing(new_df: pd.DataFrame, existing_path: Path) -> pd.DataFrame:
    """合并新结果与已存在文件（取 syms 并集，新值优先）。"""
    if not existing_path.exists():
        return new_df
    existing = pd.read_parquet(existing_path)
    # 去重：existing 先，再合并 new（new 优先）
    merged = pd.concat([existing, new_df], ignore_index=True)
    merged = merged.drop_duplicates(subset=["symbol"], keep="last")
    return merged.reset_index(drop=True)


def write_talib(target_date: str, df: pd.DataFrame, factors_dir: Path) -> None:
    """写入 factors_talib.parquet，必要时 merge 现有。"""
    out_dir = factors_dir / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "factors_talib.parquet"
    final = merge_with_existing(df, out_path)
    final.to_parquet(out_path, index=False)
    log.info(
        "[OK] %s: wrote %d rows (%d cols)",
        target_date,
        len(final),
        len(final.columns),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=260,
        help="滚动指标历史预热窗口（自然日，默认 260）",
    )
    parser.add_argument(
        "--factors-dir",
        default=str(PROJECT_ROOT / "data_cache" / "factors"),
    )
    args = parser.parse_args()

    factors_dir = Path(args.factors_dir)
    log.info("Loading panel: %s -> %s", args.start_date, args.end_date)
    panel = load_panel(args.start_date, args.end_date, args.lookback_days)
    log.info(
        "Panel rows: %d, syms: %d, dates: %d",
        len(panel),
        panel.symbol.nunique(),
        panel.date.nunique(),
    )

    log.info("Running compute_talib_factors on full panel ...")
    by_date = compute_talib_per_date(panel, args.start_date, args.end_date)
    log.info("Got %d dates", len(by_date))

    for dt, sub in sorted(by_date.items()):
        write_talib(dt, sub, factors_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
