"""回填 index_valuation.dividend_yield 列 (理杏仁 dyr.mcw 字段).

背景:
  历史上 index_valuation 表的 dividend_yield 列由
  ``data_download/compute_index_valuation.py::fetch_tushare_valuation`` 与
  ``compute_aggregation`` 写入, 这两条路径都把 dividend_yield 硬编码为 ``np.nan``
  (Tushare index_dailybasic 不返回 dv_ratio, 聚合路径未实现).
  导致 DivYieldPremiumFactor 等 etf_timing 因子 100% 空.

修复:
  1. ``data/lixinger_adapter.py::get_index_valuation`` 增加 dyr.mcw 字段拉取,
     rename 为 dividend_yield (raw 已是小数, 不再 /100).
  2. ``data/router.py`` 把 lixinger 提到 ``get_index_valuation`` 优先级首位.
  3. 本脚本调 ``DataFetcher.fetch(force=True)`` 强制重拉 2074 个分区,
     走新 lixinger 路径, 把 dividend_yield 列填上.

用法:
  uv run python3 scripts/data/backfill_index_valuation_dividend_yield.py \\
      --start 2018-01-02 --end 2026-07-08

  --dry-run              仅打印计划, 不写入
  --start / --end        指定日期区间 (YYYY-MM-DD), 必须已存在分区
  --workers              并发数 (默认 4, 理杏仁限流建议不超过 8)

退出码:
  0 = 成功
  1 = 参数错 / 无可用分区 / 理杏仁不可用
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.data_download import DataFetcher
from analysis_v2.data_download.config import INDEX_VALUATION_CODES

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_index_val_dy")

TABLE = "index_valuation"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, help="开始日期 YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="结束日期 YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=4, help="并发数 (默认 4)")
    parser.add_argument("--dry-run", action="store_true", help="仅打印计划, 不写入")
    args = parser.parse_args(argv)

    symbols = list(INDEX_VALUATION_CODES)
    logger.info(
        "准备重拉 %s: %d 个指数 × [%s ~ %s], force=True, workers=%d",
        TABLE,
        len(symbols),
        args.start,
        args.end,
        args.workers,
    )
    logger.info("指数列表: %s", symbols)

    if args.dry_run:
        logger.info("DRY-RUN: 不调用 fetcher.")
        return 0

    fetcher = DataFetcher()
    ok = fetcher.fetch(
        symbols=symbols,
        start_date=args.start,
        end_date=args.end,
        tables=[TABLE],
        force=True,
        max_workers=args.workers,
    )
    if not ok:
        logger.error("Fetch 返回失败")
        return 1

    logger.info("重拉完成. 验证 dividend_yield 列非空率...")
    from analysis_v2.factors.etf_timing._data_loader import load_index_valuation_panel

    df = load_index_valuation_panel(args.start, args.end)
    if df.empty:
        logger.error("加载验证失败: 空 DataFrame")
        return 1
    nn = df["dividend_yield"].notna().sum() if "dividend_yield" in df.columns else 0
    logger.info(
        "dividend_yield 非空: %d / %d (%.1f%%)",
        nn,
        len(df),
        100.0 * nn / max(len(df), 1),
    )
    return 0 if nn > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
