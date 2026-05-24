"""
因子读取例行脚本

演示从缓存读取因子数据、使用 FactorAPI 实时查询、以及批量读取的完整流程。

Usage:
    # 从缓存读取指定日期的因子
    python examples/read_factors.py --date 2026-04-25

    # 从缓存读取指定日期范围
    python examples/read_factors.py --start 2026-04-01 --end 2026-04-25

    # 列出所有可用因子
    python examples/read_factors.py --list

    # 通过 FactorAPI 实时查询
    python examples/read_factors.py --api --symbols 000001.SZ,000002.SZ

    # 读取单个因子
    python examples/read_factors.py --factor ma_5 --symbol 000001.SZ --end 2026-04-25

    # 作为模块使用
    from example.read_factors import (
        read_cached_factors,
        read_single_factor,
        read_factors_by_api,
        list_available_factors,
    )
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.factors.api.result import FactorResult

from analysis_v2.core.config import (
    FACTOR_CACHE_DIR,
    LOG_FORMAT,
    LOG_LEVEL,
)

logging.basicConfig(
    level=logging.DEBUG if LOG_LEVEL == "DEBUG" else logging.INFO,
    format=LOG_FORMAT,
)
logger = logging.getLogger("example.factor_reader")


def _init() -> None:
    """初始化数据源"""
    try:
        from analysis_v2.data.abstract_data_source import DataSourceContext
        from analysis_v2.data.router import AutoDataSource

        DataSourceContext.set_data_source(AutoDataSource())
        logger.info("Data source initialized")
    except Exception as e:
        logger.warning("Failed to init data source: %s", e)
        logger.warning("FactorAPI real-time queries may fail")


def list_available_factors(category: str | None = None) -> pd.DataFrame:
    """列出所有可用因子及其信息

    Args:
        category: 按类别筛选，如 "technical", "valuation", "barra"

    Returns:
        DataFrame，列：factor, factor_intro, category, category_intro
    """
    from analysis_v2.factors.api.core import FactorAPI

    api = FactorAPI()

    df = api.get_all_factors()
    if category and not df.empty:
        df = df[df["category"] == category]
        df = df.reset_index(drop=True)

    return df


def list_categories() -> list[str]:
    """列出所有因子类别"""
    from analysis_v2.factors import FactorRegistry

    return FactorRegistry.list_categories()


def read_cached_factors(
    date: str,
    symbols: list[str] | None = None,
    factors: list[str] | None = None,
) -> pd.DataFrame:
    """从缓存读取指定日期的因子数据

    Args:
        date: 日期 YYYY-MM-DD
        symbols: 筛选的股票列表，None 表示全部
        factors: 筛选的因子列表，None 表示全部

    Returns:
        DataFrame，至少包含 date, symbol 列以及因子列
    """
    from analysis_v2.core.cache import FactorStore

    store = FactorStore(FACTOR_CACHE_DIR)

    if not store.exists(date):
        logger.warning("No cached factors for date=%s", date)
        return pd.DataFrame()

    meta = store.read_meta(date)
    logger.info("Cache meta for %s: %s", date, meta)

    df = store.read(date, "factors", symbols=symbols, factors=factors)

    if df.empty:
        logger.warning("Empty result for date=%s", date)

    return df


def read_cached_range(
    start: str,
    end: str,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """从缓存读取日期范围内的因子数据

    Args:
        start: 起始日期 YYYY-MM-DD
        end: 结束日期 YYYY-MM-DD
        symbols: 筛选的股票列表

    Returns:
        DataFrame
    """
    from analysis_v2.core.cache import FactorStore

    store = FactorStore(FACTOR_CACHE_DIR)

    dates = store.list_dates()
    if not dates:
        logger.warning("No cached data available")
        return pd.DataFrame()

    available = [d for d in dates if start <= d <= end]
    logger.info("Available dates: %s", available)

    if not available:
        logger.warning("No data in range %s ~ %s", start, end)
        return pd.DataFrame()

    df = store.read_range(start, end, "factors", symbols=symbols)
    return df


def read_single_factor(
    factor_name: str,
    symbol: str,
    end_date: str | None = None,
    count: int = 100,
) -> pd.DataFrame:
    """读取单个因子的历史时序数据

    直接通过 FactorRegistry 计算，不经过缓存。

    Args:
        factor_name: 因子名称或别名
        symbol: 股票代码
        end_date: 截止日期，None 为今天
        count: 回溯天数

    Returns:
        DataFrame，index=日期，columns=因子值
    """
    from analysis_v2.factors import FactorRegistry

    _init()

    factor = FactorRegistry.get(factor_name)
    if factor is None:
        logger.error("Factor '%s' not found", factor_name)
        similar = [
            f for f in FactorRegistry.list_factors() if factor_name.lower() in f.lower()
        ]
        if similar:
            logger.info("Similar factors: %s", similar)
        return pd.DataFrame()

    logger.info(
        "Factor: %s | Category: %s | Description: %s",
        factor.name,
        factor.category,
        factor.description,
    )

    try:
        result = factor.compute(symbol=symbol, end_date=end_date, count=count)
    except Exception as e:
        logger.error("Compute failed: %s", e)
        return pd.DataFrame()

    if isinstance(result, pd.Series):
        result = result.to_frame(factor.name)

    if result.empty:
        logger.warning("Empty result for factor=%s symbol=%s", factor_name, symbol)

    return result


def read_factors_by_api(
    securities: list[str],
    factors: list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    count: int | None = None,
    winsorize: bool = False,
    standardize: bool = False,
) -> FactorResult:
    """通过 FactorAPI 批量查询因子

    这是最高层的 API，支持链式调用和后处理。

    Args:
        securities: 股票代码列表
        factors: 因子名称列表
        start_date: 起始日期
        end_date: 结束日期
        count: 回溯天数（与 start_date 二选一）
        winsorize: 是否去极值
        standardize: 是否标准化

    Returns:
        FactorResult 对象
    """
    from analysis_v2.factors import FactorAPI

    _init()

    api = FactorAPI()

    result = api.get_factors(
        securities=securities,
        factors=factors,
        start_date=start_date,
        end_date=end_date,
        count=count,
        winsorize=winsorize,
        standardize=standardize,
    )

    return result


def _format_result(result: Any) -> None:
    """格式化打印因子读取结果"""
    from analysis_v2.factors.api.result import FactorResult

    if isinstance(result, pd.DataFrame):
        if result.empty:
            print("No data")
            return
        print(f"\nShape: {result.shape}")
        print(f"Columns: {result.columns.tolist()}")
        print(result.head(20).to_string())
        return

    if isinstance(result, FactorResult):
        print("\n=== FactorResult ===")

        df_wide = result.to_wide()
        if not df_wide.empty:
            print(f"\nWide format ({df_wide.shape}):")
            print(df_wide.tail(10).to_string())

        df_long = result.to_long()
        if not df_long.empty:
            print(f"\nLong format ({df_long.shape}):")
            print(df_long.head(20).to_string())

        summary = result.summary()
        if summary is not None and not summary.empty:
            print(f"\nSummary ({summary.shape}):")
            print(summary.to_string())
        return

    if isinstance(result, pd.Series):
        print(result.tail(20).to_string())
        return

    print(result)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="因子读取例行脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python examples/read_factors.py --list
  python examples/read_factors.py --list --category technical
  python examples/read_factors.py --date 2026-04-25
  python examples/read_factors.py --date 2026-04-25 --symbols 000001.SZ,000002.SZ
  python examples/read_factors.py --start 2026-04-01 --end 2026-04-25
  python examples/read_factors.py --api --symbols 000001.SZ --factors ma_5,rsi_14 --end 2026-04-25
  python examples/read_factors.py --factor pe_ratio --symbol 000001.SZ --end 2026-04-25
  python examples/read_factors.py --factor ma_5 --symbol 000001.SZ --end 2026-04-25 --count 60
        """,
    )
    parser.add_argument("--date", type=str, help="读取缓存日期 YYYY-MM-DD")
    parser.add_argument("--start", type=str, help="日期范围起始 YYYY-MM-DD")
    parser.add_argument("--end", type=str, help="日期范围截止 YYYY-MM-DD")
    parser.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    parser.add_argument("--factors", type=str, help="因子名称，逗号分隔")
    parser.add_argument("--factor", type=str, help="单个因子名称")
    parser.add_argument("--symbol", type=str, help="单个股票代码")
    parser.add_argument("--count", type=int, default=100, help="回溯天数")
    parser.add_argument("--list", action="store_true", help="列出可用因子")
    parser.add_argument("--list-categories", action="store_true", help="列出因子类别")
    parser.add_argument("--category", type=str, help="按类别筛选因子")
    parser.add_argument("--api", action="store_true", help="使用 FactorAPI 实时查询")
    parser.add_argument("--winsorize", action="store_true", help="去极值")
    parser.add_argument("--standardize", action="store_true", help="标准化")
    parser.add_argument("--verbose", action="store_true", help="详细日志")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.list_categories:
        cats = list_categories()
        print(f"\nFactor categories ({len(cats)}):")
        for c in cats:
            from analysis_v2.factors import FactorRegistry

            n = len(FactorRegistry.list_factors(category=c))
            print(f"  {c}: {n} factors")
        return 0

    if args.list:
        df = list_available_factors(category=args.category)
        if df.empty:
            print("No factors found")
            return 0
        print(f"\nAvailable factors ({len(df)}):")
        print(df[["factor", "factor_intro", "category"]].to_string(index=False))
        return 0

    symbols = None
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]

    factors_list = None
    if args.factors:
        factors_list = [f.strip() for f in args.factors.split(",") if f.strip()]

    if args.factor and args.symbol:
        result = read_single_factor(
            factor_name=args.factor,
            symbol=args.symbol,
            end_date=args.end,
            count=args.count,
        )
        _format_result(result)
        return 0

    if args.api:
        if not symbols or not factors_list:
            print("--api requires --symbols and --factors")
            return 1
        result = read_factors_by_api(
            securities=symbols,
            factors=factors_list,
            start_date=args.start,
            end_date=args.end,
            count=args.count if not args.start else None,
            winsorize=args.winsorize,
            standardize=args.standardize,
        )
        _format_result(result)
        return 0

    if args.start and args.end:
        result = read_cached_range(args.start, args.end, symbols=symbols)
        _format_result(result)
        return 0

    if args.date:
        result = read_cached_factors(args.date, symbols=symbols, factors=factors_list)
        _format_result(result)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
