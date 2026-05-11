"""
自定义因子示例

演示如何用函数方式定义因子、注册到 FactorRegistry、然后查询结果。

Usage:
    python example/custom_factor_example.py
"""

import logging
import sys

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("example.custom_factor")


# ── 步骤 1: 定义因子计算函数 ──────────────────────────────────────


def price_momentum(close: pd.Series, window: int = 10) -> pd.Series:
    """价格动量因子：当前价格相对于 N 日前的涨跌幅

    Args:
        close: 收盘价序列
        window: 回溯窗口

    Returns:
        动量值序列
    """
    return close / close.shift(window) - 1


def volume_ratio(volume: pd.Series, window: int = 5) -> pd.Series:
    """量比因子：当日成交量相对于 N 日均量的倍数

    Args:
        volume: 成交量序列
        window: 均量窗口

    Returns:
        量比值序列
    """
    avg_volume = volume.rolling(window=window).mean()
    return volume / avg_volume


def dual_momentum(close: pd.Series, short: int = 5, long: int = 20) -> pd.Series:
    """双均线动量因子：短期均线 - 长期均线

    Args:
        close: 收盘价序列
        short: 短期窗口
        long: 长期窗口

    Returns:
        均线差值序列
    """
    ma_short = close.rolling(window=short).mean()
    ma_long = close.rolling(window=long).mean()
    return ma_short - ma_long


# ── 步骤 2: 注册因子 ──────────────────────────────────────────────


def register_factors():
    """将自定义函数注册为因子"""
    from analysis_v2.factors import FactorRegistry

    FactorRegistry.register(
        "fengzhi_price_momentum_10",
        price_momentum,
        inputs=["close"],
        params={"window": 10},
        category="custom",
        description="10日价格动量因子",
    )
    logger.info("Registered: price_momentum_10")

    FactorRegistry.register(
        "volume_ratio_5",
        volume_ratio,
        inputs=["volume"],
        params={"window": 5},
        category="custom",
        description="5日量比因子",
    )
    logger.info("Registered: volume_ratio_5")

    FactorRegistry.register(
        "dual_momentum_5_20",
        dual_momentum,
        inputs=["close"],
        params={"short": 5, "long": 20},
        category="custom",
        description="5/20双均线动量因子",
    )
    logger.info("Registered: dual_momentum_5_20")


# ── 步骤 3: 查询因子结果 ──────────────────────────────────────────


def query_single_factor(factor_name: str, symbol: str, count: int = 30):
    """查询单个因子"""
    from analysis_v2.factors import FactorRegistry

    factor = FactorRegistry.get(factor_name)
    if factor is None:
        logger.error("Factor '%s' not found", factor_name)
        return None

    logger.info(
        "Computing factor: %s | symbol: %s | count: %d", factor_name, symbol, count
    )

    result = factor.compute(symbol=symbol, count=count)

    print(f"\n{'=' * 60}")
    print(f"Factor: {factor_name}")
    print(f"Category: {factor.category}")
    print(f"Description: {factor.description}")
    print(f"{'=' * 60}")
    print(f"\nLast 10 values:\n{result.tail(10)}")
    print(f"\nStatistics:\n{result.describe()}")

    return result


def query_multiple_factors(symbols: list, factors: list, count: int = 30):
    """通过 FactorAPI 批量查询多个因子"""
    from analysis_v2.factors import FactorAPI

    api = FactorAPI()

    result = api.get_factors(
        securities=symbols,
        factors=factors,
        count=count,
    )

    print(f"\n{'=' * 60}")
    print("Batch Query Result")
    print(f"{'=' * 60}")

    df_wide = result.to_wide()
    if not df_wide.empty:
        print(f"\nWide format (last 5 rows):\n{df_wide.tail()}")

    summary = result.summary()
    if summary is not None and not summary.empty:
        print(f"\nSummary:\n{summary}")

    return result


def list_custom_factors():
    """列出所有自定义因子"""
    from analysis_v2.factors import FactorRegistry

    custom_factors = FactorRegistry.list_factors(category="custom")
    print(f"\nCustom factors ({len(custom_factors)}):")
    for name in custom_factors:
        factor = FactorRegistry.get(name)
        print(f"  - {name}: {factor.description}")


# ── 主流程 ─────────────────────────────────────────────────────────


def main() -> int:
    # 注册自定义因子（数据源在导入 analysis_v2.data 时自动初始化）
    register_factors()

    # 列出自定义因子
    list_custom_factors()

    # 查询单个因子
    query_single_factor("fengzhi_price_momentum_10", "000001.SZ", count=30)

    # 查询另一个因子
    query_single_factor("volume_ratio_5", "000001.SZ", count=30)

    # 批量查询
    try:
        query_multiple_factors(
            symbols=["000001.SZ", "000002.SZ"],
            factors=[
                "fengzhi_price_momentum_10",
                "volume_ratio_5",
                "dual_momentum_5_20",
            ],
            count=30,
        )
    except Exception as e:
        logger.warning("批量查询失败 (数据问题): %s", e)

    return 0


if __name__ == "__main__":
    sys.exit(main())
