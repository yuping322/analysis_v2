"""
示例：调用 get_stock_daily 获取 A 股日线行情数据
"""

import logging

from analysis_v2.data import get_stock_daily

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> int:
    print("=" * 60)
    print("  get_stock_daily 示例")
    print("=" * 60)

    # 1. 单只股票，取最近 10 个交易日
    print("\n1. 单只股票 (000001.SZ)，最近 10 个交易日:")
    df = get_stock_daily("000001.SZ", count=10)
    print(df.to_string())

    # 2. 指定日期范围
    print("\n\n2. 指定日期范围 (000001.SZ, 2025-01-01 ~ 2025-01-15):")
    df2 = get_stock_daily("000001.SZ", start_date="2025-01-01", end_date="2025-01-15")
    if not df2.empty:
        print(df2.to_string())
    else:
        print("  无数据（可能非交易日）")

    # 3. 多只股票
    print("\n\n3. 多只股票 (000001.SZ, 000002.SZ)，最近 5 个交易日:")
    result = get_stock_daily(["000001.SZ", "000002.SZ"], count=5)
    for sym, df3 in result.items():
        print(f"\n  {sym}:")
        print(df3.to_string())

    print("\n" + "=" * 60)
    return 0


if __name__ == "__main__":
    main()
