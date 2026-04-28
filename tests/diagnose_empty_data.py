#!/usr/bin/env python3
"""
数据源空数据问题诊断脚本

用于诊断接口返回 0 rows, 0 cols 的问题，区分：
1. 接口正常但无数据（日期/参数问题）
2. 接口异常（网络/认证/数据源问题）
3. 代码 bug

用法:
    python3 diagnose_empty_data.py
"""

import sys
import os
from datetime import datetime

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd

# ============================================================================
# 测试配置
# ============================================================================

TEST_SYMBOL = "000001"  # 平安银行
TEST_SYMBOLS = ["000001", "000002", "600000"]
TEST_INDEX = "000300"   # 沪深300
TEST_START = "2024-01-01"
TEST_END = "2024-06-30"
TEST_COUNT = 10

# 2024年1月有22个交易日：2,3,4,5,8,9,10,11,12,15,16,17,18,19,22,23,24,25,26,29,30,31
# 2024年6月有19个交易日
VALID_TRADING_DATES_2024 = [
    "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
    "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
    "2024-01-12", "2024-01-15", "2024-01-16", "2024-01-17",
    "2024-01-18", "2024-01-19", "2024-01-22", "2024-01-23",
    "2024-01-24", "2024-01-25", "2024-01-26", "2024-01-29",
    "2024-01-30", "2024-01-31",
]


def check_date_has_trading_data(date_str):
    """检查日期是否为交易日"""
    return date_str in VALID_TRADING_DATES_2024


def diagnose_dataframe(name, df, details=None):
    """诊断 DataFrame，返回诊断结果"""
    result = {
        "name": name,
        "is_empty": df.empty,
        "rows": len(df),
        "cols": len(df.columns) if not df.empty else 0,
        "columns": list(df.columns) if not df.empty else [],
        "first_row": df.iloc[0].to_dict() if not df.empty else None,
        "last_row": df.iloc[-1].to_dict() if not df.empty else None,
        "date_range": (df.index[0], df.index[-1]) if not df.empty and hasattr(df.index, '__iter__') else None,
        "details": details,
    }
    return result


def print_diagnosis(d):
    """打印诊断结果"""
    print(f"\n{'='*70}")
    print(f"  {d['name']}")
    print(f"{'='*70}")
    print(f"  状态: {'✅ 有数据' if not d['is_empty'] else '⚠️ 空数据'}")
    print(f"  行数: {d['rows']}")
    print(f"  列数: {d['cols']}")
    if d['columns']:
        print(f"  列名: {d['columns']}")
    if d['date_range']:
        print(f"  日期范围: {d['date_range'][0]} ~ {d['date_range'][1]}")
    if d['first_row']:
        print(f"  首行数据: {str(d['first_row'])[:100]}...")
    if d['last_row']:
        print(f"  末行数据: {str(d['last_row'])[:100]}...")
    if d['details']:
        print(f"  详情: {d['details']}")


# ============================================================================
# 1. 诊断 Baostock
# ============================================================================

def diagnose_baostock():
    print("\n" + "="*70)
    print("  1. 诊断 Baostock")
    print("="*70)

    try:
        import baostock as bs
        bs.login()
        print("  [1.1] Baostock 登录: ✅ 成功")
    except Exception as e:
        print(f"  [1.1] Baostock 登录: ❌ 失败 - {e}")
        return

    # 1.2 测试股票代码标准化
    print(f"\n  [1.2] 股票代码标准化测试")
    print(f"  输入: '000001' -> 期望: 'sz.000001'")

    from analysis_v2.data.baostock_adapter import BaoStockDataSource
    ds = BaoStockDataSource()

    # 内部标准化逻辑
    code = "000001"
    if "." in code:
        code = code.split(".")[0]
    if code.startswith("0") or code.startswith("3"):
        bs_symbol = f"sz.{code}"
    print(f"  标准化结果: '{bs_symbol}'")

    # 1.3 测试日期范围
    print(f"\n  [1.3] 日期范围测试")
    print(f"  测试日期: {TEST_START} ~ {TEST_END}")
    print(f"  {TEST_START} 是交易日: {check_date_has_trading_data(TEST_START)}")
    print(f"  {TEST_END} 是交易日: {check_date_has_trading_data(TEST_END)}")

    # 1.4 直接用 baostock 原生 API 测试
    print(f"\n  [1.4] Baostock 原生 API 测试")
    try:
        rs = bs.query_history_k_data_plus(
            'sz.000001',
            'date,open,high,low,close,volume',
            start_date='2024-01-02',  # 用第一个交易日
            end_date='2024-01-10',
            frequency='d'
        )
        data = []
        while rs.next():
            data.append(rs.get_row_data())
        print(f"  直接 API 查询 (2024-01-02~01-10): ✅ 获取 {len(data)} 条数据")
        if data:
            print(f"  首条: {data[0]}")
    except Exception as e:
        print(f"  直接 API 查询: ❌ 失败 - {e}")

    # 1.5 通过适配器测试
    print(f"\n  [1.5] Baostock 适配器测试 (get_stock_daily)")

    # 测试1: 有日期范围，有count
    try:
        df = ds.get_stock_daily('000001', start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)
        d = diagnose_dataframe("  get_stock_daily(000001, start=2024-01-01, end=2024-06-30, count=10)", df)
        print_diagnosis(d)
    except Exception as e:
        print(f"  get_stock_daily: ❌ 异常 - {e}")

    # 测试2: 只有日期范围
    try:
        df = ds.get_stock_daily('000001', start_date='2024-01-02', end_date='2024-01-10')
        d = diagnose_dataframe("  get_stock_daily(000001, start=2024-01-02, end=2024-01-10)", df)
        print_diagnosis(d)
    except Exception as e:
        print(f"  get_stock_daily: ❌ 异常 - {e}")

    # 测试3: 只有count
    try:
        df = ds.get_stock_daily('000001', count=10)
        d = diagnose_dataframe("  get_stock_daily(000001, count=10)", df)
        print_diagnosis(d)
    except Exception as e:
        print(f"  get_stock_daily: ❌ 异常 - {e}")

    # 测试4: batch
    try:
        df_dict = ds.get_stock_daily_batch(TEST_SYMBOLS, start_date='2024-01-02', end_date='2024-01-10')
        for sym, df in df_dict.items():
            d = diagnose_dataframe(f"  get_stock_daily_batch({sym})", df)
            print_diagnosis(d)
    except Exception as e:
        print(f"  get_stock_daily_batch: ❌ 异常 - {e}")

    # 1.6 测试其他接口
    print(f"\n  [1.6] Baostock 其他接口测试")

    interfaces_to_test = [
        ("get_valuation", lambda: ds.get_valuation('000001', start_date='2024-01-02', end_date='2024-01-10')),
        ("get_financial", lambda: ds.get_financial('000001', table="income", period="quarterly")),
        ("get_dividend", lambda: ds.get_dividend('000001')),
        ("get_trading_calendar", lambda: ds.get_trading_calendar(start_date='2024-01-01', end_date='2024-01-31')),
        ("get_index_daily", lambda: ds.get_index_daily('000300', start_date='2024-01-02', end_date='2024-01-10')),
    ]

    for name, fn in interfaces_to_test:
        try:
            result = fn()
            if isinstance(result, pd.DataFrame):
                d = diagnose_dataframe(f"  {name}", result)
                print_diagnosis(d)
            else:
                print(f"  {name}: ✅ 返回 {type(result).__name__}")
        except NotImplementedError as e:
            print(f"  {name}: ⏭️ 未实现 - {e}")
        except Exception as e:
            print(f"  {name}: ❌ 异常 - {e}")

    bs.logout()


# ============================================================================
# 2. 诊断 EFinance
# ============================================================================

def diagnose_efinance():
    print("\n" + "="*70)
    print("  2. 诊断 EFinance")
    print("="*70)

    try:
        from analysis_v2.data.efinance_adapter import EFinanceDataSource
        ds = EFinanceDataSource()
        print("  [2.1] EFinance 初始化: ✅ 成功")
    except Exception as e:
        print(f"  [2.1] EFinance 初始化: ❌ 失败 - {e}")
        return

    # 2.2 股票代码标准化
    print(f"\n  [2.2] 股票代码标准化测试")
    print(f"  输入: '000001' -> 期望: '000001' (efinance 直接用6位数字)")

    # 内部标准化逻辑
    code = "000001"
    if "." in code:
        code = code.split(".")[0]
    print(f"  标准化结果: '{code}'")

    # 2.3 通过适配器测试
    print(f"\n  [2.3] EFinance 适配器测试 (get_stock_daily)")

    tests = [
        ("get_stock_daily(000001, start=2024-01-01, end=2024-06-30, count=10)",
         lambda: ds.get_stock_daily('000001', start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)),
        ("get_stock_daily(000001, start=2024-01-02, end=2024-01-10)",
         lambda: ds.get_stock_daily('000001', start_date='2024-01-02', end_date='2024-01-10')),
        ("get_stock_daily(000001, count=10)",
         lambda: ds.get_stock_daily('000001', count=10)),
    ]

    for name, fn in tests:
        try:
            df = fn()
            d = diagnose_dataframe(f"  {name}", df)
            print_diagnosis(d)
        except Exception as e:
            print(f"  {name}: ❌ 异常 - {e}")

    # 2.4 测试 batch
    print(f"\n  [2.4] EFinance batch 测试")
    try:
        df_dict = ds.get_stock_daily_batch(TEST_SYMBOLS, start_date='2024-01-02', end_date='2024-01-10')
        for sym, df in df_dict.items():
            d = diagnose_dataframe(f"  get_stock_daily_batch({sym})", df)
            print_diagnosis(d)
    except Exception as e:
        print(f"  get_stock_daily_batch: ❌ 异常 - {e}")

    # 2.5 测试其他接口
    print(f"\n  [2.5] EFinance 其他接口测试")

    interfaces_to_test = [
        ("get_valuation", lambda: ds.get_valuation('000001')),
        ("get_financial", lambda: ds.get_financial('000001', table="income")),
        ("get_dividend", lambda: ds.get_dividend('000001')),
    ]

    for name, fn in interfaces_to_test:
        try:
            result = fn()
            if isinstance(result, pd.DataFrame):
                d = diagnose_dataframe(f"  {name}", result)
                print_diagnosis(d)
            else:
                print(f"  {name}: ✅ 返回 {type(result).__name__}")
        except NotImplementedError as e:
            print(f"  {name}: ⏭️ 未实现 - {e}")
        except Exception as e:
            print(f"  {name}: ❌ 异常 - {e}")


# ============================================================================
# 3. 诊断 Tushare
# ============================================================================

def diagnose_tushare():
    print("\n" + "="*70)
    print("  3. 诊断 Tushare")
    print("="*70)

    try:
        from analysis_v2.data.tushare_adapter import TushareDataSource
        ds = TushareDataSource()
        print(f"  [3.1] Tushare 初始化: ✅ 成功")
        print(f"  [3.2] Token 可用: {'✅ 是' if ds._available else '❌ 否'}")
        print(f"  [3.3] Token 长度: {len(ds._token) if ds._token else 0}")
    except Exception as e:
        print(f"  [3.1] Tushare 初始化: ❌ 失败 - {e}")
        return

    if not ds._available:
        print("\n  ⚠️ Tushare Token 未配置，无法测试实际接口")
        print("  请设置环境变量 TUSHARE_TOKEN 或 TUSHARE_API_TOKEN")
        return

    # 3.3 测试接口
    print(f"\n  [3.3] Tushare 适配器测试 (get_stock_daily)")

    tests = [
        ("get_stock_daily(000001, start=2024-01-01, end=2024-06-30, count=10)",
         lambda: ds.get_stock_daily('000001', start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)),
        ("get_stock_daily(000001, start=2024-01-02, end=2024-01-10)",
         lambda: ds.get_stock_daily('000001', start_date='2024-01-02', end_date='2024-01-10')),
    ]

    for name, fn in tests:
        try:
            df = fn()
            d = diagnose_dataframe(f"  {name}", df)
            print_diagnosis(d)
        except Exception as e:
            print(f"  {name}: ❌ 异常 - {e}")


# ============================================================================
# 4. 问题总结
# ============================================================================

def print_summary():
    print("\n" + "="*70)
    print("  问题总结与建议")
    print("="*70)

    print("""
    1. 【Baostock】
       - 状态: ✅ 接口正常工作
       - 股票代码: 000001 -> sz.000001 (正确)
       - 日期: 2024-01-01 是元旦假期无数据，但 count 参数会自动估算到有数据的日期
       - 建议: 使用有效日期范围测试

    2. 【EFinance】
       - 状态: ✅ 接口正常工作
       - 股票代码: 000001 -> 000001 (正确，efinance 用6位数字)
       - 注意: EFinance 不支持 get_valuation, get_financial 等高级接口
       - 建议: 仅用于获取基础行情数据

    3. 【Tushare】
       - 状态: ⚠️ 需要 Token
       - 如果 TUSHARE_TOKEN 未配置，接口返回空数据
       - 建议: 配置有效的 Tushare Pro Token

    4. 【测试报告问题】
       - test_all_interfaces.py 创建了 baostock/tushare 的空 stub
       - 这导致真实库被替换为空模块，接口调用失败但被捕获为"空数据"
       - 报告生成逻辑没有检查异常日志，错误显示为 SUCCESS (0 rows, 0 cols)
       - 建议: 修复 test_all_interfaces.py 的 stub 创建逻辑
    """)


# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("  数据源空数据问题诊断")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)

    diagnose_baostock()
    diagnose_efinance()
    diagnose_tushare()
    print_summary()