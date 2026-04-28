#!/usr/bin/env python3
"""数据源接口对比测试

测试各个数据源的接口字段、响应时间、数据差异
"""

import time
import json
from typing import Any, Dict, List

import pandas as pd

from analysis_v2.data import (
    AKShareDataSource,
    EastMoneyDataSource,
    BaoStockDataSource,
    TushareDataSource,
    EFinanceDataSource,
)
from analysis_v2.data.lixinger_adapter import LixingerDataSource

ADAPTERS = {
    "AKShare": AKShareDataSource(),
    "EastMoney": EastMoneyDataSource(),
    "BaoStock": BaoStockDataSource(),
    "Tushare": TushareDataSource(),
    "EFinance": EFinanceDataSource(),
    "Lixinger": LixingerDataSource(),
}

TEST_SYMBOL = "000001.XSHE"
TEST_COUNT = 10


def measure_time(func, *args, **kwargs):
    """测量函数执行时间"""
    start = time.time()
    try:
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        return result, elapsed, None
    except Exception as e:
        elapsed = time.time() - start
        return None, elapsed, str(e)


def get_df_info(df: pd.DataFrame) -> Dict[str, Any]:
    """获取DataFrame的基本信息"""
    if df is None or df.empty:
        return {"rows": 0, "cols": [], "dtypes": {}}

    return {
        "rows": len(df),
        "cols": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "first_row": df.iloc[0].to_dict() if len(df) > 0 else {},
        "last_row": df.iloc[-1].to_dict() if len(df) > 0 else {},
    }


def test_get_stock_daily():
    """测试日线行情接口"""
    print("\n" + "=" * 80)
    print("测试 get_stock_daily")
    print("=" * 80)

    results = {}
    for name, adapter in ADAPTERS.items():
        df, elapsed, error = measure_time(adapter.get_stock_daily, TEST_SYMBOL, count=TEST_COUNT)
        info = get_df_info(df)
        results[name] = {
            "elapsed": elapsed,
            "error": error,
            "rows": info["rows"],
            "cols": info["cols"],
            "dtypes": info["dtypes"],
            "sample": info.get("first_row", {}),
        }
        status = "OK" if error is None else f"ERROR: {error}"
        print(f"\n{name}: {status} ({elapsed:.3f}s)")
        if df is not None and not df.empty:
            print(f"  列: {list(df.columns)}")
            print(f"  行数: {len(df)}")
            print(f"  示例数据:\n{df.head(2)}")

    return results


def test_get_valuation():
    """测试估值接口"""
    print("\n" + "=" * 80)
    print("测试 get_valuation")
    print("=" * 80)

    results = {}
    for name, adapter in ADAPTERS.items():
        df, elapsed, error = measure_time(adapter.get_valuation, TEST_SYMBOL, count=TEST_COUNT)
        info = get_df_info(df)
        results[name] = {
            "elapsed": elapsed,
            "error": error,
            "rows": info["rows"],
            "cols": info["cols"],
            "dtypes": info["dtypes"],
            "sample": info.get("first_row", {}),
        }
        status = "OK" if error is None else f"ERROR: {error}"
        print(f"\n{name}: {status} ({elapsed:.3f}s)")
        if df is not None and not df.empty:
            print(f"  列: {list(df.columns)}")
            print(f"  行数: {len(df)}")
            print(f"  示例数据:\n{df.head(2)}")

    return results


def test_get_index_daily():
    """测试指数日线接口"""
    print("\n" + "=" * 80)
    print("测试 get_index_daily")
    print("=" * 80)

    results = {}
    for name, adapter in ADAPTERS.items():
        df, elapsed, error = measure_time(adapter.get_index_daily, "000001.XSHG", count=TEST_COUNT)
        info = get_df_info(df)
        results[name] = {
            "elapsed": elapsed,
            "error": error,
            "rows": info["rows"],
            "cols": info["cols"],
            "dtypes": info["dtypes"],
            "sample": info.get("first_row", {}),
        }
        status = "OK" if error is None else f"ERROR: {error}"
        print(f"\n{name}: {status} ({elapsed:.3f}s)")
        if df is not None and not df.empty:
            print(f"  列: {list(df.columns)}")
            print(f"  行数: {len(df)}")
            print(f"  示例数据:\n{df.head(2)}")

    return results


def test_get_trading_calendar():
    """测试交易日历接口"""
    print("\n" + "=" * 80)
    print("测试 get_trading_calendar")
    print("=" * 80)

    results = {}
    for name, adapter in ADAPTERS.items():
        result, elapsed, error = measure_time(adapter.get_trading_calendar, count=TEST_COUNT)
        if result is not None and hasattr(result, '__len__'):
            rows = len(result)
        else:
            rows = 0
        results[name] = {
            "elapsed": elapsed,
            "error": error,
            "rows": rows,
        }
        status = "OK" if error is None else f"ERROR: {error}"
        print(f"\n{name}: {status} ({elapsed:.3f}s)")
        if result is not None:
            print(f"  类型: {type(result)}")
            print(f"  数量: {rows}")
            print(f"  示例: {list(result[:3]) if hasattr(result, '__iter__') else result}")

    return results


def test_get_financial():
    """测试财务数据接口"""
    print("\n" + "=" * 80)
    print("测试 get_financial (income)")
    print("=" * 80)

    results = {}
    for name, adapter in ADAPTERS.items():
        df, elapsed, error = measure_time(
            adapter.get_financial, TEST_SYMBOL, "income", period="quarterly"
        )
        info = get_df_info(df)
        results[name] = {
            "elapsed": elapsed,
            "error": error,
            "rows": info["rows"],
            "cols": info["cols"],
            "dtypes": info["dtypes"],
            "sample": info.get("first_row", {}),
        }
        status = "OK" if error is None else f"ERROR: {error}"
        print(f"\n{name}: {status} ({elapsed:.3f}s)")
        if df is not None and not df.empty:
            print(f"  列: {list(df.columns)}")
            print(f"  行数: {len(df)}")
            print(f"  示例数据:\n{df.head(2)}")

    return results


def compare_columns(results: Dict[str, Dict]) -> Dict[str, List[str]]:
    """比较各数据源的列差异"""
    all_cols = set()
    for r in results.values():
        if "cols" in r:
            all_cols.update(r["cols"])

    comparison = {}
    for name, r in results.items():
        if "cols" in r:
            cols = set(r["cols"])
            comparison[name] = {
                "unique": list(cols - all_cols),
                "common": list(cols & all_cols),
                "missing": list(all_cols - cols),
            }

    return comparison


def main():
    print("数据源接口对比测试")
    print(f"测试股票: {TEST_SYMBOL}")
    print(f"获取数量: {TEST_COUNT}")

    all_results = {}

    all_results["get_stock_daily"] = test_get_stock_daily()
    all_results["get_valuation"] = test_get_valuation()
    all_results["get_index_daily"] = test_get_index_daily()
    all_results["get_trading_calendar"] = test_get_trading_calendar()
    all_results["get_financial"] = test_get_financial()

    print("\n" + "=" * 80)
    print("总结报告")
    print("=" * 80)

    for func_name, results in all_results.items():
        print(f"\n### {func_name} ###")

        elapsed_summary = []
        for name, r in results.items():
            if r["error"]:
                elapsed_summary.append(f"{name}: ERROR")
            else:
                elapsed_summary.append(f"{name}: {r['elapsed']:.3f}s ({r.get('rows', 0)}行)")

        print("响应时间:")
        for s in elapsed_summary:
            print(f"  - {s}")

        if "cols" in next(iter(results.values())):
            comparison = compare_columns(results)
            print("\n字段对比:")
            for name, comp in comparison.items():
                print(f"  {name}:")
                if comp["common"]:
                    print(f"    共同字段: {comp['common']}")
                if comp["unique"]:
                    print(f"    独有字段: {comp['unique']}")
                if comp["missing"]:
                    print(f"    缺失字段: {comp['missing']}")

    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)


if __name__ == "__main__":
    main()