"""数据源测试脚本 - 测试各数据源的代表性接口"""

import sys
import time
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class TestResult:
    source: str
    method: str
    success: bool
    data_shape: Optional[str]
    error: Optional[str]
    time_ms: float
    score: int  # 0-10

def test_method(ds, source_name: str, method_name: str, method_call, expected_cols: list = None) -> TestResult:
    """测试单个方法"""
    start = time.time()
    try:
        result = method_call()
        elapsed = (time.time() - start) * 1000

        if result is None or (hasattr(result, 'empty') and result.empty):
            return TestResult(source_name, method_name, False, None, "Empty result", elapsed, 0)

        shape = f"{len(result)} rows x {len(result.columns)} cols"
        return TestResult(source_name, method_name, True, shape, None, elapsed, 8)
    except Exception as e:
        elapsed = (time.time() - start) * 1000
        return TestResult(source_name, method_name, False, None, str(e)[:100], elapsed, 0)

def get_test_methods(source_name: str, ds):
    """获取各数据源的测试方法"""
    test_stock = "000001"
    test_index = "000300"

    if source_name == "AKShare":
        return [
            ("get_stock_daily", lambda: ds.get_stock_daily(test_stock, count=5)),
            ("get_index_daily", lambda: ds.get_index_daily(test_index, count=5)),
            ("get_valuation", lambda: ds.get_valuation(test_stock)),
            ("get_financial", lambda: ds.get_financial(test_stock, "income")),
            ("get_trading_calendar", lambda: ds.get_trading_calendar(count=10)),
            ("get_stock_info", lambda: ds.get_stock_info(test_stock)),
            ("get_industry_list", lambda: ds.get_industry_list("sw_l1")),
        ]
    elif source_name == "Tushare":
        return [
            ("get_stock_daily", lambda: ds.get_stock_daily(test_stock, count=5)),
            ("get_index_daily", lambda: ds.get_index_daily(test_index, count=5)),
            ("get_valuation", lambda: ds.get_valuation(test_stock)),
            ("get_financial", lambda: ds.get_financial(test_stock, "income")),
            ("get_trading_calendar", lambda: ds.get_trading_calendar(count=10)),
            ("get_stock_info", lambda: ds.get_stock_info(test_stock)),
        ]
    elif source_name == "BaoStock":
        return [
            ("get_stock_daily", lambda: ds.get_stock_daily(test_stock, count=5)),
            ("get_index_daily", lambda: ds.get_index_daily(test_index, count=5)),
            ("get_valuation", lambda: ds.get_valuation(test_stock)),
            ("get_financial", lambda: ds.get_financial(test_stock, "income")),
            ("get_trading_calendar", lambda: ds.get_trading_calendar(count=10)),
        ]
    elif source_name == "eFinance":
        return [
            ("get_stock_daily", lambda: ds.get_stock_daily(test_stock, count=5)),
            ("get_financial", lambda: ds.get_financial(test_stock, "income")),
            ("get_valuation", lambda: ds.get_valuation(test_stock)),
        ]
    elif source_name == "EastMoney":
        return [
            ("get_dragon_tiger_list", lambda: ds.get_dragon_tiger_list("2024-01-15")),
            ("get_limit_up_pool", lambda: ds.get_limit_up_pool("2024-01-15")),
            ("get_concept_list", lambda: ds.get_concept_list()),
            ("get_money_flow", lambda: ds.get_money_flow(test_stock)),
            ("get_north_money", lambda: ds.get_north_money(count=5)),
        ]
    elif source_name == "Lixinger":
        return [
            ("get_financial", lambda: ds.get_financial(test_stock, "income")),
            ("get_valuation", lambda: ds.get_valuation(test_stock)),
            ("get_finance_indicators", lambda: ds.get_finance_indicators(test_stock)),
            ("get_index_valuation", lambda: ds.get_index_valuation(test_index)),
        ]
    elif source_name == "Mock":
        return [
            ("get_stock_daily", lambda: ds.get_stock_daily(test_stock, count=5)),
            ("get_index_daily", lambda: ds.get_index_daily(test_index, count=5)),
            ("get_valuation", lambda: ds.get_valuation(test_stock)),
            ("get_financial", lambda: ds.get_financial(test_stock, "income")),
            ("get_trading_calendar", lambda: ds.get_trading_calendar(count=10)),
            ("get_industry_list", lambda: ds.get_industry_list("sw_l1")),
        ]
    return []

def test_source(source_name: str, ds_class, use_api_key: bool = False) -> Dict[str, Any]:
    """测试单个数据源的所有方法"""
    results = {"source": source_name, "methods": [], "summary": {}}

    try:
        if use_api_key:
            ds = ds_class()
        else:
            ds = ds_class()

        # 检查初始化
        if hasattr(ds, 'is_available'):
            if not ds.is_available():
                return {"source": source_name, "error": "Not available", "methods": [], "summary": {"score": 0, "available": False}}

        test_methods = get_test_methods(source_name, ds)

        for method_name, method_call in test_methods:
            result = test_method(ds, source_name, method_name, method_call)
            results["methods"].append({
                "name": method_name,
                "success": result.success,
                "shape": result.data_shape,
                "error": result.error,
                "time_ms": round(result.time_ms, 1),
                "score": result.score,
            })
            time.sleep(0.5)  # 避免限流

        # 计算总结
        total = len(results["methods"])
        success = sum(1 for m in results["methods"] if m["success"])
        avg_time = sum(m["time_ms"] for m in results["methods"]) / max(total, 1)

        results["summary"] = {
            "available": True,
            "total_methods": total,
            "success_count": success,
            "success_rate": f"{success}/{total}",
            "avg_time_ms": round(avg_time, 1),
            "score": round(success / max(total, 1) * 10, 1),
        }

    except Exception as e:
        results["error"] = str(e)[:200]
        results["summary"] = {"available": False, "score": 0}

    return results

def run_all_tests():
    """运行所有测试"""
    all_results = []

    # 定义数据源
    sources = [
        ("AKShare", "analysis_v2.data.akshare_adapter.AKShareDataSource", False),
        ("Tushare", "analysis_v2.data.tushare_adapter.TushareDataSource", False),
        ("BaoStock", "analysis_v2.data.baostock_adapter.BaoStockDataSource", False),
        ("eFinance", "analysis_v2.data.efinance_adapter.EFinanceDataSource", False),
        ("EastMoney", "analysis_v2.data.eastmoney_adapter.EastMoneyDataSource", False),
        ("Lixinger", "analysis_v2.data.lixinger_adapter.LixingerDataSource", False),
        ("Mock", "analysis_v2.data.mock_adapter.MockDataSource", False),
    ]

    for source_name, module_path, use_api_key in sources:
        print(f"\n{'='*60}")
        print(f"Testing: {source_name}")
        print('='*60)

        try:
            module_name, class_name = module_path.rsplit('.', 1)
            module = __import__(module_name, fromlist=[class_name])
            ds_class = getattr(module, class_name)

            result = test_source(source_name, ds_class, use_api_key)
            all_results.append(result)

            # 打印结果
            if "error" in result and not result.get("methods"):
                print(f"Error: {result['error']}")
            else:
                print(f"Available: {result['summary'].get('available', 'N/A')}")
                print(f"Success Rate: {result['summary'].get('success_rate', 'N/A')}")
                print(f"Score: {result['summary'].get('score', 'N/A')}/10")
                print("\nMethods:")
                for m in result.get("methods", []):
                    status = "OK" if m["success"] else "FAIL"
                    print(f"  [{status}] {m['name']}: {m.get('shape') or m.get('error', 'N/A')} ({m['time_ms']}ms)")

        except Exception as e:
            print(f"Failed to load {source_name}: {e}")
            all_results.append({"source": source_name, "error": str(e), "summary": {"score": 0}})

    return all_results

if __name__ == "__main__":
    results = run_all_tests()

    # 打印汇总表
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    print(f"{'Data Source':<15} {'Available':<10} {'Success Rate':<15} {'Score':<10} {'Avg Time (ms)':<15}")
    print("-"*80)

    for r in results:
        summary = r.get("summary", {})
        avg_time = summary.get("avg_time_ms", "N/A")
        print(f"{r['source']:<15} {str(summary.get('available', 'N/A')):<10} {summary.get('success_rate', 'N/A'):<15} {summary.get('score', 'N/A'):<10} {avg_time}")

    # 输出JSON格式结果，方便后续处理
    import json
    print("\n\nJSON Output:")
    print(json.dumps(results, indent=2, ensure_ascii=False))