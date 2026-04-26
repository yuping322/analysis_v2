#!/usr/bin/env python3
"""
修复验证脚本 - 验证所有修复的因子是否能够正常计算
"""

import sys
import pandas as pd
from datetime import datetime

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


TEST_SYMBOLS = ["000001.XSHE", "600519.XSHG", "000002.XSHE", "600036.XSHG", "000858.XSHE"]
END_DATE = "2026-04-25"
COUNT = 60


def setup_data_source():
    """设置数据源"""
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    return ds


def check_factor(factor_name, symbols, end_date, count):
    """检查单个因子"""
    factor = FactorRegistry.get(factor_name)
    if factor is None:
        return {
            "factor": factor_name,
            "status": "not_found",
            "message": "因子未注册",
            "samples": {}
        }

    results = {}
    for symbol in symbols:
        try:
            result = factor.compute(symbol=symbol, end_date=end_date, count=count)
            if isinstance(result, pd.DataFrame):
                if result.empty:
                    results[symbol] = {"status": "empty", "value": None}
                elif result.iloc[-1].isna().all():
                    results[symbol] = {"status": "all_nan", "value": None}
                else:
                    last_valid = result.iloc[-1].dropna().iloc[-1] if not result.iloc[-1].dropna().empty else None
                    results[symbol] = {"status": "success", "value": last_valid}
            elif isinstance(result, pd.Series):
                if result.empty:
                    results[symbol] = {"status": "empty", "value": None}
                elif result.isna().all():
                    results[symbol] = {"status": "all_nan", "value": None}
                else:
                    last_valid = result.dropna().iloc[-1] if not result.dropna().empty else None
                    results[symbol] = {"status": "success", "value": last_valid}
            elif result is None:
                results[symbol] = {"status": "none", "value": None}
            elif pd.isna(result):
                results[symbol] = {"status": "nan", "value": None}
            else:
                results[symbol] = {"status": "success", "value": result}
        except Exception as e:
            results[symbol] = {"status": "error", "value": str(e)[:50]}

    success_count = sum(1 for r in results.values() if r["status"] == "success")
    return {
        "factor": factor_name,
        "status": "success" if success_count == len(symbols) else ("partial" if success_count > 0 else "failed"),
        "success_count": success_count,
        "total_count": len(symbols),
        "samples": results
    }


def main():
    print("=" * 80)
    print("因子修复验证报告")
    print("=" * 80)
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"测试股票: {TEST_SYMBOLS}")
    print(f"截止日期: {END_DATE}, 回溯: {COUNT} 天")
    print()

    ds = setup_data_source()
    print(f"数据源类型: {type(ds).__name__}")
    print()

    factors_to_check = [
        ("shibor_beta", "SHIBOR宏观因子"),
        ("eps", "财务每股指标 - EPS"),
        ("eps_ttm", "财务每股指标 - EPS TTM"),
        ("operating_revenue_per_share", "财务每股指标 - 每股营收"),
        ("book_to_price", "Barra因子 - 账面市值比"),
        ("profitability", "Barra因子 - 盈利能力"),
        ("alpha191_021", "Qlib Alpha191_021因子"),
        ("amount_ratio", "技术因子 - 量价比"),
        ("average_turnover_120d", "情绪因子 - 120日平均换手率"),
    ]

    print("=" * 80)
    print("因子验证结果")
    print("=" * 80)

    verification_results = {}

    for factor_name, description in factors_to_check:
        print(f"\n检查 [{factor_name}]: {description}")

        result = check_factor(factor_name, TEST_SYMBOLS, END_DATE, COUNT)

        if result["status"] == "not_found":
            print(f"  ✗ 因子未注册")
            verification_results[factor_name] = {"status": "NOT_FOUND", "description": description}
        elif result["status"] == "success":
            print(f"  ✓ 全部成功 ({result['success_count']}/{result['total_count']})")
            for symbol, info in result["samples"].items():
                val = info["value"]
                if val is not None and isinstance(val, (int, float)):
                    print(f"      {symbol}: {val:.6f}")
                else:
                    print(f"      {symbol}: {val}")
            verification_results[factor_name] = {"status": "PASS", "description": description, "samples": result["samples"]}
        elif result["status"] == "partial":
            print(f"  △ 部分成功 ({result['success_count']}/{result['total_count']})")
            for symbol, info in result["samples"].items():
                status_icon = "✓" if info["status"] == "success" else "✗"
                val = info["value"]
                if val is not None and isinstance(val, (int, float)):
                    print(f"      {status_icon} {symbol}: {val:.6f} ({info['status']})")
                else:
                    print(f"      {status_icon} {symbol}: {info['status']}")
            verification_results[factor_name] = {"status": "PARTIAL", "description": description, "samples": result["samples"]}
        else:
            print(f"  ✗ 全部失败")
            for symbol, info in result["samples"].items():
                print(f"      ✗ {symbol}: {info['status']} - {info['value']}")
            verification_results[factor_name] = {"status": "FAIL", "description": description, "samples": result["samples"]}

    print("\n" + "=" * 80)
    print("验证汇总")
    print("=" * 80)

    pass_count = sum(1 for r in verification_results.values() if r["status"] == "PASS")
    partial_count = sum(1 for r in verification_results.values() if r["status"] == "PARTIAL")
    fail_count = sum(1 for r in verification_results.values() if r["status"] == "FAIL")
    not_found_count = sum(1 for r in verification_results.values() if r["status"] == "NOT_FOUND")

    print(f"\n通过: {pass_count}")
    print(f"部分通过: {partial_count}")
    print(f"失败: {fail_count}")
    print(f"未找到: {not_found_count}")

    print("\n详细结果:")
    for factor_name, result in verification_results.items():
        status_icon = {"PASS": "✓", "PARTIAL": "△", "FAIL": "✗", "NOT_FOUND": "?"}.get(result["status"], "?")
        print(f"  {status_icon} {factor_name}: {result['description']} - {result['status']}")

    print("\n" + "=" * 80)

    return verification_results


if __name__ == "__main__":
    try:
        results = main()
        print("\n验证完成!")
    except Exception as e:
        print(f"\n验证过程出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)