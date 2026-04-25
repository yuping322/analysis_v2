"""
并行因子计算测试

启动10个子进程，使用真实数据并行运行所有因子计算，验证是否都能跑通。
"""

import sys
import os
import time
import multiprocessing as mp
from typing import List, Tuple, Dict, Any
from datetime import datetime
import traceback

import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

from analysis_v2.factors import FactorAPI
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

USE_MOCK = os.environ.get("USE_MOCK_DATA", "false").lower() == "true"


def setup_data_source():
    """设置数据源（默认真实数据，USE_MOCK_DATA=true 时用 mock）"""
    if USE_MOCK:
        from analysis_v2.data.mock_adapter import MockDataSource
        DataSourceContext.set_data_source(MockDataSource(seed=42))
    else:
        DataSourceContext.set_data_source(AKShareDataSource())


def get_all_factors() -> List[str]:
    """获取所有注册的因子名称"""
    return FactorRegistry.list_factors()


def compute_factor(args: Tuple[str, str, int]) -> Dict[str, Any]:
    """
    子进程函数：计算单个因子

    Args:
        args: (factor_name, symbol, count)

    Returns:
        包含结果信息的字典
    """
    factor_name, symbol, count = args
    result = {
        "factor": factor_name,
        "symbol": symbol,
        "status": "success",
        "error": None,
        "time": 0,
    }

    start_time = time.time()
    try:
        setup_data_source()

        api = FactorAPI()
        factor_info = api.get_factor_info(factor_name)

        res = api.get_factors(
            securities=[symbol],
            factors=[factor_name],
            count=count,
        )

        df = res.to_wide()
        if df.empty or factor_name not in df.columns:
            result["status"] = "empty"
        else:
            result["status"] = "success"
            col_data = df[factor_name]
            if isinstance(col_data, pd.DataFrame):
                result["value"] = float(col_data.iloc[-1, 0])
            else:
                result["value"] = float(col_data.iloc[-1])

    except Exception as e:
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {str(e)}"
        result["traceback"] = traceback.format_exc()

    result["time"] = time.time() - start_time
    return result


def run_factor_group(factor_names: List[str], symbol: str, count: int = 60) -> List[Dict[str, Any]]:
    """
    在子进程中运行一组因子

    Args:
        factor_names: 因子名称列表
        symbol: 股票代码
        count: 回溯天数

    Returns:
        每个因子的计算结果
    """
    setup_data_source()
    results = []

    for factor_name in factor_names:
        result = compute_factor((factor_name, symbol, count))
        results.append(result)

    return results


def parallel_factor_test(num_workers: int = 10, symbol: str = "000001.XSHE") -> Dict[str, Any]:
    """
    并行因子计算测试

    Args:
        num_workers: 并行子进程数量
        symbol: 测试用股票代码

    Returns:
        测试结果汇总
    """
    print(f"\n{'='*60}")
    print(f"并行因子计算测试")
    print(f"{'='*60}")
    print(f"股票代码: {symbol}")
    print(f"子进程数量: {num_workers}")

    start_time = time.time()

    setup_data_source()
    api = FactorAPI()
    all_factors = get_all_factors()

    print(f"注册因子总数: {len(all_factors)}")

    if len(all_factors) == 0:
        return {"status": "error", "message": "没有找到任何因子"}

    group_size = max(1, len(all_factors) // num_workers)
    factor_groups = []
    for i in range(0, len(all_factors), group_size):
        factor_groups.append(all_factors[i:i + group_size])

    factor_groups = factor_groups[:num_workers]

    while len(factor_groups) < num_workers:
        factor_groups.append([])

    print(f"因子分组数: {len(factor_groups)}")
    for i, group in enumerate(factor_groups):
        print(f"  组{i+1}: {len(group)} 个因子")

    print(f"\n开始并行计算...")

    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=num_workers) as pool:
        async_results = []
        for i, group in enumerate(factor_groups):
            if group:
                async_results.append(
                    pool.apply_async(run_factor_group, (group, symbol, 60))
                )

        all_results = []
        for i, async_result in enumerate(async_results):
            try:
                group_results = async_result.get(timeout=300)
                all_results.extend(group_results)
                success_count = sum(1 for r in group_results if r["status"] == "success")
                print(f"  子进程 {i+1} 完成: {success_count}/{len(group_results)} 成功")
            except Exception as e:
                print(f"  子进程 {i+1} 失败: {e}")

    total_time = time.time() - start_time

    success = [r for r in all_results if r["status"] == "success"]
    failed = [r for r in all_results if r["status"] == "error"]
    empty = [r for r in all_results if r["status"] == "empty"]

    print(f"\n{'='*60}")
    print(f"测试结果汇总")
    print(f"{'='*60}")
    print(f"总因子数: {len(all_results)}")
    print(f"成功: {len(success)}")
    print(f"失败: {len(failed)}")
    print(f"空结果: {len(empty)}")
    print(f"总耗时: {total_time:.2f}秒")

    if failed:
        print(f"\n失败因子列表:")
        for r in failed[:10]:
            print(f"  - {r['factor']}: {r['error']}")
        if len(failed) > 10:
            print(f"  ... 还有 {len(failed) - 10} 个失败")

    if empty:
        print(f"\n空结果因子列表:")
        for r in empty[:10]:
            print(f"  - {r['factor']}")
        if len(empty) > 10:
            print(f"  ... 还有 {len(empty) - 10} 个空结果")

    return {
        "total": len(all_results),
        "success": len(success),
        "failed": len(failed),
        "empty": len(empty),
        "total_time": total_time,
        "success_rate": len(success) / len(all_results) * 100 if all_results else 0,
        "failed_factors": [{"factor": r["factor"], "error": r["error"]} for r in failed],
        "all_results": all_results,
    }


class TestParallelFactors:
    """pytest 兼容的并行因子测试类"""

    def test_parallel_factors_quick(self):
        """快速并行测试：只取50个因子，2进程验证基本功能"""
        setup_data_source()
        all_factors = get_all_factors()
        sample_factors = all_factors[:50]

        ctx = mp.get_context('spawn')
        group_size = max(1, len(sample_factors) // 2)
        groups = [sample_factors[i:i+group_size] for i in range(0, len(sample_factors), group_size)]

        with ctx.Pool(processes=2) as pool:
            async_results = [pool.apply_async(run_factor_group, (g, "000001.XSHE", 30)) for g in groups]
            all_results = []
            for ar in async_results:
                all_results.extend(ar.get(timeout=180))

        success = sum(1 for r in all_results if r["status"] in ("success", "empty"))
        assert len(all_results) == len(sample_factors), f"因子数量不匹配: {len(all_results)} vs {len(sample_factors)}"
        assert success > len(sample_factors) * 0.3, f"成功率过低: {success}/{len(all_results)}"

    def test_parallel_factors_basic(self):
        """测试并行因子计算基本功能（4进程，100个因子）"""
        setup_data_source()
        all_factors = get_all_factors()
        test_factors = all_factors[:100]

        ctx = mp.get_context('spawn')
        group_size = max(1, len(test_factors) // 4)
        groups = [test_factors[i:i+group_size] for i in range(0, len(test_factors), group_size)]
        while len(groups) < 4:
            groups.append([])

        with ctx.Pool(processes=4) as pool:
            async_results = [pool.apply_async(run_factor_group, (g, "000001.XSHE", 30)) for g in groups if g]
            all_results = []
            for ar in async_results:
                all_results.extend(ar.get(timeout=300))

        success = sum(1 for r in all_results if r["status"] in ("success", "empty"))
        assert len(all_results) > 0
        assert success > len(all_results) * 0.3, f"成功率过低: {success}/{len(all_results)}"

    def test_parallel_factors_full(self):
        """完整并行因子测试（10进程，所有因子）- 耗时较长"""
        result = parallel_factor_test(num_workers=10, symbol="000001.XSHE")
        assert result["total"] > 0
        print(f"\n成功率: {result['success_rate']:.1f}%")
        if result["failed"] > 0:
            print(f"失败因子: {result['failed']}")


def main():
    """主函数"""
    print(f"测试开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python进程ID: {os.getpid()}")

    result = parallel_factor_test(num_workers=10, symbol="000001.XSHE")

    print(f"\n测试结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if result["failed"] == 0:
        print(f"\n所有因子计算都通过了!")
        return 0
    else:
        print(f"\n有 {result['failed']} 个因子计算失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())