"""性能回归测试模块

记录和对比关键操作的性能指标，用于发现性能退化。
"""

import time
import statistics
from typing import Dict, List, Callable, Any
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class PerformanceBenchmark:
    """性能基准测试类"""

    def __init__(self, name: str = "benchmark"):
        self.name = name
        self.results: List[Dict] = []

    def measure(self, func: Callable, *args, iterations: int = 5, warmup: int = 1, **kwargs) -> Dict[str, Any]:
        """测量函数执行性能

        Args:
            func: 要测量的函数
            *args: 函数位置参数
            iterations: 测量次数
            warmup: 预热次数
            **kwargs: 函数关键字参数

        Returns:
            包含性能指标的字典
        """
        # 预热
        for _ in range(warmup):
            func(*args, **kwargs)

        # 正式测量
        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        stats = {
            "name": func.__name__,
            "mean": statistics.mean(times),
            "median": statistics.median(times),
            "stdev": statistics.stdev(times) if len(times) > 1 else 0,
            "min": min(times),
            "max": max(times),
            "iterations": iterations,
        }

        self.results.append(stats)
        return stats

    def to_dataframe(self) -> pd.DataFrame:
        """将结果转换为 DataFrame"""
        return pd.DataFrame(self.results)

    def print_summary(self) -> None:
        """打印性能摘要"""
        df = self.to_dataframe()
        print(f"\n{'='*80}")
        print(f"{self.name} 性能测试摘要")
        print(f"{'='*80}")
        print(df.to_string(index=False))
        print(f"{'='*80}\n")


def benchmark_factor_computation():
    """基准测试因子计算性能"""
    from alt_data_pipeline.factors import FactorRegistry
    from alt_data_pipeline.data.mock_adapter import MockDataSource

    ds = MockDataSource()
    from alt_data_pipeline.data.abstract_data_source import DataSourceContext
    DataSourceContext.enable_thread_local()
    DataSourceContext.set_data_source(ds)

    benchmark = PerformanceBenchmark("factor_computation")

    factors = FactorRegistry.list_factors()[:10]

    for factor_name in factors:
        factor = FactorRegistry.get(factor_name)
        if factor:
            def compute():
                return factor.compute_batch(["000001.SZ"], end_date="2024-01-31")
            benchmark.measure(compute, iterations=3)

    benchmark.print_summary()
    return benchmark.to_dataframe()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    benchmark_factor_computation()
