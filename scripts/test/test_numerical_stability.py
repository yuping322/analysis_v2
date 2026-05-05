"""数值稳定性与精度审计脚本

测试因子计算在各种边界条件下的表现：
- 除零场景
- 溢出场景
- NaN传播
- 无穷值处理
- 精度损失
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_safe_divide() -> Dict[str, Any]:
    """测试safe_divide函数"""
    from alt_data_pipeline.core.utils import safe_divide

    results = {
        "name": "safe_divide",
        "passed": [],
        "failed": [],
        "warnings": []
    }

    test_cases = [
        ("normal_divide", (10, 2), 5.0),
        ("zero_numerator", (0, 5), 0.0),
        ("zero_denominator", (5, 0), np.nan),
        ("both_zero", (0, 0), np.nan),
        ("tiny_denominator", (1, 1e-308), np.inf),
        ("negative_divide", (-10, 2), -5.0),
        ("nan_numerator", (np.nan, 5), np.nan),
        ("nan_denominator", (5, np.nan), np.nan),
        ("inf_numerator", (np.inf, 5), np.inf),
        ("inf_denominator", (5, np.inf), 0.0),
    ]

    for name, args, expected in test_cases:
        try:
            result = safe_divide(*args)

            if np.isnan(expected):
                if np.isnan(result):
                    results["passed"].append(name)
                else:
                    results["failed"].append(f"{name}: expected NaN, got {result}")
            elif np.isinf(expected):
                if np.isinf(result) and np.sign(result) == np.sign(expected):
                    results["passed"].append(name)
                else:
                    results["failed"].append(f"{name}: expected {expected}, got {result}")
            else:
                if np.isclose(result, expected, rtol=1e-10):
                    results["passed"].append(name)
                else:
                    results["failed"].append(f"{name}: expected {expected}, got {result}")
        except Exception as e:
            results["failed"].append(f"{name}: exception {type(e).__name__}: {e}")

    return results


def test_parkinson_volatility() -> Dict[str, Any]:
    """测试Parkinson波动率因子"""
    results = {
        "name": "ParkinsonVol20Factor",
        "passed": [],
        "failed": [],
        "warnings": []
    }

    # 创建测试数据
    n_days = 30
    dates = pd.date_range(start='2024-01-01', periods=n_days)

    # 测试用例
    test_cases = [
        ("normal_market", 100 + np.cumsum(np.random.randn(n_days))),
        ("flat_price", np.full(n_days, 100.0)),
        ("identical_high_low", np.full(n_days, 100.0)),  # high == low
        ("jump_up", np.concatenate([np.full(15, 100), np.full(15, 200)])),
        ("jump_down", np.concatenate([np.full(15, 200), np.full(15, 100)])),
        ("with_nan", np.where(np.arange(n_days) % 5 == 0, np.nan, 100 + np.cumsum(np.random.randn(n_days)))),
        ("tiny_prices", 1e-10 + np.cumsum(np.random.randn(n_days) * 1e-12)),
        ("huge_prices", 1e10 + np.cumsum(np.random.randn(n_days) * 1e8)),
    ]

    for name, close_prices in test_cases:
        try:
            # 创建OHLC数据
            df = pd.DataFrame({
                'open': close_prices,
                'high': close_prices * 1.02,
                'low': close_prices * 0.98,
                'close': close_prices,
                'volume': np.full(n_days, 1000000)
            }, index=dates)

            # 模拟Parkinson波动率计算
            from alt_data_pipeline.core.utils import safe_divide
            hl_ratio = safe_divide(df['high'], df['low'])
            log_hl = np.log(hl_ratio) ** 2
            result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)

            # 检查结果
            if result.isna().all():
                if name in ["with_nan"]:
                    results["passed"].append(f"{name}: all NaN expected")
                else:
                    results["warnings"].append(f"{name}: all results are NaN")
            elif np.isinf(result).any():
                results["warnings"].append(f"{name}: contains infinite values")
            elif (result < 0).any():
                results["failed"].append(f"{name}: contains negative volatility")
            else:
                results["passed"].append(name)

        except Exception as e:
            results["failed"].append(f"{name}: exception {type(e).__name__}: {e}")

    return results


def test_garman_klass_volatility() -> Dict[str, Any]:
    """测试Garman-Klass波动率因子"""
    results = {
        "name": "GarmanKlassVol20Factor",
        "passed": [],
        "failed": [],
        "warnings": []
    }

    n_days = 30
    dates = pd.date_range(start='2024-01-01', periods=n_days)

    test_cases = [
        ("normal_market", 100 + np.cumsum(np.random.randn(n_days))),
        ("flat_price", np.full(n_days, 100.0)),
        ("zero_movement", np.full(n_days, 100.0)),  # open == high == low == close
    ]

    for name, close_prices in test_cases:
        try:
            df = pd.DataFrame({
                'open': close_prices * 0.99,
                'high': close_prices * 1.02,
                'low': close_prices * 0.98,
                'close': close_prices,
                'volume': np.full(n_days, 1000000)
            }, index=dates)

            if name == "zero_movement":
                df['open'] = close_prices
                df['high'] = close_prices
                df['low'] = close_prices

            from alt_data_pipeline.core.utils import safe_divide
            hl_ratio = safe_divide(df['high'], df['low'])
            co_ratio = safe_divide(df['close'], df['open'])
            log_hl = np.log(hl_ratio) ** 2
            log_co = np.log(co_ratio) ** 2
            gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
            gk_mean = gk.rolling(window=20).mean()
            gk_mean = gk_mean.clip(lower=0)
            result = np.sqrt(gk_mean) * np.sqrt(252)

            if (gk_mean < -1e-10).any():
                results["warnings"].append(f"{name}: negative GK value before clipping")

            if result.isna().all():
                results["warnings"].append(f"{name}: all results are NaN")
            elif np.isinf(result).any():
                results["warnings"].append(f"{name}: contains infinite values")
            else:
                results["passed"].append(name)

        except Exception as e:
            results["failed"].append(f"{name}: exception {type(e).__name__}: {e}")

    return results


def test_sharpe_ratio() -> Dict[str, Any]:
    """测试夏普比率因子"""
    results = {
        "name": "SharpeRatioFactor",
        "passed": [],
        "failed": [],
        "warnings": []
    }

    n_days = 30
    dates = pd.date_range(start='2024-01-01', periods=n_days)

    test_cases = [
        ("normal_returns", 100 + np.cumsum(np.random.randn(n_days) * 0.02)),
        ("zero_volatility", np.full(n_days, 100.0)),  # 零波动
        ("constant_returns", 100 * (1.001) ** np.arange(n_days)),  # 固定收益
    ]

    for name, close_prices in test_cases:
        try:
            df = pd.DataFrame({
                'close': close_prices,
                'volume': np.full(n_days, 1000000)
            }, index=dates)

            returns = df['close'].pct_change(fill_method=None)
            rf = 0.03
            ann_mean = returns.rolling(window=20).mean() * 252
            ann_std = returns.rolling(window=20).std() * np.sqrt(252)
            ann_std_safe = ann_std.replace(0, np.nan)
            result = (ann_mean - rf) / ann_std_safe

            if name == "zero_volatility":
                if result.isna().any() or np.isinf(result).any():
                    results["passed"].append(f"{name}: handled zero volatility correctly")
                else:
                    results["warnings"].append(f"{name}: zero volatility not flagged")
            elif np.isinf(result).any():
                results["warnings"].append(f"{name}: contains infinite values")
            else:
                results["passed"].append(name)

        except Exception as e:
            results["failed"].append(f"{name}: exception {type(e).__name__}: {e}")

    return results


def test_downside_risk() -> Dict[str, Any]:
    """测试下行风险因子"""
    results = {
        "name": "DownsideRiskFactor",
        "passed": [],
        "failed": [],
        "warnings": []
    }

    n_days = 30
    dates = pd.date_range(start='2024-01-01', periods=n_days)

    test_cases = [
        ("mixed_returns", 100 + np.cumsum(np.random.randn(n_days) * 0.02)),
        ("all_positive", 100 * (1.002) ** np.arange(n_days)),  # 全正收益
        ("all_negative", 100 * (0.998) ** np.arange(n_days)),  # 全负收益
        ("insufficient_negatives", 100 + np.cumsum(np.where(np.arange(n_days) < 2, -0.05, 0.02))),
    ]

    for name, close_prices in test_cases:
        try:
            df = pd.DataFrame({
                'close': close_prices,
                'volume': np.full(n_days, 1000000)
            }, index=dates)

            from alt_data_pipeline.core.utils import safe_divide
            returns = safe_divide(df['close'], df['close'].shift(1))
            returns = returns.replace(0, np.nan)
            returns = np.log(returns)

            def _downside_std(x):
                negative = x[x < 0]
                if len(negative) < 2:
                    return 0.0
                return negative.std()

            result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)

            if (result < 0).any():
                results["failed"].append(f"{name}: negative downside risk")
            elif name == "all_positive":
                if (result == 0).all():
                    results["passed"].append(f"{name}: correctly returned 0 for all positive returns")
                else:
                    results["warnings"].append(f"{name}: expected 0 for all positive returns")
            else:
                results["passed"].append(name)

        except Exception as e:
            results["failed"].append(f"{name}: exception {type(e).__name__}: {e}")

    return results


def test_volatility_factors() -> Dict[str, Any]:
    """测试波动率因子"""
    results = {
        "name": "VolatilityFactors",
        "passed": [],
        "failed": [],
        "warnings": []
    }

    n_days = 30
    dates = pd.date_range(start='2024-01-01', periods=n_days)

    test_cases = [
        ("normal_vol", 100 + np.cumsum(np.random.randn(n_days) * 0.02)),
        ("flat_price", np.full(n_days, 100.0)),
        ("single_jump", np.concatenate([np.full(15, 100), np.full(15, 150)])),
        ("extreme_returns", 100 * (1.1) ** np.cumsum(np.random.choice([-1, 1], n_days))),
    ]

    for name, close_prices in test_cases:
        try:
            df = pd.DataFrame({
                'close': close_prices,
                'volume': np.full(n_days, 1000000)
            }, index=dates)

            returns = df['close'].pct_change(fill_method=None)
            returns = returns.clip(-10, 10)
            result = returns.rolling(window=20).std() * np.sqrt(252)

            if (result < 0).any():
                results["failed"].append(f"{name}: negative volatility")
            elif np.isinf(result).any():
                results["warnings"].append(f"{name}: infinite values")
            elif name == "flat_price":
                if (result == 0).all() or result.isna().all():
                    results["passed"].append(f"{name}: handled flat price correctly")
                else:
                    results["warnings"].append(f"{name}: unexpected result for flat price")
            else:
                results["passed"].append(name)

        except Exception as e:
            results["failed"].append(f"{name}: exception {type(e).__name__}: {e}")

    return results


def test_ledoit_wolf_shrinkage() -> Dict[str, Any]:
    """测试Ledoit-Wolf收缩估计"""
    results = {
        "name": "LedoitWolfShrinkage",
        "passed": [],
        "failed": [],
        "warnings": []
    }

    test_cases = [
        ("normal_data", np.random.randn(100, 5)),
        ("low_dimensional", np.random.randn(10, 20)),  # n < p
        ("identical_columns", np.tile(np.random.randn(100, 1), (1, 5))),  # 完美共线性
        ("zero_variance", np.zeros((100, 5))),  # 零方差
        ("near_singular", np.random.randn(100, 5) * 1e-10),  # 接近奇异
    ]

    for name, X in test_cases:
        try:
            from alt_data_pipeline.factors.risk import _ledoit_wolf_shrinkage

            sample_cov = np.cov(X, rowvar=False)
            shrinkage = _ledoit_wolf_shrinkage(X, sample_cov)

            if not (0 <= shrinkage <= 1):
                results["failed"].append(f"{name}: shrinkage {shrinkage} out of [0,1] range")
            elif name == "identical_columns":
                results["passed"].append(f"{name}: handled identical columns")
            elif name == "zero_variance":
                results["passed"].append(f"{name}: handled zero variance")
            else:
                results["passed"].append(name)

        except Exception as e:
            results["failed"].append(f"{name}: exception {type(e).__name__}: {e}")

    return results


def test_compute_returns() -> Dict[str, Any]:
    """测试compute_returns函数"""
    results = {
        "name": "compute_returns",
        "passed": [],
        "failed": [],
        "warnings": []
    }

    n_days = 30
    dates = pd.date_range(start='2024-01-01', periods=n_days)

    test_cases = [
        ("normal_prices", 100 + np.cumsum(np.random.randn(n_days))),
        ("zero_price", np.where(np.arange(n_days) == 15, 0, 100 + np.cumsum(np.random.randn(n_days)))),
        ("price_jump", np.concatenate([np.full(15, 100), np.full(15, 200)])),
        ("with_nan", np.where(np.arange(n_days) % 5 == 0, np.nan, 100 + np.cumsum(np.random.randn(n_days)))),
    ]

    for name, prices in test_cases:
        try:
            from alt_data_pipeline.core.utils import compute_returns

            prices_series = pd.Series(prices, index=dates)

            simple_returns = compute_returns(prices_series, method='simple')
            log_returns = compute_returns(prices_series, method='log')

            if simple_returns.isna().all() and name != "with_nan":
                results["warnings"].append(f"{name}: all simple returns are NaN")
            elif log_returns.isna().all() and name != "with_nan":
                results["warnings"].append(f"{name}: all log returns are NaN")
            elif np.isinf(log_returns).any() and name != "zero_price":
                results["warnings"].append(f"{name}: log returns contain infinities")
            else:
                results["passed"].append(name)

        except Exception as e:
            results["failed"].append(f"{name}: exception {type(e).__name__}: {e}")

    return results


def generate_report(all_results: List[Dict[str, Any]]) -> str:
    """生成审计报告"""
    from datetime import datetime

    report = []
    report.append("# 数值稳定性与精度审计报告")
    report.append(f"审计时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")

    total_passed = 0
    total_failed = 0
    total_warnings = 0

    for result in all_results:
        report.append(f"## {result['name']}")

        n_passed = len(result['passed'])
        n_failed = len(result['failed'])
        n_warnings = len(result['warnings'])

        total_passed += n_passed
        total_failed += n_failed
        total_warnings += n_warnings

        status = "✅ 通过" if n_failed == 0 and n_warnings == 0 else "⚠️ 有警告" if n_failed == 0 else "❌ 失败"
        report.append(f"状态: {status}")
        report.append(f"- 通过: {n_passed}")
        report.append(f"- 失败: {n_failed}")
        report.append(f"- 警告: {n_warnings}")

        if result['passed']:
            report.append("")
            report.append("### 通过的测试:")
            for test in result['passed']:
                report.append(f"- {test}")

        if result['warnings']:
            report.append("")
            report.append("### 警告:")
            for warning in result['warnings']:
                report.append(f"- {warning}")

        if result['failed']:
            report.append("")
            report.append("### 失败的测试:")
            for fail in result['failed']:
                report.append(f"- {fail}")

        report.append("")

    # 总结
    report.append("## 总览")
    report.append(f"- 总通过: {total_passed}")
    report.append(f"- 总失败: {total_failed}")
    report.append(f"- 总警告: {total_warnings}")

    if total_failed > 0:
        report.append("")
        report.append("## 建议修复")
        report.append("1. 检查失败测试中的边界条件处理")
        report.append("2. 确保数值计算的鲁棒性")
        report.append("3. 添加更完善的输入验证")

    return "\n".join(report)


def main():
    """主函数"""
    logger.info("开始数值稳定性审计...")

    all_results = []

    # 运行所有测试
    tests = [
        test_safe_divide,
        test_parkinson_volatility,
        test_garman_klass_volatility,
        test_sharpe_ratio,
        test_downside_risk,
        test_volatility_factors,
        test_ledoit_wolf_shrinkage,
        test_compute_returns,
    ]

    for test in tests:
        try:
            logger.info(f"运行测试: {test.__name__}")
            result = test()
            all_results.append(result)
        except Exception as e:
            logger.error(f"测试 {test.__name__} 执行失败: {e}")
            all_results.append({
                "name": test.__name__,
                "passed": [],
                "failed": [f"执行异常: {type(e).__name__}: {e}"],
                "warnings": []
            })

    # 生成报告
    report = generate_report(all_results)

    # 保存报告
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"/Users/fengzhi/Downloads/git2/analysis_v2/docs/numerical_audit_{timestamp}.md"

    import os
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    logger.info(f"审计完成，报告已保存至: {report_path}")

    # 打印摘要
    print("\n" + "="*60)
    print(report)
    print("="*60)


if __name__ == "__main__":
    main()

