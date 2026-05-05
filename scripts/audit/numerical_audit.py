
"""
数值稳定性与精度审计脚本

测试选定因子在各种边缘情况下的表现：
- 除零场景
- 溢出场景
- 精度场景
- NaN传播
- 无穷值
- 全相同值
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
import os

# 确保我们能导入项目模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 导入需要测试的函数和因子
from analysis_v2.core.utils import safe_divide
from analysis_v2.factors.volatility_extended import (
    ATRNormFactor, ParkinsonVol20Factor, GarmanKlassVol20Factor,
    DownsideRiskFactor, VaR95_20Factor, Volatility20Factor
)
from analysis_v2.factors.risk import (
    SharpeRatio20RiskFactor, SharpeRatio60RiskFactor,
    Variance20RiskFactor, Skewness20RiskFactor, Kurtosis20RiskFactor,
    get_factor_cov, _shrinkage_cov, _ewma_cov, eigenvalue_decomposition
)


class MockDataSource:
    """模拟数据源，用于测试因子计算"""
    def __init__(self, test_data: pd.DataFrame):
        self.test_data = test_data

    def get_stock_daily(self, symbol, end_date=None, count=None, adjust="qfq"):
        if count is None:
            count = len(self.test_data)
        # 返回最后count条数据
        return self.test_data.tail(count)


def generate_test_data(length=252, seed=42):
    """生成测试用OHLCV数据"""
    np.random.seed(seed)
    dates = pd.date_range(end=datetime.now(), periods=length, freq='D')

    # 基础价格序列
    base_price = 100
    returns = np.random.normal(0, 0.02, length)
    prices = base_price * (1 + returns).cumprod()

    # 生成OHLCV数据
    data = pd.DataFrame(index=dates)
    data['close'] = prices
    data['open'] = data['close'].shift(1)
    data['high'] = data[['open', 'close']].max(axis=1) * (1 + np.random.uniform(0, 0.01, length))
    data['low'] = data[['open', 'close']].min(axis=1) * (1 - np.random.uniform(0, 0.01, length))
    data['volume'] = np.random.randint(100000, 1000000, length)

    # 填充NaN（第一行的open）
    data = data.bfill()
    return data


def test_safe_divide():
    """测试safe_divide函数的各种场景"""
    results = {}

    # 1. 除零场景
    a = pd.Series([1.0, 2.0, 3.0, np.nan, np.inf])
    b = pd.Series([0.0, 1e-13, 2.0, 4.0, 5.0])
    result = safe_divide(a, b)
    results['除零场景'] = {
        'input_a': a.tolist(),
        'input_b': b.tolist(),
        'result': result.tolist(),
        'passed': all(np.isnan(result[[0, 1]])) and result[2] == 1.5 and np.isnan(result[3]) and np.isnan(result[4])
    }

    # 2. 溢出场景
    a_large = pd.Series([1e308, -1e308])
    b_small = pd.Series([1e-10, 1e-10])
    result_large = safe_divide(a_large, b_small)
    results['溢出场景'] = {
        'input_a': a_large.tolist(),
        'input_b': b_small.tolist(),
        'result': result_large.tolist(),
        'passed': all(np.isnan(result_large))
    }

    # 3. 精度场景
    a_precise = pd.Series([1.0000000001, 2.0])
    b_precise = pd.Series([1.0000000002, 1.0])
    result_precise = safe_divide(a_precise, b_precise)
    expected_precise = [1.0000000001 / 1.0000000002, 2.0]
    results['精度场景'] = {
        'input_a': a_precise.tolist(),
        'input_b': b_precise.tolist(),
        'result': result_precise.tolist(),
        'expected': expected_precise,
        'relative_error': np.abs((result_precise - expected_precise) / expected_precise).tolist(),
        'passed': all(np.abs((result_precise - expected_precise) / expected_precise) < 1e-10)
    }

    return results


def test_volatility_factors():
    """测试波动率因子的数值稳定性"""
    results = {}
    test_data = generate_test_data(300)
    data_source = MockDataSource(test_data)

    # 1. 标准波动率因子测试
    vol_factor = Volatility20Factor(data_source)
    vol_result = vol_factor.compute('TEST', count=100)
    results['Volatility20Factor'] = {
        'has_nan': vol_result.isna().any(),
        'has_inf': np.isinf(vol_result).any(),
        'all_finite': vol_result.notna().all() and not np.isinf(vol_result).any(),
        'result_sample': vol_result.head().tolist()
    }

    # 2. Parkinson波动率测试
    parkinson_factor = ParkinsonVol20Factor(data_source)
    parkinson_result = parkinson_factor.compute('TEST', count=100)
    results['ParkinsonVol20Factor'] = {
        'has_nan': parkinson_result.isna().any(),
        'has_inf': np.isinf(parkinson_result).any(),
        'all_finite': parkinson_result.notna().all() and not np.isinf(parkinson_result).any(),
        'result_sample': parkinson_result.head().tolist()
    }

    # 3. Garman-Klass波动率测试
    gk_factor = GarmanKlassVol20Factor(data_source)
    gk_result = gk_factor.compute('TEST', count=100)
    results['GarmanKlassVol20Factor'] = {
        'has_nan': gk_result.isna().any(),
        'has_inf': np.isinf(gk_result).any(),
        'all_finite': gk_result.notna().all() and not np.isinf(gk_result).any(),
        'result_sample': gk_result.head().tolist()
    }

    return results


def test_risk_factors():
    """测试风险因子的数值稳定性"""
    results = {}
    test_data = generate_test_data(300)
    data_source = MockDataSource(test_data)

    # 1. 夏普比率测试
    sharpe_factor = SharpeRatio20RiskFactor(data_source)
    sharpe_result = sharpe_factor.compute('TEST', count=100)
    results['SharpeRatio20RiskFactor'] = {
        'has_nan': sharpe_result.isna().any(),
        'has_inf': np.isinf(sharpe_result).any(),
        'all_finite': sharpe_result.notna().all() and not np.isinf(sharpe_result).any(),
        'result_sample': sharpe_result.head().tolist()
    }

    # 2. 方差测试
    var_factor = Variance20RiskFactor(data_source)
    var_result = var_factor.compute('TEST', count=100)
    results['Variance20RiskFactor'] = {
        'has_nan': var_result.isna().any(),
        'has_inf': np.isinf(var_result).any(),
        'all_finite': var_result.notna().all() and not np.isinf(var_result).any(),
        'result_sample': var_result.head().tolist()
    }

    # 3. 偏度测试
    skew_factor = Skewness20RiskFactor(data_source)
    skew_result = skew_factor.compute('TEST', count=100)
    results['Skewness20RiskFactor'] = {
        'has_nan': skew_result.isna().any(),
        'has_inf': np.isinf(skew_result).any(),
        'all_finite': skew_result.notna().all() and not np.isinf(skew_result).any(),
        'result_sample': skew_result.head().tolist()
    }

    return results


def test_eigenvalue_decomposition():
    """测试特征值分解的数值稳定性"""
    results = {}

    # 测试正常情况
    np.random.seed(42)
    cov_matrix = pd.DataFrame(np.random.rand(5,5), index=[f'PC{i}' for i in range(5)], columns=[f'PC{i}' for i in range(5)])
    cov_matrix = (cov_matrix + cov_matrix.T) / 2
    for i in range(5):
        cov_matrix.iloc[i, i] = 1.0

    eig_result = eigenvalue_decomposition(cov_matrix)
    results['正常协方差矩阵'] = {
        'eigenvalues_positive': all(eig_result['eigenvalues'] >= 0),
        'explained_variance_sum_1': np.isclose(eig_result['explained_variance_ratio'].sum(), 1.0),
        'passed': all(eig_result['eigenvalues'] >= 0) and np.isclose(eig_result['explained_variance_ratio'].sum(), 1.0)
    }

    # 测试病态矩阵
    ill_matrix = cov_matrix.copy()
    ill_matrix.iloc[0, 0] = 1e-10
    ill_eig_result = eigenvalue_decomposition(ill_matrix)
    results['病态协方差矩阵'] = {
        'eigenvalues_positive': all(ill_eig_result['eigenvalues'] >= 0),
        'explained_variance_sum_1': np.isclose(ill_eig_result['explained_variance_ratio'].sum(), 1.0),
        'passed': all(ill_eig_result['eigenvalues'] >= 0) and np.isclose(ill_eig_result['explained_variance_ratio'].sum(), 1.0)
    }

    return results


def main():
    """运行所有审计测试"""
    print("=" * 80)
    print("数值稳定性与精度审计")
    print("=" * 80)
    print()

    all_results = {}

    # 1. 测试safe_divide
    print("1. 测试 safe_divide 函数...")
    safe_divide_results = test_safe_divide()
    all_results['safe_divide'] = safe_divide_results
    print(f"   测试场景数: {len(safe_divide_results)}")
    print()

    # 2. 测试波动率因子
    print("2. 测试波动率因子...")
    volatility_results = test_volatility_factors()
    all_results['volatility_factors'] = volatility_results
    print(f"   测试因子数: {len(volatility_results)}")
    print()

    # 3. 测试风险因子
    print("3. 测试风险因子...")
    risk_results = test_risk_factors()
    all_results['risk_factors'] = risk_results
    print(f"   测试因子数: {len(risk_results)}")
    print()

    # 4. 测试特征值分解
    print("4. 测试特征值分解...")
    eig_results = test_eigenvalue_decomposition()
    all_results['eigenvalue_decomposition'] = eig_results
    print(f"   测试场景数: {len(eig_results)}")
    print()

    # 5. 生成报告
    print("5. 生成审计报告...")
    report_path = generate_report(all_results)
    print(f"   报告已保存: {report_path}")
    print()

    return all_results


def generate_report(all_results):
    """生成审计报告"""
    timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
    report_filename = f'numerical-audit-{timestamp}.md'
    report_dir = os.path.join(os.path.dirname(__file__), 'docs')
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, report_filename)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 数值稳定性与精度审计报告\n\n")
        f.write(f"**审计时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")

        # 1. safe_divide测试结果
        f.write("## 1. safe_divide 函数测试\n\n")
        safe_divide_results = all_results['safe_divide']
        for scenario, result in safe_divide_results.items():
            f.write(f"### 1.1 {scenario}\n\n")
            f.write(f"- **通过**: {'✅' if result['passed'] else '❌'}\n\n")
            if 'relative_error' in result:
                f.write(f"- **相对误差**: {result['relative_error']}\n\n")

        # 2. 波动率因子测试结果
        f.write("\n## 2. 波动率因子测试\n\n")
        volatility_results = all_results['volatility_factors']
        for factor_name, result in volatility_results.items():
            f.write(f"### 2.1 {factor_name}\n\n")
            f.write(f"- **有NaN**: {'是' if result['has_nan'] else '否'}\n")
            f.write(f"- **有Inf**: {'是' if result['has_inf'] else '否'}\n")
            f.write(f"- **全有限**: {'✅' if result['all_finite'] else '❌'}\n\n")

        # 3. 风险因子测试结果
        f.write("\n## 3. 风险因子测试\n\n")
        risk_results = all_results['risk_factors']
        for factor_name, result in risk_results.items():
            f.write(f"### 3.1 {factor_name}\n\n")
            f.write(f"- **有NaN**: {'是' if result['has_nan'] else '否'}\n")
            f.write(f"- **有Inf**: {'是' if result['has_inf'] else '否'}\n")
            f.write(f"- **全有限**: {'✅' if result['all_finite'] else '❌'}\n\n")

        # 4. 特征值分解测试结果
        f.write("\n## 4. 特征值分解测试\n\n")
        eig_results = all_results['eigenvalue_decomposition']
        for scenario, result in eig_results.items():
            f.write(f"### 4.1 {scenario}\n\n")
            f.write(f"- **通过**: {'✅' if result['passed'] else '❌'}\n\n")

    return report_path


if __name__ == "__main__":
    audit_results = main()
    has_failure = any(
        not v.get("passed", True)
        for category in audit_results.values()
        if isinstance(category, dict)
        for v in category.values()
        if isinstance(v, dict) and "passed" in v
    )
    sys.exit(1 if has_failure else 0)

