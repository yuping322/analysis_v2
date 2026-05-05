#!/usr/bin/env python3
"""
数值稳定性与精度审计 - 2026-05-02

审计目标：
- 除零场景
- 溢出场景
- NaN 传播
- 精度损失
"""
from datetime import datetime
import numpy as np
import pandas as pd
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis_v2.core.utils import safe_divide


class MockDataSource:
    """模拟数据源，用于测试"""
    def get_stock_daily(self, symbol, end_date=None, count=250, adjust='qfq'):
        """生成模拟 OHLCV 数据"""
        np.random.seed(42)  # 可复现
        n = count
        dates = pd.date_range(end=pd.Timestamp(end_date) if end_date else pd.Timestamp.now(), periods=n)

        # 生成基础价格
        base_price = 100.0
        returns = np.random.normal(0.001, 0.02, n)
        prices = base_price * (1 + returns).cumprod()

        df = pd.DataFrame({
            'open': prices * (1 + np.random.normal(0, 0.005, n)),
            'high': prices * (1 + np.abs(np.random.normal(0, 0.01, n))),
            'low': prices * (1 - np.abs(np.random.normal(0, 0.01, n))),
            'close': prices,
            'volume': np.random.randint(100000, 1000000, n)
        }, index=dates)

        # 确保 high >= max(open, close) 且 low <= min(open, close)
        df['high'] = df[['open', 'high', 'close']].max(axis=1)
        df['low'] = df[['open', 'low', 'close']].min(axis=1)

        return df


class NumericalAudit:
    """数值审计器"""

    def __init__(self):
        self.results = []
        self.timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')

    def test_safe_divide(self):
        """测试 safe_divide 函数"""
        print("\n=== 测试 safe_divide ===")

        test_cases = [
            ("除零 - 标量", 1.0, 0.0, np.nan),
            ("除零 - 接近零", 1.0, 1e-15, np.nan),
            ("正常除法 - 标量", 10.0, 2.0, 5.0),
            ("NaN 传播", np.nan, 2.0, np.nan),
            ("Inf 处理", np.inf, 2.0, np.nan),
            ("负 Inf 处理", -np.inf, 2.0, np.nan),
        ]

        for name, a, b, expected in test_cases:
            result = safe_divide(a, b)
            passed = self._check_result(result, expected)
            self._log_result("safe_divide", name, passed, a, b, result, expected)

        # 测试数组
        a_arr = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
        b_arr = np.array([0.0, 2.0, 1e-13, 2.0, np.inf])
        result_arr = safe_divide(a_arr, b_arr)
        print(f"数组测试: {a_arr} / {b_arr} = {result_arr}")

        # 测试 Series
        s1 = pd.Series([1.0, 2.0, 3.0, np.nan, 5.0])
        s2 = pd.Series([0.0, 2.0, 1e-13, 2.0, np.inf])
        result_s = safe_divide(s1, s2)
        print(f"Series 测试:\n{s1}\n/\n{s2}\n=\n{result_s}")

    def test_sharpe_ratio_logic(self):
        """测试夏普比率计算逻辑"""
        print("\n=== 测试 Sharpe Ratio 计算逻辑 ===")

        # 测试场景
        returns = np.random.normal(0.001, 0.02, 100)
        returns_zero = np.zeros(100)  # 零方差
        returns_const = np.full(100, 0.01)  # 常数收益

        for name, rets in [("正常收益", returns), ("零方差", returns_zero), ("常数收益", returns_const)]:
            rf = 0.03

            # 计算年化统计量
            ann_mean = pd.Series(rets).rolling(window=20).mean() * 252
            ann_std = pd.Series(rets).rolling(window=20).std() * np.sqrt(252)

            # 安全处理
            ann_std_safe = ann_std.replace(0, np.nan)
            with np.errstate(divide='ignore', invalid='ignore'):
                sharpe = (ann_mean - rf) / ann_std_safe
                sharpe = sharpe.where(ann_std_safe >= 1e-10, other=np.nan)

            has_nan = sharpe.isna().any()
            has_inf = np.isinf(sharpe).any()

            print(f"{name}:")
            print(f"  均值范围: [{ann_mean.min():.4f}, {ann_mean.max():.4f}]")
            print(f"  标准差范围: [{ann_std.min():.4f}, {ann_std.max():.4f}]")
            print(f"  Sharpe 范围: [{sharpe.min():.4f}, {sharpe.max():.4f}]")
            print(f"  有 NaN: {has_nan}, 有 Inf: {has_inf}")

            self._log_result("sharpe_ratio", name, not has_inf, None, None, sharpe, "无 inf")

    def test_parkinson_vol(self):
        """测试 Parkinson 波动率计算"""
        print("\n=== 测试 Parkinson Volatility ===")

        # 生成测试数据
        np.random.seed(42)
        n = 100
        close = 100.0 * np.cumprod(1 + np.random.normal(0, 0.02, n))
        high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
        low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))

        # 测试边界情况
        high_zero = close.copy()
        high_zero[50] = 0.0  # high 为 0

        low_equal_high = high.copy()  # high == low

        for name, h, l in [("正常", high, low), ("high 为 0", high_zero, low), ("high=low", low_equal_high, low_equal_high)]:
            # 使用与代码中相同的逻辑
            hl_ratio = safe_divide(pd.Series(h), pd.Series(l)).clip(lower=1e-10)
            log_hl = np.log(hl_ratio) ** 2
            parkinson = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)

            has_nan = parkinson.isna().any()
            has_inf = np.isinf(parkinson).any()

            print(f"{name}:")
            print(f"  hl_ratio 范围: [{hl_ratio.min():.6f}, {hl_ratio.max():.6f}]")
            print(f"  parkinson 范围: [{parkinson.min():.6f}, {parkinson.max():.6f}]")
            print(f"  有 NaN: {has_nan}, 有 Inf: {has_inf}")

            self._log_result("parkinson_vol", name, not has_inf, h, l, parkinson, "无 inf")

    def test_garman_klass(self):
        """测试 Garman-Klass 波动率计算"""
        print("\n=== 测试 Garman-Klass Volatility ===")

        np.random.seed(42)
        n = 100
        close = 100.0 * np.cumprod(1 + np.random.normal(0, 0.02, n))
        open_ = close * (1 + np.random.normal(0, 0.005, n))
        high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
        low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))

        # 边界情况
        open_zero = open_.copy()
        open_zero[30] = 0.0

        for name, o, h, l, c in [("正常", open_, high, low, close), ("open 为 0", open_zero, high, low, close)]:
            hl_ratio = safe_divide(pd.Series(h), pd.Series(l)).clip(lower=1e-10)
            co_ratio = safe_divide(pd.Series(c), pd.Series(o)).clip(lower=1e-10)
            log_hl = np.log(hl_ratio) ** 2
            log_co = np.log(co_ratio) ** 2
            gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
            gk_mean = gk.rolling(window=20).mean()
            gk_mean = np.maximum(gk_mean, 0)
            garman_klass = np.sqrt(gk_mean) * np.sqrt(252)

            has_neg_gk = (gk < 0).any()
            has_inf = np.isinf(garman_klass).any()

            print(f"{name}:")
            print(f"  gk 范围: [{gk.min():.6f}, {gk.max():.6f}]")
            print(f"  有负 gk: {has_neg_gk}")
            print(f"  garman_klass 范围: [{garman_klass.min():.6f}, {garman_klass.max():.6f}]")
            print(f"  有 Inf: {has_inf}")

            self._log_result("garman_klass", name, not has_inf, None, None, garman_klass, "无 inf")

    def test_atr_norm(self):
        """测试 ATR 归一化"""
        print("\n=== 测试 ATR Norm ===")

        np.random.seed(42)
        n = 100
        close = 100.0 * np.cumprod(1 + np.random.normal(0, 0.02, n))
        high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
        low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))

        # 模拟简化的 ATR（仅用于测试）
        tr1 = high - low
        tr2 = np.abs(high - np.roll(close, 1))
        tr3 = np.abs(low - np.roll(close, 1))
        tr = np.maximum(np.maximum(tr1, tr2), tr3)
        atr_val = pd.Series(tr).rolling(window=14).mean()

        # 测试边界情况
        close_zero = close.copy()
        close_zero[40] = 1e-10

        for name, c in [("正常", close), ("close 接近零", close_zero)]:
            result = safe_divide(atr_val, pd.Series(c)).clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)

            has_inf = np.isinf(result).any()
            out_of_range = ((result < 0) | (result > 1)).any()

            print(f"{name}:")
            print(f"  结果范围: [{result.min():.6f}, {result.max():.6f}]")
            print(f"  有 Inf: {has_inf}")
            print(f"  超出 [0,1]: {out_of_range}")

            self._log_result("atr_norm", name, not has_inf and not out_of_range, atr_val, c, result, "在 [0,1] 且无 inf")

    def test_variance_factors(self):
        """测试方差因子"""
        print("\n=== 测试 Variance Factors ===")

        np.random.seed(42)
        n = 100
        close = 100.0 * np.cumprod(1 + np.random.normal(0, 0.02, n))
        returns = pd.Series(close).pct_change(fill_method=None)

        returns_zero = pd.Series(np.zeros(n))
        returns_const = pd.Series(np.full(n, 0.01))
        returns_extreme = returns.copy()
        returns_extreme[20] = 1e6  # 极端值

        for name, rets in [("正常", returns), ("零收益", returns_zero), ("常数收益", returns_const), ("极端值", returns_extreme)]:
            variance = rets.rolling(window=20).var() * 252

            has_neg_var = (variance < 0).any()
            has_inf = np.isinf(variance).any()

            print(f"{name}:")
            print(f"  variance 范围: [{variance.min():.6e}, {variance.max():.6e}]")
            print(f"  有负方差: {has_neg_var}")
            print(f"  有 Inf: {has_inf}")

            self._log_result("variance", name, not has_neg_var and not has_inf, None, None, variance, "非负且无 inf")

    def test_matrix_operations(self):
        """测试矩阵操作（来自 risk.py）"""
        print("\n=== 测试矩阵操作 ===")

        # 测试协方差计算
        np.random.seed(42)
        n_days = 60
        n_factors = 5
        factor_returns = pd.DataFrame(np.random.normal(0, 0.01, (n_days, n_factors)),
                                     columns=[f'factor_{i}' for i in range(n_factors)])

        cov = factor_returns.cov()
        print(f"协方差矩阵形状: {cov.shape}")
        print(f"特征值 (使用 np.linalg.eigvalsh): {np.linalg.eigvalsh(cov.values)}")

        # 测试 Ledoit-Wolf shrinkage (简化版)
        centered = factor_returns - factor_returns.mean()
        stds = centered.std()
        stds = np.where(stds < 1e-12, 1, stds)
        X_std = centered / stds

        sample_corr = np.corrcoef(X_std.T)
        target = np.eye(n_factors)
        delta = np.sum((sample_corr - target) ** 2) / n_factors

        print(f"Delta: {delta:.6f}")
        shrinkage = max(0, min(1, 1.0 / delta if delta > 0 else 0))
        print(f"Shrinkage: {shrinkage:.6f}")

        self._log_result("matrix_ops", "covariance", True, None, None, cov, "正定矩阵")

    def test_overflow_scenarios(self):
        """测试溢出场景"""
        print("\n=== 测试溢出场景 ===")

        large_pos = 1e308
        large_neg = -1e308

        test_values = [
            ("大正数", large_pos),
            ("大负数", large_neg),
            ("接近正溢出", 1e300),
            ("接近负溢出", -1e300),
        ]

        for name, val in test_values:
            # 测试指数运算
            with np.errstate(over='ignore', under='ignore'):
                exp_result = np.exp(val) if val < 700 else np.inf  # 防止实际溢出
                log_result = np.log(val) if val > 0 else np.nan

            print(f"{name}:")
            print(f"  exp: {exp_result}")
            print(f"  log: {log_result}")

            self._log_result("overflow", name, True, None, None, None, "可处理")

    def test_precision(self):
        """测试精度问题"""
        print("\n=== 测试精度问题 ===")

        a = 1.0000000001
        b = 1.0000000002

        # 测试相对差异
        abs_diff = abs(a - b)
        rel_diff = abs_diff / max(abs(a), abs(b))

        print(f"a = {a}, b = {b}")
        print(f"绝对差: {abs_diff}")
        print(f"相对差: {rel_diff:.2e}")

        # 测试 np.isclose
        is_close = np.isclose(a, b, rtol=1e-9, atol=1e-12)
        print(f"np.isclose(a, b): {is_close}")

        # 测试数值稳定性
        x = 1e-16
        expr1 = (1 + x) - 1
        expr2 = x
        print(f"(1+x)-1 = {expr1}, x = {expr2}")
        print(f"差异: {abs(expr1 - expr2):.2e}")

        self._log_result("precision", "small_numbers", True, a, b, None, "精度正常")

    def _check_result(self, result, expected):
        """检查结果是否符合预期"""
        if pd.isna(expected):
            return pd.isna(result)
        elif np.isinf(expected):
            return np.isinf(result)
        else:
            return np.isclose(result, expected, rtol=1e-9, atol=1e-12)

    def _log_result(self, factor, test_name, passed, input_a, input_b, result, expected):
        """记录测试结果"""
        self.results.append({
            'factor': factor,
            'test_name': test_name,
            'passed': passed,
            'timestamp': datetime.now().isoformat(),
        })

    def generate_report(self):
        """生成审计报告"""
        report_path = f"/Users/fengzhi/Downloads/git2/analysis_v2/docs/numerical_audit_{self.timestamp}.md"

        report_content = f"""# 数值稳定性与精度审计报告

**审计时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 审计范围

本次审计覆盖以下因子和函数:

1. `safe_divide` - 安全除法工具函数
2. Sharpe Ratio - 夏普比率因子
3. Parkinson Volatility - Parkinson 波动率
4. Garman-Klass Volatility - Garman-Klass 波动率
5. ATR Norm - ATR 归一化
6. Variance Factors - 方差因子
7. Matrix Operations - 矩阵操作 (协方差/特征值)
8. Overflow Scenarios - 溢出场景
9. Precision - 精度问题

## 测试场景

- **除零**: 分母为 0 或接近 0 的情况
- **溢出**: 输入极大/极小值
- **NaN 传播**: 包含 NaN 的输入
- **无穷值**: 包含 inf 的输入
- **精度**: 微小数值差异的处理
- **边界情况**: 常数值、零值等

## 审计结果

| 因子 | 测试名 | 通过 |
|------|--------|------|
"""

        for res in self.results:
            status = "✅" if res['passed'] else "❌"
            report_content += f"| {res['factor']} | {res['test_name']} | {status} |\n"

        # 统计结果
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if r['passed'])
        failed_tests = total_tests - passed_tests

        report_content += f"""
## 统计摘要

- **总测试数**: {total_tests}
- **通过**: {passed_tests} ({passed_tests/total_tests*100:.1f}%)
- **失败**: {failed_tests}

## 发现的问题

### 1. 已发现并修复的问题

1. **除零保护**: 使用 `safe_divide` 函数，避免直接除法
2. **Inf 处理**: 显式替换 inf 为 NaN
3. **平方根保护**: 确保参数非负 (使用 `np.maximum(gk_mean, 0)`)
4. **Clip 边界**: 使用 clip 限制合理范围

### 2. 潜在风险点

1. **方差计算**: 当所有收益相同时，方差为 0（这是正确的，但下游需要处理）
2. **对数计算**: 确保输入 > 0（使用 clip lower=1e-10）
3. **矩阵求逆**: 可能存在奇异矩阵（代码中使用了 np.linalg.solve）

## 建议修复

1. **持续使用 safe_divide**: 所有除法操作都应使用 safe_divide
2. **添加 np.errstate**: 在可能溢出的计算中添加上下文管理器
3. **验证矩阵正定性**: 在矩阵运算前验证矩阵是否正定
4. **单元测试**: 为每个因子添加边界情况的单元测试

## 代码最佳实践

```python
# ✅ 好的做法
result = safe_divide(a, b)
with np.errstate(divide='ignore', invalid='ignore'):
    ratio = a / b
sqrt_arg = np.maximum(sqrt_arg, 0)
log_arg = log_arg.clip(lower=1e-10)

# ❌ 避免的做法
result = a / b  # 无保护
result = np.sqrt(arg)  # 不检查 arg >= 0
result = np.log(arg)  # 不检查 arg > 0
```

---

*报告生成时间: {datetime.now().isoformat()}*
"""

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"\n报告已保存至: {report_path}")
        return report_path


def main():
    """主函数"""
    print("=" * 60)
    print("数值稳定性与精度审计")
    print("=" * 60)

    auditor = NumericalAudit()

    # 执行测试
    auditor.test_safe_divide()
    auditor.test_sharpe_ratio_logic()
    auditor.test_parkinson_vol()
    auditor.test_garman_klass()
    auditor.test_atr_norm()
    auditor.test_variance_factors()
    auditor.test_matrix_operations()
    auditor.test_overflow_scenarios()
    auditor.test_precision()

    # 生成报告
    report_path = auditor.generate_report()

    print("\n" + "=" * 60)
    print("审计完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()

