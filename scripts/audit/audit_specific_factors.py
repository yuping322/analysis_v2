#!/usr/bin/env python3
"""
针对具体因子的数值稳定性深度审计

测试各种边界条件：除零、NaN、Inf、溢出、精度问题
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from datetime import datetime
import numpy as np
import pandas as pd
from typing import Dict, Any, List

# 创建模拟数据
def create_test_data(length=250):
    """创建包含各种边界条件的测试数据"""
    np.random.seed(42)

    dates = pd.date_range(end=datetime.now(), periods=length, freq='D')

    # 基础数据 - 正常价格
    base_price = 100 + np.cumsum(np.random.randn(length) * 2)

    data = {
        'open': base_price + np.random.randn(length) * 0.5,
        'high': base_price + np.abs(np.random.randn(length) * 1),
        'low': base_price - np.abs(np.random.randn(length) * 1),
        'close': base_price,
        'volume': np.random.randint(100000, 1000000, length),
    }

    df = pd.DataFrame(data, index=dates)

    # 插入一些特殊情况
    # 1. 零价格
    df.loc[dates[50:52], ['open', 'high', 'low', 'close']] = 0
    # 2. 零成交量
    df.loc[dates[60:62], 'volume'] = 0
    # 3. 接近零的值
    df.loc[dates[70:72], ['open', 'high', 'low', 'close']] = 1e-10
    # 4. 非常大的值
    df.loc[dates[80:82], ['open', 'high', 'low', 'close']] = 1e30
    # 5. NaN值
    df.loc[dates[90:92], :] = np.nan

    return df


# 测试 _safe_divide 函数 (来自 momentum.py)
def test_safe_divide():
    """测试安全除法函数"""
    print("=" * 60)
    print("Testing _safe_divide function (from momentum.py)")
    print("=" * 60)

    def _safe_divide(numerator, denominator, default=np.nan):
        """Safe division avoiding divide by zero."""
        denominator_safe = denominator.where(np.abs(denominator) > 1e-12, np.nan)
        result = numerator / denominator_safe
        result = result.replace([np.inf, -np.inf], default)
        return result

    test_cases = [
        ("Normal division", 10, 2, 5.0),
        ("Divide by zero", 10, 0, np.nan),
        ("Divide by near zero", 10, 1e-13, np.nan),
        ("Divide zero by number", 0, 5, 0.0),
        ("NaN numerator", np.nan, 5, np.nan),
        ("NaN denominator", 5, np.nan, np.nan),
        ("Inf numerator", np.inf, 5, np.nan),
        ("Inf denominator", 5, np.inf, np.nan),
        ("Both Inf", np.inf, np.inf, np.nan),
    ]

    issues = []
    for name, a, b, expected in test_cases:
        try:
            # 测试标量
            result = _safe_divide(a, b)

            # 检查结果
            if np.isnan(expected):
                if not np.isnan(result):
                    issues.append(f"  ❌ {name}: expected NaN, got {result}")
            elif np.isinf(expected):
                if not np.isinf(result):
                    issues.append(f"  ❌ {name}: expected Inf, got {result}")
            elif not np.isclose(result, expected, rtol=1e-10):
                issues.append(f"  ❌ {name}: expected {expected}, got {result}")
            else:
                print(f"  ✅ {name}: passed")

        except Exception as e:
            issues.append(f"  ❌ {name}: Exception - {str(e)}")

    # 测试 pandas Series
    try:
        df = create_test_data()
        result = _safe_divide(df['close'], df['open'])

        # 检查结果中没有意外的Inf
        inf_count = np.isinf(result).sum()
        if inf_count > 0:
            issues.append(f"  ❌ Series test: found {inf_count} Inf values")
        else:
            print(f"  ✅ Series test: passed")

    except Exception as e:
        issues.append(f"  ❌ Series test: Exception - {str(e)}")

    return issues


# 测试 Parkinson 波动率计算
def test_parkinson_vol():
    """测试 Parkinson 波动率计算 (来自 volatility_extended.py)"""
    print("\n" + "=" * 60)
    print("Testing Parkinson Volatility calculation")
    print("=" * 60)

    def safe_divide(a, b):
        """Minimal safe divide for testing"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = a / b
            result = result.replace([np.inf, -np.inf], np.nan)
        return result

    df = create_test_data()

    issues = []

    # 复制因子代码
    try:
        hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)

        # 检查结果
        if np.isnan(result).sum() > 10:  # 允许一定数量的NaN
            print(f"  ⚠️ Found {np.isnan(result).sum()} NaN values")
        if np.isinf(result).sum() > 0:
            issues.append(f"  ❌ Found {np.isinf(result).sum()} Inf values")
        else:
            print(f"  ✅ No Inf values found")

    except Exception as e:
        issues.append(f"  ❌ Exception - {str(e)}")

    return issues


# 测试 Garman-Klass 波动率
def test_garman_klass_vol():
    """测试 Garman-Klass 波动率计算"""
    print("\n" + "=" * 60)
    print("Testing Garman-Klass Volatility calculation")
    print("=" * 60)

    def safe_divide(a, b):
        """Minimal safe divide for testing"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = a / b
            result = result.replace([np.inf, -np.inf], np.nan)
        return result

    df = create_test_data()

    issues = []

    try:
        hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
        co_ratio = safe_divide(df["close"], df["open"]).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = gk.rolling(window=20).mean()
        gk_mean = np.maximum(gk_mean, 0)  # 关键: 确保非负
        result = np.sqrt(gk_mean) * np.sqrt(252)

        # 检查结果
        if np.isinf(result).sum() > 0:
            issues.append(f"  ❌ Found {np.isinf(result).sum()} Inf values")
        else:
            print(f"  ✅ No Inf values found")

        # 检查负值处理
        negative_gk = (gk_mean < 0).sum()
        if negative_gk > 0:
            print(f"  ⚠️ Found {negative_gk} negative values, clipped to 0")

    except Exception as e:
        issues.append(f"  ❌ Exception - {str(e)}")

    return issues


# 测试 CR20 因子
def test_cr20():
    """测试 CR20 因子 (来自 momentum.py)"""
    print("\n" + "=" * 60)
    print("Testing CR20 factor calculation")
    print("=" * 60)

    df = create_test_data()

    issues = []

    try:
        n = 20
        prev_mid = (df["high"] + df["low"]).shift(1) / 2
        rise = (df["high"] - prev_mid).clip(lower=0)
        fall = (prev_mid - df["low"]).clip(lower=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fall_sum = fall.rolling(window=n).sum()
            # 关键：安全处理除法
            result = np.where(fall_sum == 0, 100, rise.rolling(window=n).sum() / fall_sum * 100)

        result = pd.Series(result, index=df.index)

        # 检查结果
        if np.isinf(result).sum() > 0:
            issues.append(f"  ❌ Found {np.isinf(result).sum()} Inf values")
        else:
            print(f"  ✅ No Inf values found")

    except Exception as e:
        issues.append(f"  ❌ Exception - {str(e)}")

    return issues


# 测试 TRIX 因子
def test_trix():
    """测试 TRIX 因子 (来自 momentum.py)"""
    print("\n" + "=" * 60)
    print("Testing TRIX factor calculation")
    print("=" * 60)

    df = create_test_data()

    issues = []

    try:
        tr1 = df["close"].ewm(span=5, adjust=False).mean()
        tr2 = tr1.ewm(span=5, adjust=False).mean()
        tr3 = tr2.ewm(span=5, adjust=False).mean()
        tr3_shift = tr3.shift(1)

        # 关键：安全处理除法
        result = np.where(
            np.abs(tr3_shift) < 1e-10,
            np.nan,
            (tr3 - tr3_shift) / tr3_shift * 100,
        )

        result = pd.Series(result, index=df.index)

        # 检查结果
        if np.isinf(result).sum() > 0:
            issues.append(f"  ❌ Found {np.isinf(result).sum()} Inf values")
        else:
            print(f"  ✅ No Inf values found")

    except Exception as e:
        issues.append(f"  ❌ Exception - {str(e)}")

    return issues


# 生成完整审计报告
def generate_audit_report():
    """生成完整的审计报告"""
    all_issues = []

    # 运行所有测试
    all_issues.extend(test_safe_divide())
    all_issues.extend(test_parkinson_vol())
    all_issues.extend(test_garman_klass_vol())
    all_issues.extend(test_cr20())
    all_issues.extend(test_trix())

    # 生成报告
    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)

    if all_issues:
        print(f"Found {len(all_issues)} issues:")
        for issue in all_issues:
            print(issue)
    else:
        print("✅ No critical issues found!")

    # 保存报告
    report_file = f"docs/specific_factors_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 具体因子数值稳定性审计报告\n\n")
        f.write(f"**审计时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        if all_issues:
            f.write("## 发现的问题\n\n")
            for issue in all_issues:
                f.write(f"- {issue}\n")
        else:
            f.write("## 审计结果\n\n")
            f.write("✅ 未发现严重的数值稳定性问题\n\n")

        f.write("## 测试的因子\n\n")
        f.write("1. _safe_divide 函数\n")
        f.write("2. Parkinson 波动率\n")
        f.write("3. Garman-Klass 波动率\n")
        f.write("4. CR20 因子\n")
        f.write("5. TRIX 因子\n")

        f.write("\n## 边界条件测试\n\n")
        f.write("- 零值处理\n")
        f.write("- 接近零值处理\n")
        f.write("- NaN/Inf 处理\n")
        f.write("- 极大值处理\n")

    print(f"\nReport saved to: {report_file}")
    return report_file


if __name__ == "__main__":
    generate_audit_report()

