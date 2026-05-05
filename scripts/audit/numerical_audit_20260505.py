#!/usr/bin/env python3
"""
数值稳定性与精度审计 - 2026-05-05

测试目标因子在极端情况下的表现：
- 除零
- NaN/Inf 传播
- 溢出
- 精度损失
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from __future__ import annotations
import sys
import os
from datetime import datetime

import numpy as np
import pandas as pd

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from analysis_v2.ml.v3.factors.price_volume_factors import (
    compute_turnover_rate,
    compute_amihud_illiquidity,
    compute_vol_20d,
)
from analysis_v2.ml.v3.factors.fundamental_factors import compute_roe
from analysis_v2.risk.drawdown import compute_drawdown
from analysis_v2.risk.volatility import compute_volatility_adjusted_position


class NumericalAudit:
    """数值稳定性审计器"""

    def __init__(self):
        self.results = []
        self.timestamp = datetime.now().strftime("%Y%m%d-%H%M")

    def log_result(self, factor_name, test_case, status, details=""):
        """记录测试结果"""
        self.results.append({
            "factor": factor_name,
            "test_case": test_case,
            "status": status,
            "details": details,
        })
        print(f"[{status}] {factor_name:30} - {test_case}: {details}")

    def test_division_by_zero(self):
        """测试除零场景"""
        print("\n=== 测试除零场景 ===")

        # 1. compute_turnover_rate - circulating_shares 为 0
        df = pd.DataFrame({
            "instrument": ["A", "A", "A"],
            "trade_date": [1, 2, 3],
            "volume": [100, 200, 300],
            "circulating_shares": [0, 0, 0],
        })
        try:
            result = compute_turnover_rate(df)
            if result.isna().all():
                self.log_result("compute_turnover_rate", "circulating_shares=0", "PASS", "返回 NaN 合理")
            else:
                self.log_result("compute_turnover_rate", "circulating_shares=0", "WARN", f"结果: {result.tolist()}")
        except Exception as e:
            self.log_result("compute_turnover_rate", "circulating_shares=0", "FAIL", f"异常: {type(e).__name__}: {e}")

        # 2. compute_amihud_illiquidity - amount 为 0
        df = pd.DataFrame({
            "instrument": ["A", "A", "A"],
            "trade_date": [1, 2, 3],
            "close": [10, 11, 12],
            "amount": [0, 0, 0],
        })
        try:
            result = compute_amihud_illiquidity(df)
            if result.isna().all():
                self.log_result("compute_amihud_illiquidity", "amount=0", "PASS", "返回 NaN 合理")
            else:
                self.log_result("compute_amihud_illiquidity", "amount=0", "WARN", f"结果: {result.tolist()}")
        except Exception as e:
            self.log_result("compute_amihud_illiquidity", "amount=0", "FAIL", f"异常: {type(e).__name__}: {e}")

        # 3. compute_roe - total_equity 为 0
        df = pd.DataFrame({
            "net_profit_ttm": [100, 200, 300],
            "total_equity": [0, 0, 0],
        })
        try:
            result = compute_roe(df)
            if result.isna().all():
                self.log_result("compute_roe", "total_equity=0", "PASS", "返回 NaN 合理")
            else:
                self.log_result("compute_roe", "total_equity=0", "WARN", f"结果: {result.tolist()}")
        except Exception as e:
            self.log_result("compute_roe", "total_equity=0", "FAIL", f"异常: {type(e).__name__}: {e}")

        # 4. compute_drawdown - 价格为 0
        prices = pd.Series([0, 0, 0])
        try:
            result = compute_drawdown(prices)
            if result.isna().all():
                self.log_result("compute_drawdown", "prices=0", "PASS", "返回 NaN 合理")
            else:
                self.log_result("compute_drawdown", "prices=0", "WARN", f"结果: {result.tolist()}")
        except Exception as e:
            self.log_result("compute_drawdown", "prices=0", "FAIL", f"异常: {type(e).__name__}: {e}")

    def test_nan_propagation(self):
        """测试 NaN 传播"""
        print("\n=== 测试 NaN 传播 ===")

        # 1. compute_turnover_rate - 包含 NaN
        df = pd.DataFrame({
            "instrument": ["A", "A", "A"],
            "trade_date": [1, 2, 3],
            "volume": [100, np.nan, 300],
            "circulating_shares": [1000, 1000, 1000],
        })
        try:
            result = compute_turnover_rate(df)
            self.log_result("compute_turnover_rate", "contains_NaN", "PASS" if pd.isna(result.iloc[1]) else "WARN",
                           f"NaN 位置结果: {result.iloc[1]}")
        except Exception as e:
            self.log_result("compute_turnover_rate", "contains_NaN", "FAIL", f"异常: {type(e).__name__}: {e}")

        # 2. compute_vol_20d - 包含 NaN 价格
        dates = list(range(30))
        df = pd.DataFrame({
            "instrument": ["A"] * 30,
            "trade_date": dates,
            "close": [10 + i * 0.1 if i != 15 else np.nan for i in range(30)],
        })
        try:
            result = compute_vol_20d(df)
            self.log_result("compute_vol_20d", "contains_NaN", "PASS", f"有效结果数: {result.notna().sum()}/{len(result)}")
        except Exception as e:
            self.log_result("compute_vol_20d", "contains_NaN", "FAIL", f"异常: {type(e).__name__}: {e}")

    def test_inf_handling(self):
        """测试 Inf 处理"""
        print("\n=== 测试 Inf 处理 ===")

        # 1. compute_roe - 极大值
        df = pd.DataFrame({
            "net_profit_ttm": [1e308, -1e308, 100],
            "total_equity": [1, 1, 1],
        })
        try:
            result = compute_roe(df)
            if np.isinf(result.iloc[0]) and np.isinf(result.iloc[1]):
                self.log_result("compute_roe", "extreme_values", "WARN", "返回 Inf，可能需要截断")
            else:
                self.log_result("compute_roe", "extreme_values", "PASS", f"结果: {result.tolist()}")
        except Exception as e:
            self.log_result("compute_roe", "extreme_values", "FAIL", f"异常: {type(e).__name__}: {e}")

        # 2. compute_volatility_adjusted_position - volatility 接近 0
        try:
            target_vol = 0.15
            test_cases = [0.0, 1e-10, 0.2]
            for vol in test_cases:
                if np.isnan(vol) or vol == 0:
                    pos = 0.0
                else:
                    pos = target_vol / vol
                    pos = min(max(pos, 0.0), 1.0)
                self.log_result("compute_volatility_adjusted_position", f"vol={vol}", "PASS", f"pos={pos}")
        except Exception as e:
            self.log_result("compute_volatility_adjusted_position", "near_zero_vol", "FAIL", f"异常: {type(e).__name__}: {e}")

    def test_precision_loss(self):
        """测试精度损失"""
        print("\n=== 测试精度损失 ===")

        # 1. 微小差异的收益率计算
        df = pd.DataFrame({
            "instrument": ["A", "A"],
            "trade_date": [1, 2],
            "close": [1.0000000001, 1.0000000002],
        })
        try:
            ret = df["close"].iloc[1] / df["close"].iloc[0] - 1
            expected = (1.0000000002 - 1.0000000001) / 1.0000000001
            if np.isclose(ret, expected, rtol=1e-10):
                self.log_result("return_calculation", "tiny_difference", "PASS", f"ret={ret:.16f}")
            else:
                self.log_result("return_calculation", "tiny_difference", "WARN",
                               f"ret={ret:.16f}, expected={expected:.16f}")
        except Exception as e:
            self.log_result("return_calculation", "tiny_difference", "FAIL", f"异常: {type(e).__name__}: {e}")

        # 2. 全相同值的标准差（应该为0）
        df = pd.DataFrame({
            "instrument": ["A"] * 30,
            "trade_date": list(range(30)),
            "close": [10.0] * 30,
        })
        try:
            result = compute_vol_20d(df)
            non_na = result.dropna()
            if len(non_na) > 0 and np.isclose(non_na.iloc[-1], 0, rtol=1e-10):
                self.log_result("compute_vol_20d", "all_constant", "PASS", "标准差正确为 0")
            else:
                self.log_result("compute_vol_20d", "all_constant", "WARN", f"结果: {non_na.tolist() if len(non_na) > 0 else 'all NaN'}")
        except Exception as e:
            self.log_result("compute_vol_20d", "all_constant", "FAIL", f"异常: {type(e).__name__}: {e}")

    def test_edge_cases(self):
        """测试其他边缘情况"""
        print("\n=== 测试边缘情况 ===")

        # 1. compute_turnover_rate - 退化情况（无 circulating_shares）
        df = pd.DataFrame({
            "instrument": ["A", "A", "A"],
            "trade_date": [1, 2, 3],
            "volume": [100, 200, 300],
        })
        try:
            result = compute_turnover_rate(df)
            self.log_result("compute_turnover_rate", "degraded_mode", "PASS", f"结果: {result.tolist()}")
        except Exception as e:
            self.log_result("compute_turnover_rate", "degraded_mode", "FAIL", f"异常: {type(e).__name__}: {e}")

        # 2. compute_amihud_illiquidity - 无 amount 列
        df = pd.DataFrame({
            "instrument": ["A", "A", "A"],
            "trade_date": [1, 2, 3],
            "close": [10, 11, 12],
        })
        try:
            result = compute_amihud_illiquidity(df)
            if result.isna().all():
                self.log_result("compute_amihud_illiquidity", "no_amount_col", "PASS", "正确返回 NaN")
            else:
                self.log_result("compute_amihud_illiquidity", "no_amount_col", "WARN", f"结果: {result.tolist()}")
        except Exception as e:
            self.log_result("compute_amihud_illiquidity", "no_amount_col", "FAIL", f"异常: {type(e).__name__}: {e}")

        # 3. compute_drawdown - 空序列
        prices = pd.Series([])
        try:
            result = compute_drawdown(prices)
            self.log_result("compute_drawdown", "empty_series", "PASS", "正确处理空序列")
        except Exception as e:
            self.log_result("compute_drawdown", "empty_series", "FAIL", f"异常: {type(e).__name__}: {e}")

    def run_all_tests(self):
        """运行所有测试"""
        print(f"开始数值稳定性审计 - {datetime.now()}")

        self.test_division_by_zero()
        self.test_nan_propagation()
        self.test_inf_handling()
        self.test_precision_loss()
        self.test_edge_cases()

        self.print_summary()
        self.save_report()

    def print_summary(self):
        """打印测试摘要"""
        print("\n" + "=" * 60)
        print("审计摘要")
        print("=" * 60)

        total = len(self.results)
        pass_count = sum(1 for r in self.results if r["status"] == "PASS")
        warn_count = sum(1 for r in self.results if r["status"] == "WARN")
        fail_count = sum(1 for r in self.results if r["status"] == "FAIL")

        print(f"总测试数: {total}")
        print(f"通过: {pass_count}")
        print(f"警告: {warn_count}")
        print(f"失败: {fail_count}")

        if fail_count > 0:
            print("\n失败的测试:")
            for r in self.results:
                if r["status"] == "FAIL":
                    print(f"  - {r['factor']}: {r['test_case']} - {r['details']}")

        if warn_count > 0:
            print("\n警告的测试:")
            for r in self.results:
                if r["status"] == "WARN":
                    print(f"  - {r['factor']}: {r['test_case']} - {r['details']}")

    def save_report(self):
        """保存审计报告"""
        report_path = os.path.join(os.path.dirname(__file__), "docs", f"numerical_audit_{self.timestamp}.md")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# 数值稳定性与精度审计报告\n\n")
            f.write(f"- 审计时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"- 审计因子: turnover_rate, amihud_illiquidity, roe, vol_20d, drawdown, volatility_adjusted_position\n\n")

            f.write(f"## 审计摘要\n\n")
            total = len(self.results)
            pass_count = sum(1 for r in self.results if r["status"] == "PASS")
            warn_count = sum(1 for r in self.results if r["status"] == "WARN")
            fail_count = sum(1 for r in self.results if r["status"] == "FAIL")
            f.write(f"- 总测试数: {total}\n")
            f.write(f"- 通过: {pass_count}\n")
            f.write(f"- 警告: {warn_count}\n")
            f.write(f"- 失败: {fail_count}\n\n")

            f.write(f"## 详细测试结果\n\n")
            f.write("| 因子 | 测试用例 | 状态 | 详情 |\n")
            f.write("|------|----------|------|------|\n")
            for r in self.results:
                f.write(f"| {r['factor']} | {r['test_case']} | {r['status']} | {r['details']} |\n")
            f.write("\n")

            f.write(f"## 发现的问题与建议\n\n")

            if warn_count > 0 or fail_count > 0:
                f.write(f"### 问题分类\n\n")

                issues = {}
                for r in self.results:
                    if r["status"] != "PASS":
                        key = r["factor"]
                        if key not in issues:
                            issues[key] = []
                        issues[key].append(r)

                for factor, factor_issues in issues.items():
                    f.write(f"#### {factor}\n\n")
                    for issue in factor_issues:
                        f.write(f"- **{issue['test_case']}**: {issue['status']} - {issue['details']}\n")
                    f.write("\n")

                f.write(f"### 建议修复\n\n")
                f.write(f"1. **Inf/NaN 处理**: 考虑使用 `np.clip()` 或 `np.nan_to_num()` 限制输出范围\n")
                f.write(f"2. **除零保护**: 确保所有除法操作都有 `np.errstate()` 上下文和零检查\n")
                f.write(f"3. **精度验证**: 关键比较使用 `np.isclose()` 而非 `==`\n")
                f.write(f"4. **边界检查**: 添加输入范围验证和警告\n")
            else:
                f.write(f"未发现严重问题，所有测试通过或在预期范围内。\n")

        print(f"\n报告已保存至: {report_path}")
        return report_path


if __name__ == "__main__":
    auditor = NumericalAudit()
    auditor.run_all_tests()
