
#!/usr/bin/env python3
"""
因子随机抽样验证脚本

从已注册的因子中随机抽样，验证其计算是否正常，发现运行时的崩溃、NaN 泛滥、时间对齐等问题。
"""

import os
import sys
import random
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入因子模块
from analysis_v2.factors import FactorRegistry, FactorBase

# 问题优先级定义
PRIORITY_P0 = "P0"  # 崩溃/异常
PRIORITY_P1 = "P1"  # 数值错误或类型错误
PRIORITY_P2 = "P2"  # 边界条件问题（高 NaN、时间不对齐等）

class FactorValidator:
    """因子验证器"""

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        random.seed(random_seed)
        np.random.seed(random_seed)

        # 验证结果存储
        self.results: List[Dict[str, Any]] = []
        self.issues: List[Dict[str, Any]] = []

        # 测试配置
        self.test_symbol = "000001.XSHE"
        self.test_dates: List[str] = []

    def generate_test_dates(self, num_dates: int = 3) -&gt; List[str]:
        """生成测试日期"""
        today = datetime.now()
        dates = []
        for i in range(num_dates):
            days_ago = (i + 1) * 30  # 每个测试日期间隔30天
            test_date = (today - timedelta(days=days_ago)).strftime("%Y-%m-%d")
            dates.append(test_date)
        return dates

    def get_all_registered_factors(self) -&gt; Dict[str, List[str]]:
        """获取所有已注册的因子，按类别分组"""
        try:
            categories = FactorRegistry.list_categories()
            factor_dict = {}
            for cat in categories:
                factors = FactorRegistry.list_factors(category=cat)
                if factors:
                    factor_dict[cat] = factors
            return factor_dict
        except Exception as e:
            logger.error(f"获取因子列表失败: {e}")
            return {}

    def sample_factors(self, factor_dict: Dict[str, List[str]], num_samples: int = 20) -&gt; List[Tuple[str, str]]:
        """从不同类别中随机抽样因子"""
        all_factors = []
        for cat, factors in factor_dict.items():
            for f in factors:
                all_factors.append((cat, f))

        if len(all_factors) &lt;= num_samples:
            return all_factors

        # 按类别分层抽样
        sampled = []
        categories = list(factor_dict.keys())
        per_category = max(1, num_samples // len(categories)) if categories else num_samples

        for cat in categories:
            factors = factor_dict[cat]
            sample_size = min(per_category, len(factors))
            cat_sample = random.sample(factors, sample_size)
            sampled.extend([(cat, f) for f in cat_sample])

        # 如果还不够，随机补充
        if len(sampled) &lt; num_samples:
            remaining = [f for f in all_factors if f not in sampled]
            additional = random.sample(remaining, min(num_samples - len(sampled), len(remaining)))
            sampled.extend(additional)

        # 如果超过，随机截断
        if len(sampled) &gt; num_samples:
            sampled = random.sample(sampled, num_samples)

        return sampled

    def validate_factor(self, category: str, factor_name: str, test_date: str) -&gt; Dict[str, Any]:
        """验证单个因子"""
        result = {
            "factor": factor_name,
            "category": category,
            "test_date": test_date,
            "success": False,
            "error": None,
            "return_type": None,
            "nan_ratio": None,
            "index_valid": None,
            "value_range_valid": None,
            "duration_ms": None
        }

        start_time = datetime.now()

        try:
            factor = FactorRegistry.get(factor_name)
            logger.info(f"验证因子: {factor_name} (类别: {category})")

            # 尝试计算因子
            computed = factor.compute(self.test_symbol, end_date=test_date)

            # 验证返回类型
            if isinstance(computed, pd.Series):
                result["return_type"] = "Series"
                series = computed
            elif isinstance(computed, pd.DataFrame):
                result["return_type"] = "DataFrame"
                # 取第一列进行验证
                if len(computed.columns) &gt; 0:
                    series = computed.iloc[:, 0]
                else:
                    series = pd.Series(dtype=float)
            else:
                result["return_type"] = type(computed).__name__
                self._add_issue(PRIORITY_P1, factor_name, category, f"返回类型错误: {type(computed)}")
                return result

            # 验证索引
            if not series.empty:
                if pd.api.types.is_datetime64_any_dtype(series.index):
                    result["index_valid"] = True
                else:
                    result["index_valid"] = False
                    self._add_issue(PRIORITY_P2, factor_name, category, "索引不是日期类型")
            else:
                result["index_valid"] = None  # 空数据，无法判断

            # 计算 NaN 比例
            if not series.empty:
                nan_ratio = series.isna().sum() / len(series)
                result["nan_ratio"] = nan_ratio
                if nan_ratio &gt; 0.5 and category != "financials":  # 财务因子除外
                    self._add_issue(PRIORITY_P2, factor_name, category, f"NaN 比例过高: {nan_ratio:.2%}")

            # 验证值范围（针对特定因子）
            if not series.empty:
                valid, reason = self._check_value_range(factor_name, series)
                result["value_range_valid"] = valid
                if not valid and reason:
                    self._add_issue(PRIORITY_P2, factor_name, category, reason)

            result["success"] = True

        except ImportError as e:
            result["error"] = f"ImportError: {e}"
            logger.warning(f"因子 {factor_name} 缺少依赖，跳过: {e}")
            # 缺少依赖不算严重问题，不记录到 issues

        except Exception as e:
            result["error"] = str(e)
            self._add_issue(PRIORITY_P0, factor_name, category, f"计算崩溃: {e}")
            logger.error(f"因子 {factor_name} 计算失败: {e}", exc_info=True)

        finally:
            duration = (datetime.now() - start_time).total_seconds() * 1000
            result["duration_ms"] = duration

        return result

    def _check_value_range(self, factor_name: str, series: pd.Series) -&gt; Tuple[bool, Optional[str]]:
        """检查值范围是否合理"""
        if series.empty or series.isna().all():
            return True, None

        name_lower = factor_name.lower()

        # RSI 应该在 0-100 之间
        if "rsi" in name_lower:
            min_val, max_val = series.min(), series.max()
            if min_val &lt; 0 or max_val &gt; 100:
                return False, f"RSI 值范围异常: [{min_val:.2f}, {max_val:.2f}]，预期 [0, 100]"

        # 波动率应该 &gt;= 0
        if "volatility" in name_lower or "vol" in name_lower:
            min_val = series.min()
            if min_val &lt; 0:
                return False, f"波动率为负: {min_val:.2f}"

        return True, None

    def _add_issue(self, priority: str, factor_name: str, category: str, description: str):
        """添加问题记录"""
        self.issues.append({
            "priority": priority,
            "factor": factor_name,
            "category": category,
            "description": description,
            "timestamp": datetime.now().isoformat()
        })

    def run_validation(self, num_factors: int = 20, num_dates: int = 3) -&gt; Dict[str, Any]:
        """运行完整的验证流程"""
        logger.info("=" * 60)
        logger.info("开始因子验证")
        logger.info("=" * 60)

        # 1. 获取所有因子
        factor_dict = self.get_all_registered_factors()
        if not factor_dict:
            logger.error("没有找到已注册的因子")
            return {"success": False, "error": "没有找到已注册的因子"}

        total_factors = sum(len(f) for f in factor_dict.values())
        logger.info(f"发现 {total_factors} 个因子，分布在 {len(factor_dict)} 个类别中")
        for cat, factors in factor_dict.items():
            logger.info(f"  - {cat}: {len(factors)} 个")

        # 2. 抽样因子
        sampled_factors = self.sample_factors(factor_dict, num_factors)
        logger.info(f"抽样 {len(sampled_factors)} 个因子进行验证")

        # 3. 生成测试日期
        self.test_dates = self.generate_test_dates(num_dates)
        logger.info(f"测试日期: {self.test_dates}")

        # 4. 逐个验证
        for category, factor_name in sampled_factors:
            for test_date in self.test_dates:
                result = self.validate_factor(category, factor_name, test_date)
                self.results.append(result)

        # 5. 生成报告
        report = self._generate_report(factor_dict, sampled_factors)

        logger.info("=" * 60)
        logger.info("验证完成")
        logger.info(f"  - 成功: {sum(1 for r in self.results if r['success'])}")
        logger.info(f"  - 失败: {sum(1 for r in self.results if not r['success'])}")
        logger.info(f"  - 发现问题: {len(self.issues)}")
        logger.info("=" * 60)

        return report

    def _generate_report(self, factor_dict: Dict[str, List[str]], sampled_factors: List[Tuple[str, str]]) -&gt; Dict[str, Any]:
        """生成验证报告"""
        # 统计数据
        total_tests = len(self.results)
        success_tests = sum(1 for r in self.results if r['success'])
        failed_tests = total_tests - success_tests

        # 按优先级统计问题
        p0_issues = [i for i in self.issues if i['priority'] == PRIORITY_P0]
        p1_issues = [i for i in self.issues if i['priority'] == PRIORITY_P1]
        p2_issues = [i for i in self.issues if i['priority'] == PRIORITY_P2]

        # 覆盖率统计
        covered_categories = set(cat for cat, _ in sampled_factors)
        all_categories = set(factor_dict.keys())
        coverage = {
            "total_categories": len(all_categories),
            "covered_categories": len(covered_categories),
            "uncovered_categories": list(all_categories - covered_categories),
            "category_breakdown": {}
        }

        for cat in all_categories:
            total_in_cat = len(factor_dict.get(cat, []))
            sampled_in_cat = sum(1 for c, _ in sampled_factors if c == cat)
            coverage["category_breakdown"][cat] = {
                "total": total_in_cat,
                "sampled": sampled_in_cat,
                "percentage": sampled_in_cat / total_in_cat * 100 if total_in_cat &gt; 0 else 0
            }

        return {
            "timestamp": datetime.now().isoformat(),
            "random_seed": self.random_seed,
            "summary": {
                "total_tests": total_tests,
                "success_tests": success_tests,
                "failed_tests": failed_tests,
                "success_rate": success_tests / total_tests * 100 if total_tests &gt; 0 else 0
            },
            "issues": {
                "total": len(self.issues),
                "P0": p0_issues,
                "P1": p1_issues,
                "P2": p2_issues
            },
            "coverage": coverage,
            "sampled_factors": sampled_factors,
            "test_dates": self.test_dates,
            "detailed_results": self.results
        }


def save_report_to_markdown(report: Dict[str, Any], output_dir: str = "docs"):
    """将报告保存为 Markdown 文件"""
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"factor_validation_{timestamp}.md"
    filepath = os.path.join(output_dir, filename)

    # 构建 Markdown 内容
    md_content = f"""# 因子验证报告

生成时间: {report['timestamp']}
随机种子: {report['random_seed']}

## 执行摘要

| 指标 | 数值 |
|------|------|
| 总测试次数 | {report['summary']['total_tests']} |
| 成功 | {report['summary']['success_tests']} |
| 失败 | {report['summary']['failed_tests']} |
| 成功率 | {report['summary']['success_rate']:.2f}% |

## 发现的问题

### P0 - 崩溃/异常 ({len(report['issues']['P0'])})

"""

    if report['issues']['P0']:
        md_content += "| 因子 | 类别 | 描述 |\n"
        md_content += "|------|------|------|\n"
        for issue in report['issues']['P0']:
            md_content += f"| {issue['factor']} | {issue['category']} | {issue['description']} |\n"
    else:
        md_content += "无 P0 问题\n"

    md_content += f"\n### P1 - 数值错误或类型错误 ({len(report['issues']['P1'])})\n\n"

    if report['issues']['P1']:
        md_content += "| 因子 | 类别 | 描述 |\n"
        md_content += "|------|------|------|\n"
        for issue in report['issues']['P1']:
            md_content += f"| {issue['factor']} | {issue['category']} | {issue['description']} |\n"
    else:
        md_content += "无 P1 问题\n"

    md_content += f"\n### P2 - 边界条件问题 ({len(report['issues']['P2'])})\n\n"

    if report['issues']['P2']:
        md_content += "| 因子 | 类别 | 描述 |\n"
        md_content += "|------|------|------|\n"
        for issue in report['issues']['P2']:
            md_content += f"| {issue['factor']} | {issue['category']} | {issue['description']} |\n"
    else:
        md_content += "无 P2 问题\n"

    md_content += "\n## 覆盖率分析\n\n"
    md_content += f"- 总类别数: {report['coverage']['total_categories']}\n"
    md_content += f"- 覆盖类别数: {report['coverage']['covered_categories']}\n"

    if report['coverage']['uncovered_categories']:
        md_content += f"- 未覆盖类别: {', '.join(report['coverage']['uncovered_categories'])}\n"

    md_content += "\n### 各类别覆盖情况\n\n"
    md_content += "| 类别 | 总数 | 抽样 | 覆盖率 |\n"
    md_content += "|------|------|------|--------|\n"
    for cat, stats in report['coverage']['category_breakdown'].items():
        md_content += f"| {cat} | {stats['total']} | {stats['sampled']} | {stats['percentage']:.2f}% |\n"

    md_content += "\n## 抽样因子列表\n\n"
    md_content += "| 因子 | 类别 |\n"
    md_content += "|------|------|\n"
    for cat, factor in report['sampled_factors']:
        md_content += f"| {factor} | {cat} |\n"

    md_content += f"\n## 测试日期\n\n"
    md_content += f"- {', '.join(report['test_dates'])}\n"

    # 写入文件
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(md_content)

    logger.info(f"报告已保存到: {filepath}")
    return filepath


def main():
    """主函数"""
    validator = FactorValidator(random_seed=42)
    report = validator.run_validation(num_factors=20, num_dates=3)

    # 保存报告
    try:
        report_path = save_report_to_markdown(report, output_dir="docs")
        print(f"\n验证完成！报告已保存到: {report_path}")
    except Exception as e:
        logger.error(f"保存报告失败: {e}")
        # 打印简单报告
        print(f"\n验证完成！发现 {len(report['issues']['P0'])} 个 P0 问题，{len(report['issues']['P1'])} 个 P1 问题，{len(report['issues']['P2'])} 个 P2 问题")

    # 返回退出码
    if report['issues']['P0']:
        return 1  # 有 P0 问题，非零退出码
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

