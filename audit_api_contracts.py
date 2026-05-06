#!/usr/bin/env python3
"""
API 契约与类型安全审计脚本

审计方向:
1. 数据源契约一致性 - AbstractDataSource 实现类的签名完整性
2. 返回类型一致性 - 关键接口的类型注解完整性
3. 类型注解准确性 - 公开 API 的类型注解覆盖率
"""

import inspect
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple, Optional

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


class APIContractAudit:
    """API 契约审计主类"""

    def __init__(self):
        self.issues: List[Dict] = []
        self.passed_checks: List[str] = []

    def add_issue(self, severity: str, category: str, description: str, location: str = None):
        """添加发现的问题"""
        self.issues.append({
            "severity": severity,  # P0 (critical), P1 (high), P2 (medium), P3 (low)
            "category": category,
            "description": description,
            "location": location
        })

    def add_pass(self, check: str):
        """记录通过的检查"""
        self.passed_checks.append(check)

    def get_all_data_source_adapters(self) -> List[type]:
        """获取所有继承 AbstractDataSource 的实现类"""
        adapters = []
        try:
            from analysis_v2.data.abstract_data_source import AbstractDataSource
            from analysis_v2.data import (
                akshare_adapter, baostock_adapter, bigquant_data_adapter,
                eastmoney_adapter, efinance_adapter, jk2bt_data_adapter,
                joinquant_adapter, joinquant_cli_adapter, lixinger_adapter,
                mock_adapter, mootdx_adapter, ricequant_adapter,
                thsquant_adapter, tickflow_adapter, tushare_adapter,
            )
            from analysis_v2.data.router import AutoDataSource

            modules = [
                akshare_adapter, baostock_adapter, bigquant_data_adapter,
                eastmoney_adapter, efinance_adapter, jk2bt_data_adapter,
                joinquant_adapter, joinquant_cli_adapter, lixinger_adapter,
                mock_adapter, mootdx_adapter, ricequant_adapter,
                thsquant_adapter, tickflow_adapter, tushare_adapter,
            ]

            for module in modules:
                for name, obj in inspect.getmembers(module, inspect.isclass):
                    if (
                        issubclass(obj, AbstractDataSource) and
                        obj is not AbstractDataSource
                    ):
                        adapters.append(obj)

            adapters.append(AutoDataSource)
        except Exception as e:
            self.add_issue("P2", "setup", f"加载适配器失败: {e}")

        return adapters

    def get_abstract_methods(self) -> Dict[str, inspect.Signature]:
        """获取 AbstractDataSource 的所有抽象方法和签名"""
        methods = {}
        try:
            from analysis_v2.data.abstract_data_source import AbstractDataSource

            for name, member in inspect.getmembers(AbstractDataSource, inspect.isfunction):
                if getattr(member, "__isabstractmethod__", False):
                    methods[name] = inspect.signature(member)
        except Exception as e:
            self.add_issue("P1", "setup", f"获取抽象方法失败: {e}")

        return methods

    def audit_data_source_contracts(self):
        """审计数据源契约一致性"""
        print("\n[审计 1/3] 数据源契约一致性...")
        adapters = self.get_all_data_source_adapters()
        abstract_methods = self.get_abstract_methods()

        if not adapters or not abstract_methods:
            self.add_issue("P1", "data_source", "无法获取适配器或抽象方法列表")
            return

        total_methods = len(abstract_methods)
        total_adapters = len(adapters)

        print(f"  发现 {total_adapters} 个数据源适配器")
        print(f"  抽象接口定义 {total_methods} 个方法")

        missing_count = 0
        signature_mismatch_count = 0

        for adapter_cls in adapters:
            adapter_name = adapter_cls.__name__

            for method_name, abstract_sig in abstract_methods.items():
                # 检查方法是否存在
                if not hasattr(adapter_cls, method_name):
                    self.add_issue(
                        "P0", "data_source",
                        f"{adapter_name} 缺少抽象方法 {method_name}",
                        f"{adapter_cls.__module__}"
                    )
                    missing_count += 1
                    continue

                # 检查签名
                adapter_method = getattr(adapter_cls, method_name)
                try:
                    adapter_sig = inspect.signature(adapter_method)

                    # 检查参数数量
                    abstract_params = list(abstract_sig.parameters.keys())
                    adapter_params = list(adapter_sig.parameters.keys())

                    # 移除 'self' 后比较
                    abstract_param_names = [p for p in abstract_params if p != 'self']
                    adapter_param_names = [p for p in adapter_params if p != 'self']

                    # 检查适配器参数是否包含所有抽象接口的参数（允许额外参数）
                    missing_params = set(abstract_param_names) - set(adapter_param_names)
                    if missing_params:
                        self.add_issue(
                            "P0", "data_source",
                            f"{adapter_name}.{method_name} 缺少参数: {', '.join(missing_params)}",
                            f"{adapter_cls.__module__}"
                        )
                        signature_mismatch_count += 1

                except Exception as e:
                    self.add_issue(
                        "P2", "data_source",
                        f"{adapter_name}.{method_name} 无法解析签名: {e}",
                        f"{adapter_cls.__module__}"
                    )

        if missing_count == 0 and signature_mismatch_count == 0:
            self.add_pass(f"所有 {total_adapters} 个适配器的 {total_methods} 个方法契约一致")
        else:
            self.add_issue(
                "P0" if missing_count > 0 else "P1",
                "data_source",
                f"发现 {missing_count} 个缺失方法, {signature_mismatch_count} 个签名不匹配"
            )

    def audit_return_type_annotations(self):
        """审计返回类型一致性"""
        print("\n[审计 2/3] 返回类型注解完整性...")
        try:
            from analysis_v2.data.abstract_data_source import AbstractDataSource

            methods_missing_return = []

            for name, member in inspect.getmembers(AbstractDataSource, inspect.isfunction):
                if getattr(member, "__isabstractmethod__", False):
                    sig = inspect.signature(member)
                    if sig.return_annotation == inspect.Parameter.empty:
                        methods_missing_return.append(name)

            if methods_missing_return:
                self.add_issue(
                    "P2", "return_type",
                    f"抽象方法缺少返回类型注解: {', '.join(methods_missing_return)}"
                )
            else:
                self.add_pass("所有抽象方法都有返回类型注解")

        except Exception as e:
            self.add_issue("P2", "return_type", f"审计返回类型失败: {e}")

    def audit_type_annotation_coverage(self):
        """审计类型注解覆盖率"""
        print("\n[审计 3/3] 类型注解覆盖率...")
        try:
            from analysis_v2.data.abstract_data_source import AbstractDataSource

            methods_without_annotations = []

            for name, member in inspect.getmembers(AbstractDataSource, inspect.isfunction):
                if getattr(member, "__isabstractmethod__", False):
                    sig = inspect.signature(member)
                    has_missing = False

                    for param_name, param in sig.parameters.items():
                        if param_name == 'self':
                            continue
                        if param.annotation == inspect.Parameter.empty:
                            has_missing = True
                            break

                    if has_missing:
                        methods_without_annotations.append(name)

            if methods_without_annotations:
                self.add_issue(
                    "P3", "type_coverage",
                    f"{len(methods_without_annotations)} 个抽象方法有未注解的参数"
                )
            else:
                self.add_pass("所有抽象方法的参数都有类型注解")

        except Exception as e:
            self.add_issue("P3", "type_coverage", f"审计类型覆盖率失败: {e}")

    def generate_report(self) -> str:
        """生成审计报告"""
        from datetime import datetime

        issue_counts = {
            "P0": len([i for i in self.issues if i["severity"] == "P0"]),
            "P1": len([i for i in self.issues if i["severity"] == "P1"]),
            "P2": len([i for i in self.issues if i["severity"] == "P2"]),
            "P3": len([i for i in self.issues if i["severity"] == "P3"]),
        }

        report_lines = []
        report_lines.append("# API 契约与类型安全审计报告")
        report_lines.append("")
        report_lines.append(f"- **审计时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("- **审计范围**: 数据源契约、返回类型一致性、类型注解覆盖率")
        report_lines.append("")

        # 摘要
        report_lines.append("## 审计摘要")
        report_lines.append("")
        report_lines.append("| 严重程度 | 数量 |")
        report_lines.append("|---------|------|")
        report_lines.append(f"| P0 (严重) | {issue_counts['P0']} |")
        report_lines.append(f"| P1 (高) | {issue_counts['P1']} |")
        report_lines.append(f"| P2 (中) | {issue_counts['P2']} |")
        report_lines.append(f"| P3 (低) | {issue_counts['P3']} |")
        report_lines.append("")
        report_lines.append(f"**通过检查**: {len(self.passed_checks)} 项")
        report_lines.append("")

        # 通过的检查
        if self.passed_checks:
            report_lines.append("## ✅ 通过的检查")
            report_lines.append("")
            for check in self.passed_checks:
                report_lines.append(f"- {check}")
            report_lines.append("")

        # 问题详情
        if self.issues:
            report_lines.append("## ❌ 发现的问题")
            report_lines.append("")

            for severity in ["P0", "P1", "P2", "P3"]:
                severity_issues = [i for i in self.issues if i["severity"] == severity]
                if severity_issues:
                    report_lines.append(f"### {severity} 问题")
                    report_lines.append("")
                    for issue in severity_issues:
                        loc = f" ({issue['location']})" if issue.get('location') else ""
                        report_lines.append(f"- **{issue['category']}**: {issue['description']}{loc}")
                    report_lines.append("")

        # 修复建议
        report_lines.append("## 修复建议")
        report_lines.append("")
        if issue_counts["P0"] > 0:
            report_lines.append("1. **P0 优先级**: 立即修复缺失的抽象方法实现")
        if issue_counts["P1"] > 0:
            report_lines.append("2. **P1 优先级**: 修复方法签名不匹配问题")
        if issue_counts["P2"] > 0:
            report_lines.append("3. **P2 优先级**: 添加缺失的返回类型注解")
        if issue_counts["P3"] > 0:
            report_lines.append("4. **P3 优先级**: 完善参数类型注解")
        if sum(issue_counts.values()) == 0:
            report_lines.append("无需要修复的问题！")

        return "\n".join(report_lines)

    def run_all_audits(self):
        """运行所有审计"""
        print("=" * 60)
        print("API 契约与类型安全审计")
        print("=" * 60)

        self.audit_data_source_contracts()
        self.audit_return_type_annotations()
        self.audit_type_annotation_coverage()

        print("\n" + "=" * 60)
        print("审计完成！")
        print("=" * 60)

        # 输出统计
        issue_counts = {
            "P0": len([i for i in self.issues if i["severity"] == "P0"]),
            "P1": len([i for i in self.issues if i["severity"] == "P1"]),
            "P2": len([i for i in self.issues if i["severity"] == "P2"]),
            "P3": len([i for i in self.issues if i["severity"] == "P3"]),
        }
        print(f"\n问题统计: P0={issue_counts['P0']}, P1={issue_counts['P1']}, "
              f"P2={issue_counts['P2']}, P3={issue_counts['P3']}")
        print(f"通过检查: {len(self.passed_checks)} 项")


def main():
    audit = APIContractAudit()
    audit.run_all_audits()

    # 生成报告
    report = audit.generate_report()

    # 保存报告
    from datetime import datetime
    docs_dir = project_root / "docs"
    docs_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = docs_dir / f"api_contract_audit_{timestamp}.md"
    report_file.write_text(report, encoding='utf-8')

    print(f"\n审计报告已保存到: {report_file}")
    print(f"\n报告预览:\n{'-' * 60}\n{report[:500]}...\n")

    # 如果有 P0 问题，退出码为 1
    has_p0 = any(i["severity"] == "P0" for i in audit.issues)
    return 1 if has_p0 else 0


if __name__ == "__main__":
    sys.exit(main())
