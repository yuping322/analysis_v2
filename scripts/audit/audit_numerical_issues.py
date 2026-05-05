#!/usr/bin/env python3
"""
代码库数值安全问题审计

扫描代码库，查找潜在的数值问题模式
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import ast
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple


def find_python_files(root_dir: str) -> List[Path]:
    """查找所有 Python 文件"""
    python_files = []
    for path in Path(root_dir).rglob("*.py"):
        # 排除一些目录
        if any(part in path.parts for part in [".venv", "venv", "__pycache__", ".git"]):
            continue
        python_files.append(path)
    return python_files


class NumericalIssueFinder(ast.NodeVisitor):
    """AST 访问者，查找数值问题"""

    def __init__(self):
        self.issues: List[Dict[str, Any]] = []
        self.current_file: str = ""

    def visit_FunctionDef(self, node):
        """访问函数定义"""
        self.current_function = node.name
        self.generic_visit(node)

    def visit_BinOp(self, node):
        """检查二元运算"""
        # 检查除法（排除整数除法 // 和 safe_divide 内部）
        if isinstance(node.op, ast.Div) and not isinstance(node.op, ast.FloorDiv):
            # 排除 safe_divide 函数内部
            func_name = getattr(self, 'current_function', '')
            if func_name in ('safe_divide', '_safe_divide'):
                self.generic_visit(node)
                return
            line = node.lineno
            # 判断是否为整数除法（两个操作数都是整数字面量或很明显是整数）
            is_int_div = (
                (isinstance(node.left, ast.Constant) and isinstance(node.left.value, int)
                 and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int))
                or (isinstance(node.left, ast.Call) and isinstance(node.left.func, ast.Name)
                    and node.left.func.id in ('len', 'int'))
                or (isinstance(node.right, ast.Call) and isinstance(node.right.func, ast.Name)
                    and node.right.func.id in ('len', 'int'))
            )
            if not is_int_div:
                self.issues.append({
                    "type": "division",
                    "file": self.current_file,
                    "function": func_name,
                    "line": line,
                    "warning": "Direct division without safe_divide wrapper"
                })
        self.generic_visit(node)

    def _is_float_expr(self, node) -> bool:
        """判断表达式是否可能产生浮点数"""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, float)
        if isinstance(node, ast.Attribute) and node.attr in ('close', 'high', 'low', 'open', 'volume'):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Mult, ast.Sub, ast.Add)):
            return True
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                if func.attr in ('mean', 'std', 'var', 'sum', 'max', 'min', 'pct_change', 'shift'):
                    return True
        return False

    def visit_Compare(self, node):
        """检查浮点数相等比较"""
        if isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            if self._is_float_expr(node.left) or self._is_float_expr(node.right):
                line = node.lineno
                self.issues.append({
                    "type": "float_comparison",
                    "file": self.current_file,
                    "function": getattr(self, 'current_function', 'unknown'),
                    "line": line,
                    "warning": "Potential float equality comparison, consider using np.isclose"
                })
        self.generic_visit(node)

    def _has_protection(self, node, func_name: str) -> bool:
        """检查函数调用是否有输入保护（clip, abs, max等）"""
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Attribute):
                    if child.func.attr in ('clip', 'maximum', 'where'):
                        return True
        return False

    def visit_Call(self, node):
        """检查函数调用"""
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
            if func_name in ['log', 'log10', 'log2', 'exp', 'sqrt']:
                # 跳过保护上下文内的调用
                if self._has_protection(node, func_name):
                    self.generic_visit(node)
                    return
                line = node.lineno
                self.issues.append({
                    "type": "math_function",
                    "file": self.current_file,
                    "function": getattr(self, 'current_function', 'unknown'),
                    "line": line,
                    "function_name": func_name,
                    "warning": f"Use of np.{func_name}, check for invalid inputs (negative, zero)"
                })
        self.generic_visit(node)


def scan_file_for_issues(file_path: Path) -> List[Dict[str, Any]]:
    """扫描单个文件的问题"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    issues = []

    # 1. AST 分析
    try:
        tree = ast.parse(content)
        finder = NumericalIssueFinder()
        finder.current_file = str(file_path)
        finder.visit(tree)
        issues.extend(finder.issues)
    except Exception as e:
        issues.append({
            "type": "parse_error",
            "file": str(file_path),
            "error": str(e)
        })

    # 2. 正则表达式检查（仅补充 AST 未覆盖的 safe_divide 调用检测）
    # 检查已有的 safe_divide 调用是否用了 fill_value 参数
    safe_divide_pattern = r'safe_divide\s*\(([^)]+)\)'
    for match in re.finditer(safe_divide_pattern, content):
        line_no = content.count('\n', 0, match.start()) + 1
        args = match.group(1)
        # 如果没有 fill_value 参数
        if ',' in args and len(args.split(',')) < 3:
            issues.append({
                "type": "safe_divide_no_fill",
                "file": str(file_path),
                "line": line_no,
                "match": match.group(0),
                "warning": "safe_divide called without explicit fill_value"
            })

    return issues


def audit_numerical_safety(root_dir: str) -> Dict[str, Any]:
    """执行数值安全审计"""
    python_files = find_python_files(root_dir)

    all_issues = []
    files_scanned = 0

    print(f"Scanning {len(python_files)} Python files...")

    for file_path in python_files:
        files_scanned += 1
        if files_scanned % 10 == 0:
            print(f"  Scanned {files_scanned}/{len(python_files)}...")

        issues = scan_file_for_issues(file_path)
        all_issues.extend(issues)

    # 汇总
    summary = {
        "files_scanned": files_scanned,
        "total_issues": len(all_issues),
        "issues_by_type": {},
        "issues": all_issues
    }

    # 按类型统计
    for issue in all_issues:
        issue_type = issue.get("type", "unknown")
        if issue_type not in summary["issues_by_type"]:
            summary["issues_by_type"][issue_type] = 0
        summary["issues_by_type"][issue_type] += 1

    return summary


def generate_audit_report(audit_result: Dict[str, Any], output_file: str):
    """生成审计报告"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# 代码库数值安全审计报告\n\n")
        f.write(f"**审计时间**: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## 审计摘要\n\n")
        f.write(f"- 扫描文件数: {audit_result['files_scanned']}\n")
        f.write(f"- 发现问题数: {audit_result['total_issues']}\n\n")

        f.write("### 问题类型分布\n\n")
        for issue_type, count in audit_result['issues_by_type'].items():
            f.write(f"- {issue_type}: {count}\n")
        f.write("\n")

        f.write("## 详细问题列表\n\n")

        # 按文件分组
        issues_by_file: Dict[str, List] = {}
        for issue in audit_result['issues']:
            file = issue.get('file', 'unknown')
            if file not in issues_by_file:
                issues_by_file[file] = []
            issues_by_file[file].append(issue)

        for file, issues in sorted(issues_by_file.items()):
            f.write(f"### {file}\n\n")
            for issue in issues:
                line = issue.get('line', 'unknown')
                warning = issue.get('warning', '')
                match = issue.get('match', '')
                f.write(f"- 第 {line} 行: {warning}")
                if match:
                    f.write(f" `{match}`")
                f.write("\n")
            f.write("\n")

        f.write("## 最佳实践建议\n\n")
        f.write("""1. **使用 safe_divide 代替直接除法**
2. **使用 np.isclose 比较浮点数是否相等**
3. **使用 np.errstate 上下文管理数值警告**
4. **验证对数/指数/平方根的输入范围**
5. **检查计算结果的有限性 (np.isfinite)**
6. **在滚动窗口计算中设置合理的 min_periods**
        """)

    print(f"审计报告已保存到: {output_file}")


def main():
    """主函数"""
    root_dir = "alt_data_pipeline"
    if not os.path.exists(root_dir):
        print(f"Directory {root_dir} not found, using current directory")
        root_dir = "."

    print("=" * 60)
    print("代码库数值安全审计")
    print("=" * 60)

    audit_result = audit_numerical_safety(root_dir)

    print(f"\n扫描完成!")
    print(f"  文件数: {audit_result['files_scanned']}")
    print(f"  问题数: {audit_result['total_issues']}")
    print(f"\n问题分布:")
    for issue_type, count in audit_result['issues_by_type'].items():
        print(f"  {issue_type}: {count}")

    # 生成报告
    os.makedirs("docs", exist_ok=True)
    timestamp = __import__('datetime').datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"docs/codebase_numerical_audit_{timestamp}.md"
    generate_audit_report(audit_result, output_file)


if __name__ == "__main__":
    main()
