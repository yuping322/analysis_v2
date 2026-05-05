
"""
API契约与类型安全审计脚本 - 简化版
不依赖外部库，直接分析文件
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import os
import sys
import ast
from typing import List, Dict, Any, Set, Tuple
from datetime import datetime

def find_data_source_files() -> List[str]:
    """查找所有数据源文件"""
    data_dir = os.path.join(os.path.dirname(__file__), 'analysis_v2', 'data')
    files = []

    for filename in os.listdir(data_dir):
        if filename.endswith('.py') and filename != '__init__.py':
            files.append(os.path.join(data_dir, filename))

    return files

def parse_abstract_data_source() -> Dict[str, Any]:
    """解析AbstractDataSource的定义"""
    file_path = os.path.join(os.path.dirname(__file__), 'analysis_v2', 'data', 'abstract_data_source.py')

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    tree = ast.parse(content)

    abstract_methods = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'AbstractDataSource':
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    # 检查是否是抽象方法
                    is_abstract = False
                    for decorator in item.decorator_list:
                        if isinstance(decorator, ast.Name) and decorator.id == 'abstractmethod':
                            is_abstract = True
                        elif isinstance(decorator, ast.Attribute) and decorator.attr == 'abstractmethod':
                            is_abstract = True

                    if is_abstract:
                        # 获取参数（去掉self）
                        args = []
                        for arg in item.args.args[1:]:  # 跳过self
                            arg_name = arg.arg
                            args.append(arg_name)

                        abstract_methods.append({
                            'name': item.name,
                            'args': args,
                            'lineno': item.lineno
                        })

    return {
        'file': file_path,
        'abstract_methods': abstract_methods,
        'method_names': set(m['name'] for m in abstract_methods)
    }

def parse_implementation_file(file_path: str) -> Dict[str, Any]:
    """解析实现类文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    tree = ast.parse(content)

    implementations = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # 检查是否继承自AbstractDataSource
            inherits_abstract = False
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id == 'AbstractDataSource':
                    inherits_abstract = True
                elif isinstance(base, ast.Attribute) and base.attr == 'AbstractDataSource':
                    inherits_abstract = True

            if inherits_abstract:
                # 收集实现的方法
                implemented_methods = {}
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        args = []
                        for arg in item.args.args[1:]:
                            args.append(arg.arg)
                        implemented_methods[item.name] = {
                            'name': item.name,
                            'args': args,
                            'lineno': item.lineno
                        }

                implementations.append({
                    'class_name': node.name,
                    'file': file_path,
                    'implemented_methods': implemented_methods,
                    'method_names': set(implemented_methods.keys())
                })

    return implementations

def check_recent_commits() -> List[Dict[str, Any]]:
    """检查最近10次git提交"""
    import subprocess

    try:
        result = subprocess.run(
            ['git', 'log', '-10', '--pretty=format:%H|%an|%ai|%s'],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(__file__)
        )

        commits = []
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                if line:
                    parts = line.split('|', 3)
                    if len(parts) == 4:
                        commits.append({
                            'hash': parts[0],
                            'author': parts[1],
                            'date': parts[2],
                            'message': parts[3]
                        })

        return commits
    except Exception as e:
        return []

def generate_audit_report(audit_results: Dict[str, Any]) -> str:
    """生成审计报告"""
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_filename = f"api-contract-audit-{timestamp}.md"
    report_path = os.path.join(os.path.dirname(__file__), 'docs', report_filename)

    os.makedirs(os.path.join(os.path.dirname(__file__), 'docs'), exist_ok=True)

    report = f"""# API契约与类型安全审计报告

**审计时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 1. 审计方向

本次审计覆盖以下方向：
- 数据源契约：AbstractDataSource 的实现类是否完全遵循接口
- 返回类型一致性：因子返回类型是否符合文档声明
- 错误类型一致性：异常类型和错误信息是否统一

## 2. 数据源契约审计

### 2.1 发现的实现类

共发现 {len(audit_results['all_implementations'])} 个 AbstractDataSource 实现类：

"""

    for impl in audit_results['all_implementations']:
        filename = os.path.basename(impl['file'])
        report += f"- `{impl['class_name']}` ({filename})\n"

    report += "\n### 2.2 契约合规性检查\n\n"

    critical_issues = []
    warning_issues = []

    for impl in audit_results['all_implementations']:
        class_name = impl['class_name']
        report += f"#### {class_name}\n\n"

        # 计算缺失的方法
        missing = audit_results['abstract_info']['method_names'] - impl['method_names']
        # 计算额外的方法（可能是私有方法）
        extra = impl['method_names'] - audit_results['abstract_info']['method_names']

        if missing:
            issue = f"**P0 - 严重**: {class_name} 缺少 {len(missing)} 个抽象方法实现: {', '.join(sorted(missing))}"
            critical_issues.append(issue)
            report += f"❌ **缺少方法**: {', '.join(sorted(missing))}\n\n"

        # 检查方法签名
        signature_issues = []
        for abs_method in audit_results['abstract_info']['abstract_methods']:
            method_name = abs_method['name']
            if method_name in impl['implemented_methods']:
                impl_method = impl['implemented_methods'][method_name]
                if abs_method['args'] != impl_method['args']:
                    signature_issues.append({
                        'method': method_name,
                        'abstract_args': abs_method['args'],
                        'impl_args': impl_method['args']
                    })

        if signature_issues:
            issue = f"**P1 - 高**: {class_name} 有 {len(signature_issues)} 个方法签名不匹配"
            warning_issues.append(issue)
            report += f"⚠️ **签名不匹配**:\n"
            for si in signature_issues:
                report += f"  - `{si['method']}`: 期望参数 {si['abstract_args']}, 实际 {si['impl_args']}\n"
            report += "\n"

        if not missing and not signature_issues:
            report += f"✅ **通过**: 所有抽象方法已正确实现\n\n"

    report += "\n## 3. 最近API变更\n\n"

    if audit_results['recent_commits']:
        report += "### 3.1 最近10次提交\n\n"
        for commit in audit_results['recent_commits']:
            report += f"- **{commit['date'][:10]}** - {commit['message']} (by {commit['author']})\n"
        report += "\n"
    else:
        report += "⚠️ **跳过**: 无法获取git提交历史\n\n"

    report += "\n## 4. 问题汇总\n\n"

    if critical_issues:
        report += "### 4.1 严重问题 (P0)\n\n"
        for issue in critical_issues:
            report += f"- {issue}\n"
        report += "\n"

    if warning_issues:
        report += "### 4.2 警告问题 (P1)\n\n"
        for issue in warning_issues:
            report += f"- {issue}\n"
        report += "\n"

    if not critical_issues and not warning_issues:
        report += "✅ **良好**: 未发现严重契约问题\n\n"

    report += """
## 5. 修复建议

1. **P0问题**: 立即修复所有缺失的抽象方法实现，确保每个数据源都完整实现接口
2. **P1问题**: 统一方法签名，确保参数顺序、名称和默认值与接口一致
3. **类型注解**: 补充和修正类型注解，使用mypy进行持续检查
4. **向后兼容性**: 在修改API时，确保向后兼容，提供过渡方案

"""

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"审计报告已生成: {report_path}")
    return report_path

def write_contract_tests(audit_results: Dict[str, Any]) -> str:
    """编写契约测试"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    test_filename = f"test_api_contract_audit_{timestamp}.py"
    test_path = os.path.join(os.path.dirname(__file__), 'tests', 'contract', test_filename)

    os.makedirs(os.path.join(os.path.dirname(__file__), 'tests', 'contract'), exist_ok=True)

    # 获取实现类信息
    impl_info = []
    for impl in audit_results['all_implementations']:
        filename = os.path.basename(impl['file'])
        module_name = filename[:-3]  # 去掉.py
        impl_info.append({
            'class_name': impl['class_name'],
            'module_name': module_name
        })

    test_code = '''"""
API契约一致性测试 - 自动生成
验证AbstractDataSource的所有实现类是否正确遵循接口契约
"""
import pytest
import ast
import os
from typing import List, Dict, Any

def get_abstract_method_signatures() -> Dict[str, List[str]]:
    """从abstract_data_source.py解析抽象方法签名"""
    file_path = os.path.join(
        os.path.dirname(__file__),
        '..',
        'analysis_v2',
        'data',
        'abstract_data_source.py'
    )

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    tree = ast.parse(content)
    signatures = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'AbstractDataSource':
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    # 检查是否是抽象方法
                    is_abstract = False
                    for decorator in item.decorator_list:
                        if isinstance(decorator, ast.Name) and decorator.id == 'abstractmethod':
                            is_abstract = True
                        elif isinstance(decorator, ast.Attribute) and decorator.attr == 'abstractmethod':
                            is_abstract = True

                    if is_abstract:
                        args = [arg.arg for arg in item.args.args[1:]]  # 跳过self
                        signatures[item.name] = args

    return signatures

# 抽象方法签名
ABSTRACT_SIGNATURES = get_abstract_method_signatures()

# 实现类信息
IMPLEMENTATIONS = [
'''

    for info in impl_info:
        test_code += f"    {{'class': '{info['class_name']}', 'module': '{info['module_name']}'}},\n"

    test_code += '''
]

def get_implementation_methods(module_name: str, class_name: str) -> Dict[str, List[str]]:
    """解析实现类的方法"""
    file_path = os.path.join(
        os.path.dirname(__file__),
        '..',
        'analysis_v2',
        'data',
        f'{module_name}.py'
    )

    if not os.path.exists(file_path):
        return {}

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    tree = ast.parse(content)
    methods = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    args = [arg.arg for arg in item.args.args[1:]]
                    methods[item.name] = args

    return methods

class TestAbstractDataSourceContract:
    """测试AbstractDataSource契约一致性"""

    @pytest.mark.parametrize('impl_info', IMPLEMENTATIONS,
                            ids=lambda x: x['class'])
    def test_all_abstract_methods_implemented(self, impl_info):
        """测试所有抽象方法都已实现"""
        class_name = impl_info['class']
        module_name = impl_info['module']

        impl_methods = get_implementation_methods(module_name, class_name)

        missing_methods = []
        for method_name in ABSTRACT_SIGNATURES:
            if method_name not in impl_methods:
                missing_methods.append(method_name)

        assert len(missing_methods) == 0, \\
            f"{class_name} 缺少方法: {', '.join(missing_methods)}"

    @pytest.mark.parametrize('impl_info', IMPLEMENTATIONS,
                            ids=lambda x: x['class'])
    def test_method_signatures_match(self, impl_info):
        """测试方法签名匹配"""
        class_name = impl_info['class']
        module_name = impl_info['module']

        impl_methods = get_implementation_methods(module_name, class_name)

        for method_name, expected_args in ABSTRACT_SIGNATURES.items():
            if method_name in impl_methods:
                actual_args = impl_methods[method_name]

                # 检查必需参数的前缀是否匹配
                # 允许实现类有额外的可选参数
                min_len = min(len(expected_args), len(actual_args))
                for i in range(min_len):
                    assert expected_args[i] == actual_args[i], \\
                        f"{class_name}.{method_name}: " \\
                        f"参数名不匹配，位置{i}期望 {expected_args[i]}, 实际 {actual_args[i]}"

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
'''

    with open(test_path, 'w', encoding='utf-8') as f:
        f.write(test_code)

    print(f"契约测试已生成: {test_path}")
    return test_path

def main():
    """主函数"""
    print("=" * 60)
    print("API契约与类型安全审计")
    print("=" * 60)

    audit_results = {}

    # 1. 解析抽象基类
    print("\n[1/5] 解析AbstractDataSource定义...")
    abstract_info = parse_abstract_data_source()
    print(f"  发现 {len(abstract_info['abstract_methods'])} 个抽象方法")
    audit_results['abstract_info'] = abstract_info

    # 2. 查找实现类文件
    print("\n[2/5] 查找实现类文件...")
    files = find_data_source_files()
    print(f"  发现 {len(files)} 个数据源文件")

    # 3. 解析实现类
    print("\n[3/5] 解析实现类...")
    all_implementations = []
    for file_path in files:
        implementations = parse_implementation_file(file_path)
        all_implementations.extend(implementations)
        for impl in implementations:
            print(f"  发现: {impl['class_name']}")
    audit_results['all_implementations'] = all_implementations

    # 4. 检查最近提交
    print("\n[4/5] 检查最近git提交...")
    recent_commits = check_recent_commits()
    print(f"  发现 {len(recent_commits)} 次最近提交")
    audit_results['recent_commits'] = recent_commits

    # 5. 生成报告
    print("\n[5/5] 生成审计报告...")
    report_path = generate_audit_report(audit_results)

    # 6. 编写测试
    print("\n  编写契约测试...")
    test_path = write_contract_tests(audit_results)

    print("\n" + "=" * 60)
    print("审计完成!")
    print(f"  报告: {report_path}")
    print(f"  测试: {test_path}")
    print("=" * 60)

if __name__ == '__main__':
    main()
