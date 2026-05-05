"""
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
    {'class': 'THSQuantDataSource', 'module': 'thsquant_adapter'},
    {'class': 'BaoStockDataSource', 'module': 'baostock_adapter'},
    {'class': 'RiceQuantDataSource', 'module': 'ricequant_adapter'},
    {'class': 'TushareDataSource', 'module': 'tushare_adapter'},
    {'class': 'EastMoneyDataSource', 'module': 'eastmoney_adapter'},
    {'class': 'LixingerDataSource', 'module': 'lixinger_adapter'},
    {'class': 'MockDataSource', 'module': 'mock_adapter'},
    {'class': 'JoinQuantDataSource', 'module': 'joinquant_adapter'},
    {'class': 'JoinQuantCLIAdapter', 'module': 'joinquant_cli_adapter'},
    {'class': 'TickFlowDataSource', 'module': 'tickflow_adapter'},
    {'class': 'Jk2btDataAdapter', 'module': 'jk2bt_data_adapter'},
    {'class': 'AutoDataSource', 'module': 'router'},
    {'class': 'BigQuantDataSource', 'module': 'bigquant_data_adapter'},
    {'class': 'AKShareDataSource', 'module': 'akshare_adapter'},
    {'class': 'EFinanceDataSource', 'module': 'efinance_adapter'},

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

        assert len(missing_methods) == 0, \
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
                    assert expected_args[i] == actual_args[i], \
                        f"{class_name}.{method_name}: " \
                        f"参数名不匹配，位置{i}期望 {expected_args[i]}, 实际 {actual_args[i]}"

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
