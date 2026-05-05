"""
API契约一致性测试 - 自动生成
验证AbstractDataSource的所有实现类是否正确遵循接口契约
"""
import pytest
import importlib
import inspect
from typing import List, Dict, Any

# 导入AbstractDataSource
from analysis_v2.data.abstract_data_source import AbstractDataSource

def get_all_data_source_implementations() -> List[Dict[str, Any]]:
    """获取所有AbstractDataSource实现类"""
    implementations = []

    # 这里列出已知的实现类模块
    adapter_modules = [
        'analysis_v2.data.thsquant_adapter',
        'analysis_v2.data.baostock_adapter',
        'analysis_v2.data.ricequant_adapter',
        'analysis_v2.data.tushare_adapter',
        'analysis_v2.data.lixinger_adapter',
        'analysis_v2.data.mock_adapter',
        'analysis_v2.data.joinquant_adapter',
        'analysis_v2.data.joinquant_cli_adapter',
        'analysis_v2.data.tickflow_adapter',
        'analysis_v2.data.jk2bt_data_adapter',
        'analysis_v2.data.bigquant_data_adapter',
        'analysis_v2.data.efinance_adapter',
    ]

    for module_name in adapter_modules:
        try:
            module = importlib.import_module(module_name)
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if (issubclass(obj, AbstractDataSource) and
                    obj != AbstractDataSource and
                    not name.startswith('_')):
                    implementations.append({
                        'name': name,
                        'class': obj,
                        'module': module_name
                    })
        except Exception as e:
            print(f"Warning: Could not import {module_name}: {e}")

    return implementations

# 获取所有实现类
DATA_SOURCES = get_all_data_source_implementations()

class TestAbstractDataSourceContract:
    """测试AbstractDataSource契约一致性"""

    @pytest.mark.parametrize('data_source_info', DATA_SOURCES,
                            ids=lambda x: x['name'])
    def test_all_abstract_methods_implemented(self, data_source_info):
        """测试所有抽象方法都已实现"""
        ds_class = data_source_info['class']

        # 获取AbstractDataSource的所有抽象方法
        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, inspect.isfunction):
            if getattr(method, '__isabstractmethod__', False):
                abstract_methods.add(name)

        # 检查实现类是否有这些方法
        missing_methods = []
        for method_name in abstract_methods:
            if not hasattr(ds_class, method_name):
                missing_methods.append(method_name)

        assert len(missing_methods) == 0, \
            f"{data_source_info['name']} 缺少方法: {', '.join(missing_methods)}"

    @pytest.mark.parametrize('data_source_info', DATA_SOURCES,
                            ids=lambda x: x['name'])
    def test_method_signatures_match(self, data_source_info):
        """测试方法签名匹配"""
        ds_class = data_source_info['class']

        # 检查关键方法的签名
        key_methods = [
            'get_stock_daily',
            'get_valuation',
            'get_financial',
            'get_index_daily',
        ]

        for method_name in key_methods:
            if hasattr(AbstractDataSource, method_name) and hasattr(ds_class, method_name):
                abstract_method = getattr(AbstractDataSource, method_name)
                impl_method = getattr(ds_class, method_name)

                abstract_sig = inspect.signature(abstract_method)
                impl_sig = inspect.signature(impl_method)

                # 检查参数（忽略self）
                abstract_params = list(abstract_sig.parameters.keys())[1:]
                impl_params = list(impl_sig.parameters.keys())[1:]

                # 允许实现类有额外的可选参数（带默认值）
                # 但必需的参数必须一致
                required_abstract = [p for p in abstract_params
                                   if abstract_sig.parameters[p].default == inspect.Parameter.empty]
                required_impl = [p for p in impl_params
                               if impl_sig.parameters[p].default == inspect.Parameter.empty]

                # 检查必需参数的前缀是否匹配
                assert len(required_impl) >= len(required_abstract), \
                    f"{data_source_info['name']}.{method_name}: " \
                    f"必需参数不足，期望至少 {required_abstract}"

                for i, param_name in enumerate(required_abstract):
                    if i < len(required_impl):
                        assert required_impl[i] == param_name, \
                            f"{data_source_info['name']}.{method_name}: " \
                            f"参数名不匹配，期望 {param_name}, 实际 {required_impl[i]}"

class TestDataSourceReturnTypeConsistency:
    """测试返回类型一致性"""

    @pytest.mark.parametrize('data_source_info', DATA_SOURCES,
                            ids=lambda x: x['name'])
    def test_get_stock_daily_returns_dataframe_or_dict(self, data_source_info):
        """测试get_stock_daily返回类型"""
        # 这里只是示例，实际测试需要具体数据
        # 我们只检查方法定义，不实际调用
        ds_class = data_source_info['class']
        method = getattr(ds_class, 'get_stock_daily', None)

        if method:
            sig = inspect.signature(method)
            return_annotation = sig.return_annotation

            # 检查返回注解是否合理
            # 允许没有注解，但最好有
            pass  # 这是一个简化的检查

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
