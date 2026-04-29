"""API 契约审计测试 — 数据源接口一致性与类型安全

运行方式:
    python -m pytest analysis_v2/tests/test_api_contract_audit.py -v

测试覆盖:
1. AbstractDataSource 实现类契约合规性
2. 因子返回类型注解一致性
3. 错误处理与异常类型一致性
"""
import ast
import inspect
import unittest
from typing import List, Dict
import sys
import os

# Ensure analysis_v2 is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _get_abstract_methods() -> Dict[str, List[str]]:
    """从 AbstractDataSource 提取抽象方法名和参数名."""
    from analysis_v2.data.abstract_data_source import AbstractDataSource
    source = inspect.getsource(AbstractDataSource)
    tree = ast.parse(source)
    methods = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "AbstractDataSource":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    args = [a.arg for a in item.args.args if a.arg != "self"]
                    methods[item.name] = args
    return methods


def _get_adapter_methods(adapter_class) -> Dict[str, List[str]]:
    """从适配器类提取方法名和参数名."""
    methods = {}
    for name, method in inspect.getmembers(adapter_class, predicate=inspect.isfunction):
        if not name.startswith("_"):
            sig = inspect.signature(method)
            params = [p for p in sig.parameters if p != "self"]
            methods[name] = params
    return methods


def _load_adapter(module_path: str, class_name: str):
    """动态加载一个数据源适配器类."""
    import importlib
    try:
        mod = importlib.import_module(module_path)
        return class_name, getattr(mod, class_name)
    except Exception:
        return None


# 可测试的适配器列表（不需要外部 API key）
ADAPTER_CANDIDATES = [
    ("analysis_v2.data.mock_adapter", "MockDataSource"),
    ("analysis_v2.data.akshare_adapter", "AKShareDataSource"),
    ("analysis_v2.data.baostock_adapter", "BaoStockDataSource"),
]


class TestDataSourceContractCompliance(unittest.TestCase):
    """测试 1: AbstractDataSource 的实现类是否完全遵循接口契约"""

    @classmethod
    def setUpClass(cls):
        cls.abstract_methods = _get_abstract_methods()
        cls.adapters = []
        for module_path, class_name in ADAPTER_CANDIDATES:
            result = _load_adapter(module_path, class_name)
            if result:
                cls.adapters.append(result)

    def test_mock_adapter_implements_all_abstract_methods(self):
        """MockDataSource 必须实现所有抽象方法"""
        mock_cls = None
        for name, cls in self.adapters:
            if name == "MockDataSource":
                mock_cls = cls
                break
        if mock_cls is None:
            self.skipTest("MockDataSource not importable")

        adapter_methods = _get_adapter_methods(mock_cls)
        missing = [
            m for m in self.abstract_methods
            if m not in adapter_methods
        ]
        self.assertEqual(
            missing, [],
            f"MockDataSource missing abstract methods: {missing}"
        )

    def test_mock_adapter_method_signatures_match(self):
        """MockDataSource 方法签名必须与抽象方法参数名一致"""
        mock_cls = None
        for name, cls in self.adapters:
            if name == "MockDataSource":
                mock_cls = cls
                break
        if mock_cls is None:
            self.skipTest("MockDataSource not importable")

        adapter_methods = _get_adapter_methods(mock_cls)
        mismatches = []
        for method_name, abstract_params in self.abstract_methods.items():
            if method_name in adapter_methods:
                adapter_params = adapter_methods[method_name]
                for p in abstract_params:
                    if p not in adapter_params:
                        mismatches.append(
                            f"{method_name}: missing param '{p}' "
                            f"(has {adapter_params}, needs {abstract_params})"
                        )

        self.assertEqual(
            mismatches, [],
            f"Signature mismatches: {mismatches}"
        )

    def test_all_adapters_no_signature_mismatch_on_required_params(self):
        """所有可加载适配器的必需参数必须包含抽象接口定义的所有参数"""
        for class_name, adapter_cls in self.adapters:
            adapter_methods = _get_adapter_methods(adapter_cls)
            for method_name, abstract_params in self.abstract_methods.items():
                if method_name in adapter_methods:
                    adapter_params = adapter_methods[method_name]
                    for p in abstract_params:
                        self.assertIn(
                            p, adapter_params,
                            f"{class_name}.{method_name}: missing required "
                            f"param '{p}'"
                        )


class TestReturnTypeConsistency(unittest.TestCase):
    """测试 2: 因子返回值类型注解与接口声明一致性"""

    def test_compute_return_type_is_union_series_dataframe(self):
        """FactorBase.compute 必须声明 Union[pd.Series, pd.DataFrame] 返回类型"""
        from analysis_v2.factors.base import FactorBase
        compute_method = getattr(FactorBase, "compute", None)
        self.assertIsNotNone(compute_method)

        hints = getattr(compute_method, "__annotations__", {})
        self.assertIn("return", hints, "compute() missing 'return' annotation")

        return_type = str(hints["return"])
        self.assertIn("Series", return_type,
                       "compute() return type should include pd.Series")
        self.assertIn("DataFrame", return_type,
                       "compute() return type should include pd.DataFrame")

    def test_compute_batch_return_type_is_dataframe(self):
        """FactorRegistry.compute_batch 必须声明 pd.DataFrame 返回类型"""
        from analysis_v2.factors.base import FactorRegistry
        hints = getattr(FactorRegistry.compute_batch, "__annotations__", {})
        self.assertIn("return", hints)
        return_type = str(hints["return"])
        self.assertIn("DataFrame", return_type)

    def test_datasource_context_get_returns_abstract_datasource(self):
        """DataSourceContext.get_data_source 必须声明返回 AbstractDataSource"""
        from analysis_v2.data.abstract_data_source import DataSourceContext
        hints = getattr(DataSourceContext.get_data_source, "__annotations__", {})
        self.assertIn("return", hints)
        return_type = str(hints["return"])
        self.assertIn("AbstractDataSource", return_type)


class TestErrorHandlingConsistency(unittest.TestCase):
    """测试 3: 错误输入时的错误类型和错误信息一致性"""

    def test_uninitialized_data_source_raises_runtime_error(self):
        """未初始化的数据源应抛出 RuntimeError，包含明确错误信息"""
        from analysis_v2.data.abstract_data_source import DataSourceContext
        DataSourceContext.reset()
        with self.assertRaises(RuntimeError) as ctx:
            DataSourceContext.get_data_source()
        error_msg = str(ctx.exception)
        self.assertIn("未初始化", error_msg,
                       "Error message should mention '未初始化'")

    def test_unknown_factor_raises_value_error(self):
        """请求不存在的因子应抛出 ValueError，包含因子名称"""
        from analysis_v2.factors.base import compute_factor
        with self.assertRaises(ValueError) as ctx:
            compute_factor("__nonexistent_factor_xyz__", "000001.SZ")
        error_msg = str(ctx.exception)
        self.assertIn("Unknown factor", error_msg)
        self.assertIn("__nonexistent_factor_xyz__", error_msg)

    def test_router_catches_not_implemented_error(self):
        """AutoDataSource 路由应正确处理 NotImplementedError（跳过不支持的方法）"""
        from analysis_v2.data.router import AutoDataSource
        source = inspect.getsource(AutoDataSource)
        self.assertIn("NotImplementedError", source,
                       "Router should catch NotImplementedError to skip "
                       "unsupported methods in adapters")


if __name__ == "__main__":
    unittest.main(verbosity=2)
