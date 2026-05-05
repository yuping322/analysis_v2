
"""
API Contract Audit Tests - 2026-05-01
Tests for AbstractDataSource implementation completeness and factor return type consistency
"""
import pytest
import pandas as pd
from typing import Dict, List
from pathlib import Path
import ast

# Path to repo
REPO_ROOT = Path(__file__).parent.parent.parent


def get_abstract_methods():
    """Get all abstract method names from AbstractDataSource using AST"""
    abstract_file = REPO_ROOT / "analysis_v2" / "data" / "abstract_data_source.py"
    with open(abstract_file, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    
    abstract_methods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "AbstractDataSource":
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for decorator in item.decorator_list:
                        if (isinstance(decorator, ast.Name) and
                            decorator.id == "abstractmethod"):
                            abstract_methods.append(item.name)
                        # Also check for @abstractmethod with Attribute like abc.abstractmethod
                        elif (isinstance(decorator, ast.Attribute) and
                              decorator.attr == "abstractmethod"):
                            abstract_methods.append(item.name)
    return abstract_methods


def get_implemented_methods(adapter_file: Path):
    """Get all method names from an adapter's AbstractDataSource subclass"""
    with open(adapter_file, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    
    implemented = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                # Check if this class inherits from AbstractDataSource
                is_abstract_ds = False
                if isinstance(base, ast.Name) and base.id == "AbstractDataSource":
                    is_abstract_ds = True
                elif isinstance(base, ast.Attribute) and base.attr == "AbstractDataSource":
                    is_abstract_ds = True
                
                if is_abstract_ds:
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            implemented.append(item.name)
                    break
    return implemented


def list_adapters() -> List[Path]:
    """List all adapter files in data/ directory"""
    data_dir = REPO_ROOT / "analysis_v2" / "data"
    return list(data_dir.glob("*_adapter.py"))


class TestAbstractDataSourceContract:
    """Test that all adapters implement all abstract methods of AbstractDataSource"""

    @pytest.mark.parametrize("adapter_file", list_adapters(),
                             ids=lambda x: x.name)
    def test_all_abstract_methods_implemented(self, adapter_file: Path):
        """Each adapter should implement all abstract methods from AbstractDataSource"""
        abstract_methods = get_abstract_methods()
        implemented = get_implemented_methods(adapter_file)

        missing = [m for m in abstract_methods if m not in implemented]
        assert not missing, (f"Adapter {adapter_file.name} missing {len(missing)} "
                             f"abstract methods: {missing}")


class TestFactorReturnTypeConsistency:
    """Test that factor functions return expected types"""

    def test_mock_data_source_instantiation(self):
        """Test that MockDataSource can be instantiated (basic sanity check)"""
        from analysis_v2.data.mock_adapter import MockDataSource
        ds = MockDataSource()
        assert ds is not None

    def test_get_stock_daily_return_type(self):
        """Test get_stock_daily returns DataFrame or dict as expected"""
        from analysis_v2.data.mock_adapter import MockDataSource
        ds = MockDataSource()

        # Test single symbol
        result_single = ds.get_stock_daily("000001.XSHE")
        assert isinstance(result_single, pd.DataFrame)

        # Test list of symbols
        result_multi = ds.get_stock_daily(["000001.XSHE", "000002.XSHE"])
        assert isinstance(result_multi, dict)
        assert all(isinstance(v, pd.DataFrame) for v in result_multi.values())
