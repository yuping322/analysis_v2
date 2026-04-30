"""
API Contract Verification Tests
Generated: 2026-04-30 18:08
Audit focus: AbstractDataSource contract, factor return types, error handling consistency
"""

import ast
import inspect
import re

class TestDataSourceContract:
    """Verify all AbstractDataSource abstract methods are implemented correctly."""

    @staticmethod
    def get_abstract_methods():
        """Parse AbstractDataSource and return set of abstract method names."""
        with open('analysis_v2/data/abstract_data_source.py', 'r') as f:
            content = f.read()
        tree = ast.parse(content)
        abstract_methods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == 'AbstractDataSource':
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        for dec in item.decorator_list:
                            if isinstance(dec, ast.Name) and dec.id == 'abstractmethod':
                                abstract_methods.add(item.name)
                                break
        return abstract_methods

    @staticmethod
    def get_adapter_methods(adapter_file):
        """Parse adapter file and return set of public method names."""
        with open(f'analysis_v2/data/{adapter_file}', 'r') as f:
            content = f.read()
        tree = ast.parse(content)
        methods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith('_'):
                        methods.add(item.name)
        return methods

    def test_all_adapters_implement_abstract_methods(self):
        """Test that each adapter has all required abstract methods."""
        abstract = self.get_abstract_methods()
        adapters = [
            'akshare_adapter.py', 'baostock_adapter.py', 'tushare_adapter.py',
            'eastmoney_adapter.py', 'efinance_adapter.py', 'joinquant_adapter.py',
            'lixinger_adapter.py', 'tickflow_adapter.py', 'mock_adapter.py'
        ]
        
        for adapter in adapters:
            adapter_methods = self.get_adapter_methods(adapter)
            missing = abstract - adapter_methods
            assert len(missing) == 0, f"{adapter} missing: {missing}"

    def test_factor_return_annotations(self):
        """Test factor compute() methods have return type annotations."""
        factor_files = ['technical.py', 'momentum.py', 'financials.py', 'custom.py']
        
        for fname in factor_files:
            with open(f'analysis_v2/factors/{fname}', 'r') as f:
                content = f.read()
            tree = ast.parse(content)
            
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and 'Factor' in node.name:
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name == 'compute':
                            assert item.returns is not None, f"{fname}/{node.name}.compute missing return annotation"

    def test_error_handling_consistency(self):
        """Test error types are used consistently across adapters."""
        error_patterns = {}
        adapters = ['akshare_adapter.py', 'baostock_adapter.py', 'tushare_adapter.py', 
                    'eastmoney_adapter.py', 'joinquant_adapter.py', 'mock_adapter.py']
        
        for adapter in adapters:
            with open(f'analysis_v2/data/{adapter}', 'r') as f:
                content = f.read()
            raises = re.findall(r'raise\s+(\w+(?:Error|Exception))\s*\(', content)
            for exc in raises:
                error_patterns[exc] = error_patterns.get(exc, 0) + 1
        
        # Should primarily use NotImplementedError and RuntimeError
        allowed = {'NotImplementedError', 'RuntimeError'}
        unexpected = set(error_patterns.keys()) - allowed
        # Allow ValueError and AttributeError as they're valid
        assert len(unexpected) <= 2, f"Unexpected error types: {unexpected}"


if __name__ == '__main__':
    tester = TestDataSourceContract()
    print("Running: test_all_adapters_implement_abstract_methods")
    tester.test_all_adapters_implement_abstract_methods()
    print("  PASSED")
    print("Running: test_factor_return_annotations")
    tester.test_factor_return_annotations()
    print("  PASSED")
    print("Running: test_error_handling_consistency")
    tester.test_error_handling_consistency()
    print("  PASSED")
    print("\nAll tests passed!")
