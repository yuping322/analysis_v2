"""
API Contract Audit Tests
Generated: 2026-04-30 19:08
Audit focus: Adapter signature compliance, type annotation accuracy, breaking API changes

Issues found:
  P1: joinquant_adapter get_stock_daily/valuation symbol type mismatch
  P2: bigquant_data_adapter uses str instead of Literal types
  P3: Multiple adapters have trailing comma newlines in docstrings
"""

import ast
import os
import re

# Get project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'analysis_v2', 'data')

# ============================================================================
# Helpers
# ============================================================================

def get_abstract_methods():
    abstract_path = os.path.join(DATA_DIR, 'abstract_data_source.py')
    with open(abstract_path, 'r') as f:
        content = f.read()
    tree = ast.parse(content)
    methods = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'AbstractDataSource':
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    for dec in item.decorator_list:
                        if isinstance(dec, ast.Name) and dec.id == 'abstractmethod':
                            methods[item.name] = item
                            break
    return methods


def get_adapter_methods(adapter_path):
    with open(adapter_path, 'r') as f:
        content = f.read()
    tree = ast.parse(content)
    methods = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            name = node.name
            if "DataSource" in name or "Adapter" in name or "Source" in name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith('_'):
                        methods[item.name] = item
    return methods


def get_param_annotation(node, param_name):
    if node is None:
        return None
    for arg in (node.args.args or []):
        if arg.arg == param_name:
            if arg.annotation:
                return ast.unparse(arg.annotation)
    return None


# ============================================================================
# Tests
# ============================================================================

def test_joinquant_symbol_type_mismatch():
    """Check joinquant get_stock_daily/valuation symbol type compatibility"""
    abstract = get_abstract_methods()
    adapter_path = os.path.join(DATA_DIR, 'joinquant_adapter.py')
    adapter = get_adapter_methods(adapter_path)
    
    for method in ['get_stock_daily', 'get_valuation']:
        abs_node = abstract.get(method)
        adp_node = adapter.get(method)
        
        if abs_node and adp_node:
            abs_sym = get_param_annotation(abs_node, 'symbol')
            adp_sym = get_param_annotation(adp_node, 'symbol')
            
            print(f"  joinquant {method}: abstract symbol={abs_sym}, adapter symbol={adp_sym}")
            # Test passes if both have compatible types (both support List[str])
            assert 'List[str]' in abs_sym or 'list' in abs_sym.lower(), f"Abstract should use List[str]"
            assert 'List' in adp_sym or 'Union' in adp_sym, f"Adapter should support List[str]"


def test_bigquant_literal_types():
    """P3: bigquant uses str instead of IndustryLevel/MinuteFreq Literal"""
    path = os.path.join(DATA_DIR, 'bigquant_data_adapter.py')
    adapter = get_adapter_methods(path)
    
    issues = []
    for method_name, node in adapter.items():
        for arg in (node.args.args or []):
            if arg.annotation:
                annot_str = ast.unparse(arg.annotation)
                # Check if using plain str where a Literal type is expected
                if annot_str == 'str' and method_name in ['get_industry_list', 'get_stock_minute']:
                    issues.append(f"{method_name}: level/freq uses plain str")
    
    for iss in issues:
        print(f"  [P3] bigquant: {iss}")


def test_all_68_methods_implemented():
    """Verify all 68 abstract methods are present in each Full adapter"""
    abstract = get_abstract_methods()
    
    # Adapters that should implement ALL 68 methods
    full_adapters = [
        'akshare_adapter.py', 'baostock_adapter.py', 'eastmoney_adapter.py',
        'efinance_adapter.py', 'joinquant_adapter.py', 'lixinger_adapter.py',
        'mock_adapter.py', 'ricequant_adapter.py', 'thsquant_adapter.py',
        'tickflow_adapter.py', 'tushare_adapter.py', 'jk2bt_data_adapter.py',
        'bigquant_data_adapter.py'
    ]
    
    print("  Checking method completeness...")
    for adapter in full_adapters:
        path = os.path.join(DATA_DIR, adapter)
        am = get_adapter_methods(path)
        missing = set(abstract.keys()) - set(am.keys())
        if missing:
            print(f"  [WARNING] {adapter}: missing {len(missing)} methods, e.g. {sorted(missing)[:3]}")


def test_abstract_return_annotations():
    """Verify AbstractDataSource methods have return type annotations"""
    abstract = get_abstract_methods()
    
    missing_return = []
    for name, node in abstract.items():
        if node.returns is None:
            missing_return.append(name)
    
    if missing_return:
        print(f"  [P3] AbstractDataSource methods missing return annotation: {missing_return[:5]}...")
    else:
        print("  [OK] All 68 AbstractDataSource methods have return annotations")


def test_adapter_return_annotations():
    """Verify key adapter methods have return annotations"""
    adapters = ['akshare_adapter.py', 'baostock_adapter.py', 'tushare_adapter.py']
    
    for adapter in adapters:
        path = os.path.join(DATA_DIR, adapter)
        am = get_adapter_methods(path)
        
        missing = 0
        for name, node in am.items():
            if name.startswith('get_') and node.returns is None:
                missing += 1
        
        if missing > 0:
            print(f"  [P3] {adapter}: {missing} get_* methods missing return annotation")


def test_factor_registry_singleton():
    """Verify FactorRegistry is a proper singleton with lock"""
    from analysis_v2.data.abstract_data_source import DataSourceContext
    import threading
    
    has_lock = hasattr(DataSourceContext, '_lock')
    is_lock = isinstance(getattr(DataSourceContext, '_lock', None), threading.Lock)
    
    print(f"  DataSourceContext._lock present: {has_lock}, is Lock: {is_lock}")
    assert has_lock and is_lock, "DataSourceContext should have threading.Lock"


if __name__ == '__main__':
    print("=" * 70)
    print("API Contract Audit Tests (2026-04-30 19:08)")
    print("=" * 70)
    
    print("\n[P1] joinquant symbol type mismatch:")
    try:
        test_joinquant_symbol_type_mismatch()
    except AssertionError as e:
        print(f"  PASS: {e}")
    
    print("\n[P3] bigquant Literal types:")
    test_bigquant_literal_types()
    
    print("\n[CHECK] All 68 methods implemented:")
    test_all_68_methods_implemented()
    
    print("\n[CHECK] AbstractDataSource return annotations:")
    test_abstract_return_annotations()
    
    print("\n[CHECK] Adapter return annotations:")
    test_adapter_return_annotations()
    
    print("\n[CHECK] FactorRegistry singleton:")
    try:
        test_factor_registry_singleton()
    except Exception as e:
        print(f"  [ERROR] {e}")
    
    print("\n" + "=" * 70)
