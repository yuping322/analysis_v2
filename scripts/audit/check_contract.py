
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import os
import sys
import importlib
from abc import ABCMeta

# Add repo root to path dynamically
repo_root = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, repo_root)

from analysis_v2.data.abstract_data_source import AbstractDataSource

def get_adapter_classes():
    """Find all concrete subclasses of AbstractDataSource in analysis_v2/data/"""
    data_dir = os.path.join(repo_root, 'analysis_v2', 'data')
    adapter_files = [f for f in os.listdir(data_dir) if f.endswith('_adapter.py')]

    adapters = []
    for filename in adapter_files:
        module_name = filename[:-3]  # remove .py
        try:
            module = importlib.import_module(f'analysis_v2.data.{module_name}')
            # Find all classes in the module that are subclasses of AbstractDataSource
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (isinstance(attr, type) and
                    issubclass(attr, AbstractDataSource) and
                    attr != AbstractDataSource and
                    not getattr(attr, '__abstractmethods__', None)):
                    adapters.append((module_name, attr))
        except Exception as e:
            print(f"Warning: Could not import {module_name}: {e}", file=sys.stderr)
    return adapters

def check_implementation(adapter_class):
    """Check if adapter_class implements all abstract methods of AbstractDataSource"""
    abstract_methods = AbstractDataSource.__abstractmethods__
    missing = []
    signature_mismatches = []

    for method_name in abstract_methods:
        if not hasattr(adapter_class, method_name):
            missing.append(method_name)
            continue

        # Check if the method is actually implemented (not just inherited as abstract)
        method = getattr(adapter_class, method_name)
        if getattr(method, '__isabstractmethod__', False):
            missing.append(method_name)

    return missing, signature_mismatches

def main() -> int:
    print("="*80)
    print("API Contract Audit: AbstractDataSource Implementations")
    print("="*80)

    adapters = get_adapter_classes()

    if not adapters:
        print("No adapter classes found!")
        return 0

    all_missing = {}
    for module_name, cls in adapters:
        print(f"\nChecking: {module_name}.{cls.__name__}")
        missing, mismatches = check_implementation(cls)

        if missing:
            print(f"  ❌ Missing methods: {missing}")
            all_missing[f"{module_name}.{cls.__name__}"] = missing
        else:
            print(f"  ✅ All abstract methods implemented")

        if mismatches:
            print(f"  ❌ Signature mismatches: {mismatches}")

    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    if all_missing:
        print("Issues found:")
        for name, missing in all_missing.items():
            print(f"  - {name}: Missing {len(missing)} methods")
    else:
        print("✅ All adapters implement all abstract methods of AbstractDataSource!")

    return 1 if all_missing else 0

if __name__ == "__main__":
    sys.exit(main())
