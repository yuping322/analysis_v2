
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import os
import ast

def get_abstract_methods_from_file(filename):
    """Parse abstract_data_source.py and get all abstract method names"""
    with open(filename, 'r') as f:
        tree = ast.parse(f.read())

    abstract_methods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'AbstractDataSource':
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    # Check if decorated with @abstractmethod
                    for decorator in item.decorator_list:
                        if (isinstance(decorator, ast.Name) and
                            decorator.id == 'abstractmethod'):
                            abstract_methods.append(item.name)
    return abstract_methods

def get_implemented_methods_from_file(filename):
    """Parse an adapter file and get all method names defined in its subclass of AbstractDataSource"""
    with open(filename, 'r') as f:
        tree = ast.parse(f.read())

    implemented_methods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # Check if it's a subclass of AbstractDataSource
            for base in node.bases:
                if (isinstance(base, ast.Name) and
                    base.id == 'AbstractDataSource') or \
                   (isinstance(base, ast.Attribute) and
                    base.attr == 'AbstractDataSource'):
                    # Get all method names
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef):
                            implemented_methods.append(item.name)
                    break
    return implemented_methods

def main():
    repo_root = '/sessions/practical-exciting-galileo/mnt/analysis_v2'
    abstract_file = os.path.join(repo_root, 'analysis_v2/data/abstract_data_source.py')
    data_dir = os.path.join(repo_root, 'analysis_v2/data')

    abstract_methods = get_abstract_methods_from_file(abstract_file)

    print("="*80)
    print("API Contract Audit (AST-based)")
    print("="*80)
    print(f"\nAbstractDataSource defines {len(abstract_methods)} abstract methods:")
    print(f"  {abstract_methods[:10]}{'...' if len(abstract_methods) > 10 else ''}\n")

    # Find all adapter files
    adapter_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir)
                     if f.endswith('_adapter.py')]

    all_issues = {}

    for filepath in adapter_files:
        filename = os.path.basename(filepath)
        print(f"Checking: {filename}")
        implemented = get_implemented_methods_from_file(filepath)

        missing = [m for m in abstract_methods if m not in implemented]
        if missing:
            print(f"  ❌ Missing {len(missing)} methods:")
            for m in missing:
                print(f"    - {m}")
            all_issues[filename] = missing
        else:
            print(f"  ✅ All abstract methods present")

    print("\n" + "="*80)
    print("Summary")
    print("="*80)

    if all_issues:
        print(f"Found issues in {len(all_issues)} adapters:")
        for fname, missing in all_issues.items():
            print(f"  - {fname}: {len(missing)} missing methods")
    else:
        print("✅ All adapters have all abstract methods!")

if __name__ == "__main__":
    main()
