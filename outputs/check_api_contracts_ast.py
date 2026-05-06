DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/


import ast
import sys
from pathlib import Path


def get_abstract_methods_from_file(file_path):
    """Parse abstract_data_source.py to get all abstract method names using AST"""
    with open(file_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())

    abstract_methods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "AbstractDataSource":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    # Check if it has @abstractmethod decorator
                    for decorator in item.decorator_list:
                        if isinstance(decorator, ast.Name) and decorator.id == "abstractmethod":
                            abstract_methods.add(item.name)
                        elif isinstance(decorator, ast.Attribute) and decorator.attr == "abstractmethod":
                            abstract_methods.add(item.name)
    return abstract_methods


def check_class_implements_methods(file_path, abstract_methods):
    """Check all classes in a file that might inherit from AbstractDataSource"""
    with open(file_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())

    results = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # Check if any base is AbstractDataSource or similar
            is_subclass = False
            for base in node.bases:
                if isinstance(base, ast.Name):
                    if "DataSource" in base.id:
                        is_subclass = True
                elif isinstance(base, ast.Attribute):
                    if "DataSource" in base.attr:
                        is_subclass = True
            if is_subclass:
                # Get all method names defined in this class
                defined_methods = set()
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        defined_methods.add(item.name)
                # Find missing methods
                missing = abstract_methods - defined_methods
                results.append({
                    "class_name": node.name,
                    "file": str(file_path),
                    "defined_methods": defined_methods,
                    "missing_methods": missing
                })
    return results


def main():
    repo_root = Path(__file__).parent.parent
    abstract_file = repo_root / "analysis_v2" / "data" / "abstract_data_source.py"
    data_dir = repo_root / "analysis_v2" / "data"

    print("Checking AbstractDataSource API contracts (using AST parsing)...")
    print("=" * 80)

    # Step 1: Get abstract methods from AbstractDataSource
    abstract_methods = get_abstract_methods_from_file(abstract_file)
    print(f"AbstractDataSource defines {len(abstract_methods)} abstract methods:")
    for method in sorted(abstract_methods):
        print(f"  - {method}")
    print()

    # Step 2: Check all adapter files
    adapter_files = list(data_dir.glob("*adapter.py"))
    all_results = []
    for file in adapter_files:
        print(f"Checking {file.name}...")
        results = check_class_implements_methods(file, abstract_methods)
        all_results.extend(results)
        for res in results:
            print(f"  Class: {res['class_name']}")
            if res['missing_methods']:
                print(f"    ❌ Missing {len(res['missing_methods'])} methods:")
                for method in sorted(res['missing_methods']):
                    print(f"      - {method}")
            else:
                print(f"    ✅ All methods are defined")
        print()

    # Step 3: Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    total_issues = sum(len(res["missing_methods"]) for res in all_results)
    if total_issues > 0:
        print(f"Found {total_issues} missing methods across {len(all_results)} classes:")
        for res in all_results:
            if res["missing_methods"]:
                print(f"\n  {res['class_name']} ({res['file']}):")
                for method in sorted(res["missing_methods"]):
                    print(f"    - {method}")
    else:
        print("✅ All classes implement all abstract methods!")


if __name__ == "__main__":
    main()
