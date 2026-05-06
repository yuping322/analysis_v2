DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/


import sys
import os
import inspect
from pathlib import Path

# Add analysis_v2 to path
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from analysis_v2.data.abstract_data_source import AbstractDataSource


def get_abstract_methods(cls):
    """Get all abstract method names from a class"""
    abstract_methods = set()
    for name, member in inspect.getmembers(cls):
        if getattr(member, "__isabstractmethod__", False):
            abstract_methods.add(name)
    return abstract_methods


def get_all_subclasses(cls):
    """Recursively get all subclasses of a class"""
    subclasses = set()
    for subclass in cls.__subclasses__():
        subclasses.add(subclass)
        subclasses.update(get_all_subclasses(subclass))
    return subclasses


def main():
    print("Checking AbstractDataSource API contracts...")
    print("=" * 80)

    # Get all abstract methods from AbstractDataSource
    abstract_methods = get_abstract_methods(AbstractDataSource)
    print(f"AbstractDataSource has {len(abstract_methods)} abstract methods:")
    for method in sorted(abstract_methods):
        print(f"  - {method}")
    print()

    # Import all data adapter modules
    data_dir = repo_root / "analysis_v2" / "data"
    for file in data_dir.glob("*adapter.py"):
        module_name = f"analysis_v2.data.{file.stem}"
        try:
            __import__(module_name)
        except Exception as e:
            print(f"Warning: Could not import {module_name}: {e}")

    # Get all AbstractDataSource subclasses
    subclasses = get_all_subclasses(AbstractDataSource)
    print(f"\nFound {len(subclasses)} AbstractDataSource subclasses:")
    for subclass in sorted(subclasses, key=lambda x: x.__name__):
        print(f"  - {subclass.__name__}")
    print()

    # Check each subclass
    all_issues = []
    for subclass in sorted(subclasses, key=lambda x: x.__name__):
        print(f"Checking {subclass.__name__}...")
        print("-" * 60)

        # Get methods defined in the subclass
        subclass_methods = set(subclass.__dict__.keys())

        # Find missing abstract methods
        missing = abstract_methods - subclass_methods
        if missing:
            print(f"❌ Missing {len(missing)} abstract methods:")
            for method in sorted(missing):
                print(f"  - {method}")
                all_issues.append((subclass.__name__, "missing_method", method))
        else:
            print("✅ All abstract methods are defined")

        # Check if it's still abstract (can't be instantiated)
        try:
            subclass()
            print("✅ Can be instantiated (not abstract)")
        except TypeError as e:
            if "Can't instantiate abstract class" in str(e):
                print(f"⚠️ Still abstract: {e}")
                all_issues.append((subclass.__name__, "still_abstract", str(e)))
            else:
                print(f"⚠️ Instantiation failed for other reason: {e}")
        except Exception as e:
            print(f"⚠️ Instantiation failed: {e}")
        print()

    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    if all_issues:
        print(f"Found {len(all_issues)} issues:")
        for issue in all_issues:
            print(f"  - {issue[0]}: {issue[1]} - {issue[2]}")
    else:
        print("✅ No issues found!")


if __name__ == "__main__":
    main()
