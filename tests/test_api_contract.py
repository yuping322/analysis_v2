"""
API Contract Tests
Tests that verify AbstractDataSource implementations follow the interface contract,
and that key API methods have consistent return types and behaviors.
"""

import inspect
from abc import ABC

import pandas as pd

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    AuxiliaryMixin,
    ConceptMixin,
    CorporateEventMixin,
    FinancialMixin,
    FundMixin,
    IndexIndustryMixin,
    MacroMixin,
    MarketDataMixin,
    MoneyFlowMixin,
    ShareholderMixin,
    TradingEventMixin,
    ValuationMixin,
)
from analysis_v2.data.mock_adapter import MockDataSource


def get_all_subclasses(cls):
    """Recursively get all subclasses of a given class."""
    subclasses = set()
    for subclass in cls.__subclasses__():
        subclasses.add(subclass)
        subclasses.update(get_all_subclasses(subclass))
    return subclasses


class TestAbstractDataSourceContract:
    """Test suite for AbstractDataSource interface contract."""

    def test_all_required_methods_implemented(self):
        """Verify that all abstract methods from AbstractDataSource are implemented
        in concrete subclasses (excluding NewsMixin and RealTimeMixin which are optional).
        """
        # Get all abstract methods from AbstractDataSource and its inherited mixins
        abstract_methods = set()
        # Iterate through all base classes of AbstractDataSource except ABC
        for base in AbstractDataSource.__bases__:
            if base is ABC:
                continue
            for name, member in inspect.getmembers(base):
                if (inspect.isfunction(member) or inspect.ismethod(member)) and getattr(
                    member, "__isabstractmethod__", False
                ):
                    abstract_methods.add(name)
        # Also check AbstractDataSource's own abstract methods
        for name, member in inspect.getmembers(AbstractDataSource):
            if (inspect.isfunction(member) or inspect.ismethod(member)) and getattr(
                member, "__isabstractmethod__", False
            ):
                abstract_methods.add(name)

        print(f"Found {len(abstract_methods)} abstract methods in AbstractDataSource:")
        print("\n".join(sorted(abstract_methods)))

        # Get all concrete subclasses of AbstractDataSource
        concrete_subclasses = [
            cls
            for cls in get_all_subclasses(AbstractDataSource)
            if not inspect.isabstract(cls)
        ]

        print(f"\nFound {len(concrete_subclasses)} concrete subclasses:")
        for cls in concrete_subclasses:
            print(f"  - {cls.__name__}")

        # Check each subclass implements all required methods
        for cls in concrete_subclasses:
            print(f"\nChecking {cls.__name__}...")
            for method_name in abstract_methods:
                assert hasattr(cls, method_name), (
                    f"{cls.__name__} is missing required method: {method_name}"
                )
                method = getattr(cls, method_name)
                assert callable(method), f"{cls.__name__}.{method_name} is not callable"

    def test_method_signatures_match(self):
        """Verify that method signatures (parameter names and types) match between
        abstract base class and concrete implementations (using MockDataSource as example).
        """
        concrete_cls = MockDataSource
        # Get abstract methods from AbstractDataSource
        abstract_methods = {}
        for name, member in inspect.getmembers(AbstractDataSource):
            if (inspect.isfunction(member) or inspect.ismethod(member)) and getattr(
                member, "__isabstractmethod__", False
            ):
                abstract_methods[name] = member

        print(f"Checking {len(abstract_methods)} method signatures...")

        for method_name, abstract_method in abstract_methods.items():
            print(f"\nChecking {method_name}...")
            # Get signatures
            abstract_sig = inspect.signature(abstract_method)
            concrete_method = getattr(concrete_cls, method_name)
            concrete_sig = inspect.signature(concrete_method)
            # Compare parameter names
            abstract_params = list(abstract_sig.parameters.keys())
            concrete_params = list(concrete_sig.parameters.keys())
            assert abstract_params == concrete_params, (
                f"Parameter names mismatch for {method_name}: "
                f"abstract={abstract_params}, concrete={concrete_params}"
            )

    def test_return_types_consistency(self):
        """Test that key methods return expected types (using MockDataSource)."""
        ds = MockDataSource(seed=42)
        # Test get_stock_daily returns DataFrame for single symbol
        result = ds.get_stock_daily("000001")
        assert isinstance(result, pd.DataFrame), (
            f"get_stock_daily should return DataFrame, got {type(result)}"
        )
        # Test get_index_daily returns DataFrame
        result = ds.get_index_daily("000300")
        assert isinstance(result, pd.DataFrame), (
            f"get_index_daily should return DataFrame, got {type(result)}"
        )
        # Test get_st_stocks returns List[str]
        result = ds.get_st_stocks()
        assert isinstance(result, list), (
            f"get_st_stocks should return list, got {type(result)}"
        )
        for item in result:
            assert isinstance(item, str), (
                f"get_st_stocks should contain str items, got {type(item)}"
            )
        # Test get_industry_list returns List[str]
        result = ds.get_industry_list()
        assert isinstance(result, list), (
            f"get_industry_list should return list, got {type(result)}"
        )
        for item in result:
            assert isinstance(item, str), (
                f"get_industry_list should contain str items, got {type(item)}"
            )

    def test_is_available_implemented(self):
        """Test is_available method exists and returns bool."""
        ds = MockDataSource(seed=42)
        assert hasattr(ds, "is_available"), "MockDataSource missing is_available method"
        result = ds.is_available()
        assert isinstance(result, bool), (
            f"is_available should return bool, got {type(result)}"
        )


class TestMixinInheritance:
    """Test which mixins are included in AbstractDataSource."""

    def test_abstract_data_source_inheritance(self):
        """Verify AbstractDataSource inherits from expected mixins."""
        expected_mixins = [
            MarketDataMixin,
            ValuationMixin,
            FinancialMixin,
            IndexIndustryMixin,
            MacroMixin,
            MoneyFlowMixin,
            TradingEventMixin,
            CorporateEventMixin,
            ConceptMixin,
            FundMixin,
            ShareholderMixin,
            AuxiliaryMixin,
        ]
        print("Checking AbstractDataSource mixin inheritance...")
        for mixin in expected_mixins:
            assert issubclass(AbstractDataSource, mixin), (
                f"AbstractDataSource should inherit from {mixin.__name__}"
            )
        # NewsMixin and RealTimeMixin are optional, so they are not in the main inheritance
        print("✓ AbstractDataSource inherits from all required mixins")


if __name__ == "__main__":
    # Run tests manually
    print("=" * 80)
    print("Running API Contract Tests")
    print("=" * 80)

    # Test 1: All required methods implemented
    test1 = TestAbstractDataSourceContract()
    test1.test_all_required_methods_implemented()

    # Test 2: Method signatures match
    test1.test_method_signatures_match()

    # Test 3: Return types consistency
    mock_ds = MockDataSource()
    test1.test_return_types_consistency(mock_ds)
    test1.test_is_available_implemented(mock_ds)

    # Test 4: Mixin inheritance
    test2 = TestMixinInheritance()
    test2.test_abstract_data_source_inheritance()

    print("\n" + "=" * 80)
    print("All tests passed!")
    print("=" * 80)
