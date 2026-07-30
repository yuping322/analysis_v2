"""
Contract tests: DataSource ESGMixin contract compliance.

Validates:
- ESGMixin is properly documented as optional
- All adapters correctly handle the optional ESGMixin requirement
- New adapters don't break the optional mixin contract

自 docs/plans/data_layer_workplan_20260729.md Phase 1 起，"required" 方法不再靠
@abstractmethod（ABC 强制契约）表达——那套机制曾迫使每新增一个数据源方法就要在
全部 16 个 adapter 补 stub，router.py/storage.py 甚至要手工擦除
__abstractmethods__ 才能实例化。现在的契约是：方法必须在 Mixin 里"有定义"，
未被具体 adapter 覆写时默认 raise NotImplementedError，由 router 的
except NotImplementedError: continue 处理 fallback。下面的测试相应地检查
"方法存在 + 默认实现 raise NotImplementedError"，而不是 __isabstractmethod__。
"""

import inspect
import sys


def test_esg_mixin_documented_as_optional():
    """AbstractDataSource docstring must mention ESGMixin is optional."""
    from analysis_v2.data.abstract_data_source import AbstractDataSource

    docstring = AbstractDataSource.__doc__
    assert docstring is not None, "AbstractDataSource should have a docstring"
    assert "ESGMixin" in docstring, (
        "AbstractDataSource docstring must reference ESGMixin"
    )
    # Should be in "可选 Mixin" section
    assert "可选" in docstring or "optional" in docstring.lower(), (
        "ESGMixin should be documented as optional"
    )


def test_get_esg_rating_is_abstract_in_esg_mixin():
    """get_esg_rating must be defined in ESGMixin, defaulting to NotImplementedError."""
    from analysis_v2.data.abstract_data_source import ESGMixin

    assert hasattr(ESGMixin, "get_esg_rating")
    method = ESGMixin.get_esg_rating
    assert "raise NotImplementedError" in inspect.getsource(method), (
        "get_esg_rating's default body in ESGMixin must raise NotImplementedError "
        "so router fallback (except NotImplementedError: continue) applies"
    )


def test_esg_mixin_not_inherits_from_abstract_datasource():
    """ESGMixin should be a standalone mixin, not inherited by AbstractDataSource."""
    from analysis_v2.data.abstract_data_source import AbstractDataSource

    # ESGMixin should NOT be in the AbstractDataSource inheritance chain
    # It should be documented as optional but not mixed in
    mro_names = [cls.__name__ for cls in AbstractDataSource.__mro__]
    assert "ESGMixin" not in mro_names, (
        "ESGMixin should not be in AbstractDataSource MRO - it's optional"
    )


def test_market_data_mixin_required_methods():
    """MarketDataMixin requires: get_stock_daily, get_stock_minute, get_call_auction."""
    from analysis_v2.data.abstract_data_source import MarketDataMixin

    required = ["get_stock_daily", "get_stock_minute", "get_call_auction"]
    for method_name in required:
        method = getattr(MarketDataMixin, method_name, None)
        assert method is not None, f"Missing required method: {method_name}"
        assert "raise NotImplementedError" in inspect.getsource(method), (
            f"{method_name}'s default body in MarketDataMixin must raise "
            f"NotImplementedError so router fallback applies"
        )


def test_financial_mixin_required_methods():
    """FinancialMixin requires: get_financial, get_finance_indicators, get_dividend."""
    from analysis_v2.data.abstract_data_source import FinancialMixin

    required = ["get_financial", "get_finance_indicators", "get_dividend"]
    for method_name in required:
        method = getattr(FinancialMixin, method_name, None)
        assert method is not None, f"Missing required method: {method_name}"
        assert "raise NotImplementedError" in inspect.getsource(method), (
            f"{method_name}'s default body in FinancialMixin must raise "
            f"NotImplementedError so router fallback applies"
        )


if __name__ == "__main__":
    tests_passed = 0
    tests_failed = 0

    test_functions = [
        test_esg_mixin_documented_as_optional,
        test_get_esg_rating_is_abstract_in_esg_mixin,
        test_esg_mixin_not_inherits_from_abstract_datasource,
        test_market_data_mixin_required_methods,
        test_financial_mixin_required_methods,
    ]

    for test_func in test_functions:
        try:
            test_func()
            print(f"PASS: {test_func.__name__}")
            tests_passed += 1
        except AssertionError as e:
            print(f"FAIL: {test_func.__name__}: {e}")
            tests_failed += 1
        except Exception as e:
            print(f"ERROR: {test_func.__name__}: {e}")
            tests_failed += 1

    print(f"\n{tests_passed} passed, {tests_failed} failed")
    sys.exit(0 if tests_failed == 0 else 1)
