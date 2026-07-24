"""API 契约补强测试（2026-07-24 批次）

现有 tests/contract/test_datasource_api_contract.py 已经覆盖：
- 所有 adapter 实现 @abstractmethod（test_adapter_has_required_methods）
- get_index_components date 参数必填
- 部分方法返回类型注解存在性

本文件补充两类未覆盖的契约：
1. 所有 @abstractmethod 的位置参数顺序 / 必填参数保持一致（防止 LSP 破坏）
2. core/registry.py::Registry 在并发注册下不丢写（防止线程安全回归）

运行时要求：pytest + pandas（项目标准测试栈），与项目其他契约测试一致。
"""

from __future__ import annotations

import inspect
import threading

import pytest


# ---------------------------------------------------------------------------
# 测试 1：所有 @abstractmethod 的位置参数顺序 / 必填参数 LSP 一致性
# ---------------------------------------------------------------------------

class TestAbstractMethodSignatureLSP:
    """契约：所有 @abstractmethod 在各 adapter 中必填参数位置必须一致。

    允许：在已有参数之后追加带默认值的新参数（向后兼容）。
    不允许：重命名、删除、修改必填参数位置、给抽象的必填参数加默认值
    （这会破坏调用方对参数位置的隐含假设）。
    """

    REQUIRED_ADAPTERS = [
        ("analysis_v2.data.akshare_adapter", "AKShareDataSource"),
        ("analysis_v2.data.baostock_adapter", "BaoStockDataSource"),
        ("analysis_v2.data.bigquant_data_adapter", "BigQuantDataSource"),
        ("analysis_v2.data.eastmoney_adapter", "EastMoneyDataSource"),
        ("analysis_v2.data.efinance_adapter", "EFinanceDataSource"),
        ("analysis_v2.data.tushare_adapter", "TushareDataSource"),
    ]

    @pytest.fixture(scope="class")
    def abstract_methods(self):
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        return {
            name: inspect.signature(member)
            for name, member in inspect.getmembers(
                AbstractDataSource, predicate=inspect.isfunction
            )
            if getattr(member, "__isabstractmethod__", False)
        }

    @pytest.mark.parametrize("module_name,class_name", REQUIRED_ADAPTERS)
    def test_required_params_match_abstract(
        self, module_name, class_name, abstract_methods
    ):
        module = __import__(module_name, fromlist=[class_name])
        cls = getattr(module, class_name)

        violations: list[str] = []
        for mname, abs_sig in abstract_methods.items():
            try:
                impl_sig = inspect.signature(getattr(cls, mname))
            except (TypeError, ValueError):
                continue
            abs_required = [
                p
                for p, info in abs_sig.parameters.items()
                if info.default is inspect.Parameter.empty
            ]
            impl_params = list(impl_sig.parameters)
            # impl 前缀必须覆盖所有抽象必填参数，且名称一致
            for idx, expected_name in enumerate(abs_required):
                if idx >= len(impl_params):
                    violations.append(
                        f"{mname}: 抽象前 {len(abs_required)} 个必填参数至少需要 "
                        f"({abs_required});impl 只声明了 {len(impl_params)} 个"
                    )
                    break
                if impl_params[idx] != expected_name:
                    violations.append(
                        f"{mname}: 第 {idx + 1} 个位置参数应为 '{expected_name}', "
                        f"实际为 '{impl_params[idx]}'"
                    )
                    break
            # 抽象的必填参数在 impl 中也不得有默认值（否则破坏调用契约）
            for required_name in abs_required:
                if required_name not in impl_sig.parameters:
                    violations.append(
                        f"{mname}: 抽象必填参数 '{required_name}' 在 impl 中缺失"
                    )
                    continue
                if impl_sig.parameters[required_name].default is not inspect.Parameter.empty:
                    violations.append(
                        f"{mname}: 抽象必填参数 '{required_name}' 在 impl 中变为可选，"
                        f"破坏 LSP"
                    )

        assert not violations, (
            f"{class_name} 签名违反 LSP:\n  " + "\n  ".join(violations)
        )


# ---------------------------------------------------------------------------
# 测试 2：core/registry.py::Registry 并发注册不丢写
# ---------------------------------------------------------------------------

class TestRegistryConcurrentRegister:
    """契约：Registry.register 在并发下不丢写（线程安全）。"""

    def _make_registry(self):
        from analysis_v2.core.registry import Registry

        class _R(Registry):
            _items = {}

        return _R

    def test_concurrent_register_writes_all_keys(self):
        """N 个线程并发注册 N 个不同 key，list() 必须包含全部 N 个。"""
        Reg = self._make_registry()
        n = 200
        errors: list[Exception] = []

        def worker(i: int):
            try:
                Reg.register(f"k_{i}", i)
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"并发注册报错: {errors}"
        assert len(Reg.list()) == n, (
            f"预期 {n} 个 key，实际 {len(Reg.list())} 个 — 锁未生效导致丢写"
        )

        Reg.clear()

    def test_subclass_state_isolation(self):
        """两个 Registry 子类的 _items 必须互不污染。"""
        RegA = self._make_registry()
        RegB = self._make_registry()

        RegA.register("foo", 1)
        RegB.register("bar", 2)
        assert RegA.list() == ["foo"]
        assert RegB.list() == ["bar"]

        RegA.clear()
        RegB.clear()

    def test_concurrent_get_returns_value_after_register(self):
        """register 后 get 必须立即可见（同进程内；跨进程不在契约范围）。"""
        Reg = self._make_registry()
        Reg.register("k", 42)
        assert Reg.get("k") == 42
        assert Reg.has("k") is True
        assert "k" in Reg

        Reg.clear()


# ---------------------------------------------------------------------------
# 测试 3：AbstractDataSource 自身的契约（不依赖具体 adapter）
# ---------------------------------------------------------------------------

class TestAbstractDataSourceInternalContract:
    """契约：AbstractDataSource 的 @abstractmethod 必须有返回类型注解。

    这是 adapter 实现者的合约基线——若抽象方法本身没声明返回类型，
    impl 即便声明了具体类型也无法对齐。
    """

    def test_all_abstract_methods_have_return_annotation(self):
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        missing: list[str] = []
        for name, member in inspect.getmembers(
            AbstractDataSource, predicate=inspect.isfunction
        ):
            if not getattr(member, "__isabstractmethod__", False):
                continue
            sig = inspect.signature(member)
            if sig.return_annotation is inspect.Signature.empty:
                missing.append(name)

        assert not missing, (
            "以下 @abstractmethod 缺少返回类型注解:\n  " + "\n  ".join(missing)
        )

    def test_abstract_method_count_sanity(self):
        """AbstractDataSource 应有 50+ 个抽象方法（少于则疑似 Mixin 退化）。"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        n = sum(
            1
            for _, m in inspect.getmembers(
                AbstractDataSource, predicate=inspect.isfunction
            )
            if getattr(m, "__isabstractmethod__", False)
        )
        assert n >= 50, (
            f"AbstractDataSource 仅 {n} 个抽象方法，"
            f"少于预期（≥50）;可能是某个 Mixin 被错误移除"
        )