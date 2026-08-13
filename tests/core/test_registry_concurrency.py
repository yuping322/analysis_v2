"""`core/registry.py::Registry` 的线程安全契约。

2026-08-13：本文件原名 `tests/data/test_abstract_data_source_contract.py`，
里面还有两组针对旧栈 `AbstractDataSource` 的内省用例——
`TestAbstractMethodSignatureLSP`（遍历 `@abstractmethod` 校验 LSP 签名一致性）
与 `TestAbstractDataSourceInternalContract`（校验返回类型注解齐全、13 个 Mixin
未被误删）。两者随 `abstract_data_source.py` 退役一并删除：

- LSP 那组遍历的是 `__isabstractmethod__ 为真` 的成员，而
  data_layer_workplan Phase 1 已移除全部 134 个 `@abstractmethod`，实测该集合
  为空，删除前就已经是空转。
- Mixin 那组断言的是巨类的继承结构，继承链本身不复存在。

`Registry` 的并发测试与数据源无关，是本文件唯一有独立价值的部分，整体保留、
换个名字继续跑。
"""

from __future__ import annotations

import threading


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
