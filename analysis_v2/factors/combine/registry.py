"""CombineOp 协议与注册表 —— 因子合成算子的唯一注册处（ADR-0014）。

从 ``strategies/_runtime/registry.py`` 拆出 ComposeOp 部分并下沉到 Layer 1。
Overlay 注册表留在策略层不动——那是"权重矩阵的后处理覆盖层"，属于建仓语义，
不是因子合成。

与原协议唯一的差别是第四个参数的名字与类型口径：原来叫 ``meta`` 且实际传的是
``StrategyMeta``（Layer 2.5 的数据类），这正是算子当年下沉不下来的原因。
现在它叫 ``spec``，是一个**结构化契约**——任何具备下列属性的对象都可以传：

    directional_weights / weights   因子名 → 权重（前者带方向，优先）
    negate_factors                  需要取负的因子名集合
    standardize                     "raw" / "zscore" / "rank_pct"
    weight_compose                  带 op / window / min_periods / clip_ic 的规格

``StrategyMeta`` 天然满足这组属性，所以策略层的 107 个存量调用点一行不用改；
`factors/combine/spec.py::CombineSpec` 是给策略层之外的调用方用的轻量实现。
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class CombineOp(Protocol):
    """因子合成算子。

    实现必须：

      - 接受 ``(factor_panels, returns_panel, close_panel, spec, **kwargs)``
      - 返回 ``DataFrame(date x symbol)`` 的**分数**（不是权重）
      - **无状态、可重入**：同样输入两次调用结果逐位相同
      - 不修改入参
      - 不依赖隐藏状态、缓存或文件系统
      - **不认识任何 Layer ≥ 2 的类型**（ADR-0014 硬规则 2 —— 这是它能待在
        Layer 1 的前提）

    协议是结构化的（``@runtime_checkable``），实现不需要继承基类。
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        spec: Any,
        **kwargs: Any,
    ) -> pd.DataFrame: ...


class _Registry:
    """线程安全的 name → callable 注册表。"""

    def __init__(self) -> None:
        self._items: dict[str, Any] = {}
        self._lock = threading.Lock()

    def register(self, name: str, obj: Any) -> None:
        with self._lock:
            self._items[name] = obj

    def get(self, name: str) -> Any:
        with self._lock:
            if name not in self._items:
                raise KeyError(
                    f"operator {name!r} not registered; known: {sorted(self._items)}"
                )
            return self._items[name]

    def list(self) -> list[str]:
        with self._lock:
            return sorted(self._items)

    def contains(self, name: str) -> bool:
        with self._lock:
            return name in self._items


CombineOpRegistry = _Registry()


def register_combine(name: str) -> Callable[[type], type]:
    """类装饰器：把实例注册到 ``name`` 下。"""

    def deco(cls: type) -> type:
        instance = cls()
        if not isinstance(instance, CombineOp):
            raise TypeError(f"{cls.__name__} does not satisfy CombineOp protocol")
        CombineOpRegistry.register(name, instance)
        return cls

    return deco


__all__ = [
    "CombineOp",
    "CombineOpRegistry",
    "register_combine",
]
