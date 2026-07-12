"""
Gate ABC + GateRegistry

所有 Gate 必须实现 Gate ABC, 并通过 @register_gate 或 GateRegistry.register() 注册。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from analysis_v2.core.registry import Registry

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult

logger = logging.getLogger(__name__)


class Gate(ABC):
    """Gate 基类 — 所有评估门必须实现此接口。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """Gate 的唯一名称，用于索引和 CLI。"""
        ...

    @abstractmethod
    def evaluate(self, ctx: GateContext) -> GateResult:
        """对因子进行单 Gate 评估，返回 GateResult。"""
        ...

    def __repr__(self) -> str:
        return f"<Gate {self.name}>"


class GateRegistry(Registry):
    """全局 Gate 注册表。

    继承自 Registry，自动获得 get/list/has/clear/__contains__/__len__。
    额外提供 Gate 专用的 instantiate_all 和 register_instance。
    """

    _items: ClassVar[dict[str, type[Gate]]] = {}

    @classmethod
    def register(cls, gate_cls: type[Gate]) -> type[Gate]:  # type: ignore[override]
        try:
            instance = gate_cls()
            cls._items[instance.name] = gate_cls
        except Exception as e:
            logger.warning(
                "Gate %s failed default construction (%s); registering "
                "under class name as a fallback key — check its __init__ "
                "for required args without defaults.",
                gate_cls.__name__, e,
            )
            cls._items[gate_cls.__name__] = gate_cls
        return gate_cls

    @classmethod
    def register_instance(cls, name: str, gate_cls: type[Gate]) -> None:
        cls._items[name] = gate_cls

    @classmethod
    def instantiate_all(cls, config: dict[str, Any] | None = None) -> list[Gate]:
        """实例化所有注册的 Gate。"""
        cfg = config or {}
        instances: list[Gate] = []
        for name, gate_cls in cls._items.items():
            try:
                gate_cfg = cfg.get(name, {})
                instances.append(gate_cls(**gate_cfg))
            except Exception as e:
                logging.getLogger(__name__).warning(
                    "Failed to instantiate gate %s: %s", name, e
                )
        return instances

    # 向后兼容：list_gates 是 list() 的别名
    @classmethod
    def list_gates(cls) -> list[str]:
        return cls.list()


def register_gate(cls: type[Gate]) -> type[Gate]:
    """装饰器：注册 Gate 类。"""
    GateRegistry.register(cls)
    return cls
