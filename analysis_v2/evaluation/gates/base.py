"""
Gate ABC + GateRegistry

所有 Gate 必须实现 Gate ABC, 并通过 @register_gate 或 GateRegistry.register() 注册。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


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


class GateRegistry:
    """全局 Gate 注册表。"""

    _gates: dict[str, type[Gate]] = {}

    @classmethod
    def register(cls, gate_cls: type[Gate]) -> type[Gate]:
        name = gate_cls.name  # 调用 property，需要实例
        # 用实例获取 name
        try:
            instance = gate_cls()
            cls._gates[instance.name] = gate_cls
        except Exception:
            # 如果实例化需要参数，用类名作为 key
            cls._gates[gate_cls.__name__] = gate_cls
        return gate_cls

    @classmethod
    def register_instance(cls, name: str, gate_cls: type[Gate]) -> None:
        cls._gates[name] = gate_cls

    @classmethod
    def get(cls, name: str) -> type[Gate] | None:
        return cls._gates.get(name)

    @classmethod
    def list_gates(cls) -> list[str]:
        return list(cls._gates.keys())

    @classmethod
    def instantiate_all(cls, config: dict[str, Any] | None = None) -> list[Gate]:
        """实例化所有注册的 Gate。"""
        cfg = config or {}
        instances: list[Gate] = []
        for name, gate_cls in cls._gates.items():
            try:
                gate_cfg = cfg.get(name, {})
                instances.append(gate_cls(**gate_cfg))
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(
                    "Failed to instantiate gate %s: %s", name, e
                )
        return instances


def register_gate(cls: type[Gate]) -> type[Gate]:
    """装饰器：注册 Gate 类。"""
    GateRegistry.register(cls)
    return cls
