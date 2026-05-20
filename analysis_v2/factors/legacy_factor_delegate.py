"""将仍为 FactorBase 的财报族 / 特例因子包装为 Factor（不向 Phase1 eval 暴露 inputs）。

迁移验收：`isinstance(registry.get(name), Factor)` 对 BACKFILL_CATEGORIES ∪ valuation
及少量 OHLCV 复合 / 商业占位因子成立；`evaluate` 仅为占位（Phase1 不会调度），
单票与 Phase2 仍走委托的 ``compute`` / ``compute_batch``。
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from .base import Factor, FactorBase, FactorRegistry
from .context import DataContext  # noqa: TC001 — evaluate 注解依赖运行时类型

# 估值类单独列出（财报回填集合不含 valuation）
_FINANCIAL_ADAPTER_CATEGORIES: frozenset[str] = frozenset(
    {
        "financial", "quality", "growth", "guosheng", "barra", "valuation",
    }
)

_EXTRA_LEGACY_CANONICAL: frozenset[str] = frozenset(
    {
        "relative_strength",
        "factor_momentum",
        "is_limit",
        "price_no_fq",
        "maximum_margin",
    }
)

_DELEGATE_CLASS_CACHE: dict[type[FactorBase], type[Factor]] = {}


def _make_delegate_class(orig_cls: type[FactorBase]) -> type[Factor]:
    if orig_cls in _DELEGATE_CLASS_CACHE:
        return _DELEGATE_CLASS_CACHE[orig_cls]

    class LegacyDelegatedFactor(Factor):
        """委托底层 FactorBase 实现；不参与 build_batch_groups 的 eval 分组。"""

        _legacy_cls: ClassVar[type[FactorBase]] = orig_cls

        def batch_input_map(self) -> dict[str, tuple[str, str, str]]:
            return {}

        def evaluate(self, ctx: DataContext) -> np.ndarray:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)

        def compute(
            self,
            symbol: str,
            end_date: str | None = None,
            **kwargs,
        ):
            return self._legacy_cls().compute(symbol, end_date=end_date, **kwargs)

        def compute_batch(
            self,
            symbols: list[str],
            end_date: str | None = None,
            serial: bool = False,  # noqa: FBT001, FBT002
            use_process: bool = False,  # noqa: FBT001, FBT002
            **kwargs,
        ):
            return self._legacy_cls().compute_batch(
                symbols,
                end_date,
                serial=serial,
                use_process=use_process,
                **kwargs,
            )

    LegacyDelegatedFactor.__name__ = f"LegacyDeleg_{orig_cls.__name__}"
    LegacyDelegatedFactor.__qualname__ = LegacyDelegatedFactor.__name__
    _DELEGATE_CLASS_CACHE[orig_cls] = LegacyDelegatedFactor
    return LegacyDelegatedFactor


def register_legacy_factor_delegates() -> None:
    """将仍为 ``FactorBase`` 的财报/估值注册项包装为 ``Factor``。

    当前主链路因子均已继承 ``Factor``；若无待包装项则 O(1) 返回。
    """
    names = list(FactorRegistry.list_factors())
    pending: list[tuple[str, FactorBase]] = []
    for name in names:
        try:
            old = FactorRegistry.get(name)
        except ValueError:
            continue
        if isinstance(old, Factor):
            continue
        if type(old).__module__ == "analysis_v2.factors.guosheng":
            continue
        if not isinstance(old, FactorBase):
            continue
        canon = getattr(old, "name", name)
        cat = getattr(old, "category", "") or ""
        fin_cat = cat not in _FINANCIAL_ADAPTER_CATEGORIES
        extra_miss = canon not in _EXTRA_LEGACY_CANONICAL
        if extra_miss and fin_cat:
            continue
        pending.append((name, old))

    if not pending:
        return

    for name, old in pending:
        orig_cls = type(old)
        cls_ = _make_delegate_class(orig_cls)
        neu = cls_()
        neu.name = old.name
        neu.category = old.category
        neu.description = getattr(old, "description", "") or ""
        neu.detail = getattr(old, "detail", "") or ""
        if old.aliases:
            neu.aliases = list(old.aliases)
        FactorRegistry.register(name, neu, aliases=list(old.aliases or []))


__all__ = ["register_legacy_factor_delegates"]
