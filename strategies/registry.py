"""strategies/registry.py — 策略注册表

沉淀经过 OOS 验证的策略配方，让 CLI 和 agent 可发现/复用。

用法:
    from strategies.registry import register, Registry, list_strategies

    @register(
        "s1_regime_conditional",
        version="1.0.0",
        tags=["regime", "conditional", "factor-selection"],
        sharpe_2y=0.539,
    )
    def run(...):
        ...

    Registry.list()          # 所有策略
    Registry.show("s1")      # 单个详情
    Registry.recommend(market_state="sideways")  # 按市场状态推荐
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml


@dataclass
class StrategyRecipe:
    """策略配方：版本锁定的完整定义"""
    name: str
    version: str
    tags: list[str] = field(default_factory=list)
    regime_required: bool = False
    factor_families: list[str] = field(default_factory=list)
    n_factors: int = 0
    factor_names: list[str] = field(default_factory=list)
    signal_logic: str = ""
    rebalance_days: int = 5
    top_n: int = 30
    side: str = "long_only"
    cash_map: dict[str, float] | None = None    # regime → cash_pct
    regime_factor_map: dict[str, list[str]] | None = None  # regime → factors
    sharpe_2y: float | None = None
    annual_return_2y: float | None = None
    max_drawdown_2y: float | None = None
    bench_sharpe_2y: float | None = None
    risk_assessment: str = "balanced"   # aggressive / defensive / balanced
    run_fn: Callable | None = field(default=None, repr=False)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    tags_display: str = ""  # 用于 CLI 展示

    def __post_init__(self):
        if not self.tags_display and self.tags:
            self.tags_display = ", ".join(self.tags)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("run_fn", None)
        return d


class _Registry:
    """策略注册表——单例，全局可访问"""
    _strategies: dict[str, StrategyRecipe] = {}

    def register(self, name: str = None, **kw) -> Callable:
        """装饰器 @register(name='s1', ...)"""
        def deco(fn):
            recipe_name = name or fn.__name__
            if "name" not in kw:
                kw["name"] = recipe_name
            recipe = StrategyRecipe(**kw, run_fn=fn)
            self._strategies[recipe_name] = recipe
            return fn
        return deco

    def list(self) -> list[StrategyRecipe]:
        return list(self._strategies.values())

    def show(self, name: str) -> StrategyRecipe | None:
        return self._strategies.get(name)

    def recommend(self, market_state: str = None) -> list[StrategyRecipe]:
        """按市场状态推荐（待实现，目前返回全部）"""
        return list(self._strategies.values())

    def to_json(self, path: str | Path = None) -> str:
        data = {k: v.to_dict() for k, v in self._strategies.items()}
        text = json.dumps(data, ensure_ascii=False, indent=2)
        if path:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_yaml(self, path: str | Path = None) -> str:
        data = {k: v.to_dict() for k, v in self._strategies.items()}
        text = yaml.dump(data, default_flow_style=False, allow_unicode=True)
        if path:
            Path(path).write_text(text, encoding="utf-8")
        return text


Registry = _Registry()
register = Registry.register
