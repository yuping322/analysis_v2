"""把 `core/champion_set.py` 的 25 代表清单与 FactorRegistry 求交集。

清单本身（`CHAMPION_25` / `names()` / `family_of()`）留在
`core/champion_set.py`——那是不依赖任何人的数据。**查 FactorRegistry**
的这两个函数 2026-08-15 搬到 factors 侧：它们问的是"这些名字在因子注册表里
活着吗"，那是 factors 的知识，而 core 在 Layer 0，原先只能靠函数体内的延迟
import 去够上层（运行时不炸，静态依赖照样成立，tach 判违规）。

注意与 `factors/champions/` 不是一回事：那个子包是 qsearch 冠军因子的回流
管道，这里的"champion"指 ENB=25 全量聚类得到的 25 个代表因子。
"""

from __future__ import annotations

from analysis_v2.core.champion_set import names


def _active() -> set[str]:
    from analysis_v2.factors.base import FactorRegistry  # noqa: PLC0415

    return set(FactorRegistry.list_factors(status="active"))


def registered_factors() -> list[str]:
    """返回当前已注册到 FactorRegistry 的 25 代表子集。

    用于 QC: 验证 25 个名字在 FactorRegistry.list_factors(status="active") 中
    全部可达。下游 ML/backtest 应在加载前先调一次, 缺失的 25 名走 fallback。
    """
    active = _active()
    return [n for n in names() if n in active]


def missing_from_registry() -> list[str]:
    """返回 25 清单中**未**在 FactorRegistry 找到的因子名。"""
    active = _active()
    return [n for n in names() if n not in active]
