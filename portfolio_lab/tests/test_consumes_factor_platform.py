"""portfolio_lab 作为 analysis_v2 下游消费方的契约（ADR-0014 §3.1）。

搬迁的切分原则是"按谁做决策切，不按用哪些因子切"：因子计算层是共享地基，
`portfolio_lab` 只带走了"消费因子面板做组合决策"的那部分逻辑。

具体到风险模型：`risk_model/registry.py` 只持有 Barra 十风格因子的**名字**，
计算实现留在 `analysis_v2/factors/barra.py`（而且那十个名字同时也是 alpha
因子，本来就注册在同一个 FactorRegistry 里）。这条测试保证那十个名字在主链
里真的能解析到——如果哪天有人把 barra.py 也搬走或改了注册名，这里会红。
"""

from __future__ import annotations

from analysis_v2.factors.base import FactorRegistry
from portfolio_lab.risk_model import BARRA_TEN_STYLE_FACTORS


def test_barra_style_names_resolve_in_main_chain_registry() -> None:
    unresolved = []
    for name in BARRA_TEN_STYLE_FACTORS:
        try:
            FactorRegistry.get(name)
        except Exception as exc:  # 只关心"解析不到"这一件事
            unresolved.append((name, type(exc).__name__))
    assert not unresolved, (
        "风险模型引用的 Barra 风格因子必须能在 analysis_v2 的 FactorRegistry "
        f"里解析到（因子计算层是共享地基，没有被搬走）：{unresolved}"
    )


def test_dependency_direction_is_one_way() -> None:
    """本包 import analysis_v2 合法；反向由主链的架构测试禁止。"""
    import analysis_v2  # 能 import 就是合法方向的证明

    import portfolio_lab

    assert analysis_v2 is not None
    assert portfolio_lab.__doc__ is not None
    assert "ADR-0014" in portfolio_lab.__doc__
