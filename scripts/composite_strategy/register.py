"""
register.py — 运行时注册 4 个 composite + ens_equal 到 FactorRegistry

不动 analysis_v2/ 代码。通过 import analysis_v2.factors 触发自动发现后,
手动调用 FactorRegistry.register() 注册 CompoundExpressionFactor。

注意: 注册是运行时行为, 退出后消失。每个需要用到 composite 因子的进程
都需要 import register.py 触发注册。

用法:
    # 方式 1: 直接运行
    uv run python3 scripts/composite_strategy/register.py

    # 方式 2: 其他脚本 import 本模块 (推荐)
    from scripts.composite_strategy.register import register
    register()
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# ── 触发已有因子自动发现 ──
import analysis_v2.factors  # noqa: F401
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.compound import CompoundExpressionFactor
from analysis_v2.factors.champion_factors import sync_champions_to_factors

_registered: set[str] = set()


def register(*, force: bool = False) -> int:
    """注册 5 个复合因子到 FactorRegistry.

    Args:
        force: 若 True, 即使已注册也重新注册 (先取消注册旧的同名因子)
    """
    if _registered and not force:
        return len(_registered)

    # 确保 champion 已同步
    sync_champions_to_factors()

    specs: list[tuple[str, str, str]] = [
        (
            "mf_rev",
            "-0.35*rank(amount) - 0.25*rank(volume) "
            "- 0.15*rank(single_day_vpt_12) "
            "- 0.15*rank(force_index_ma) "
            "+ 0.10*rank(champion_gen_1)",
            "资金流反转 (IC=0.108, IR=0.718)",
        ),
        (
            "aplus_emac_gate",
            "(emac_120 > 0) * (0.25*rank(champion_gen_1) "
            "+ 0.18*rank(champion_gen_7) + 0.18*rank(champion_gen_8)) "
            "+ 0.15*rank(emac_120) + 0.12*rank(bbic) "
            "- 0.07*rank(amount) - 0.05*rank(volume)",
            "A+趋势门控 (IC=0.090, IR=0.586)",
        ),
        (
            "champ_trend",
            "0.20*rank(champion_gen_1) + 0.15*rank(champion_gen_10) "
            "+ 0.20*rank(emac_120) + 0.15*rank(bbic) "
            "- 0.15*rank(amount) - 0.10*rank(volume) "
            "- 0.05*rank(force_index_ma)",
            "冠军趋势 (IC=0.093, IR=0.587)",
        ),
        (
            "pure_mf_gate",
            "(bbic > 0) * 0.15*rank(champion_gen_1) "
            "- 0.30*rank(amount) - 0.25*rank(volume) "
            "- 0.15*rank(single_day_vpt_12) "
            "- 0.15*rank(force_index_ma)",
            "纯资金流门控 (IC=0.107, IR=0.714)",
        ),
        (
            "ens_equal",
            "rank(mf_rev) + rank(aplus_emac_gate) "
            "+ rank(champ_trend) + rank(pure_mf_gate)",
            "4 composite 等权 rank 集成 (OOS IC=0.126, IR=0.845)",
        ),
    ]

    for name, expr, desc in specs:
        try:
            if force:
                # 先尝试取消注册旧版本
                try:
                    FactorRegistry.unregister(name)
                except Exception:
                    pass
            else:
                # 已存在则跳过
                FactorRegistry.get(name)
                continue
        except (ValueError, KeyError):
            pass

        factor = CompoundExpressionFactor(
            name=name,
            expression=expr,
            description=desc,
            category="composite_strategy",
        )
        FactorRegistry.register(name, factor)
        _registered.add(name)

    return len(_registered)


if __name__ == "__main__":
    n = register(force=False)
    print(f"Registered {n} factors:")
    for f in sorted(_registered):
        print(f"  {f}")
