"""Phase1 请求因子名展开（多输出父因子 → 子列）。"""

from __future__ import annotations

from analysis_v2.factors.api.cached import MULTI_OUTPUT_MAP


def expand_batch_factor_names(names: list[str]) -> list[str]:
    """将 macd → macd_dif,..., kdj → kdj_k,... 等展开为引擎实际计算的列名。"""
    out: list[str] = []
    seen: set[str] = set()
    for n in names:
        for s in MULTI_OUTPUT_MAP.get(n, [n]):
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out
