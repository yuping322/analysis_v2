"""ChampionRegistrarComponent — A+ 冠军因子注册 Component。

将 A+ 因子写入 ALChampionRegistry。
依赖面板: a_plus_scores (来自 a_plus_grader)
产出面板: registration_result (含 n_registered)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.config import TEMP_ALPHA_LAB_CHAMPIONS_DIR
from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.registry import ALChampionRegistry

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


class ChampionRegistrarComponent(ComponentBase):
    """将 A+ 因子注册到 ALChampionRegistry。PERIPHERY 级别。"""

    meta = ComponentMeta(
        name="champion_registrar",
        category="registry",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=("a_plus_scores",),
        description="Register A+ factors to champion registry",
    )

    def __init__(self, storage_path: str | None = None):
        self.storage_path = storage_path or str(TEMP_ALPHA_LAB_CHAMPIONS_DIR)

    def __call__(self, ctx: Context) -> pd.DataFrame:
        scores = ctx.panel("a_plus_scores")
        a_plus = scores[scores["is_a_plus"] == True]

        reg = ALChampionRegistry(storage_path=self.storage_path)
        n = 0
        for i, (_, row) in enumerate(a_plus.iterrows()):
            name = row.get("name", f"candidate_{i}")
            expr = row.get("expression", "")
            if not expr:
                continue
            reg.register_a_plus(
                name=f"al_{name}", expression=expr, score=row.to_dict(), generation=i
            )
            n += 1

        logger.info("Registered %d A+ factors", n)
        return pd.DataFrame({"n_registered": [n]})
