"""概念域的例外——`get_concept_list` 全量无过滤、`get_concept_constituents`
方法名不等于表名（读 `concept_member`），照抄旧 `data/storage.py` 对应方法
的语义（P5 读取切换，2026-08-06）。
见 docs/plans/data_v2_migration_plan_20260803.md P5。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin

if TYPE_CHECKING:
    import pandas as pd


class ConceptDataMixin(DomainMixin):
    """概念域的例外。"""

    def get_concept_list(self: Any) -> pd.DataFrame:
        return self.manager.read("concept_list")

    def get_concept_constituents(self: Any, concept_code: str) -> pd.DataFrame:
        return self.manager.read("concept_member", where={"concept_code": concept_code})
