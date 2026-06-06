"""因子注册表：管理所有因子的元信息和计算函数。"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class FactorMeta:
    name: str
    family: str  # price_volume / fundamental / quality / growth / momentum / risk
    description: str
    compute_fn: Callable[[pd.DataFrame], pd.Series]
    higher_is_better: bool = True
    requires_cols: list[str] = field(default_factory=list)


class FactorRegistry:
    """因子注册表，支持按家族批量计算。"""

    def __init__(self) -> None:
        self._registry: dict[str, FactorMeta] = {}
        self._lock = threading.Lock()

    def register(self, meta: FactorMeta) -> None:
        with self._lock:
            self._registry[meta.name] = meta
            logger.debug("注册因子：%s [%s]", meta.name, meta.family)

    def get(self, name: str) -> FactorMeta | None:
        with self._lock:
            return self._registry.get(name)

    def list_factors(self, family: str | None = None) -> list[str]:
        with self._lock:
            if family is None:
                return list(self._registry.keys())
            return [n for n, m in self._registry.items() if m.family == family]

    def compute_all(
        self,
        df: pd.DataFrame,
        families: list[str] | None = None,
    ) -> pd.DataFrame:
        """批量计算所有（或指定家族的）因子，追加到 df 中。

        参数
        ----
        df : pd.DataFrame
            含 trade_date / instrument 及行情/财务字段的底表。
        families : list[str] | None
            指定计算的因子家族，None 表示全部。

        返回
        ----
        pd.DataFrame
            新增因子列的数据框（副本）。
        """
        out = df.copy()
        names = self.list_factors(family=None)
        if families:
            names = [n for n in names if self._registry[n].family in families]

        computed, skipped = 0, 0
        for name in names:
            meta = self._registry[name]
            # 检查依赖列
            missing = [c for c in meta.requires_cols if c not in out.columns]
            if missing:
                logger.debug("跳过因子 %s：缺少列 %s", name, missing)
                skipped += 1
                continue
            try:
                out[name] = meta.compute_fn(out)
                computed += 1
            except Exception as e:
                logger.warning("计算因子 %s 失败：%s", name, e)
                skipped += 1

        logger.info("因子计算完成：成功=%d，跳过=%d", computed, skipped)
        return out


# 全局注册表单例
FACTOR_REGISTRY = FactorRegistry()
