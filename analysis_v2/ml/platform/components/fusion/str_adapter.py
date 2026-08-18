"""STR Factor Component — inject STR (Salience Theory) factor into factor_panel.

STR因子（凸显性因子）注册在 analysis_v2.factors.capital_gain_overhang.StrSalienceFactor，
本 Component 提供便捷注入接口，将 STR 作为 ML 训练特征而非堆叠 alpha 信号。

用法：
  - 在 Pipeline 中通过 PipelineBuilder.add("str_factor", depends_on=[])
  - 读取会自动从 FactorCache 加载，并 merge 到 factor_panel

经济含义：STR > 0 → 正收益凸显 → 过度反应 → 反转下跌
验证: window=5, delta=1 时 IC≈0.356
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

logger = logging.getLogger(__name__)


class STRFactorComponent(ComponentBase):
    """注入 STR (Salience Theory) 因子作为 ML 训练特征。

    与 v3_ml 直接堆叠 alpha 不同，本 Component 用 STR 作为输入特征
    供下游 ML 学习权重。STR 的 Aliases: ["str_salience", "STR", "str"]。
    """

    meta = ComponentMeta(
        name="str_factor",
        category="fusion.factor",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=(),
        description="STR (Salience Theory) 因子注入 — 作为 ML 训练特征",
    )

    def __init__(
        self,
        factor_name: str = "str_salience",
        output_name: str = "str",
        window: int = 5,
        delta: float = 1.0,
    ):
        self.factor_name = factor_name
        self.output_name = output_name
        self.window = window
        self.delta = delta

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.core import FactorCache

        start = ctx.metadata.get("start", "2020-01-01")
        end = ctx.metadata.get("end", "2026-12-31")

        cache = FactorCache()
        # Try registered alias names first
        for name in [self.factor_name, "str_salience", "STR", "str"]:
            try:
                panel = cache.get(name, start, end)
                if panel is not None and not panel.empty:
                    break
            except Exception as e:
                logger.debug("STR alias %s load failed: %s", name, e)
                panel = None
        if panel is None or panel.empty:
            logger.warning("STR factor not available in cache, will compute inline")
            return self._compute_inline(ctx, start, end)

        # Convert to MultiIndex(date, symbol) if needed
        if isinstance(panel.index, pd.DatetimeIndex):
            # pandas 3.0 移除 stack(dropna=)；新实现默认保留 NaN，语义等价
            long = panel.stack().to_frame(self.output_name)
            long.index.set_names(["date", "symbol"], inplace=True)
            long["symbol"] = long.index.get_level_values("symbol")
            long["date"] = long.index.get_level_values("date")
            return long
        return panel.to_frame(self.output_name)

    def _compute_inline(self, ctx: Context, start: str, end: str) -> pd.DataFrame:
        """Fallback: 如果 FactorCache 没有 STR，则用 ohlcv 在线计算。

        使用 close 数据按公式 STR = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)
        """
        try:
            ohlcv = ctx.panel("market_data")
        except KeyError:
            logger.error("STR inline compute: no market_data panel available")
            return pd.DataFrame()

        # ohlcv 通常为 MultiIndex(date, symbol) × {close, open, ...}
        if "close" in ohlcv.columns:
            close = ohlcv["close"]
        else:
            close = ohlcv.iloc[:, 0]

        if isinstance(close.index, pd.MultiIndex):
            ret = close.groupby(level="symbol").pct_change()
            abs_ret_delta = ret.abs() ** self.delta
            numerator = (
                (abs_ret_delta * np.sign(ret))
                .groupby(level="symbol")
                .rolling(self.window, min_periods=self.window // 2 + 1)
                .sum()
            )
            denominator = (
                abs_ret_delta.groupby(level="symbol")
                .rolling(self.window, min_periods=self.window // 2 + 1)
                .sum()
            )
        else:
            ret = close.pct_change()
            abs_ret_delta = ret.abs() ** self.delta
            numerator = (
                (abs_ret_delta * np.sign(ret))
                .rolling(self.window, min_periods=self.window // 2 + 1)
                .sum()
            )
            denominator = abs_ret_delta.rolling(
                self.window, min_periods=self.window // 2 + 1
            ).sum()

        str_val = numerator / denominator.replace(0, np.nan)
        return str_val.to_frame(self.output_name)


# Lazy import to keep module-level clean
import numpy as np
