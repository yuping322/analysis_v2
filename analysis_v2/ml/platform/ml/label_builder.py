"""LabelBuilder — 未来 N 日收益率标签组件。

支持 4 种标签类型：
  - raw:   原始未来收益率（不变换）
  - rank:  截面 rank 标准化（默认）
  - zscore: 截面 zscore 标准化
  - extreme: 极端样本训练 —— 只保留收益率 top/bottom extreme_pct
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform.protocols.component import ComponentBase, ComponentMeta
from analysis_v2.ml.platform.ml.v3_ml.label_builder import build_labels as _build_labels


class LabelBuilder(ComponentBase):
    """构建未来 N 日收益率标签。

    参数
    ----
    label_type : str
        "raw" | "rank" | "zscore" | "extreme"
    horizon : int
        预测期（交易日数），默认 1。
    extreme_pct : float
        极端样本比例（label_type="extreme" 时有效），默认 0.10。
    close_col : str
        收盘价列名，默认 "close"。
    """

    meta = ComponentMeta(name="label_builder", category="ml", lifecycle="CORE",
                         description="未来 N 日收益率标签 (v3/ml/label_builder)")

    def __init__(
        self,
        label_type: str = "rank",
        horizon: int = 1,
        extreme_pct: float = 0.10,
        close_col: str = "close",
    ):
        self.label_type = label_type
        self.horizon = horizon
        self.extreme_pct = extreme_pct
        self.close_col = close_col

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        df = ohlcv.reset_index()
        rename = {}
        if "datetime" in df.columns and "trade_date" not in df.columns:
            rename["datetime"] = "trade_date"
        if rename:
            df = df.rename(columns=rename)
        if "trade_date" not in df.columns:
            df["trade_date"] = df.index.get_level_values("datetime") if isinstance(df.index, pd.MultiIndex) else df.index

        result = _build_labels(
            df,
            horizon=self.horizon,
            label_type=self.label_type,
            close_col=self.close_col,
            extreme_pct=self.extreme_pct,
        )
        label_col = result.get("label", None) if isinstance(result, dict) else None
        rank_col = result.get("label_rank", None) if isinstance(result, dict) else None
        return pd.DataFrame({"label": label_col, "label_rank": rank_col}, index=ohlcv.index)
