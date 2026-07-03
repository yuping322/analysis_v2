"""LabelBuilder — 未来 N 日收益率标签组件。"""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform.protocols.component import ComponentBase, ComponentMeta
from analysis_v2.ml.platform.ml.v3_ml.label_builder import build_labels as _build_labels


class LabelBuilder(ComponentBase):
    """构建未来 N 日收益率标签 (wrapping v3/ml/label_builder)."""

    meta = ComponentMeta(name="label_builder", category="ml", lifecycle="CORE",
                         description="未来 N 日收益率标签 (v3/ml/label_builder)")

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

        result = _build_labels(df, horizon=1, label_type="rank")
        label_col = result.get("label", None) if isinstance(result, dict) else None
        rank_col = result.get("label_rank", None) if isinstance(result, dict) else None
        return pd.DataFrame({"label": label_col, "label_rank": rank_col}, index=ohlcv.index)
