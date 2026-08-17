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

from analysis_v2.core.component import ComponentBase, ComponentMeta
from analysis_v2.ml.contracts import LabelSpec
from analysis_v2.ml.labels import build_forward_labels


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

    meta = ComponentMeta(
        name="label_builder",
        category="ml",
        lifecycle="CORE",
        description="未来 N 日收益率标签 (v3/ml/label_builder)",
    )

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
            df["trade_date"] = (
                df.index.get_level_values("datetime")
                if isinstance(df.index, pd.MultiIndex)
                else df.index
            )

        symbol_col = next(
            (name for name in ("symbol", "instrument", "code") if name in df.columns),
            None,
        )
        if symbol_col is None or "trade_date" not in df.columns:
            msg = "market_data must contain symbol/instrument and trade_date"
            raise ValueError(
                msg
            )
        if self.close_col not in df.columns:
            raise ValueError(f"market_data missing close column: {self.close_col}")
        close = df.pivot(index="trade_date", columns=symbol_col, values=self.close_col)
        raw, _, _ = build_forward_labels(
            close,
            LabelSpec(
                horizon=self.horizon,
                execution_delay=0,
                transform="raw",
                clip_quantiles=None,
            ),
        )
        if self.label_type == "raw":
            label = raw
        elif self.label_type == "zscore":
            label = raw.sub(raw.mean(axis=1), axis=0).div(
                raw.std(axis=1).replace(0, pd.NA),
                axis=0,
            )
        elif self.label_type == "extreme":
            ranks = raw.rank(axis=1, pct=True)
            label = raw.where(
                (ranks <= self.extreme_pct) | (ranks >= 1 - self.extreme_pct)
            )
        elif self.label_type == "rank":
            label = raw.rank(axis=1, pct=True)
        else:
            raise ValueError(f"unknown label_type: {self.label_type}")
        label_rank = raw.rank(axis=1, pct=True)
        key = pd.MultiIndex.from_frame(df[[symbol_col, "trade_date"]])
        values = pd.DataFrame(
            {
                "label": [
                    label.at[d, s] if d in label.index and s in label.columns else pd.NA
                    for s, d in zip(df[symbol_col], df["trade_date"], strict=False)
                ],
                "label_rank": [
                    label_rank.at[d, s]
                    if d in label_rank.index and s in label_rank.columns
                    else pd.NA
                    for s, d in zip(df[symbol_col], df["trade_date"], strict=False)
                ],
            },
            index=key,
        )
        values.index = ohlcv.index
        return values
