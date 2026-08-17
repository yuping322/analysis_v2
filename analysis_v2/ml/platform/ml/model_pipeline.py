"""MLPipeline — 模型训练+推理管道（平台组件形态）。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.core.component import ComponentBase, ComponentMeta
from analysis_v2.ml.platform.ml.v3_ml.model_inference import (
    score_cross_section as _score_cross_section,
)
from analysis_v2.ml.platform.ml.v3_ml.model_training import (
    TrainingConfig,
)
from analysis_v2.ml.platform.ml.v3_ml.model_training import (
    load_model as _load_model,
)
from analysis_v2.ml.platform.ml.v3_ml.model_training import (
    train_model as _train_model,
)


class MLPipeline(ComponentBase):
    """ML 模型管道：训练或推理。

    Parameters
    ----------
    task : "train" | "score"
    feature_cols : list[str] | None
    model_path : str | Path | None
    label_col : str
    """

    meta = ComponentMeta(
        name="ml_pipeline",
        category="ml",
        lifecycle="CORE",
        description="ML 模型训练/推理管道",
    )

    def __init__(
        self,
        task: str = "score",
        feature_cols: list[str] | None = None,
        model_path: str | Path | None = None,
        label_col: str = "label",
        panel_name: str = "market_data",
    ) -> None:
        self.task = task
        self.feature_cols = feature_cols or []
        self.model_path = Path(model_path) if model_path else None
        self.label_col = label_col
        self.panel_name = panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        if self.task == "train":
            return self._train(ctx)
        return self._score(ctx)

    def _train(self, ctx: Context) -> pd.DataFrame:
        ohlcv = ctx.panel(self.panel_name)
        label_df = ctx.panel("labels") if ctx.has_panel("labels") else None
        df = self._prepare_df(ohlcv, ctx)

        if label_df is not None and self.label_col in label_df.columns:
            df[self.label_col] = label_df[self.label_col].values

        config = TrainingConfig(
            feature_cols=self.feature_cols, label_col=self.label_col
        )
        result = _train_model(
            df,
            self.feature_cols,
            label_col=self.label_col,
            config=config,
        )
        return pd.DataFrame(
            {"model_path": [str(result.model_path) if result.model_path else ""]},
            index=ohlcv.index[:1],
        )

    def _score(self, ctx: Context) -> pd.DataFrame:
        if self.model_path is None or not self.model_path.exists():
            msg = f"Model not found: {self.model_path}"
            raise FileNotFoundError(msg)

        model = _load_model(self.model_path)
        ohlcv = ctx.panel(self.panel_name)
        df = self._prepare_df(ohlcv, ctx)

        result = _score_cross_section(
            df,
            self.feature_cols,
            model=model.model if hasattr(model, "model") else model,
        )
        if not isinstance(result, pd.DataFrame):
            msg_0 = "model inference must return a DataFrame"
            raise TypeError(msg_0)
        if len(result) != len(ohlcv.index):
            msg_0 = "model inference row count does not match input panel"
            raise ValueError(msg_0)
        result.index = ohlcv.index
        return result[["ml_score", "score_rank"]]

    def _prepare_df(self, ohlcv: pd.DataFrame, ctx: Context) -> pd.DataFrame:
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
        for col in self.feature_cols:
            if col in ohlcv.columns:
                continue
            if ctx.has_panel(col):
                df[col] = ctx.panel(col).iloc[:, 0]
        return df


class TrainScorePipeline(ComponentBase):
    """组合式训练+推理管道（stub，后续实现）。"""

    meta = ComponentMeta(
        name="train_score_pipeline",
        category="ml",
        lifecycle="EXPERIMENTAL",
        description="组合式训练+推理",
    )

    def __init__(self, feature_cols: list[str], label_col: str = "label") -> None:
        self.feature_cols = feature_cols
        self.label_col = label_col

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        return pd.DataFrame({"status": ["train_score_pipeline_component"]})
