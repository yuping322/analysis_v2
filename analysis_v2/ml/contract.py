"""ml 对外契约 — 分数工厂的两种合法产出（ADR-0009）。

ml 是独立旁挂包：与主链（strategies/backtesting/CLI）的唯一接口是**文件**，
不是 import。本模块定义这两种产出的生产与落盘 API：

    ScorePanel  — date x symbol 模型分数宽表
                  落盘 ``data_cache/ml_data/score_panels/<name>.parquet``
    Weights     — date x symbol 目标权重宽表
                  落盘 ``data_cache/ml_data/weights/<name>.parquet``

主链消费方式（手动搬运，零代码耦合）::

    from analysis_v2.ml import load_weights
    from analysis_v2.backtesting import execute_weights

    result = execute_weights(load_weights("lgbm_v1"), returns)

ml 侧建仓（选股/调仓频率等）合法，但收益/成本/指标数学必须委托
``execute_weights``（ADR-0005 规则 4，架构测试强制）。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.config import ML_DATA_DIR
from analysis_v2.core.contracts import (
    ContractError,
    validate_score_panel,
    validate_weights,
)

if TYPE_CHECKING:
    from analysis_v2.ml.build_weights import BuildWeightsResult

SCORE_PANEL_DIR = ML_DATA_DIR / "score_panels"
WEIGHTS_DIR = ML_DATA_DIR / "weights"

__all__ = [
    "SCORE_PANEL_DIR",
    "WEIGHTS_DIR",
    "build_weights",
    "build_weights_from_file",
    "export_weights",
    "load_score_panel",
    "load_weights",
    "save_score_panel",
    "to_score_panel",
    "train_and_score",
]


def build_weights(
    score_panel: pd.DataFrame,
    **kwargs,
) -> BuildWeightsResult:
    """ScorePanel → gated portfolio → Weights panel (see ``ml.build_weights``)."""
    from analysis_v2.ml.build_weights import build_weights as _build

    return _build(score_panel, **kwargs)


def build_weights_from_file(
    score_name: str,
    **kwargs,
) -> BuildWeightsResult:
    """Load saved ScorePanel and build weights (see ``ml.build_weights``)."""
    from analysis_v2.ml.build_weights import (
        build_weights_from_file as _build,
    )

    return _build(score_name, **kwargs)


def to_score_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a score frame to the ScorePanel contract (date x symbol wide).

    Accepts either an already-wide panel (DatetimeIndex x symbol columns) or a
    long frame with ``date``/``instrument``/``ml_score`` columns (the shape
    ``MLPipeline`` scoring emits). Raises ``ContractError`` when the frame
    carries no usable date information — undated cross-sections are not a
    valid ScorePanel.
    """
    if df is None or df.empty:
        msg = "ScorePanel: input frame is empty."
        raise ContractError(msg)

    if "ml_score" in df.columns:  # long format
        long = df.reset_index() if df.index.nlevels > 1 else df.copy()
        if "instrument" not in long.columns and "stock_id" in long.columns:
            long = long.rename(columns={"stock_id": "instrument"})
        date_col = next(
            (c for c in ("date", "trade_date", "datetime") if c in long.columns),
            None,
        )
        if date_col is None or "instrument" not in long.columns:
            msg = (
                "ScorePanel: long frame needs date + instrument columns; "
                "undated cross-sections cannot form a ScorePanel."
            )
            raise ContractError(msg)
        long[date_col] = pd.to_datetime(long[date_col])
        wide = long.pivot_table(
            index=date_col, columns="instrument", values="ml_score"
        ).sort_index()
    else:  # assume wide already
        wide = df.copy()
        wide.index = pd.to_datetime(wide.index)
        wide = wide.sort_index()

    return validate_score_panel(wide)


def train_and_score(
    factor_panels: dict[str, pd.DataFrame],
    *,
    model_path: str | Path,
    feature_cols: list[str] | None = None,
    close_panel: pd.DataFrame | None = None,
    name: str | None = None,
) -> pd.DataFrame:
    """Score a trained model over factor panels → validated ScorePanel.

    This is the formal producer of the ScorePanel contract. Pass ``name`` to
    also persist the panel under ``SCORE_PANEL_DIR`` for manual hand-off.
    """
    from analysis_v2.ml.platform.ml.model_pipeline import MLPipeline

    path = Path(model_path)
    if not path.exists():
        msg = f"Model not found: {path}"
        raise FileNotFoundError(msg)

    from analysis_v2.ml.platform.components.strategy.ml_scoring import (
        _PanelContext,
    )

    pipeline = MLPipeline(
        task="score",
        feature_cols=feature_cols or list(factor_panels.keys()),
        model_path=path,
    )
    raw = pipeline(_PanelContext(panels=factor_panels, close=close_panel))
    panel = to_score_panel(raw.reset_index())
    if name:
        save_score_panel(panel, name)
    return panel


def save_score_panel(panel: pd.DataFrame, name: str) -> Path:
    """Persist a validated ScorePanel to ``SCORE_PANEL_DIR/<name>.parquet``."""
    validate_score_panel(panel)
    SCORE_PANEL_DIR.mkdir(parents=True, exist_ok=True)
    path = SCORE_PANEL_DIR / f"{name}.parquet"
    panel.to_parquet(path)
    return path


def load_score_panel(name: str) -> pd.DataFrame:
    """Load a ScorePanel previously saved with :func:`save_score_panel`."""
    path = SCORE_PANEL_DIR / f"{name}.parquet"
    return validate_score_panel(pd.read_parquet(path))


def export_weights(weights: pd.DataFrame, name: str) -> Path:
    """Persist a validated Weights panel to ``WEIGHTS_DIR/<name>.parquet``.

    The file is the hand-off artifact to the main chain: load it back with
    :func:`load_weights` and feed it to ``backtesting.execute_weights``.
    """
    validate_weights(weights)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    path = WEIGHTS_DIR / f"{name}.parquet"
    weights.to_parquet(path)
    return path


def load_weights(name: str) -> pd.DataFrame:
    """Load a Weights panel previously saved with :func:`export_weights`."""
    path = WEIGHTS_DIR / f"{name}.parquet"
    return validate_weights(pd.read_parquet(path))
