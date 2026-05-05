"""ML 截面打分（推理）：支持真实 ML 模型和简单等权基线。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def score_cross_section(
    df: pd.DataFrame,
    feature_cols: list[str],
    model: Any | None = None,
) -> pd.DataFrame:
    """对截面数据打分，输出 ml_score 和 score_rank。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument / feature_cols 的数据框。
    feature_cols : list[str]
        特征列名列表（不能为空）。
    model : Any | None
        已训练的 sklearn 兼容模型（含 predict 方法）。
        若为 None，退化为等权 rank 均值打分（基线）。

    返回
    ----
    pd.DataFrame
        含 trade_date / instrument / ml_score / score_rank 的数据框。
    """
    if not feature_cols:
        raise ValueError("feature_cols cannot be empty")

    scored = df[["trade_date", "instrument", *feature_cols]].copy()

    if model is not None:
        # 真实 ML 模型推理
        X = scored[feature_cols].values.astype(float)
        # 处理 NaN：用列均值填补（推理时不应有大量 NaN）
        col_means = np.nanmean(X, axis=0)
        nan_mask = np.isnan(X)
        if nan_mask.any():
            rows, cols = np.where(nan_mask)
            X[rows, cols] = col_means[cols]
        try:
            scored["ml_score"] = model.predict(X)
            logger.debug("ML 模型推理完成，样本数=%d", len(scored))
        except Exception as e:
            logger.warning("ML 模型推理失败，退化为等权打分：%s", e)
            scored["ml_score"] = _equal_weight_score(scored, feature_cols)
    else:
        # 基线：截面 rank 均值打分（参考 v2 family score 逻辑）
        scored["ml_score"] = _equal_weight_score(scored, feature_cols)

    scored["score_rank"] = scored.groupby("trade_date")["ml_score"].rank(
        method="first", ascending=False
    )
    return scored[["trade_date", "instrument", "ml_score", "score_rank"]]


def _equal_weight_score(df: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    """等权 rank 均值打分：对每个截面，各因子 rank 后取均值。"""
    ranked = (
        df.groupby("trade_date")[feature_cols]
        .transform(lambda s: s.rank(pct=True))
    )
    return ranked.mean(axis=1)


def score_with_family_weights(
    df: pd.DataFrame,
    feature_cols: list[str],
    family_map: dict[str, list[str]],
    family_weights: dict[str, float],
) -> pd.DataFrame:
    """按因子家族加权打分（参考 v2 predictor 逻辑）。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument / feature_cols 的数据框。
    feature_cols : list[str]
        所有特征列名。
    family_map : dict[str, list[str]]
        家族名 → 因子列名列表。
    family_weights : dict[str, float]
        家族名 → 权重（beta）。

    返回
    ----
    pd.DataFrame
        含 trade_date / instrument / ml_score / score_rank 的数据框。
    """
    scored = df[["trade_date", "instrument"]].copy()
    prediction = np.zeros(len(df))

    for family_name, factors in family_map.items():
        beta = family_weights.get(family_name, 0.0)
        if beta == 0.0:
            continue
        available = [c for c in factors if c in df.columns]
        if not available:
            continue
        family_score = np.zeros(len(df))
        for factor in available:
            # 按截面（trade_date）分组 rank，与 v2 predictor 保持一致
            col_filled = df[factor].fillna(df.groupby("trade_date")[factor].transform("median"))
            cross_rank = df.groupby("trade_date")[factor].transform(
                lambda s: s.fillna(s.median()).rank(pct=True)
            )
            family_score += cross_rank.fillna(0.5).values
        family_score /= len(available)
        prediction += beta * family_score

    scored["ml_score"] = prediction
    scored["score_rank"] = scored.groupby("trade_date")["ml_score"].rank(
        method="first", ascending=False
    )
    return scored[["trade_date", "instrument", "ml_score", "score_rank"]]


def load_model_and_score(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_path: str | Path,
) -> pd.DataFrame:
    """加载已保存的模型并打分。"""
    from analysis_v2.ml.v3.ml.model_training import load_model
    result = load_model(model_path)
    return score_cross_section(df, feature_cols, model=result.model)
