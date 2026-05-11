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


def ensemble_score(
    df: pd.DataFrame,
    feature_cols: list[str],
    models: dict[str, Any],
    weights: dict[str, float] | None = None,
    date_col: str = "trade_date",
) -> pd.DataFrame:
    """多模型集成打分。

    对多个模型的预测结果进行加权平均。

    参数
    ----
    df : pd.DataFrame
        含 date_col / instrument / feature_cols 的数据框。
    feature_cols : list[str]
        特征列名列表。
    models : dict[str, Any]
        模型字典 {name: model}，model 需含 predict 方法。
    weights : dict[str, float] | None
        模型权重字典 {name: weight}，None 则等权。
    date_col : str
        日期列名，默认 "trade_date"。

    返回
    ----
    pd.DataFrame
        含 date_col / instrument / ml_score / score_rank / score_{name} 的数据框。
    """
    if not feature_cols:
        raise ValueError("feature_cols cannot be empty")

    if not models:
        raise ValueError("models cannot be empty")

    # 默认等权
    if weights is None:
        weights = {k: 1.0 / len(models) for k in models}

    scored = df[[date_col, "instrument", *feature_cols]].copy()

    # 计算每个模型的预测
    model_scores = {}
    for name, model in models.items():
        X = scored[feature_cols].values.astype(float)

        # 处理 NaN
        col_means = np.nanmean(X, axis=0)
        nan_mask = np.isnan(X)
        if nan_mask.any():
            rows, cols = np.where(nan_mask)
            X[rows, cols] = col_means[cols]

        try:
            model_scores[name] = model.predict(X)
            scored[f"score_{name}"] = model_scores[name]
        except Exception as e:
            logger.warning(f"模型 {name} 预测失败：{e}")
            model_scores[name] = np.zeros(len(df))

    # 加权平均
    ensemble = np.zeros(len(df))
    total_weight = 0.0
    for name, score in model_scores.items():
        w = weights.get(name, 0.0)
        if w > 0:
            ensemble += w * score
            total_weight += w

    if total_weight > 0:
        ensemble /= total_weight

    scored["ml_score"] = ensemble
    scored["score_rank"] = scored.groupby(date_col)["ml_score"].rank(
        method="first", ascending=False
    )

    return scored


def load_ensemble_models(
    model_dir: str | Path,
    model_type_prefix: str = "model_",
) -> dict[str, Any]:
    """加载目录下所有模型用于集成。

    参数
    ----
    model_dir : str | Path
        模型目录。
    model_type_prefix : str
        模型文件名前缀。

    返回
    ----
    dict[str, Any]
        {model_name: model} 字典
    """
    import pickle

    model_dir = Path(model_dir)
    if not model_dir.exists():
        logger.warning(f"模型目录不存在：{model_dir}")
        return {}

    models = {}
    for pkl_file in sorted(model_dir.glob(f"{model_type_prefix}*.pkl")):
        try:
            with open(pkl_file, "rb") as f:
                obj = pickle.load(f)
            model = obj.get("model")
            if model is not None:
                name = pkl_file.stem.replace(model_type_prefix, "")
                models[name] = model
                logger.info(f"加载模型：{name}")
        except Exception as e:
            logger.warning(f"加载模型失败 {pkl_file.name}：{e}")

    return models
