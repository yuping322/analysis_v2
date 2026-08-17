"""ML 模型训练：支持 LightGBM / XGBoost / 线性模型，时序交叉验证。

训练流程：
  1. 特征预处理（去极值 + 标准化）
  2. 时序 Walk-Forward 交叉验证
  3. 模型训练与验证
  4. 模型序列化保存
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic_long

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    model_type: str = "lightgbm"  # "lightgbm" | "xgboost" | "linear"
    n_estimators: int = 200
    learning_rate: float = 0.05
    max_depth: int = 6
    num_leaves: int = 31
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    random_state: int = 42
    # 时序交叉验证
    n_splits: int = 5
    train_window_months: int = 24  # 训练窗口（月）
    val_window_months: int = 3  # 验证窗口（月）
    gap_months: int = 1  # 训练/验证间隔（防止数据泄漏）
    # 标签
    label_col: str = "label_1d"
    # 特征
    feature_cols: list[str] = field(default_factory=list)


@dataclass
class TrainingResult:
    model: Any
    config: TrainingConfig
    feature_importance: dict[str, float]
    cv_metrics: list[dict]
    train_dates: tuple[str, str]
    model_path: str | None = None

    def summary(self) -> dict:
        ic_vals = [m.get("ic", 0) for m in self.cv_metrics if "ic" in m]
        return {
            "model_type": self.config.model_type,
            "n_features": len(self.config.feature_cols),
            "n_cv_folds": len(self.cv_metrics),
            "mean_ic": float(np.mean(ic_vals)) if ic_vals else None,
            "std_ic": float(np.std(ic_vals)) if ic_vals else None,
            "train_dates": self.train_dates,
        }


def _build_lgbm_model(config: TrainingConfig) -> Any:
    try:
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=config.n_estimators,
            learning_rate=config.learning_rate,
            max_depth=config.max_depth,
            num_leaves=config.num_leaves,
            min_child_samples=config.min_child_samples,
            subsample=config.subsample,
            colsample_bytree=config.colsample_bytree,
            reg_alpha=config.reg_alpha,
            reg_lambda=config.reg_lambda,
            random_state=config.random_state,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        logger.warning("LightGBM 未安装，退化为线性模型")
        return _build_linear_model(config)


def _build_xgb_model(config: TrainingConfig) -> Any:
    try:
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=config.n_estimators,
            learning_rate=config.learning_rate,
            max_depth=config.max_depth,
            subsample=config.subsample,
            colsample_bytree=config.colsample_bytree,
            reg_alpha=config.reg_alpha,
            reg_lambda=config.reg_lambda,
            random_state=config.random_state,
            n_jobs=-1,
            verbosity=0,
        )
    except ImportError:
        logger.warning("XGBoost 未安装，退化为线性模型")
        return _build_linear_model(config)


def _build_linear_model(config: TrainingConfig) -> Any:
    from sklearn.linear_model import Ridge

    return Ridge(alpha=config.reg_lambda, random_state=config.random_state)


def _build_gbm_model(config: TrainingConfig) -> Any:
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        max_depth=config.max_depth,
        min_samples_leaf=config.min_child_samples,
        subsample=config.subsample,
        max_features=config.colsample_bytree,
        random_state=config.random_state,
        validation_fraction=0.1,
        n_iter_no_change=20,
        verbose=0,
    )


def _build_model(config: TrainingConfig) -> Any:
    if config.model_type == "lightgbm":
        return _build_lgbm_model(config)
    if config.model_type == "xgboost":
        return _build_xgb_model(config)
    if config.model_type == "gbm":
        return _build_gbm_model(config)
    # linear
    return _build_linear_model(config)


def _compute_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """已弃用：请使用 daily-mean IC。

    旧实现为 pooled spearmanr（与评估口径不一致）。
    保留供外部调用兼容，内部 time_series_cv 已改为 daily-mean 方式。
    """
    from scipy.stats import spearmanr

    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    if valid.sum() < 5:
        return 0.0
    corr, _ = spearmanr(y_true[valid], y_pred[valid])
    return float(corr)


def time_series_cv(
    df: pd.DataFrame,
    config: TrainingConfig,
) -> list[dict]:
    """时序 Walk-Forward 交叉验证，返回每折的评估指标。"""
    if not config.feature_cols:
        msg = "feature_cols 不能为空"
        raise ValueError(msg)
    if config.label_col not in df.columns:
        raise ValueError(f"标签列 {config.label_col} 不存在")

    df = df.sort_values("trade_date").copy()
    dates = sorted(df["trade_date"].unique())

    if len(dates) < 10:
        logger.warning("数据量不足，跳过交叉验证")
        return []

    cv_metrics = []
    # 简化：按日期数量均分折数
    fold_size = max(len(dates) // (config.n_splits + 1), 5)

    for fold in range(config.n_splits):
        train_end_idx = fold_size * (fold + 1)
        val_start_idx = train_end_idx + 1
        val_end_idx = min(val_start_idx + fold_size, len(dates))

        if val_start_idx >= len(dates):
            break

        train_dates = dates[:train_end_idx]
        val_dates = dates[val_start_idx:val_end_idx]

        train_df = df[df["trade_date"].isin(train_dates)]
        val_df = df[df["trade_date"].isin(val_dates)]

        # 过滤有效样本
        train_valid = train_df[[*config.feature_cols, config.label_col]].dropna()
        val_valid = val_df[[*config.feature_cols, config.label_col]].dropna()

        if len(train_valid) < 50 or len(val_valid) < 10:
            continue

        X_train = train_valid[config.feature_cols].values
        y_train = train_valid[config.label_col].values
        X_val = val_valid[config.feature_cols].values
        y_val = val_valid[config.label_col].values

        model = _build_model(config)
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            # 使用 daily-mean IC（与 compute_ic_series 口径一致，而非 pooled spearmanr）
            val_pred = val_valid.copy()
            val_pred["y_pred"] = y_pred
            daily_ic = cross_sectional_ic_long(
                val_pred,
                factor_col="y_pred",
                label_col=config.label_col,
                date_col="trade_date",
                min_stocks=5,
            )
            ic = float(daily_ic.dropna().mean()) if len(daily_ic.dropna()) > 0 else 0.0

            cv_metrics.append(
                {
                    "fold": fold,
                    "train_size": len(train_valid),
                    "val_size": len(val_valid),
                    "ic": ic,
                    "train_end": str(train_dates[-1]),
                    "val_end": str(val_dates[-1]),
                }
            )
            logger.info(
                "Fold %d: IC=%.4f (daily-mean), train=%d, val=%d",
                fold,
                ic,
                len(train_valid),
                len(val_valid),
            )
        except Exception as e:
            logger.warning("Fold %d 训练失败：%s", fold, e)

    return cv_metrics


def train_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label_1d",
    config: TrainingConfig | None = None,
    save_path: str | Path | None = None,
) -> TrainingResult:
    """训练 ML 模型。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument / feature_cols / label_col 的训练数据。
    feature_cols : list[str]
        特征列名列表。
    label_col : str
        标签列名，默认 "label_1d"。
    config : TrainingConfig | None
        训练配置，None 使用默认配置。
    save_path : str | Path | None
        模型保存路径（.pkl），None 不保存。

    返回
    ----
    TrainingResult
        训练结果，含模型、特征重要性、CV 指标。
    """
    if config is None:
        config = TrainingConfig(feature_cols=feature_cols, label_col=label_col)
    else:
        config = TrainingConfig(
            **{**asdict(config), "feature_cols": feature_cols, "label_col": label_col}
        )

    logger.info(
        "开始训练：model=%s，features=%d，label=%s",
        config.model_type,
        len(feature_cols),
        label_col,
    )

    # 交叉验证
    cv_metrics = time_series_cv(df, config)

    # 全量训练
    valid_df = df[[*feature_cols, label_col]].dropna()
    if len(valid_df) < 50:
        raise ValueError(f"有效训练样本不足：{len(valid_df)}")

    X = valid_df[feature_cols].values
    y = valid_df[label_col].values

    model = _build_model(config)
    model.fit(X, y)
    logger.info("全量训练完成，样本数=%d", len(valid_df))

    # 特征重要性
    feature_importance: dict[str, float] = {}
    if hasattr(model, "feature_importances_"):
        total = model.feature_importances_.sum()
        for name, imp in zip(feature_cols, model.feature_importances_, strict=False):
            feature_importance[name] = float(imp / total) if total > 0 else 0.0
    elif hasattr(model, "coef_"):
        coefs = np.abs(model.coef_)
        total = coefs.sum()
        for name, coef in zip(feature_cols, coefs, strict=False):
            feature_importance[name] = float(coef / total) if total > 0 else 0.0

    train_dates = (
        str(df["trade_date"].min()),
        str(df["trade_date"].max()),
    )

    result = TrainingResult(
        model=model,
        config=config,
        feature_importance=feature_importance,
        cv_metrics=cv_metrics,
        train_dates=train_dates,
    )

    # 保存模型
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(result, f)
        result.model_path = str(save_path)
        # 同时保存 summary json
        summary_path = save_path.with_suffix(".json")
        with open(summary_path, "w") as f:
            json.dump(result.summary(), f, indent=2, ensure_ascii=False)
        logger.info("模型已保存：%s", save_path)

    return result


def load_model(model_path: str | Path) -> TrainingResult:
    """加载已保存的模型。"""
    with open(model_path, "rb") as f:
        return pickle.load(f)
