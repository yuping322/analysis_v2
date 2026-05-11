"""
统一的交叉验证工具模块

提供：
- walk_forward_cv(): 时序 Walk-Forward 交叉验证
- walk_forward_cv_multi_horizon(): 多周期标签的 Walk-Forward CV

消除 train.py 和 rolling_backtest.py 中的重复代码。
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic_long

logger = logging.getLogger(__name__)


def walk_forward_cv(
    df: pd.DataFrame,
    factor_cols: list[str],
    model_fn: Callable,
    n_splits: int = 5,
    label_col: str = "label",
    date_col: str = "trade_date",
    min_train_samples: int = 500,
    min_val_samples: int = 100,
    ic_min_stocks: int = 5,
) -> list[dict]:
    """时序 Walk-Forward 交叉验证。

    与 train.py 中的 walk_forward_cv 完全兼容。

    Args:
        df: 预处理后的数据（含 label 列）
        factor_cols: 因子列列表
        model_fn: 模型工厂函数 () -> model
        n_splits: 折数
        label_col: 标签列名
        date_col: 日期列名
        min_train_samples: 最小训练样本数
        min_val_samples: 最小验证样本数
        ic_min_stocks: IC 计算的最小股票数

    Returns:
        每折的 IC 指标列表
    """
    dates = sorted(df[date_col].unique())
    fold_size = len(dates) // (n_splits + 1)
    results = []

    for fold in range(n_splits):
        train_end_idx = fold_size * (fold + 1)
        val_start_idx = train_end_idx + 1
        val_end_idx = min(val_start_idx + fold_size, len(dates))

        if val_start_idx >= len(dates):
            break

        train_dates = dates[:train_end_idx]
        val_dates = dates[val_start_idx:val_end_idx]

        train_df = df[df[date_col].isin(train_dates)]
        val_df = df[df[date_col].isin(val_dates)]

        X_train = train_df[factor_cols].fillna(0).values
        y_train = train_df[label_col].values
        X_val = val_df[factor_cols].fillna(0).values
        y_val = val_df[label_col].values

        if len(X_train) < min_train_samples or len(X_val) < min_val_samples:
            logger.warning(f"Fold {fold}: 数据量不足，跳过")
            continue

        model = model_fn()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        # 使用 daily-mean IC（与 evaluate 口径一致）
        val_pred = val_df.copy()
        val_pred["y_pred"] = y_pred
        daily_ic = cross_sectional_ic_long(
            val_pred,
            factor_col="y_pred",
            label_col=label_col,
            date_col=date_col,
            min_stocks=ic_min_stocks,
        )
        ic = float(daily_ic.dropna().mean()) if len(daily_ic.dropna()) > 0 else 0.0

        results.append(
            {
                "fold": fold,
                "train_days": len(train_dates),
                "val_days": len(val_dates),
                "train_samples": len(X_train),
                "val_samples": len(X_val),
                "ic": ic,
                "train_end": str(train_dates[-1].date()),
                "val_end": str(val_dates[-1].date()),
            }
        )
        logger.info(
            "Fold %d: IC=%.4f (daily-mean)  train=%d天  val=%d天",
            fold,
            ic,
            len(train_dates),
            len(val_dates),
        )

    return results


def walk_forward_cv_multi_horizon(
    df: pd.DataFrame,
    factor_cols: list[str],
    model_fn: Callable,
    horizons: list[int] | None = None,
    n_splits: int = 5,
    label_col: str = "label",
    date_col: str = "trade_date",
    label_horizon_col: str = "label_horizon",
) -> dict[int, list[dict]]:
    """多周期标签的 Walk-Forward 交叉验证。

    对每个标签周期分别运行 Walk-Forward CV。

    Args:
        df: 预处理后的数据（含 label_{N}d 列）
        factor_cols: 因子列列表
        model_fn: 模型工厂函数 () -> model
        horizons: 标签周期列表，默认 [1, 3, 5, 10]
        n_splits: 折数
        label_col: 基础标签列名（将被替换）
        date_col: 日期列名
        label_horizon_col: 标签周期记录列名

    Returns:
        {horizon: [cv_results]} 的字典
    """
    if horizons is None:
        horizons = [1, 3, 5, 10]

    all_results = {}

    for horizon in horizons:
        logger.info(f"运行 Walk-Forward CV（标签周期={horizon}日）")

        # 创建当前周期的标签
        horizon_label_col = f"label_{horizon}d"
        if horizon_label_col in df.columns:
            cv_df = df.copy()
            cv_df[label_col] = cv_df[horizon_label_col]
        else:
            logger.warning(f"缺少 {horizon_label_col} 列，跳过")
            continue

        # 运行 CV
        results = walk_forward_cv(
            cv_df,
            factor_cols,
            model_fn,
            n_splits=n_splits,
            label_col=label_col,
            date_col=date_col,
        )

        # 添加 horizon 标记
        for r in results:
            r["label_horizon"] = horizon

        all_results[horizon] = results

    return all_results


def compare_cv_results(results_dict: dict) -> pd.DataFrame:
    """对比不同配置的 CV 结果。

    Args:
        results_dict: {name: [cv_results]} 的字典

    Returns:
        对比表格 DataFrame
    """
    rows = []
    for name, results in results_dict.items():
        if not results:
            continue
        ic_vals = [r["ic"] for r in results]
        rows.append(
            {
                "name": name,
                "n_folds": len(results),
                "mean_ic": np.mean(ic_vals),
                "std_ic": np.std(ic_vals),
                "positive_rate": np.mean([ic > 0 for ic in ic_vals]),
            }
        )

    return pd.DataFrame(rows)
