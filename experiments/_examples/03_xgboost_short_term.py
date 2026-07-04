"""Example 03 — XGBoost 5 日收益预测。

特征（在 long 表上 groupby('symbol').transform() 计算）：
  - mom_5/10/20: 5/10/20 日动量
  - vol_20:     20 日收益波动率
  - dev_60:     距离 60 日均线偏离
  - turn_20:    20 日均换手率（可选）

目标：未来 5 日收益
模型：XGBoost（fallback GradientBoosting）

输出：宽表因子 (date × symbol) = 预测的 5 日收益。
"""
from __future__ import annotations

from functools import reduce

import numpy as np
import pandas as pd

from analysis_v2.mining.controllib import (
    long_to_wide, build_forward_returns, to_long,
    sma,
)
from analysis_v2.mining.plugin import register_plugin


def _build_features_long(daily: pd.DataFrame, has_turnover: bool) -> pd.DataFrame:
    """在 long 表上 groupby(symbol) 算各类特征。"""
    df = daily.sort_values(["symbol", "date"]).copy()

    # 5/10/20 日动量
    for w in (5, 10, 20):
        df[f"mom_{w}"] = (
            df.groupby("symbol")["close"]
              .transform(lambda s: s.pct_change(w))
        )
    # 20 日收益波动
    df["ret_1d"] = df.groupby("symbol")["close"].transform(lambda s: s.pct_change())
    df["vol_20"] = df.groupby("symbol")["ret_1d"].transform(lambda s: s.rolling(20).std())
    # 偏离 60 日均线
    df["sma_60"] = df.groupby("symbol")["close"].transform(lambda s: sma(s, 60))
    df["dev_60"] = (df["close"] - df["sma_60"]) / (df["sma_60"] + 1e-12)
    if has_turnover and "turnover_rate" in df.columns:
        df["turn_20"] = (
            df.groupby("symbol")["turnover_rate"]
              .transform(lambda s: s.rolling(20).mean())
        )

    feat_cols = ["mom_5", "mom_10", "mom_20", "vol_20", "dev_60"]
    if has_turnover and "turn_20" in df.columns:
        feat_cols.append("turn_20")
    keep = ["date", "symbol"] + feat_cols
    return df[keep]


def _fit_xgb_or_gbm(X: pd.DataFrame, y: pd.Series):
    """优先 XGBoost，fallback GradientBoosting。"""
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(
            n_estimators=80, max_depth=4, learning_rate=0.05,
            n_jobs=2, random_state=42, verbosity=0,
        ).fit(X, y)
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(
            n_estimators=80, max_depth=4, learning_rate=0.05,
            random_state=42,
        ).fit(X, y)


@register_plugin(
    "ex_xgb_short_term",
    direction="00_examples",
    description="XGBoost 5 日收益预测（动量+波动+换手特征）",
    horizon=5,
    n_estimators=80,
)
def produce(panel, horizon: int = 5, n_estimators: int = 80):
    """XGBoost 短周期预测。

    expand-window split：前 60% 训练；预测覆盖全部有有效特征的日期，包括 target 缺失的最后 horizon 天（不丢日期覆盖率）。
    """
    daily = panel.daily
    if daily is None or daily.empty:
        return None
    long_df = to_long(daily)
    has_turnover = "turnover_rate" in long_df.columns

    feats_long = _build_features_long(long_df, has_turnover)
    feat_cols = [c for c in feats_long.columns if c not in ("date", "symbol")]

    # 目标（前瞻收益）
    close_wide = panel.column_wide("close")
    target_wide = build_forward_returns(close_wide, horizon=horizon)
    target_long = target_wide.stack(future_stack=True).reset_index()
    target_long.columns = ["date", "symbol", "target"]

    # 训练集: inner join (features × target, 都有效), dropna
    train_merged = (
        feats_long
        .merge(target_long, on=["date", "symbol"], how="inner")
        .dropna(subset=feat_cols + ["target"])
    )
    if len(train_merged) < 200:
        return None

    # expand-window split: 前 60% 训练
    train_merged = train_merged.sort_values(["date", "symbol"]).reset_index(drop=True)
    split = int(len(train_merged) * 0.6)
    X_train = train_merged.iloc[:split][feat_cols]
    y_train = train_merged.iloc[:split]["target"]

    model = _fit_xgb_or_gbm(X_train, y_train)

    # 预测集: 用 ALL 有效特征行 (覆盖最近 3 个交易日; target NaN 不影响预测)
    pred_part = feats_long.dropna(subset=feat_cols).copy()
    pred_part["pred"] = model.predict(pred_part[feat_cols])

    # 转宽表
    factor = pred_part.pivot_table(
        index="date", columns="symbol", values="pred",
        aggfunc="last", dropna=False,
    ).sort_index()
    return factor
