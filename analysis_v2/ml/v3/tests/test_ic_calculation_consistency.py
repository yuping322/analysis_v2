"""
测试 train_daily_model.py 中的 IC 计算与 compute_ic_series 的一致性

验证 Bug 4 修复：walk_forward_cv 中的按日截面 IC 均值计算
应与 metrics_daily.compute_ic_series 在相同数据上的结果一致（误差 < 1e-6）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def test_ic_calculation_consistency():
    """验证 walk_forward_cv 的 IC 计算与 compute_ic_series 一致"""
    from analysis_v2.ml.v3.evaluation.metrics_daily import compute_ic_series

    # 创建测试数据：3 个交易日，每日 100 个股票
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    instruments = [f"stock_{i:03d}" for i in range(100)]

    data = []
    for date in dates:
        for inst in instruments:
            data.append(
                {
                    "trade_date": date,
                    "instrument": inst,
                    "label": np.random.randn(),
                    "y_pred": np.random.randn(),
                    "future_return_1d": np.random.randn() * 0.02,
                }
            )

    df = pd.DataFrame(data)

    # 方法 1：模拟 walk_forward_cv 中的按日 IC 计算
    daily_ics_method1 = []
    for d, grp in df.groupby("trade_date"):
        valid = grp[["label", "y_pred"]].dropna()
        if len(valid) >= 5:
            ic_d, _ = spearmanr(valid["label"], valid["y_pred"])
            if not np.isnan(ic_d):
                daily_ics_method1.append(ic_d)
    ic_method1 = float(np.mean(daily_ics_method1)) if daily_ics_method1 else 0.0

    # 方法 2：使用 compute_ic_series（评估模块的标准方法）
    score_df = df[["trade_date", "instrument", "y_pred"]].copy()
    score_df = score_df.rename(columns={"y_pred": "ml_score"})
    market_df = df[["trade_date", "instrument", "future_return_1d"]].copy()

    ic_series = compute_ic_series(score_df, market_df, score_col="ml_score")
    ic_method2 = float(ic_series.mean()) if len(ic_series) > 0 else 0.0

    # 验证：两种方法的结果应该一致（误差 < 1e-6）
    print(f"方法 1 (walk_forward_cv 逻辑): IC = {ic_method1:.8f}")
    print(f"方法 2 (compute_ic_series):   IC = {ic_method2:.8f}")
    print(f"差异: {abs(ic_method1 - ic_method2):.2e}")

    # 注意：这里我们用 label 和 y_pred 计算 IC，而 compute_ic_series 用 ml_score 和 future_return_1d
    # 为了验证计算逻辑一致性，我们需要用相同的列
    # 重新计算方法 2，使用 label 作为 return_col
    market_df_label = df[["trade_date", "instrument", "label"]].copy()
    ic_series_label = compute_ic_series(
        score_df, market_df_label, score_col="ml_score", return_col="label"
    )
    ic_method2_label = (
        float(ic_series_label.mean()) if len(ic_series_label) > 0 else 0.0
    )

    print("\n使用相同列验证：")
    print(f"方法 1 (walk_forward_cv 逻辑): IC = {ic_method1:.8f}")
    print(f"方法 2 (compute_ic_series):   IC = {ic_method2_label:.8f}")
    print(f"差异: {abs(ic_method1 - ic_method2_label):.2e}")

    assert abs(ic_method1 - ic_method2_label) < 1e-6, (
        f"IC 计算不一致：方法 1 = {ic_method1:.8f}, 方法 2 = {ic_method2_label:.8f}"
    )

    print("\n✓ 测试通过：IC 计算方法一致（误差 < 1e-6）")


def test_ic_calculation_with_missing_data():
    """验证在有缺失数据时的 IC 计算一致性"""
    from analysis_v2.ml.v3.evaluation.metrics_daily import compute_ic_series

    # 创建测试数据：包含一些 NaN 值
    np.random.seed(123)
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    instruments = [f"stock_{i:03d}" for i in range(50)]

    data = []
    for date in dates:
        for inst in instruments:
            # 随机插入一些 NaN
            label = np.random.randn() if np.random.rand() > 0.1 else np.nan
            y_pred = np.random.randn() if np.random.rand() > 0.1 else np.nan
            data.append(
                {
                    "trade_date": date,
                    "instrument": inst,
                    "label": label,
                    "y_pred": y_pred,
                }
            )

    df = pd.DataFrame(data)

    # 方法 1：模拟 walk_forward_cv 中的按日 IC 计算
    daily_ics_method1 = []
    for d, grp in df.groupby("trade_date"):
        valid = grp[["label", "y_pred"]].dropna()
        if len(valid) >= 5:
            ic_d, _ = spearmanr(valid["label"], valid["y_pred"])
            if not np.isnan(ic_d):
                daily_ics_method1.append(ic_d)
    ic_method1 = float(np.mean(daily_ics_method1)) if daily_ics_method1 else 0.0

    # 方法 2：使用 compute_ic_series
    score_df = df[["trade_date", "instrument", "y_pred"]].copy()
    score_df = score_df.rename(columns={"y_pred": "ml_score"})
    market_df = df[["trade_date", "instrument", "label"]].copy()
    market_df = market_df.rename(columns={"label": "future_return_1d"})

    ic_series = compute_ic_series(
        score_df, market_df, score_col="ml_score", return_col="future_return_1d"
    )
    ic_method2 = float(ic_series.mean()) if len(ic_series) > 0 else 0.0

    print("\n有缺失数据的情况：")
    print(f"方法 1 (walk_forward_cv 逻辑): IC = {ic_method1:.8f}")
    print(f"方法 2 (compute_ic_series):   IC = {ic_method2:.8f}")
    print(f"差异: {abs(ic_method1 - ic_method2):.2e}")

    assert abs(ic_method1 - ic_method2) < 1e-6, (
        f"IC 计算不一致（有缺失数据）：方法 1 = {ic_method1:.8f}, 方法 2 = {ic_method2:.8f}"
    )

    print("✓ 测试通过：有缺失数据时 IC 计算方法一致（误差 < 1e-6）")


if __name__ == "__main__":
    print("=" * 80)
    print("测试 IC 计算一致性（Bug 4 修复验证）")
    print("=" * 80)

    test_ic_calculation_consistency()
    print()
    test_ic_calculation_with_missing_data()

    print("\n" + "=" * 80)
    print("所有测试通过 ✓")
    print("=" * 80)
