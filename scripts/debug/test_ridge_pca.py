"""实验：ridge/pc1 在大族下的可行性验证（PCA 预降维）

验证内容：
1. PCA 预降维在大族（momentum 485, technical 199）上的信息保持率
2. ridge 在大族 + PCA(50) 下的时间/内存
3. pc1 在大族 + PCA(50) 下的时间/内存
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(message)s]")
logger = logging.getLogger("test_ridge_pca")


# ========================================================================
# PCA 预降维
# ========================================================================


def pca_preprocess(
    arr: np.ndarray,
    n_components: int = 50,
) -> np.ndarray:
    """PCA 预降维：保留前 n_components 主成分

    Parameters
    ----------
    arr : np.ndarray, shape (N, F)
        原始因子值。
    n_components : int
        保留的主成分数量。

    Returns
    -------
    np.ndarray, shape (N, n_components)
        降维后的主成分得分。
    """
    # 中心化
    arr_centered = arr - np.nanmean(arr, axis=0)
    # 填充 NaN 为 0
    arr_clean = np.nan_to_num(arr_centered, nan=0.0)

    # SVD
    U, S, Vt = np.linalg.svd(arr_clean, full_matrices=False)

    # 取前 n_components
    components = U[:, :n_components] * S[:n_components]
    return components


def ridge_regression_oof(
    df: pd.DataFrame,
    factor_cols: list[str],
    label_col: str = "pchg",
    alpha: float = 1.0,
    n_pca: int = 50,
) -> pd.Series:
    """带 PCA 降维的 ridge OOF 预测（简化版：单折）"""
    dates = sorted(df["date"].unique())
    split = int(len(dates) * 0.7)
    train_dates = dates[:split]
    test_dates = dates[split:]

    train_df = df[df["date"].isin(train_dates)]
    test_df = df[df["date"].isin(test_dates)]

    # 数据准备
    X_train_raw = train_df[factor_cols].fillna(0).values
    X_test_raw = test_df[factor_cols].fillna(0).values

    t0 = time.time()
    if n_pca is not None and n_pca < len(factor_cols):
        # PCA 降维
        train_centered = X_train_raw - np.nanmean(X_train_raw, axis=0)
        test_centered = X_test_raw - np.nanmean(X_train_raw, axis=0)
        X_train_clean = np.nan_to_num(train_centered, nan=0.0)
        X_test_clean = np.nan_to_num(test_centered, nan=0.0)

        U, S, Vt = np.linalg.svd(X_train_clean, full_matrices=False)
        components = min(n_pca, len(S))
        X_train = U[:, :components] * S[:components]
        X_test = X_test_clean @ Vt[:components, :].T
        pca_time = time.time() - t0
        logger.info(f"  PCA 降维 {len(factor_cols)}→{components}: {pca_time:.2f}s")
    else:
        # 无 PCA
        X_train = X_train_raw
        X_test = X_test_raw
        pca_time = time.time() - t0
        logger.info(f"  无 PCA, 使用 {len(factor_cols)} 原始因子: {pca_time:.2f}s")

    # Ridge 回归（纯 numpy）
    t0 = time.time()
    y_train = train_df[label_col].fillna(0).values
    n_feat = X_train.shape[1]
    X_mean = X_train.mean(axis=0, keepdims=True)
    y_mean = y_train.mean()
    Xc = X_train - X_mean
    yc = y_train - y_mean
    reg = alpha * np.eye(n_feat)
    beta = np.linalg.solve(Xc.T @ Xc + reg, Xc.T @ yc)
    Xt_c = X_test - X_mean
    preds = Xt_c @ beta + y_mean
    ridge_time = time.time() - t0
    logger.info(f"  Ridge 求解 (n_feat={n_feat}): {ridge_time:.3f}s")

    # 构建 Series
    idx = pd.MultiIndex.from_frame(test_df[["date", "stock_id"]])
    return pd.Series(preds, index=idx, name="ridge_pca_score")


def pc1_with_pca(
    df: pd.DataFrame,
    factor_cols: list[str],
    n_pca: int = 50,
) -> pd.Series:
    """带 PCA 降维的 PC1（先降维再取第一主成分）"""
    all_scores: dict = {}

    dates = sorted(df["date"].unique())
    for date in dates:
        t0 = time.time()
        cross = df[df["date"] == date][["stock_id"] + factor_cols].dropna(subset=factor_cols)
        if len(cross) < 10:
            continue

        X = cross[factor_cols].values

        # PCA 降维
        X_centered = X - X.mean(axis=0)
        X_clean = np.nan_to_num(X_centered, nan=0.0)

        if n_pca is not None and X_clean.shape[1] > n_pca:
            U, S, Vt = np.linalg.svd(X_clean, full_matrices=False)
            X_reduced = U[:, :n_pca] * S[:n_pca]
        else:
            X_reduced = X_clean

        # 在降维后的空间取 PC1
        X_norm = X_reduced - X_reduced.mean(axis=0)
        X_std = X_norm.std(axis=0)
        X_std[X_std < 1e-8] = 1.0
        X_norm = X_norm / X_std

        U2, S2, Vt2 = np.linalg.svd(X_norm, full_matrices=False)
        pc1 = U2[:, 0] * S2[0]

        for i, stock in enumerate(cross["stock_id"].tolist()):
            all_scores[(date, stock)] = pc1[i]

    idx = pd.MultiIndex.from_tuples(list(all_scores.keys()), names=["date", "stock_id"])
    return pd.Series(list(all_scores.values()), index=idx, name="pc1_pca_score")


# ========================================================================
# 主测试
# ========================================================================


def test_pca_information_retention():
    """测试 PCA 降维的信息保持率"""
    logger.info("=" * 60)
    logger.info("实验 C1: PCA 信息保持率")
    logger.info("=" * 60)

    np.random.seed(42)
    n_stocks = 3000
    n_factors = 485  # momentum 级别

    # 模拟有结构的因子数据（部分相关）
    n_components = 30
    base = np.random.randn(n_stocks, n_components)
    loadings = np.random.randn(n_components, n_factors) * 0.5
    X = base @ loadings + np.random.randn(n_stocks, n_factors) * 0.3
    X[np.random.random(X.shape) < 0.05] = np.nan  # 5% NaN

    X_clean = np.nan_to_num(X - np.nanmean(X, axis=0), nan=0.0)
    U, S, Vt = np.linalg.svd(X_clean, full_matrices=False)
    var_total = (S**2).sum()

    logger.info(f"模拟数据: {n_stocks} 股票 × {n_factors} 因子, 真秩={n_components}")
    for n_pca in [10, 20, 30, 50, 80, 100]:
        var_retained = (S[:n_pca] ** 2).sum()
        ratio = var_retained / var_total
        logger.info(f"  PCA({n_pca:3d}): 解释方差 {ratio:.1%}")


def test_ridge_feasibility():
    """测试 PCA+Ridge 的时间可行性"""
    logger.info("=" * 60)
    logger.info("实验 C2: PCA+Ridge 时间/内存可行性")
    logger.info("=" * 60)

    np.random.seed(42)
    n_dates = 50
    n_stocks = 3000
    n_factors = 485
    n_rows = n_dates * n_stocks

    dates = sorted(pd.date_range("2026-01-01", periods=n_dates, freq="W").strftime("%Y-%m-%d").tolist())
    stocks = [f"S{i:06d}" for i in range(n_stocks)]

    df = pd.DataFrame({
        "date": np.repeat(dates, n_stocks),
        "stock_id": np.tile(stocks, n_dates),
        "pchg": np.random.randn(n_rows) * 2,
    })
    for i in range(200):
        df[f"f{i:04d}"] = np.random.randn(n_rows) * 10 + 50
    for i in range(200, n_factors):
        df[f"f{i:04d}"] = np.random.randn(n_rows) * 10 + 50

    factor_cols = [c for c in df.columns if c.startswith("f")]

    for n_pca in [20, 50, 100]:
        logger.info(f"PCA({n_pca}) + Ridge...")
        t0 = time.time()
        result = ridge_regression_oof(
            df, factor_cols, n_pca=n_pca,
        )
        elapsed = time.time() - t0
        logger.info(f"  总计: {elapsed:.1f}s, 预测数={len(result)}")

    # 原始 ridge（无 PCA 降维，直接用所有因子）
    logger.info("原始 Ridge（无 PCA, 全量 485 因子）...")
    factor_arr = df[factor_cols].fillna(0).values
    logger.info(f"  X_train 大小: {factor_arr.shape} = {factor_arr.nbytes / 1024**3:.1f}GB")
    t0 = time.time()
    # 只做一小部分来估算时间（10 个随机列）
    subset = np.random.choice(factor_cols, min(50, len(factor_cols)), replace=False).tolist()
    result = ridge_regression_oof(df, subset, n_pca=50)
    elapsed = time.time() - t0
    logger.info(f"  子集(50 因子+PCA(50)): {elapsed:.1f}s")


def test_pc1_feasibility():
    """测试 PCA+PC1 的时间可行性"""
    logger.info("=" * 60)
    logger.info("实验 C3: PCA+PC1 时间可行性")
    logger.info("=" * 60)

    np.random.seed(42)
    n_dates = 20
    n_stocks = 3000
    n_factors = 485
    n_rows = n_dates * n_stocks

    dates = sorted(pd.date_range("2026-01-01", periods=n_dates, freq="W").strftime("%Y-%m-%d").tolist())
    stocks = [f"S{i:06d}" for i in range(n_stocks)]

    df = pd.DataFrame({
        "date": np.repeat(dates, n_stocks),
        "stock_id": np.tile(stocks, n_dates),
    })
    for i in range(n_factors):
        df[f"f{i:04d}"] = np.random.randn(n_rows) * 10 + 50

    factor_cols = [c for c in df.columns if c.startswith("f")]

    for n_pca in [20, 50]:
        logger.info(f"PCA({n_pca}) + PC1...")
        t0 = time.time()
        result = pc1_with_pca(df, factor_cols, n_pca=n_pca)
        elapsed = time.time() - t0
        logger.info(f"  总计: {elapsed:.1f}s, 预测数={len(result)}")

    # 原始 PC1（无 PCA）
    logger.info("原始 PC1（无 PCA, 485 因子）...")
    t0 = time.time()
    result = pc1_with_pca(df, factor_cols, n_pca=None)
    elapsed = time.time() - t0
    logger.info(f"  总计: {elapsed:.1f}s, 预测数={len(result)}")


def main():
    logger.info("大族 ridge/pc1 可行性验证")
    logger.info("=" * 60)

    test_pca_information_retention()
    print()

    logger.info("测试 C2 需要 50 日×3000 股票，可能较慢...")
    test_ridge_feasibility()
    print()

    test_pc1_feasibility()
    print()

    logger.info("=" * 60)
    logger.info("全部完成 ✓")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
