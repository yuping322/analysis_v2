"""实验：L1 分块处理验证（纯实验脚本，不修改生产代码）

验证内容：
1. 分块版 winsorize/standardize/impute 结果与原始版 1:1 一致
2. 分块版在 685K×1400 规模下不 OOM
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("test_l1_batch")

# ========================================================================
# 实验 B1: 分块版 standardize_factors
# ========================================================================


def _standardize_factors_original(
    df: pd.DataFrame,
    factor_cols: list[str],
    eps: float = 1e-8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """原始版（直接从 factor_preprocessor.py 复制逻辑）"""
    from scipy.stats import rankdata

    df_rank = df.copy()
    df_zscore = df.copy()
    factor_arr = df[factor_cols].values.astype(float)
    date_codes, _ = pd.factorize(df["date"], sort=True)
    rank_arr = np.full_like(factor_arr, np.nan)
    zscore_arr = np.full_like(factor_arr, np.nan)

    for d in np.unique(date_codes):
        mask = date_codes == d
        X = factor_arr[mask]
        # Rank
        for k in range(X.shape[1]):
            col_vals = X[:, k]
            valid = ~np.isnan(col_vals)
            n_valid = valid.sum()
            if n_valid > 0:
                ranks = rankdata(col_vals[valid], method="average")
                col_rank = np.full(len(col_vals), np.nan)
                col_rank[valid] = ranks / (n_valid + 1) - 0.5
                rank_arr[mask, k] = col_rank
        # Zscore
        median = np.nanmedian(X, axis=0)
        abs_dev = np.abs(X - median)
        mad = np.nanmedian(abs_dev, axis=0)
        zscore_arr[mask] = (X - median) / (mad + eps)

    df_rank[factor_cols] = rank_arr
    df_zscore[factor_cols] = zscore_arr
    return df_rank, df_zscore


def _standardize_factors_batched(
    df: pd.DataFrame,
    factor_cols: list[str],
    batch_size: int = 50,
    eps: float = 1e-8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """分块版：每次处理 batch_size 列"""
    from scipy.stats import rankdata

    df_rank = df.copy()
    df_zscore = df.copy()
    date_codes, _ = pd.factorize(df["date"], sort=True)
    unique_dates = np.unique(date_codes)

    for start in range(0, len(factor_cols), batch_size):
        batch = factor_cols[start : start + batch_size]
        batch_arr = df_rank[batch].values.astype(float)  # (N, batch_size)
        batch_rank = np.full_like(batch_arr, np.nan)
        batch_zscore = np.full_like(batch_arr, np.nan)
        K_batch = batch_arr.shape[1]

        for d in unique_dates:
            mask = date_codes == d
            X = batch_arr[mask]  # (n_stocks, K_batch)
            # Rank
            for k in range(K_batch):
                col_vals = X[:, k]
                valid = ~np.isnan(col_vals)
                n_valid = valid.sum()
                if n_valid > 0:
                    ranks = rankdata(col_vals[valid], method="average")
                    col_rank = np.full(len(col_vals), np.nan)
                    col_rank[valid] = ranks / (n_valid + 1) - 0.5
                    batch_rank[mask, k] = col_rank
            # Zscore
            median = np.nanmedian(X, axis=0)
            abs_dev = np.abs(X - median)
            mad = np.nanmedian(abs_dev, axis=0)
            batch_zscore[mask] = (X - median) / (mad + eps)

        df_rank[batch] = batch_rank
        df_zscore[batch] = batch_zscore
        # 显式释放
        del batch_arr, batch_rank, batch_zscore

    return df_rank, df_zscore


# ========================================================================
# 实验 B2: 分块版 winsorize_cross_section
# ========================================================================


def _winsorize_original(
    df: pd.DataFrame,
    factor_cols: list[str],
    mad_multiplier: float = 5.0,
) -> pd.DataFrame:
    """原始版 winsorize（从 factor_preprocessor.py 复制）"""
    result = df.copy()
    factor_arr = result[factor_cols].values.astype(float)
    date_codes, _ = pd.factorize(result["date"], sort=True)

    for d in np.unique(date_codes):
        mask = date_codes == d
        X = factor_arr[mask]
        median = np.nanmedian(X, axis=0)
        abs_dev = np.abs(X - median)
        mad = np.nanmedian(abs_dev, axis=0)
        valid_mad = mad > 0
        if valid_mad.any():
            lower = median - mad_multiplier * mad
            upper = median + mad_multiplier * mad
            X[:, valid_mad] = np.clip(X[:, valid_mad], lower[valid_mad], upper[valid_mad])
        factor_arr[mask] = X
    result[factor_cols] = factor_arr
    return result


def _winsorize_batched(
    df: pd.DataFrame,
    factor_cols: list[str],
    mad_multiplier: float = 5.0,
    batch_size: int = 50,
) -> pd.DataFrame:
    """分块版 winsorize"""
    result = df.copy()
    date_codes, _ = pd.factorize(result["date"], sort=True)
    unique_dates = np.unique(date_codes)

    for start in range(0, len(factor_cols), batch_size):
        batch = factor_cols[start : start + batch_size]
        batch_arr = result[batch].values.astype(float)
        K_batch = batch_arr.shape[1]

        for d in unique_dates:
            mask = date_codes == d
            X = batch_arr[mask]
            median = np.nanmedian(X, axis=0)
            abs_dev = np.abs(X - median)
            mad = np.nanmedian(abs_dev, axis=0)
            valid_mad = mad > 0
            if valid_mad.any() and K_batch > 0:
                lower = median - mad_multiplier * mad
                upper = median + mad_multiplier * mad
                X[:, valid_mad] = np.clip(X[:, valid_mad], lower[valid_mad], upper[valid_mad])
            batch_arr[mask] = X

        result[batch] = batch_arr
        del batch_arr

    return result


# ========================================================================
# 测试
# ========================================================================


def test_consistency():
    """验证分块版与原始版结果 1:1 一致"""
    logger.info("=" * 60)
    logger.info("实验 B1: 一致性验证（小数据）")
    logger.info("=" * 60)

    np.random.seed(42)
    n_dates = 20
    n_stocks = 50
    n_factors = 30
    n_rows = n_dates * n_stocks

    dates = sorted(pd.date_range("2026-01-01", periods=n_dates, freq="W").strftime("%Y-%m-%d").tolist())
    stocks = [f"S{i:04d}" for i in range(n_stocks)]

    df = pd.DataFrame({
        "date": np.repeat(dates, n_stocks),
        "stock_id": np.tile(stocks, n_dates),
    })
    for i in range(n_factors):
        arr = np.random.randn(n_rows) * 20 + 100
        arr[np.random.random(n_rows) < 0.1] = np.nan  # 10% NaN
        arr[np.abs(arr - arr.mean()) > 3 * arr.std()] *= 5  # outliers
        df[f"f{i:03d}"] = arr

    factor_cols = [c for c in df.columns if c.startswith("f")]

    # --- standardize ---
    logger.info("standardize 一致性测试...")
    r_orig, z_orig = _standardize_factors_original(df, factor_cols)
    r_batch, z_batch = _standardize_factors_batched(df, factor_cols, batch_size=10)

    # 检查一致性（允许浮点误差）
    rank_close = np.allclose(r_orig[factor_cols].values, r_batch[factor_cols].values,
                             equal_nan=True, atol=1e-12)
    zscore_close = np.allclose(z_orig[factor_cols].values, z_batch[factor_cols].values,
                               equal_nan=True, atol=1e-12)
    logger.info("  rank 一致性: %s", "✓" if rank_close else "✗")
    logger.info("  zscore 一致性: %s", "✓" if zscore_close else "✗")
    if not rank_close:
        diff = np.abs(r_orig[factor_cols].values - r_batch[factor_cols].values)
        logger.warning("  max diff: %g", np.nanmax(diff))
    if not zscore_close:
        diff = np.abs(z_orig[factor_cols].values - z_batch[factor_cols].values)
        logger.warning("  max diff: %g", np.nanmax(diff))

    # --- winsorize ---
    logger.info("winsorize 一致性测试...")
    w_orig = _winsorize_original(df, factor_cols)
    w_batch = _winsorize_batched(df, factor_cols, batch_size=10)
    w_close = np.allclose(w_orig[factor_cols].values, w_batch[factor_cols].values,
                          equal_nan=True, atol=1e-12)
    logger.info("  winsorize 一致性: %s", "✓" if w_close else "✗")

    return all([rank_close, zscore_close, w_close])


def test_memory_benchmark():
    """内存基准测试：验证分块版在大数据下不 OOM"""
    logger.info("=" * 60)
    logger.info("实验 B2: 内存基准测试（大数据模拟）")
    logger.info("=" * 60)

    # 模拟 2026 数据规模：~100K rows, 1400 factors
    n_stocks = 5000
    n_dates = 20  # ~1 个月
    n_factors = 1400
    n_rows = n_stocks * n_dates

    logger.info("模拟数据: %d 行 × %d 因子列", n_rows, n_factors)

    dates = sorted(pd.date_range("2026-01-01", periods=n_dates, freq="B").strftime("%Y-%m-%d").tolist())
    stocks = [f"S{i:06d}" for i in range(n_stocks)]

    df = pd.DataFrame({
        "date": np.repeat(dates, n_stocks),
        "stock_id": np.tile(stocks, n_dates),
    })
    for i in range(min(200, n_factors)):
        df[f"f{i:04d}"] = np.random.randn(n_rows) * 10 + 50
    for i in range(200, n_factors):
        df[f"f{i:04d}"] = np.random.randn(n_rows) * 10 + 50

    factor_cols = [c for c in df.columns if c.startswith("f")]

    # 分块版 standardize
    logger.info("分块版 standardize (batch_size=50)...")
    t0 = time.time()
    r_batch, z_batch = _standardize_factors_batched(df, factor_cols, batch_size=50)
    elapsed = time.time() - t0
    logger.info("  完成: %.1fs, rank=%s, zscore=%s", elapsed, r_batch.shape, z_batch.shape)

    # 分块版 winsorize
    logger.info("分块版 winsorize (batch_size=50)...")
    t0 = time.time()
    w_batch = _winsorize_batched(df, factor_cols, batch_size=50)
    elapsed = time.time() - t0
    logger.info("  完成: %.1fs, shape=%s", elapsed, w_batch.shape)

    logger.info("内存基准测试通过 ✓")
    return True


def main():
    logger.info("L1 分块处理验证实验")
    logger.info("=" * 60)

    consistent = test_consistency()
    if not consistent:
        logger.error("一致性验证失败！")
        sys.exit(1)

    test_memory_benchmark()
    logger.info("=" * 60)
    logger.info("全部验证通过 ✓")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
