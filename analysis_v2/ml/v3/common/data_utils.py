"""
统一的因子数据工具模块

提供：
- load_factor_panel(): 统一的因子面板加载
- preprocess_factors(): 统一的因子预处理
- build_multi_horizon_labels(): 多周期标签构建

消除 train.py 和 rolling_backtest.py 中的重复代码。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

# 默认因子数据目录
DEFAULT_FACTORS_DIR = str(CACHE_DIR / "ml_data" / "factors")


def load_factor_panel(
    start: str,
    end: str,
    factor_cols: list[str] | None = None,
    factors_dir: str = DEFAULT_FACTORS_DIR,
    include_multi_horizon: bool = True,
) -> pd.DataFrame:
    """加载天级 CSV 面板，统一入口。

    Args:
        start: 起始日期 YYYY-MM-DD
        end: 结束日期 YYYY-MM-DD
        factor_cols: 需要的因子列列表，None 则取全部
        factors_dir: 因子文件根目录
        include_multi_horizon: 是否包含多周期收益列

    Returns:
        DataFrame，含 trade_date, instrument, [因子列...], future_return_{1,3,5,10}d
    """
    start_c, end_c = start.replace("-", ""), end.replace("-", "")
    files = sorted(Path(factors_dir).rglob("factors_*.csv"))
    files = [
        f for f in files
        if start_c <= f.stem.replace("factors_", "") <= end_c
        and f.stat().st_size > 1000
    ]

    if not files:
        raise FileNotFoundError(f"无 CSV 文件：{factors_dir} ({start} ~ {end})")

    logger.info("加载 %d 个文件（%s ~ %s）", len(files), files[0].stem, files[-1].stem)

    # 基础列 + 多周期收益列
    base_cols = ["instrument", "trade_date", "is_suspended", "is_st",
                 "is_limit", "future_return_1d"]

    if include_multi_horizon:
        for h in [3, 5, 10]:
            base_cols.append(f"future_return_{h}d")

    dfs = []
    for f in files:
        try:
            header = pd.read_csv(f, nrows=0).columns.tolist()
            if factor_cols is None:
                load_cols = None  # 读全部列
            else:
                load_cols = base_cols + [c for c in factor_cols if c in header]
            df = pd.read_csv(f, usecols=load_cols, low_memory=False)
            dfs.append(df)
        except Exception as e:
            logger.warning("跳过 %s: %s", f.name, e)

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    logger.info("面板 shape=%s，交易日=%d，股票=%d",
                panel.shape, panel["trade_date"].nunique(), panel["instrument"].nunique())
    return panel


def preprocess_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    horizon: int = 1,
    winsorize: bool = True,
    winsorize_multiplier: float = 5.0,
    standardize_method: Literal["rank", "zscore"] = "rank",
    filter_suspended: bool = True,
    filter_st: bool = True,
    filter_limit: bool = True,
    date_col: str = "trade_date",
    instrument_col: str = "instrument",
) -> pd.DataFrame:
    """统一的因子预处理流水线。

    流程：
    1. 过滤不可交易行（停牌、ST、涨跌停）
    2. Winsorize（去极值，MAD 方法）
    3. 截面 rank 标准化
    4. 构建标签（指定周期的 future_return_Nd）

    Args:
        df: 原始因子数据
        factor_cols: 因子列列表
        horizon: 标签周期（天），默认 1
        winsorize: 是否去极值
        winsorize_multiplier: MAD 倍数
        standardize_method: 标准化方法
        filter_suspended: 过滤停牌
        filter_st: 过滤 ST
        filter_limit: 过滤涨跌停
        date_col: 日期列名
        instrument_col: 股票代码列名

    Returns:
        预处理后的 DataFrame
    """
    result = df.copy()

    # 1. 过滤不可交易行
    if filter_suspended and "is_suspended" in result.columns:
        result = result[result["is_suspended"] == 0]
    if filter_st and "is_st" in result.columns:
        result = result[result["is_st"] == 0]
    if filter_limit and "is_limit" in result.columns:
        result = result[result["is_limit"] == 0]

    if result.empty:
        return result

    # 2. Winsorize（可选）
    if winsorize and factor_cols:
        result = _winsorize_cross_section(
            result, factor_cols, date_col, multiplier=winsorize_multiplier
        )

    # 3. 截面 rank 标准化
    if standardize_method == "rank":
        result = _rank_standardize_cross_section(result, factor_cols, date_col)
    elif standardize_method == "zscore":
        result = _zscore_standardize_cross_section(result, factor_cols, date_col)

    # 4. 构建标签
    return_col = f"future_return_{horizon}d"
    if return_col not in result.columns:
        logger.warning("缺少 %s 列，回退到 future_return_1d", return_col)
        return_col = "future_return_1d"

    result["label"] = result.groupby(date_col)[return_col].transform(
        lambda s: s.rank(pct=True) - 0.5
    )
    result["label_horizon"] = horizon

    return result.dropna(subset=["label"])


def _winsorize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    date_col: str,
    multiplier: float = 5.0,
) -> pd.DataFrame:
    """截面 MAD 去极值。"""
    if not factor_cols:
        return df

    result = df.copy()
    valid_cols = [c for c in factor_cols if c in result.columns]
    if not valid_cols:
        return result

    factor_arr = result[valid_cols].values.astype(float)
    date_codes, _ = pd.factorize(result[date_col], sort=True)

    for d in np.unique(date_codes):
        mask = date_codes == d
        X = factor_arr[mask]
        median = np.nanmedian(X, axis=0)
        abs_dev = np.abs(X - median)
        mad = np.nanmedian(abs_dev, axis=0)
        valid_mad = mad > 0
        if valid_mad.any():
            lower = median - multiplier * mad
            upper = median + multiplier * mad
            X[:, valid_mad] = np.clip(X[:, valid_mad], lower[valid_mad], upper[valid_mad])
        factor_arr[mask] = X

    result[valid_cols] = factor_arr
    return result


def _rank_standardize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    date_col: str,
    rank_center: float = 0.5,
) -> pd.DataFrame:
    """截面 rank 标准化：rank(pct=True) - rank_center。"""
    if not factor_cols:
        return df

    result = df.copy()
    valid_cols = [c for c in factor_cols if c in result.columns]

    for col in valid_cols:
        result[col] = result.groupby(date_col)[col].transform(
            lambda s: s.fillna(s.median()).rank(pct=True) - rank_center
        )

    return result


def _zscore_standardize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    date_col: str,
) -> pd.DataFrame:
    """截面 zscore 标准化：(x - mean) / std。"""
    if not factor_cols:
        return df

    result = df.copy()
    valid_cols = [c for c in factor_cols if c in result.columns]

    for col in valid_cols:
        result[col] = result.groupby(date_col)[col].transform(
            lambda s: (s - s.mean()) / (s.std() + 1e-8)
        )

    return result


def build_multi_horizon_labels(
    df: pd.DataFrame,
    horizons: list[int] | None = None,
    label_type: str = "rank",
    date_col: str = "trade_date",
    instrument_col: str = "instrument",
    close_col: str = "close",
) -> pd.DataFrame:
    """构建多期收益率标签。

    Args:
        df: 原始数据
        horizons: 预测期列表，默认 [1, 5, 10]
        label_type: 标签类型："rank" 或 "zscore"
        date_col: 日期列名
        instrument_col: 股票代码列名
        close_col: 收盘价列名

    Returns:
        添加了 label_{N}d 列的 DataFrame
    """
    if horizons is None:
        horizons = [1, 5, 10]

    out = df.copy()
    for h in horizons:
        label_col = f"label_{h}d"

        # 已有收益列直接使用
        return_col = f"future_return_{h}d"
        if return_col in out.columns:
            returns = out[return_col]
        elif close_col in out.columns:
            # 从 close 计算
            out = out.sort_values([instrument_col, date_col])
            returns = out.groupby(instrument_col)[close_col].transform(
                lambda s: s.shift(-h) / s - 1
            )
        else:
            continue

        # 标签变换
        if label_type == "rank":
            out[label_col] = out.groupby(date_col)[returns.name if hasattr(returns, 'name') else return_col].transform(
                lambda s: s.rank(pct=True) - 0.5
            ) if return_col in out.columns else out.groupby(date_col)[return_col].transform(
                lambda s: s.rank(pct=True) - 0.5
            )
            out[label_col] = out.groupby(date_col)[return_col].transform(
                lambda s: s.rank(pct=True) - 0.5
            )
        elif label_type == "zscore":
            out[label_col] = out.groupby(date_col)[return_col].transform(
                lambda s: (s - s.mean()) / (s.std() + 1e-8)
            )

    return out
