"""构建标准化研究底表（Base Panel）。

从原始日频数据生成干净的研究底表，包含：
  - 可交易掩码（停牌/ST/涨跌停/新股/退市）
  - 基础行情字段标准化
  - 未来收益标签（future_return_1d / future_return_5d）
  - 市值分层标签
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# 涨跌停识别阈值
_LIMIT_UP_THRESHOLD = 0.099  # 普通股 ~10%
_LIMIT_DOWN_THRESHOLD = -0.099
_LIMIT_UP_20 = 0.195  # 科创板/创业板 ~20%
_LIMIT_DOWN_20 = -0.195


def build_tradable_mask(
    df: pd.DataFrame, new_stock_cooldown_days: int = 60
) -> pd.Series:
    """构建可交易掩码，True 表示可交易。

    过滤规则（按优先级）：
    1. ST/*ST 股票
    2. 停牌股票
    3. 涨跌停一字板（high==low 或 |pchg| 接近阈值）
    4. 新股冷启动（上市不足 N 个交易日）
    5. 退市整理期
    """
    n = len(df)
    mask = pd.Series(True, index=df.index, dtype=bool)
    if n == 0:
        return mask

    # 1. ST 过滤
    for col in ("is_st", "st_status"):
        if col in df.columns:
            st_mask = df[col].astype(bool)
            mask &= ~st_mask
            logger.info("ST过滤 [%s]: 过滤 %d 行", col, st_mask.sum())
            break

    # 2. 停牌过滤
    for col in ("is_suspended", "paused"):
        if col in df.columns:
            sus_mask = df[col].astype(bool)
            mask &= ~sus_mask
            logger.info("停牌过滤 [%s]: 过滤 %d 行", col, sus_mask.sum())
            break

    # 3. 涨跌停一字板
    if "high" in df.columns and "low" in df.columns:
        limit_mask = df["high"] == df["low"]
        mask &= ~limit_mask
        logger.info("一字板过滤 (high==low): 过滤 %d 行", limit_mask.sum())
    elif "future_return_1d" in df.columns:
        abs_r = df["future_return_1d"].abs()
        tol = 0.005
        near_10 = (abs_r >= _LIMIT_UP_THRESHOLD) & (abs_r <= _LIMIT_UP_THRESHOLD + tol)
        near_20 = (abs_r >= _LIMIT_UP_20) & (abs_r <= _LIMIT_UP_20 + tol)
        limit_mask = near_10 | near_20
        mask &= ~limit_mask
        logger.info("一字板过滤 (|return|): 过滤 %d 行", limit_mask.sum())

    # 4. 新股冷启动
    if "instrument" in df.columns and "trade_date" in df.columns:
        first_date = df.groupby("instrument")["trade_date"].transform("min")
        trading_days_since = df.groupby("instrument")["trade_date"].transform(
            lambda s: pd.Series(range(len(s)), index=s.sort_values().index)
        )
        # 简化：用日历天数近似（实际应用中应用交易日历）
        days_since = (df["trade_date"] - first_date).dt.days
        new_stock_mask = days_since < new_stock_cooldown_days
        mask &= ~new_stock_mask
        logger.info(
            "新股冷启动过滤 (%d天): 过滤 %d 行",
            new_stock_cooldown_days,
            new_stock_mask.sum(),
        )

    # 5. 退市整理期
    for col in ("is_delisting", "delisting"):
        if col in df.columns:
            del_mask = df[col].astype(bool)
            mask &= ~del_mask
            logger.info("退市整理过滤 [%s]: 过滤 %d 行", col, del_mask.sum())
            break

    logger.info(
        "可交易掩码完成：总=%d，可交易=%d (%.1f%%)",
        n,
        mask.sum(),
        100.0 * mask.sum() / n,
    )
    return mask


def build_future_returns(
    df: pd.DataFrame,
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    """构建未来收益标签。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument / close 的日频数据。
    horizons : list[int] | None
        预测期（交易日数），默认 [1, 5]。

    返回
    ----
    pd.DataFrame
        新增 future_return_{n}d 列的数据框。
    """
    if horizons is None:
        horizons = [1, 5]

    if "close" not in df.columns or "instrument" not in df.columns:
        logger.warning("build_future_returns: 缺少 close 或 instrument 列，跳过。")
        return df.copy()

    out = df.copy()
    out = out.sort_values(["instrument", "trade_date"]).reset_index(drop=True)

    for h in horizons:
        col_name = f"future_return_{h}d"
        if col_name in out.columns:
            logger.info("future_return_%dd 已存在，跳过构建。", h)
            continue
        out[col_name] = out.groupby("instrument")["close"].transform(
            lambda s: s.shift(-h) / s - 1
        )
        logger.info(
            "构建 %s 完成，非空率=%.1f%%", col_name, out[col_name].notna().mean() * 100
        )

    return out.sort_values(["trade_date", "instrument"]).reset_index(drop=True)


def add_market_cap_tier(df: pd.DataFrame, n_tiers: int = 5) -> pd.DataFrame:
    """按截面市值分层，添加 market_cap_tier 列（1=最小，n_tiers=最大）。"""
    if "circulating_market_cap" not in df.columns and "market_cap" not in df.columns:
        logger.warning("add_market_cap_tier: 缺少市值列，跳过。")
        return df.copy()

    out = df.copy()
    mcap_col = (
        "circulating_market_cap"
        if "circulating_market_cap" in out.columns
        else "market_cap"
    )

    out["market_cap_tier"] = out.groupby("trade_date")[mcap_col].transform(
        lambda s: pd.qcut(s, n_tiers, labels=False, duplicates="drop") + 1
    )
    return out


def build_base_panel(
    df: pd.DataFrame,
    new_stock_cooldown_days: int = 60,
    future_horizons: list[int] | None = None,
) -> pd.DataFrame:
    """构建完整研究底表。

    步骤：
    1. 构建可交易掩码
    2. 构建未来收益标签（若 close 存在且 future_return_1d 不存在）
    3. 添加市值分层
    4. 添加 tradable 列

    参数
    ----
    df : pd.DataFrame
        原始日频数据（已完成列名标准化）。
    new_stock_cooldown_days : int
        新股冷启动天数，默认 60。
    future_horizons : list[int] | None
        未来收益预测期，默认 [1, 5]。

    返回
    ----
    pd.DataFrame
        标准化研究底表。
    """
    logger.info("build_base_panel 开始，输入 shape=%s", df.shape)

    out = df.copy()

    # 构建未来收益
    if "future_return_1d" not in out.columns:
        out = build_future_returns(out, horizons=future_horizons or [1, 5])

    # 添加市值分层
    out = add_market_cap_tier(out)

    # 构建可交易掩码
    tradable = build_tradable_mask(out, new_stock_cooldown_days=new_stock_cooldown_days)
    out["tradable"] = tradable.astype(int)

    logger.info("build_base_panel 完成，输出 shape=%s", out.shape)
    return out
