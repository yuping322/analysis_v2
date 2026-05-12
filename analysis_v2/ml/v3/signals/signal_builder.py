"""信号构建：从 ML 打分生成候选信号，支持信号平滑和持仓衰减。"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def smooth_signal_ema(
    score_df: pd.DataFrame,
    halflife: int = 5,
    score_col: str = "ml_score",
) -> pd.DataFrame:
    """对 ML 打分做 EMA 平滑，减少日频噪声。

    参数
    ----
    score_df : pd.DataFrame
        含 trade_date / instrument / ml_score 的打分数据。
    halflife : int
        EMA 半衰期（交易日），默认 5。
    score_col : str
        打分列名。

    返回
    ----
    pd.DataFrame
        新增 {score_col}_smoothed 列的数据框。
    """
    out = score_df.copy().sort_values(["instrument", "trade_date"])
    if halflife <= 0:
        raise ValueError(f"halflife must be positive, got {halflife}")
    alpha = 1 - np.exp(-np.log(2) / halflife)

    out[f"{score_col}_smoothed"] = out.groupby("instrument")[score_col].transform(
        lambda s: s.ewm(alpha=alpha, adjust=False).mean()
    )
    logger.debug("EMA 平滑完成：halflife=%d，alpha=%.4f", halflife, alpha)
    return out.sort_values(["trade_date", "instrument"]).reset_index(drop=True)


def apply_holding_decay(
    score_df: pd.DataFrame,
    current_holdings: set[str],
    decay_factor: float = 0.9,
    score_col: str = "ml_score",
    instrument_col: str = "instrument",
) -> pd.DataFrame:
    """对当前持仓股票的打分施加持仓衰减，降低换手率。

    持仓股票的打分乘以 decay_factor（> 1 表示偏好持有，< 1 表示偏好换出）。
    通常设 decay_factor > 1（如 1.1）以降低换手。

    参数
    ----
    score_df : pd.DataFrame
        含 instrument / ml_score 的单截面打分数据。
    current_holdings : set[str]
        当前持仓股票代码集合。
    decay_factor : float
        持仓衰减因子，默认 0.9（轻微偏好换出）。
        设为 > 1 可降低换手（偏好持有）。
    score_col : str
        打分列名。

    返回
    ----
    pd.DataFrame
        调整后的打分数据框。
    """
    out = score_df.copy()
    holding_mask = out[instrument_col].isin(current_holdings)
    out.loc[holding_mask, score_col] = out.loc[holding_mask, score_col] * decay_factor
    logger.debug(
        "持仓衰减：持仓=%d支，decay_factor=%.2f", holding_mask.sum(), decay_factor
    )
    return out


def build_candidate_signal(
    score_df: pd.DataFrame,
    rule_df: pd.DataFrame,
    top_pct: float = 0.2,
    min_candidates: int = 20,
    score_col: str = "ml_score",
) -> pd.DataFrame:
    """从 ML 打分 + Rule 过滤生成候选信号池。

    参数
    ----
    score_df : pd.DataFrame
        含 trade_date / instrument / ml_score 的打分数据。
    rule_df : pd.DataFrame
        含 trade_date / instrument / pass_flag 的规则过滤结果。
    top_pct : float
        取打分前 top_pct 比例的股票，默认 20%。
    min_candidates : int
        候选池最少股票数，默认 20。
    score_col : str
        打分列名。

    返回
    ----
    pd.DataFrame
        候选信号池，含 trade_date / instrument / ml_score / score_rank / pass_flag。
    """
    merged = score_df.merge(
        rule_df[["trade_date", "instrument", "pass_flag"]],
        on=["trade_date", "instrument"],
        how="left",
    )
    merged["pass_flag"] = merged["pass_flag"].fillna(0).astype(int)

    # 先按打分排名，再过滤规则
    merged["score_rank"] = merged.groupby("trade_date")[score_col].rank(
        method="first", ascending=False
    )
    total_per_date = merged.groupby("trade_date")["instrument"].transform("count")
    top_n = (total_per_date * top_pct).clip(lower=min_candidates).astype(int)
    merged["in_top_pct"] = merged["score_rank"] <= top_n

    # 候选池：在 top_pct 内且通过规则
    candidates = merged[merged["in_top_pct"] & (merged["pass_flag"] == 1)].copy()
    logger.info(
        "候选信号池：总=%d，top_pct后=%d，规则过滤后=%d",
        len(merged),
        merged["in_top_pct"].sum(),
        len(candidates),
    )
    return candidates[
        ["trade_date", "instrument", score_col, "score_rank", "pass_flag"]
    ]
