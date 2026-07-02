"""事件驱动交易规则层（事件策略的事件信号 → 决策）。

来源: 聚宽社区策略汇总报告 §11.10。

约定
----
每条规则的输出 schema 与 v3/rules 同侪一致:
    trade_date / instrument / pass_flag / reject_reason / rule_id / rule_level

但事件规则的语义与 tradability/risk_guard 不同:
- tradability.pass_flag = 1 → 通过,可交易
- 事件规则  .pass_flag = 1 → 触发,应执行对应动作 (buy / sell)

为区分动作方向,本模块在标准 4 列之上新增 `action` 列:
    "buy"  | "sell"

调用方拿到该层结果后:
    pass_flag == 1 → 按 action 列下单
    pass_flag == 0 → 不动作

缺列时优雅降级 (pass_flag=0, reject_reason="missing_cols"),不会因上游无
分钟级/tick 级列而中断流水线。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── 共用工具 ──────────────────────────────────────────────────────────────────


def _empty_out(
    df: pd.DataFrame, rule_id: str, reason: str = "missing_cols"
) -> pd.DataFrame:
    """构造缺列情形下的占位输出。"""
    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 0
    out["reject_reason"] = reason
    out["rule_id"] = rule_id
    out["rule_level"] = "L2"
    out["action"] = ""
    return out


def _ensure_out(df: pd.DataFrame, rule_id: str, action: str) -> pd.DataFrame:
    """构造规则输出的骨架 (无结论)。"""
    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 0
    out["reject_reason"] = ""
    out["rule_id"] = rule_id
    out["rule_level"] = "L2"
    out["action"] = action
    return out


# ── 尾盘非涨停即出 (报告 §11.10.1) ─────────────────────────────────────────────


def apply_tail_no_limitup_rule(
    df: pd.DataFrame,
    last_price_col: str = "last_price",
    high_limit_col: str = "high_limit",
) -> pd.DataFrame:
    """尾盘非涨停即出 (报告 §11.10.1, 默认触发时间 14:50)。

    卖出触发条件 (已是持仓):
      last_price < high_limit

    列:
        df: 含 last_price 与 high_limit 的 panel。
        触发时机可由 upstream 在 last_price 列所在 trade_date 行的
        exec_time=14:50 之后取值,实现"尾盘";此处不强制 exec_time 列,
        若需要可在外层过滤后再调用。

    用法示例:
        out = apply_tail_no_limitup_rule(panel_14_50)
        sells = out.loc[out["pass_flag"] == 1, ["trade_date", "instrument"]]
    """
    out = _ensure_out(df, "tail_no_limitup", "sell")
    cols = {last_price_col, high_limit_col}
    if not cols.issubset(df.columns):
        return _empty_out(
            df, "tail_no_limitup", f"missing_cols {cols - set(df.columns)}"
        )
    fired = df[last_price_col] < df[high_limit_col] - 1e-6
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "is_limitup"
    return out


# ── 最高点回撤止损 (报告 §11.10.3) ─────────────────────────────────────────────


def apply_max_drawdown_stop_rule(
    df: pd.DataFrame,
    threshold_pct: float = 10.0,
    last_price_col: str = "last_price",
    high_allday_col: str = "high_allday",
) -> pd.DataFrame:
    """最高点回撤止损 (报告 §11.10.3, threshold 默认 10%)。

    卖出触发条件:
      last_price < high_allday * (1 - threshold_pct / 100)

    报告给出的阈值范围 7-15%:
      - 龙头首阴 (13.1%)
      - 缩量分歧反包 (8%)
      - 昨日炸板股 (7%)
      - 分歧反包二板 (8%)
    """
    out = _ensure_out(df, "max_drawdown_stop", "sell")
    cols = {last_price_col, high_allday_col}
    if not cols.issubset(df.columns):
        return _empty_out(
            df, "max_drawdown_stop", f"missing_cols {cols - set(df.columns)}"
        )
    threshold = 1.0 - threshold_pct / 100.0
    fired = df[last_price_col] < df[high_allday_col] * threshold
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "within_band"
    return out


# ── 5 分钟 K 线暴跌检测 (报告 §11.10.4) ────────────────────────────────────────


def apply_five_min_crash_rule(
    df: pd.DataFrame,
    threshold_pct: float = 5.0,
    col_cur: str = "close_5m_0",
    col_prev: str = "close_5m_1",
) -> pd.DataFrame:
    """5 分钟 K 线暴跌检测 (报告 §11.10.4, 阈值默认 5%)。

    卖出触发条件:
      连续 lookback_bars 根 5 分钟 K 累计跌幅 > threshold_pct
      即 close_5m_0 < close_5m_{lookback_bars} × (1 - threshold/100)
    报告里 lookback_bars=2、threshold=5%,是 5+ 策略共用的判据。

    注: 需要 5-min K 线数据;缺列时占位。
    """
    out = _ensure_out(df, "five_min_crash", "sell")
    needed = {col_cur, col_prev}
    if not needed.issubset(df.columns):
        return _empty_out(
            df, "five_min_crash", f"missing_cols {needed - set(df.columns)}"
        )
    threshold = 1.0 - threshold_pct / 100.0
    fired = df[col_cur] < df[col_prev] * threshold
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "no_crash"
    return out


# ── 竞价走弱卖出 (报告 §11.10.5) ──────────────────────────────────────────────


def apply_auction_weak_rule(
    df: pd.DataFrame,
    a1_p_cols: tuple[str, str, str] = ("a1_p_0", "a1_p_1", "a1_p_2"),
    prev_close_col: str = "prev_close",
) -> pd.DataFrame:
    """竞价走弱卖出 (报告 §11.10.5)。

    卖出触发条件 (任一):
      1. a1_p_0 < a1_p_1  (a1_p 最近一个 tick 下降)
      2. a1_p_1 < a1_p_2  (倒数第二个 tick 也降)
      3. a1_p_0 / prev_close < 0.98   (竞价弱于前收 -2%)

    注: 需要 get_ticks 注入逐笔 a1_p;缺列时占位。
    """
    out = _ensure_out(df, "auction_weak", "sell")
    needed = set(a1_p_cols) | {prev_close_col}
    if not needed.issubset(df.columns):
        return _empty_out(
            df, "auction_weak", f"missing_cols {needed - set(df.columns)}"
        )
    a0, a1, a2 = a1_p_cols
    cond_trend = (df[a0] < df[a1]) | (df[a1] < df[a2])
    cond_weak = df[a0] / df[prev_close_col].replace(0, np.nan) < 0.98
    fired = (cond_trend | cond_weak).fillna(value=False).astype(bool)
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "auction_strong"
    return out


# ── 涨停排板买入 (报告 §九.模板3 / §11.1) ─────────────────────────────────────


def apply_limit_up_board_entry_rule(
    df: pd.DataFrame,
    last_price_col: str = "last_price",
    high_limit_col: str = "high_limit",
) -> pd.DataFrame:
    """涨停排板买入 (报告 §九 打板模板)。

    买入触发条件:
      last_price == high_limit    (已封板)
    同时 is_st / suspended 等通用排雷由 tradability_rules 负责,此函数
    只决定"是否触发入板排单"。

    实际下单使用 report §11.8.2 的限价单排队:
      if last_price == high_limit:
          order_value(s, value, LimitOrderStyle(day_open))
    """
    out = _ensure_out(df, "limit_up_board_entry", "buy")
    cols = {last_price_col, high_limit_col}
    if not cols.issubset(df.columns):
        return _empty_out(
            df, "limit_up_board_entry", f"missing_cols {cols - set(df.columns)}"
        )
    fired = df[last_price_col] >= df[high_limit_col] - 1e-6
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "not_sealed"
    return out


# ── 炸板回封买入 (报告 §11.8.1) ───────────────────────────────────────────────


def apply_break_limit_replay_rule(
    df: pd.DataFrame,
    yesterday_high_col: str = "yesterday_high",
    yesterday_high_limit_col: str = "yesterday_high_limit",
    today_high_col: str = "high",
    today_high_limit_col: str = "high_limit",
) -> pd.DataFrame:
    """炸板回封买入 (报告 §11.8.1 炸板回封模式)。

    买入触发条件:
      yesterday_high     ≥ yesterday_high_limit   (昨日触及涨停)
      yesterday_close    <  yesterday_high_limit   (昨日未封板 = 炸板)
      today_high         ≥ yesterday_high          (今日突破昨日最高)

    列依赖:
      panel 必须已注入 yesterday_high / yesterday_high_limit 列,通常由
      daily cache + shift(1) 拼装 (preprocessor 阶段处理)。

    注: 报告里的 shadow_ratio ≤ 30% 上影线过滤未在此函数中实现,因为
    需要当天的 K 线形态数据,如需要可在外层预先过滤后传入。
    """
    out = _ensure_out(df, "break_limit_replay", "buy")
    needed = {
        yesterday_high_col,
        yesterday_high_limit_col,
        today_high_col,
        today_high_limit_col,
    }
    if not needed.issubset(df.columns):
        return _empty_out(
            df, "break_limit_replay", f"missing_cols {needed - set(df.columns)}"
        )
    if "close" in df.columns:
        bombed_yesterday = (
            df[yesterday_high_col] >= df[yesterday_high_limit_col] - 1e-6
        ) & (df["close"].shift(1) < df[yesterday_high_limit_col] - 1e-6)
        fired = bombed_yesterday & (df[today_high_col] >= df[yesterday_high_col])
    else:
        fired = pd.Series(np.zeros(len(df), dtype=bool), index=df.index)
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "no_replay_signal"
    return out


# ── 一站式入口 (报告 §11.10 全部规则) ──────────────────────────────────────────


__all__ = [
    "apply_auction_weak_rule",
    "apply_break_limit_replay_rule",
    "apply_five_min_crash_rule",
    "apply_limit_up_board_entry_rule",
    "apply_max_drawdown_stop_rule",
    "apply_tail_no_limitup_rule",
]
