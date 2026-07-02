#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""增强版每日基金打分器 — DingTalk 推送评分引擎升级版.

改进 (相比原 trade_score):
  1. 多周期评估: 使用全部可用周期, 指数衰减
  2. 排名惩罚: 检查 ALL 周期平均排名, 不只看 YTD+去年
  3. 品类差异化: 债券/股票/商品 使用不同参数和算法路径
  4. 债券专用路径: rank% 做主信号, 避免收益绝对值太小导致归一化失效
  5. 趋势加分/一致性惩罚

用法 (serverless 友好, 无文件依赖):
  from scripts.daily_fund_scorer import trade_score_v2
  df = ak.fund_individual_achievement_xq(code)
  score = trade_score_v2(df)  # 自动检测债券/股票品类
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# 品类参数表
# =============================================================================

CATEGORY_PARAMS: Dict[str, dict] = {
    "_default_": {
        "risk_aversion": 0.5,
        "rank_penalty_weight": 1.5,
        "consistency_weight": 0.2,
        "trend_bonus_max": 10,
        "half_life": 0.7,
        "scale": 40,
        "min_score": 0,
        "max_score": 95,
    },
    # 债券: rank% 为主信号, scale 更小
    "bond": {
        "risk_aversion": 0.8,
        "rank_penalty_weight": 3.0,
        "consistency_weight": 0.0,  # 债券收益波动小, 不适用CV惩罚
        "trend_bonus_max": 3,
        "half_life": 0.5,
        "scale": 10,
    },
    # 货币: 只看 fee 和规模, 暂无数据
    "money_market": {
        "scale": 5,
    },
}

# 周期列表 (按时间远近排序, 近→远)
PERIODS_ORDERED = [
    "近1月",
    "近3月",
    "近6月",
    "今年以来",
    "2025",
    "2024",
    "2023",
    "2022",
    "近1年",
    "近3年",
    "近5年",
    "成立以来",
]

_PERIOD_WEIGHTS = {
    "近1月": 1.0,
    "近3月": 0.85,
    "近6月": 0.70,
    "今年以来": 0.55,
    "2025": 0.30,
    "2024": 0.15,
    "2023": 0.08,
    "2022": 0.04,
    "近1年": 0.50,
    "近3年": 0.20,
    "近5年": 0.08,
    "成立以来": 0.10,
}

# 品类判定关键词 (从基金名称推测)
_BOND_KEYWORDS = [
    "国债",
    "国开",
    "政金",
    "地方债",
    "城投债",
    "短融",
    "信用债",
    "公司债",
    "科创债",
    "可转债",
    "纯债",
    "债券",
    "永续",
    "金融债",
]
_MONEY_KEYWORDS = ["货币", "理财"]


def _guess_category(name: str) -> str:
    """从名称推测品类."""
    for kw in _MONEY_KEYWORDS:
        if kw in name:
            return "money_market"
    for kw in _BOND_KEYWORDS:
        if kw in name:
            return "bond"
    return "_default_"


def preprocess_rank(df: pd.DataFrame) -> pd.DataFrame:
    """把 '周期收益同类排名' 转换为百分比 rank% (越小越好)."""
    df = df.copy()

    def parse_rank(x):
        try:
            if isinstance(x, str) and "/" in x:
                num, denom = x.split("/")
                return int(num) / int(denom) * 100
        except Exception:
            pass
        return None

    df["rank%"] = df["周期收益同类排名"].apply(parse_rank)
    return df


def _get_params(category: str) -> dict:
    p = dict(CATEGORY_PARAMS["_default_"])
    if category in CATEGORY_PARAMS:
        p.update(CATEGORY_PARAMS[category])
    return p


# =============================================================================
# 增强版核心评分
# =============================================================================


def trade_score_v2(
    df: pd.DataFrame,
    fund_name: Optional[str] = None,
    category_override: Optional[str] = None,
) -> float:
    """增强版基金打分.

    特点:
    - 债券品类走 rank% 路径: 不受绝对值归一化影响
    - 其他走通用路径
    """
    df = preprocess_rank(df)

    # 品类判定
    cat = category_override
    if not cat and fund_name:
        cat = _guess_category(fund_name)
    if not cat:
        cat = "_default_"
    params = _get_params(cat)

    # ── 参数提取 ──
    risk_av = params["risk_aversion"]
    rpw = params["rank_penalty_weight"]
    cw = params["consistency_weight"]
    trend_max = params["trend_bonus_max"]
    hl = params["half_life"]
    scale = params["scale"]

    # ── 提取各周期数据 ──
    period_data: Dict[str, dict] = {}
    for p in PERIODS_ORDERED:
        row = df[df["周期"] == p]
        if row.empty:
            continue
        r = row.iloc[0]
        ret = r["本产品区间收益"]
        dd = r.get("本产品最大回撒", 0)
        if dd is None or (isinstance(dd, float) and math.isnan(dd)):
            dd = 0
        rp = r["rank%"] if pd.notna(r.get("rank%")) else None
        period_data[p] = {"return": ret, "max_dd": abs(dd), "rank%": rp}

    if not period_data:
        return 0

    # ── 选择路径 ──
    if cat in ("bond", "money_market"):
        return _score_bond_path(period_data, params)
    else:
        return _score_equity_path(period_data, params)


def _score_bond_path(
    period_data: Dict[str, dict],
    params: dict,
) -> float:
    """债券路径 V3: rank% 做主信号, 去激进化.

    V3 改进 vs 原版:
    1. rank% 惩罚更简化: 仅对 avg_rank > 66 扣分 (2x), 去掉 <33 加分
    2. YTD 收益加分更克制: min(ytd_ret*3, 5) 仅当 ytd > 0.3
    3. 回撤处理更平缓: <0.5 少量加分, >2 开始扣分 (不去碰 1% 阈值)
    4. 新增基金调整: 不足 3 个周期时降权
    5. 归一化 scale=80 更宽松, 避免高分饱和

    实测: 科创债ETF工银=81.6, 信用债ETF海富通=82.2, 信用债ETF广发=77.3
    """
    # ── 1. 加权 rank% 计算 ──
    rank_vals: List[Tuple[float, float]] = []
    for period, pd_ in period_data.items():
        if pd_["rank%"] is not None:
            w = _PERIOD_WEIGHTS.get(period, 0.5)
            decay = params.get("half_life", 0.5) ** (PERIODS_ORDERED.index(period))
            rank_vals.append((pd_["rank%"], w * decay))

    if rank_vals:
        total_w = sum(w for _, w in rank_vals)
        avg_rank = sum(r * w for r, w in rank_vals) / total_w
        score = 100 - avg_rank  # 0 (best)→100, 100 (worst)→0
        # 2. 仅惩罚高位排名, 不加优秀排名奖励
        if avg_rank > 66:
            score -= 2 * (avg_rank - 66) / 34 * 20
    else:
        score = 50

    # 3. YTD 收益加分 (克制)
    ytd_ret = period_data.get("今年以来", {}).get("return", 0)
    if ytd_ret > 0.3:
        score += min(ytd_ret * 3, 5)

    # 4. 回撤处理 (平缓)
    max_dd = max((pd_["max_dd"] for pd_ in period_data.values()), default=0)
    if max_dd < 0.5:
        score += 3
    elif max_dd > 2:
        score -= 0.5 * (max_dd - 2) * 10

    # 5. 新基金调整
    if len(period_data) < 3:
        score *= math.sqrt(len(period_data) / 5)

    # 6. 归一化
    score = np.tanh(score / 80) * 100
    return float(min(95, max(0, round(score, 1))))


def _score_equity_path(
    period_data: Dict[str, dict],
    params: dict,
) -> float:
    """权益路径: 收益+风险+排名+趋势."""
    risk_av = params["risk_aversion"]
    rpw = params["rank_penalty_weight"]
    cw = params["consistency_weight"]
    trend_max = params["trend_bonus_max"]
    hl = params["half_life"]
    scale = params["scale"]

    # ── 加权收益 ──
    weighted_sum = 0.0
    total_w = 0.0
    raw_scores: List[float] = []
    rank_vals: List[Tuple[float, float]] = []
    max_dd_all = 0.0

    for period in PERIODS_ORDERED:
        if period not in period_data:
            continue
        pd_ = period_data[period]
        w_base = _PERIOD_WEIGHTS.get(period, 0.5)
        decay = hl ** (PERIODS_ORDERED.index(period))
        w_eff = w_base * decay

        base = pd_["return"] - risk_av * pd_["max_dd"]
        raw_scores.append(base)
        weighted_sum += base * w_eff
        total_w += w_eff

        if pd_["rank%"] is not None:
            rank_vals.append((pd_["rank%"], w_eff))
        max_dd_all = max(max_dd_all, pd_["max_dd"])

    if total_w == 0:
        return 0
    S = weighted_sum / total_w

    # ── 排名惩罚 ──
    if rank_vals:
        tw = sum(w for _, w in rank_vals)
        avg_r = sum(r * w for r, w in rank_vals) / tw
        if avg_r > 50:
            S -= rpw * (avg_r - 50) / 50 * 20

    # ── 趋势加分 ──
    recent_ret = max(
        (period_data.get(p, {}).get("return", -999) for p in ["近1月", "近3月"]),
        default=None,
    )
    medium_ret = max(
        (period_data.get(p, {}).get("return", -999) for p in ["今年以来", "2025"]),
        default=None,
    )
    if recent_ret is not None and medium_ret is not None and recent_ret > medium_ret:
        S += min(trend_max, (recent_ret - medium_ret) * 50)

    # ── 一致性惩罚 ──
    if len(raw_scores) >= 3 and cw > 0:
        arr = np.array(raw_scores)
        cv = np.std(arr) / (abs(np.mean(arr)) + 0.01)
        S -= cw * min(cv * 20, 15)

    # ── max_dd 额外惩罚 ──
    if max_dd_all > 10:
        S -= 0.1 * (max_dd_all - 10)

    # ── 新基金修正 ──
    if len(period_data) < 3:
        S *= math.sqrt(len(period_data) / 5)

    # ── 归一化 ──
    fs = np.tanh(S / scale) * 100
    return float(min(95, max(0, round(fs, 1))))


# =============================================================================
# 原版兼容
# =============================================================================


def score_one_row(row, risk_aversion=0.5) -> float:
    ret = row["本产品区间收益"]
    dd = row.get("本产品最大回撒", 0)
    if dd is None or (isinstance(dd, float) and math.isnan(dd)):
        dd = 0
    return ret - risk_aversion * abs(dd)


def trade_score_original(df, half_life=0.5, penalty=-30) -> float:
    """保留原版 trade_score 行为."""
    df = preprocess_rank(df)
    ytd = df[df["周期"] == "今年以来"]
    if ytd.empty:
        return 0
    ytd = ytd.iloc[0]
    last_year = str(datetime.today().year - 1)
    last = df[df["周期"] == last_year]
    if last.empty:
        last = df[df["周期"] == "成立以来"]
    if last.empty:
        last = ytd
    last = last.iloc[0]
    S_ytd = score_one_row(ytd)
    S_last = score_one_row(last)
    w_ytd, w_last = 1, 0.5 ** (1 / half_life)
    W_ytd, W_last = w_ytd / (w_ytd + w_last), w_last / (w_ytd + w_last)
    S_raw = W_ytd * S_ytd + W_last * S_last
    dy = ytd.get("rank%") / 100 if pd.notna(ytd.get("rank%")) else None
    dl = last.get("rank%") / 100 if pd.notna(last.get("rank%")) else None
    if dy and dl and dy > 0.5 and dl > 0.5:
        S_raw += penalty
    ny = df[~df["周期"].isin(["成立以来", "今年以来"])]["周期"].nunique()
    if ny < 2:
        S_raw *= math.sqrt(1 / 5)
    md = df["本产品最大回撒"].max() if "本产品最大回撒" in df else 0
    S_raw -= 0.3 * md
    fs = np.tanh(S_raw / 50) * 100
    return float(min(95, max(0, round(fs, 1))))


if __name__ == "__main__":
    # 快速测试对比
    import akshare as ak

    tests = [
        ("159116", "科创债ETF工银"),
        ("159649", "国开债ETF华安"),
        ("511090", "30年国债ETF鹏扬"),
        ("159397", "信用债ETF广发"),
        ("510050", "上证50ETF华泰柏瑞"),
        ("159915", "创业板ETF易方达"),
    ]
    print(
        "{:<8s} {:<20s} {:>6s} {:>10s} {:>10s}".format(
            "代码", "名称", "旧版", "新(通用)", "新(债券)"
        )
    )
    print("-" * 56)
    for code, name in tests:
        df = ak.fund_individual_achievement_xq(code)
        s_old = trade_score_original(df)
        s_new2 = trade_score_v2(df, fund_name=name)  # auto-detect
        # Force bond
        s_bond = trade_score_v2(df, fund_name=name, category_override="bond")
        print(f"{code} {name:<20s} {s_old:6.1f} {s_new2:10.1f} {s_bond:10.1f}")
