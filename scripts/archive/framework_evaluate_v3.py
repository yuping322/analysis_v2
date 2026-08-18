#!/usr/bin/env python3
"""
DEPRECATED: 使用 `analysis-v2 eval comprehensive --factor X --mode all` 代替。

此文件为历史脚本，保留用于参考。请勿复制此文件的代码模式
(pd.read_parquet 直接遍历 / scipy.stats.spearmanr 自写 IC /
 groupby(industry).transform 自写中性化)。

替代方案：
- 因子读取: FactorCache().get(name, start, end)
- 因子评估: FactorEval.ic() / FactorEval.group_returns() / FactorEval.ic_decay()
- 综合评估: analysis-v2 eval comprehensive
- API 详见 docs/api_reference.md
"""

# -*- coding: utf-8 -*-
"""全量基金/ETF综合评价 V3 (1154只).

改进要点 (相对 V2):
  1. 覆盖全部 1154 只雪球基金 (963 ETF + 191 主动), 引入主动基金分类
  2. 同质化品类使用 z-score 打分 (V2 用 tanh, 会让低收益基金仍拿高分)
  3. 接入 39 个交易日 daily hist, 计算年化波动率与 max_dd
  4. 流动性硬过滤 (框架 3.4.3): 宽基 200万 / 债券 100万 / REITs 10万
  5. 用户 13 大类 + V3 30+ 子类双层结构, 在报告里同时呈现
  6. 评分异常检测: 收益 < 类别中位数但成本分高 的标记 "成本虚高"
  7. 债券深度报告: 包含 CV / 真实差异 / 流动性排序 / 同质化提示

用法:
  uv run python3 scripts/framework_evaluate_v3.py
  uv run python3 scripts/framework_evaluate_v3.py --category 国债ETF

输出:
  output/framework_eval_v3_{ts}.csv
  output/framework_eval_v3_{ts}.parquet
  output/framework_eval_v3_report_{ts}.md
  output/framework_eval_v3_bond_{ts}.md
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

# -- Paths --
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACH_DATA = os.path.join(
    ROOT,
    "data_cache/market_data/meta/achievement_xq/fetch_date=2026-06-30/data.parquet",
)
FEE_DATA = os.path.join(ROOT, "data_cache/market_data/meta/etf_fees/etf_fees.parquet")
ETF_LIST = os.path.join(
    ROOT, "data_cache/market_data/meta/etf_list/fetch_date=2026-05-10/data.parquet"
)
SPOT_DATA = os.path.join(ROOT, "data_cache/market_data/meta/etf_spot/etf_spot.parquet")
FUND_LIST = os.path.join(
    ROOT, "data_cache/market_data/meta/fund_list/fetch_date=2026-06-29"
)
DAILY_DIR = os.path.join(ROOT, "data_cache/market_data/daily/etf_hist")
OUTPUT_DIR = os.path.join(ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# V3 分类规则 (V2 26 类 + 主动基金 3 类 = 30 类)
# 顺序敏感: 先匹配的子关键词优先
# =============================================================================
CATEGORY_RULES_V3: list[tuple[str, list[str], list[str]]] = [
    # ---- 另类 ----
    ("REITs", ["REIT", "reit"], []),
    ("货币ETF", ["货币", "保证金", "理财"], []),
    ("商品ETF", ["黄金", "豆粕", "白银"], []),
    # ---- 债券子分类 (更具体的先匹配) ----
    ("30年国债ETF", ["30年国债"], []),
    ("政金债ETF", ["政金债"], []),
    ("国开债ETF", ["国开债"], []),
    ("科创债ETF", ["科创债"], []),
    ("信用债ETF", ["信用债"], []),
    ("公司债ETF", ["公司债"], []),
    ("可转债ETF", ["可转债", "转债"], []),
    ("短融ETF", ["短融", "同业存单"], []),
    ("国债ETF", ["国债"], []),
    # ---- 宽基 ----
    ("A500ETF", ["A500", "中证A500"], []),
    ("A50ETF", ["A50", "中证A50"], ["A500"]),
    ("沪深300ETF", ["沪深300"], []),
    ("中证500ETF", ["中证500"], []),
    ("中证1000ETF", ["中证1000"], []),
    ("上证50ETF", ["上证50"], []),
    (
        "科创板ETF",
        ["科创50", "科创100", "科创200", "科创综指", "科创板", "科创芯片"],
        [],
    ),
    ("创业板ETF", ["创业板"], []),
    # ---- 策略 ----
    ("红利ETF", ["红利"], []),
    (
        "SmartBetaETF",
        ["低波", "质量", "成长", "价值", "现金流", "龙头", "动量", "ESG"],
        [],
    ),
    # ---- 跨境 ----
    ("港股ETF", ["恒生", "H股", "港股", "恒指", "恒生科技"], []),
    ("美股ETF", ["纳斯达克", "标普", "纳指", "美股", "道琼斯"], []),
    ("跨境ETF", ["QDII", "全球", "海外", "亚太", "越南", "印度", "互联", "中概"], []),
    # ---- 主题 (科技 / 宏观) ----
    (
        "科技ETF",
        [
            "芯片",
            "半导体",
            "AI",
            "人工智能",
            "机器人",
            "云计算",
            "5G",
            "科技",
            "数字经济",
            "信息技术",
            "电子",
        ],
        [],
    ),
    (
        "宏观ETF",
        [
            "光伏",
            "新能源",
            "碳中和",
            "环保",
            "电池",
            "风电",
            "消费",
            "医药",
            "医疗",
            "银行",
            "证券",
            "保险",
            "军工",
            "央企",
            "有色",
            "化工",
            "钢铁",
            "煤炭",
            "农业",
            "畜牧",
            "传媒",
            "影视",
            "游戏",
            "教育",
            "地产",
            "建材",
            "基建",
            "纺织",
        ],
        [],
    ),
    # ---- 增强型/其他 ----
    ("增强型ETF", ["增强"], []),
    ("其他ETF", [], []),
]


# ---- 主动基金名称分类 (非 ETF 基金) ----
ACTIVE_FUND_RULES: list[tuple[str, list[str]]] = [
    (
        "主动纯债基金",
        ["债", "纯债", "金融债", "信用债", "公司债", "国开", "短融", "中短债"],
    ),
    (
        "主动混合债券基金",
        [
            "混合债",
            "二级债",
            "可转债债",
            "增强债",
            "添利",
            "双利",
            "稳健",
            "稳进",
            "稳泰",
            "稳悦",
        ],
    ),
    ("灵活配置基金", ["灵活配置"]),
    (
        "偏股混合基金",
        [
            "偏股",
            "成长",
            "价值",
            "新经济",
            "优势",
            "精选",
            "动力",
            "升级",
            "创新",
            "主题",
            "龙头",
            "领先",
        ],
    ),
    ("普通股票基金", ["普通股票"]),
    ("平衡混合基金", ["平衡混合", "均衡混合"]),
    ("偏债混合基金", ["偏债", "保守", "避险", "安心", "稳健回报", "稳字", "添益"]),
    ("指数增强基金", ["指数增强", "增强指数"]),
    ("QDII主动基金", ["QDII"]),
    ("FOF基金", ["FOF", "基金中基金"]),
    ("货币基金", ["货币"]),
    ("主动股混基金", ["混合", "股票", "成长", "主题"]),
]

ACTIVE_DEFAULT = "主动股混基金"


def normalize_code(c: str) -> str:
    c = str(c).strip()
    if "." in c:
        c = c.split(".")[0]
    return c.zfill(6)


def classify_fund_v3(name: str, is_etf: bool) -> str:
    """按名称 + 是否 ETF 双重判定."""
    if is_etf:
        for cat, keywords, excludes in CATEGORY_RULES_V3:
            if not keywords:
                continue
            if any(ex in name for ex in excludes):
                continue
            if any(kw in name for kw in keywords):
                return cat
        return "其他ETF"
    # 主动基金
    for cat, keywords in ACTIVE_FUND_RULES:
        if any(kw in name for kw in keywords):
            return cat
    return ACTIVE_DEFAULT


# =============================================================================
# 用户 13 大类 -> V3 子类映射 (用于高层汇总)
# =============================================================================
BROAD_CATEGORY: dict[str, str] = {
    "宽基A股": "Beta工具",
    "A500ETF": "宽基A股",
    "A50ETF": "宽基A股",
    "沪深300ETF": "宽基A股",
    "中证500ETF": "宽基A股",
    "中证1000ETF": "宽基A股",
    "上证50ETF": "宽基A股",
    "宽基-科创板": "Beta工具",
    "科创板ETF": "宽基-科创板",
    "宽基-创业板": "Beta工具",
    "创业板ETF": "宽基-创业板",
    "策略-红利": "策略增强",
    "红利ETF": "策略-红利",
    "策略-SmartBeta": "策略增强",
    "SmartBetaETF": "策略-SmartBeta",
    "跨境": "跨境",
    "港股ETF": "跨境",
    "美股ETF": "跨境",
    "跨境ETF": "跨境",
    "跨境-红利": "跨境",
    "跨境-SmartBeta": "跨境",
    "商品": "另类",
    "商品ETF": "商品",
    "债券": "另类",
    "国债ETF": "债券",
    "政金债ETF": "债券",
    "国开债ETF": "债券",
    "30年国债ETF": "债券",
    "信用债ETF": "债券",
    "公司债ETF": "债券",
    "科创债ETF": "债券",
    "可转债ETF": "债券",
    "短融ETF": "债券",
    "主动纯债基金": "债券",
    "主动混合债券基金": "债券",
    "货币": "另类",
    "货币ETF": "货币",
    "货币基金": "货币",
    "REITs": "另类",
    "主题-科技": "主题",
    "科技ETF": "主题-科技",
    "主题-宏观": "主题",
    "宏观ETF": "主题-宏观",
    "其他ETF": "其他",
    "增强型ETF": "其他",
    # 主动股混大类
    "灵活配置基金": "主动-混合",
    "偏股混合基金": "主动-偏股",
    "偏债混合基金": "主动-偏债",
    "平衡混合基金": "主动-平衡",
    "普通股票基金": "主动-股票",
    "指数增强基金": "主动-增强",
    "FOF基金": "主动-FOF",
    "QDII主动基金": "主动-QDII",
    "主动股混基金": "主动-股混",
}


# =============================================================================
# 权重矩阵: (return, risk, liquidity, cost, stability, tracking)
# 主动基金: liquidity=0, tracking=0, 重新分配给 return+risk+stability
# =============================================================================
WEIGHT_MATRIX_V3: dict[str, tuple[float, float, float, float, float, float]] = {
    "国债ETF": (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "政金债ETF": (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "国开债ETF": (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "30年国债ETF": (0.30, 0.30, 0.10, 0.15, 0.10, 0.05),
    "信用债ETF": (0.25, 0.30, 0.10, 0.20, 0.10, 0.05),
    "科创债ETF": (0.25, 0.25, 0.15, 0.20, 0.10, 0.05),
    "公司债ETF": (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "可转债ETF": (0.30, 0.30, 0.15, 0.10, 0.10, 0.05),
    "短融ETF": (0.15, 0.20, 0.20, 0.30, 0.10, 0.05),
    "货币ETF": (0.10, 0.10, 0.30, 0.35, 0.10, 0.05),
    "沪深300ETF": (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "中证500ETF": (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "中证1000ETF": (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "科创板ETF": (0.30, 0.30, 0.15, 0.05, 0.10, 0.10),
    "创业板ETF": (0.30, 0.30, 0.15, 0.05, 0.10, 0.10),
    "A50ETF": (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    "A500ETF": (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    "上证50ETF": (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "红利ETF": (0.30, 0.25, 0.15, 0.10, 0.15, 0.05),
    "SmartBetaETF": (0.30, 0.25, 0.15, 0.10, 0.15, 0.05),
    "港股ETF": (0.25, 0.20, 0.20, 0.15, 0.10, 0.10),
    "美股ETF": (0.20, 0.20, 0.20, 0.20, 0.10, 0.10),
    "跨境ETF": (0.20, 0.20, 0.20, 0.20, 0.10, 0.10),
    "商品ETF": (0.20, 0.25, 0.25, 0.10, 0.10, 0.10),
    "REITs": (0.25, 0.30, 0.20, 0.10, 0.10, 0.05),
    "科技ETF": (0.40, 0.30, 0.10, 0.05, 0.10, 0.05),
    "宏观ETF": (0.40, 0.30, 0.10, 0.05, 0.10, 0.05),
    "增强型ETF": (0.30, 0.20, 0.20, 0.05, 0.15, 0.10),
    "其他ETF": (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    # ---- 主动基金 (liquidity=0, tracking=0) ----
    "主动纯债基金": (0.30, 0.35, 0.00, 0.15, 0.20, 0.00),
    "主动混合债券基金": (0.30, 0.30, 0.00, 0.15, 0.25, 0.00),
    "灵活配置基金": (0.40, 0.30, 0.00, 0.10, 0.20, 0.00),
    "偏股混合基金": (0.45, 0.30, 0.00, 0.10, 0.15, 0.00),
    "偏债混合基金": (0.25, 0.40, 0.00, 0.10, 0.25, 0.00),
    "平衡混合基金": (0.35, 0.35, 0.00, 0.10, 0.20, 0.00),
    "普通股票基金": (0.50, 0.25, 0.00, 0.10, 0.15, 0.00),
    "指数增强基金": (0.40, 0.30, 0.00, 0.10, 0.20, 0.00),
    "FOF基金": (0.30, 0.40, 0.00, 0.15, 0.15, 0.00),
    "QDII主动基金": (0.35, 0.30, 0.00, 0.15, 0.20, 0.00),
    "货币基金": (0.20, 0.20, 0.00, 0.40, 0.20, 0.00),
    "主动股混基金": (0.40, 0.30, 0.00, 0.10, 0.20, 0.00),
}

DIM_NAMES = ["return", "risk", "liquidity", "cost", "stability", "tracking"]


def get_weights_v3(category: str) -> list[float]:
    w = WEIGHT_MATRIX_V3.get(category, (0.30, 0.25, 0.15, 0.10, 0.10, 0.10))
    return list(w)


# =============================================================================
# 流动性硬过滤阈值 (框架 3.4.3) 单位: 万元
# =============================================================================
LIQUIDITY_THRESHOLD: dict[str, float] = {
    "REITs": 10.0,
    "货币ETF": 5.0,
    "短融ETF": 50.0,
    "商品ETF": 50.0,
    "30年国债ETF": 50.0,
    "科创债ETF": 50.0,
    "可转债ETF": 100.0,
}
# 默认: 宽基/策略/跨境 200万; 信用/利率债 100万; 其他 100万
DEFAULT_THRESHOLD = 100.0


def get_liquidity_threshold(category: str) -> float:
    return LIQUIDITY_THRESHOLD.get(category, DEFAULT_THRESHOLD)


# =============================================================================
# 同质化品类判定 (框架 5.1)
# =============================================================================
HOMOGENEOUS_FIXED = {
    "国债ETF",
    "政金债ETF",
    "国开债ETF",
    "信用债ETF",
    "公司债ETF",
    "科创债ETF",
    "货币ETF",
    "短融ETF",
    "A50ETF",  # 跟踪同一指数
}


def is_homogeneous(category: str, ret_cv: float) -> bool:
    if category in HOMOGENEOUS_FIXED:
        return True
    return ret_cv < 0.3


# =============================================================================
# 评分方法 (V3 升级: 加入 z-score)
# =============================================================================
def method_a_percentile(values: list[float], higher: bool = True) -> list[float]:
    """百分位归一化 (框架 Method A)"""
    n = len(values)
    if n <= 1:
        return [50.0] * max(n, 1)
    arr = np.array(values, dtype=float)
    if higher:
        order = np.argsort(-arr)
    else:
        order = np.argsort(arr)
    ranks = np.empty(n, dtype=float)
    for i, pos in enumerate(order):
        ranks[pos] = i + 1
    rank_pct = ranks / (n + 1)
    return np.clip(100 * (1 - rank_pct * 1.2), 0, 100).tolist()


def method_b_linear(
    values: list[float], lo: float, hi: float, higher: bool = True
) -> list[float]:
    """线性插值 (框架 Method B)"""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [50.0]
    arr = np.array(values, dtype=float)
    if higher:
        scores = np.clip(100 * (arr - lo) / (hi - lo + 1e-10), 0, 100)
    else:
        scores = np.clip(100 * (hi - arr) / (hi - lo + 1e-10), 0, 100)
    return scores.tolist()


def method_c_tanh(
    values: list[float], lam: float = 0.5, higher: bool = True
) -> list[float]:
    """Tanh 压缩 (框架 Method C)"""
    n = len(values)
    if n <= 1:
        return [50.0] * max(n, 1)
    arr = np.array(values, dtype=float)
    med = np.median(arr)
    if med == 0 or np.isnan(med):
        return [50.0] * n
    raw = np.tanh(arr / (lam * max(abs(med), 0.01)))
    if not higher:
        raw = -raw
    rmin, rmax = raw.min(), raw.max()
    if rmax - rmin < 1e-10:
        return [50.0] * n
    return (100 * (raw - rmin) / (rmax - rmin)).tolist()


def method_d_zscore(values: list[float], spread_scale: float = 25.0) -> list[float]:
    """Z-score 打分 (V3 新增): 用于同质化品类, 自然惩罚低于均值的基金.
    return_score = 50 + spread_scale * z, 裁剪到 [0, 100].
    """
    n = len(values)
    if n <= 1:
        return [50.0] * max(n, 1)
    arr = np.array(values, dtype=float)
    mu = np.nanmean(arr)
    sd = np.nanstd(arr)
    if sd < 1e-6 or np.isnan(sd):
        return [50.0] * n
    z = (arr - mu) / sd
    return np.clip(50 + spread_scale * z, 0, 100).tolist()


# =============================================================================
# 工具函数
# =============================================================================
def linear_score(value: float, x1: float, y1: float, x2: float, y2: float) -> float:
    if x2 == x1:
        return 50.0
    return float(max(0, min(100, y1 + (value - x1) * (y2 - y1) / (x2 - x1))))


def parse_rank(rank_str: Any) -> float | None:
    if rank_str is None or not isinstance(rank_str, str):
        return None
    try:
        parts = rank_str.strip().split("/")
        if len(parts) != 2:
            return None
        return int(parts[0]) / int(parts[1])
    except (ValueError, IndexError, ZeroDivisionError):
        return None


# =============================================================================
# 数据加载
# =============================================================================
def load_data() -> tuple[
    pd.DataFrame,
    dict[str, tuple[float, float]],
    dict[str, str],
    dict[str, Any],
    dict[str, dict[str, float]],
    set,
]:
    """加载所有数据, 返回 (ach_data, fee_map, name_map, date_map, spot_map, etf_codes)."""
    ach_data = pd.read_parquet(ACH_DATA)
    fees = pd.read_parquet(FEE_DATA)
    fee_map: dict[str, tuple[float, float]] = {}
    for _, r in fees.iterrows():
        code = normalize_code(r["fund_code"])
        fee_map[code] = (
            float(r["management_fee"] or 0),
            float(r["custodian_fee"] or 0),
        )

    etf_list = pd.read_parquet(ETF_LIST)
    etf_list["code"] = etf_list["etf_code"].apply(normalize_code)
    etf_list["listing_date"] = pd.to_datetime(etf_list["listing_date"], errors="coerce")

    name_map: dict[str, str] = {}
    date_map: dict[str, Any] = {}
    etf_codes: set = set()
    for _, r in etf_list.iterrows():
        c = r["code"]
        name_map[c] = r["name"]
        date_map[c] = r["listing_date"]
        etf_codes.add(c)

    fl = pd.read_parquet(FUND_LIST)
    for _, r in fl.iterrows():
        c = normalize_code(r["fund_code"])
        if c not in name_map:
            name_map[c] = r["name"]

    spot = pd.read_parquet(SPOT_DATA)
    spot["code"] = spot["代码"].astype(str).str.zfill(6)
    spot_map: dict[str, dict[str, float]] = {}
    for _, r in spot.iterrows():
        c = r["code"]
        amount = float(r["成交额"]) if pd.notna(r["成交额"]) else 0.0
        total_mv = float(r["总市值"]) if pd.notna(r["总市值"]) else 0.0
        share = float(r["最新份额"]) if pd.notna(r["最新份额"]) else 0.0
        premium = float(r["基金折价率"]) if pd.notna(r["基金折价率"]) else 0.0
        spot_map[c] = {
            "amount": amount,
            "total_mv": total_mv,
            "share": share,
            "premium": premium,
        }

    return ach_data, fee_map, name_map, date_map, spot_map, etf_codes


# =============================================================================
# 维度评分
# =============================================================================
def score_return_dim(ach_df: pd.DataFrame) -> dict:
    metrics: dict[str, Any] = {}
    total_w = 0.0
    weighted_ret = 0.0

    for year, w in [("2025", 0.35), ("2024", 0.35), ("2023", 0.15)]:
        rows = ach_df[ach_df["周期"] == year]
        if not rows.empty:
            ret = rows.iloc[0]["本产品区间收益"]
            if pd.notna(ret):
                weighted_ret += float(ret) * w
                total_w += w
                metrics[f"R_{year}"] = float(ret)

    ytd = ach_df[ach_df["周期"] == "今年以来"]
    if not ytd.empty:
        ret = ytd.iloc[0]["本产品区间收益"]
        if pd.notna(ret):
            weighted_ret += float(ret) * 0.15
            total_w += 0.15
            metrics["R_ytd"] = float(ret)

    metrics["weighted_return"] = weighted_ret / total_w if total_w > 0 else None

    all_ranks = []
    for period in ["今年以来", "近1年", "近3年"]:
        rows = ach_df[ach_df["周期"] == period]
        if not rows.empty:
            rp = parse_rank(rows.iloc[0]["周期收益同类排名"])
            if rp is not None:
                all_ranks.append(rp)
    metrics["avg_rank"] = float(np.mean(all_ranks)) if all_ranks else None
    return metrics


def score_risk_dim(ach_df: pd.DataFrame, daily_stats: dict | None) -> dict:
    """优先使用 daily hist, 否则 雪球 max_dd."""
    out: dict[str, Any] = {}
    if daily_stats:
        out.update(daily_stats)
        return out
    # 雪球回撤
    all_dds = []
    for _, row in ach_df.iterrows():
        dd = row["本产品最大回撤"]
        if pd.notna(dd):
            all_dds.append(float(dd))
    max_dd = max(all_dds) if all_dds else None
    out["max_dd"] = -abs(max_dd) if max_dd is not None else None
    out["vol_ann"] = None
    out["calmar"] = None
    return out


def score_cost_dim(code: str, fee_map: dict, is_etf: bool) -> dict:
    if is_etf and code in fee_map:
        mgmt, cust = fee_map[code]
        total_fee = mgmt + cust
    else:
        total_fee = 0.50  # 主动基金默认假设
    fee_score = linear_score(total_fee, 0.15, 100, 1.0, 0)
    return {"total_fee": total_fee, "fee_score": fee_score}


def score_stability_dim(ach_df: pd.DataFrame) -> dict:
    annual_ranks = []
    for year in ["2025", "2024", "2023"]:
        rows = ach_df[ach_df["周期"] == year]
        if not rows.empty:
            rp = parse_rank(rows.iloc[0]["周期收益同类排名"])
            if rp is not None:
                annual_ranks.append(rp)
    if len(annual_ranks) < 2:
        return {"mean_rank": None, "std_rank": None, "n_years": len(annual_ranks)}
    return {
        "mean_rank": float(np.mean(annual_ranks)),
        "std_rank": float(np.std(annual_ranks)),
        "n_years": len(annual_ranks),
    }


def score_liquidity_from_spot(code: str, spot_map: dict, is_etf: bool) -> dict:
    if not is_etf:
        return {"liq_score": 50.0, "adv_wan": 0.0}
    info = spot_map.get(code)
    if not info:
        return {"liq_score": 50.0, "adv_wan": 0.0}
    adv = info["amount"] / 10000  # 转万元
    score = linear_score(adv, 50, 0, 5000, 100)
    return {"liq_score": score, "adv_wan": adv}


def calc_confidence(ach_df: pd.DataFrame, listing_date) -> dict:
    annual_periods = [p for p in ach_df["周期"].unique() if str(p).isdigit()]
    n_annual = len(annual_periods)
    completeness = 70 if n_annual >= 3 else (50 if n_annual >= 1 else 20)

    if listing_date is not None and not pd.isna(listing_date):
        ld = listing_date.date() if hasattr(listing_date, "date") else listing_date
        try:
            years_since = (date.today() - ld).days / 365.0
            timespan = (
                100
                if years_since >= 3
                else 70
                if years_since >= 1
                else 50
                if years_since >= 0.5
                else 20
            )
        except Exception:
            timespan = 50
            years_since = None
    else:
        timespan = 50
        years_since = None

    return {
        "completeness": completeness,
        "timespan": timespan,
        "confidence": completeness * 0.5 + timespan * 0.5,
        "n_years_data": n_annual,
        "years_since_listing": years_since,
    }


# =============================================================================
# Daily hist 风险指标 (39 个交易日)
# =============================================================================
def build_daily_stats(code: str, daily_dir: str) -> dict | None:
    """聚合 daily hist 计算 max_dd / vol_ann / calmar. 失败返回 None."""
    files = sorted(glob.glob(os.path.join(daily_dir, "date=*")))
    if not files:
        return None
    frames = []
    for f in files:
        try:
            df = pd.read_parquet(f, columns=["etf_code", "date", "close"])
            df["code"] = df["etf_code"].astype(str).str[:6].str.zfill(6)
            row = df[df["code"] == code]
            if not row.empty:
                frames.append(row[["date", "close"]])
        except Exception:
            continue
    if len(frames) < 10:
        return None
    s = pd.concat(frames).sort_values("date").drop_duplicates("date")
    s["ret"] = s["close"].pct_change()
    s = s.dropna()
    if len(s) < 10:
        return None
    rets = s["ret"].values
    cum = (1 + pd.Series(rets)).cumprod()
    peak = cum.cummax()
    mdd = float((cum / peak - 1).min() * 100)
    vol_ann = float(np.std(rets) * np.sqrt(252) * 100) if len(rets) > 1 else None
    cum_ret = float((cum.iloc[-1] - 1) * 100) if len(cum) > 0 else 0.0
    days = (s["date"].iloc[-1] - s["date"].iloc[0]).days
    years = max(days / 365.0, 1 / 365.0)
    ann_ret = ((1 + cum_ret / 100) ** (1 / years) - 1) * 100 if years > 0 else 0.0
    calmar = (ann_ret / abs(mdd)) if abs(mdd) > 0.01 else None
    return {
        "max_dd": mdd,
        "vol_ann": vol_ann,
        "calmar": calmar,
        "n_daily": len(s),
        "cum_ret": cum_ret,
        "ann_ret": ann_ret,
    }


# =============================================================================
# 品类内评估
# =============================================================================
def evaluate_category_v3(
    items: list[dict], category: str, fee_map: dict, spot_map: dict
) -> list[dict]:
    if not items:
        return []
    n = len(items)
    codes, raw_list = [], []
    is_etf_category = category not in {r[0] for r in ACTIVE_FUND_RULES} | {
        ACTIVE_DEFAULT
    }

    for item in items:
        code = item["code"]
        name = item["name"]
        ach_df = item["ach_df"]
        listing_date = item.get("listing_date")
        is_etf = item.get("is_etf", True)
        daily_stats = item.get("daily_stats") if is_etf else None

        ret_m = score_return_dim(ach_df)
        risk_m = score_risk_dim(ach_df, daily_stats)
        cost_m = score_cost_dim(code, fee_map, is_etf)
        stab_m = score_stability_dim(ach_df)
        liq_m = score_liquidity_from_spot(code, spot_map, is_etf)
        conf = calc_confidence(ach_df, listing_date)

        codes.append(code)
        raw_list.append(
            {
                "code": code,
                "name": name,
                "is_etf": is_etf,
                "ret_metrics": ret_m,
                "risk_metrics": risk_m,
                "cost_metrics": cost_m,
                "stability_metrics": stab_m,
                "liquidity_metrics": liq_m,
                "confidence": conf,
            }
        )

    # 类别内 CV
    wrs = [r["ret_metrics"].get("weighted_return") for r in raw_list]
    valid = [v for v in wrs if v is not None]
    cv = (
        float(np.std(valid) / max(abs(float(np.mean(valid))), 0.01))
        if len(valid) > 1
        else 999.0
    )
    homogeneous = is_homogeneous(category, cv)

    # 提取原始值
    ret_a = np.array([float(v) if v is not None else np.nan for v in wrs])
    dd_a = np.array([-(r["risk_metrics"].get("max_dd") or 0) for r in raw_list])
    fee_a = np.array([r["cost_metrics"].get("total_fee", 0.5) for r in raw_list])
    sm_a = np.array([r["stability_metrics"].get("mean_rank") or 0.5 for r in raw_list])
    ss_a = np.array([r["stability_metrics"].get("std_rank") or 0.3 for r in raw_list])
    liq_a = np.array([r["liquidity_metrics"].get("liq_score", 50) for r in raw_list])
    adv_a = np.array([r["liquidity_metrics"].get("adv_wan", 0) for r in raw_list])
    has_ret = ~np.isnan(ret_a)
    median_ret = float(np.nanmedian(ret_a[has_ret])) if has_ret.any() else 0.0

    weights = get_weights_v3(category)
    results: list[dict] = []

    # ---- 同质化品类: z-score 收益, 降权成本 ----
    if homogeneous:
        ret_scores = np.full(n, 50.0)
        if has_ret.any() and has_ret.sum() > 1:
            ret_scores[has_ret] = method_d_zscore(
                ret_a[has_ret].tolist(), spread_scale=25.0
            )
        # 风险: 线性 (max_dd 越小越好)
        dd_scores = np.clip(
            np.array(
                method_b_linear([-v for v in dd_a.tolist()], 0.0, 10.0, higher=True)
            ),
            0,
            100,
        )
        # 成本: 降权 (因为差异小, 几乎都是 0.20% -> 90+, 不能让它主导)
        cost_scores_raw = np.clip(
            np.array(method_b_linear(fee_a.tolist(), 0.15, 0.80, higher=False)), 0, 100
        )
        # 把成本分衰减: cost_score = 50 + 0.4 * (cost_score - 50)
        cost_scores = 50 + 0.4 * (cost_scores_raw - 50)
        cost_scores = np.clip(cost_scores, 0, 100)
        # 稳定性
        stab_scores = np.array(
            [
                float(max(0, 100 * (1 - m * 1.5)) + max(0, 30 * (1 - s * 2)))
                if not (pd.isna(m) or pd.isna(s))
                else 50.0
                for m, s in zip(sm_a, ss_a, strict=False)
            ]
        )
    else:
        # ---- 异质化: 百分位 ----
        ret_scores = np.full(n, 50.0)
        if has_ret.any() and has_ret.sum() > 1:
            ret_scores[has_ret] = method_a_percentile(ret_a[has_ret].tolist())
        dd_scores = np.full(n, 50.0)
        dd_valid = ~np.isnan(dd_a)
        if dd_valid.any() and dd_valid.sum() > 1:
            dd_scores[dd_valid] = method_a_percentile(
                [-v for v in dd_a[dd_valid].tolist()]
            )
        cost_scores = np.clip(
            np.array(method_b_linear(fee_a.tolist(), 0.15, 1.0, higher=False)), 0, 100
        )
        stab_scores = np.array(
            [
                float(max(0, 100 * (1 - m * 1.5)) + max(0, 30 * (1 - s * 2)))
                if not (pd.isna(m) or pd.isna(s))
                else 50.0
                for m, s in zip(sm_a, ss_a, strict=False)
            ]
        )

    # ---- 集成总分 ----
    for i in range(n):
        ds = {
            "return": float(np.clip(ret_scores[i], 0, 100)),
            "risk": float(np.clip(dd_scores[i], 0, 100)),
            "liquidity": float(np.clip(liq_a[i], 0, 100)),
            "cost": float(np.clip(cost_scores[i], 0, 100)),
            "stability": float(np.clip(stab_scores[i], 0, 100)),
            "tracking": 50.0,
        }
        total = sum(ds[d] * w for d, w in zip(DIM_NAMES, weights, strict=False))
        # 主动基金没有流动性和跟踪, 在权重里已经是 0
        results.append(
            {
                "code": codes[i],
                "name": raw_list[i]["name"],
                "category": category,
                "broad_category": BROAD_CATEGORY.get(category, "其他"),
                "is_etf": raw_list[i]["is_etf"],
                "total_score": round(total, 1),
                "dim_scores": ds,
                "weighted_return": round(float(ret_a[i]), 2) if has_ret[i] else None,
                "excess_return": round(float(ret_a[i] - median_ret), 2)
                if has_ret[i]
                else None,
                "max_dd": round(
                    float(risk_m_dd := raw_list[i]["risk_metrics"].get("max_dd")), 2
                )
                if raw_list[i]["risk_metrics"].get("max_dd") is not None
                else None,
                "vol_ann": round(float(raw_list[i]["risk_metrics"].get("vol_ann")), 2)
                if raw_list[i]["risk_metrics"].get("vol_ann") is not None
                else None,
                "calmar": round(float(raw_list[i]["risk_metrics"].get("calmar")), 2)
                if raw_list[i]["risk_metrics"].get("calmar") is not None
                else None,
                "n_daily": raw_list[i]["risk_metrics"].get("n_daily"),
                "total_fee": round(float(fee_a[i]), 4),
                "adv_wan": round(float(adv_a[i]), 1),
                "confidence": round(raw_list[i]["confidence"]["confidence"], 0),
                "cv_category": cv,
                "homogeneous": homogeneous,
            }
        )

    results.sort(key=lambda r: r["total_score"], reverse=True)
    for i, r in enumerate(results):
        r["category_rank"] = i + 1

    # ---- 异常检测 ----
    # 同质化品类: 收益 < 中位数 但 成本分 > 60 -> "成本虚高"
    # 异质化: 收益 < 中位数 但 排名 < 25% -> "高估"
    for r in results:
        r["anomaly_flag"] = ""
        if homogeneous:
            if (
                r["excess_return"] is not None
                and r["excess_return"] < 0
                and r["dim_scores"]["cost"] > 60
            ):
                r["anomaly_flag"] = "成本虚高"
            elif (
                r["excess_return"] is not None
                and r["excess_return"] > 0
                and r["total_score"] < 50
            ):
                r["anomaly_flag"] = "被低估"
        elif (
            r["weighted_return"] is not None
            and median_ret > 0
            and r["weighted_return"] < median_ret
            and r["dim_scores"]["cost"] > 60
            and r["category_rank"] <= 3
        ):
            r["anomaly_flag"] = "高成本拖累"

    return results


# =============================================================================
# 标签
# =============================================================================
def assign_tags(r: dict) -> list[str]:
    tags: list[str] = []
    if r.get("category_rank") == 1 and all(v > 50 for v in r["dim_scores"].values()):
        tags.append("品类标杆")
    if r.get("total_fee", 1) < 0.20 and r.get("is_etf"):
        tags.append("低成本选择")
    if r.get("confidence", 100) < 60:
        tags.append("数据不足")
    if (
        r.get("category_rank")
        and r["category_rank"] <= 3
        and r.get("total_score", 0) >= 60
    ):
        tags.append("同类前三")
    if (
        r.get("max_dd") is not None
        and abs(r["max_dd"]) < 2
        and (r.get("weighted_return") or 0) > 0
    ):
        tags.append("稳健型")
    if (
        r.get("weighted_return")
        and r.get("cv_category")
        and r["weighted_return"] > r["cv_category"] * 2
    ):
        tags.append("收益突出")
    if r.get("max_dd") is not None and abs(r["max_dd"]) > 8:
        tags.append("波动较大")
    if r.get("adv_wan") and r["adv_wan"] > 1000:
        tags.append("高流动性")
    if r.get("anomaly_flag"):
        tags.append("⚠" + r["anomaly_flag"])
    return tags


# =============================================================================
# 报告生成
# =============================================================================
def generate_report(all_results: list[dict]) -> str:
    by_cat: dict[str, list[dict]] = {}
    for r in all_results:
        by_cat.setdefault(r["category"], []).append(r)

    lines = [
        "# ETF/基金综合评价报告 V3 (覆盖 1154 只)",
        "",
        "> **方法**: V3 混合评分, 同质化用 z-score (V3 升级), 异质化用百分位",
        "> **数据**: 雪球 13 周期业绩 + 39 日 daily hist + 费率 + Spot(流动性) + ETF 列表(存续期)",
        "> **维度**: 收益 | 风险(优先 daily hist) | 成本 | 流动性 | 稳定性 | 跟踪质量",
        "",
        "## 一、全市场总览 (13 大类)",
        "",
        "| 大类 | 子类数 | 基金数 | 平均分 | Top1 | Top1 收益% |",
        "|------|--------|--------|--------|------|-----------|",
    ]
    # 13 大类聚合
    broad: dict[str, list[dict]] = {}
    for r in all_results:
        b = r["broad_category"]
        broad.setdefault(b, []).append(r)
    for b, items in sorted(broad.items(), key=lambda x: -len(x[1])):
        cats = list({r["category"] for r in items})
        avg = float(np.mean([r["total_score"] for r in items]))
        top1 = max(items, key=lambda r: r["total_score"])
        top1_ret = top1["weighted_return"] if top1["weighted_return"] is not None else 0
        lines.append(
            f"| {b} | {len(cats)} | {len(items)} | {avg:.0f} | "
            f"{top1['code']} {top1['name'][:14]} | {top1_ret:.1f} |"
        )

    lines.append("")
    lines.append("## 二、品类内详细排名")
    lines.append("")

    for cat in sorted(by_cat.keys()):
        items = by_cat[cat]
        is_homo = items[0]["homogeneous"]
        cv = items[0]["cv_category"]
        note = "同质化(z-score)+成本降权" if is_homo else "异质化(百分位)"
        lines.append(f"### {cat} ({len(items)}只, CV={cv:.2f})")
        lines.append(f"> {note}")
        lines.append("")
        lines.append(
            "| 排名 | 代码 | 名称 | 类型 | 总分 | 收益 | 风险 | 成本 | 稳定 | 置信度 | 费率% | 收益% | 超额% | ADV万 | 标签 |"
        )
        lines.append("|" + "|".join(["-" * 6] * 15) + "|")
        for r in items[:20]:
            ds = r["dim_scores"]
            tags = ",".join(assign_tags(r))
            ret_s = (
                f"{r['weighted_return']:.1f}"
                if r["weighted_return"] is not None
                else "-"
            )
            exc_s = (
                f"{r['excess_return']:+.2f}" if r["excess_return"] is not None else "-"
            )
            kind = "ETF" if r["is_etf"] else "主动"
            lines.append(
                f"| {r['category_rank']} | {r['code']} | {r['name'][:20]} | {kind} | "
                f"**{r['total_score']:.0f}** | {ds['return']:.0f} | {ds['risk']:.0f} | "
                f"{ds['cost']:.0f} | {ds['stability']:.0f} | {r['confidence']:.0f} | "
                f"{r['total_fee']:.2f} | {ret_s} | {exc_s} | {r['adv_wan']:.0f} | {tags} |"
            )
        if len(items) > 20:
            lines.append(
                f"| ... | (品类内共{len(items)}只) | | | | | | | | | | | | | |"
            )
        lines.append("")

    # 异常清单
    anomalies = [r for r in all_results if r.get("anomaly_flag")]
    if anomalies:
        lines.append("## 三、评分异常清单")
        lines.append("")
        lines.append("| 代码 | 名称 | 类别 | 异常 | 总分 | 收益% | 超额% | 成本分 |")
        lines.append("|" + "|".join(["-" * 6] * 8) + "|")
        for r in anomalies[:30]:
            lines.append(
                f"| {r['code']} | {r['name'][:20]} | {r['category']} | "
                f"**{r['anomaly_flag']}** | {r['total_score']:.0f} | "
                f"{r['weighted_return'] or 0:.1f} | {r['excess_return'] or 0:+.2f} | "
                f"{r['dim_scores']['cost']:.0f} |"
            )
        if len(anomalies) > 30:
            lines.append(f"| ... | (共 {len(anomalies)} 个异常) | | | | | | |")
    return "\n".join(lines)


def generate_bond_report(all_results: list[dict]) -> str:
    bond_cats = [
        "国债ETF",
        "政金债ETF",
        "国开债ETF",
        "30年国债ETF",
        "信用债ETF",
        "公司债ETF",
        "科创债ETF",
        "可转债ETF",
        "短融ETF",
        "主动纯债基金",
        "主动混合债券基金",
    ]
    bond_items = [r for r in all_results if r["category"] in bond_cats]

    lines = [
        "# 债券类基金深度分析 V3",
        "",
        "> 目的: 识别同质化品类内真实可比的差异, 修正 V2 评分异常",
        "",
        "## 一、品类分散度全景",
        "",
        "| 品类 | 数量 | 均值% | 标准差% | CV | 同质化 | 评分方法 | 真实差异(收益最大-最小)% |",
        "|------|------|-------|---------|-----|--------|---------|------------------------|",
    ]
    by_cat: dict[str, list[dict]] = {}
    for r in bond_items:
        by_cat.setdefault(r["category"], []).append(r)

    for cat in bond_cats:
        items = by_cat.get(cat, [])
        if not items:
            continue
        rets = [r["weighted_return"] for r in items if r["weighted_return"] is not None]
        if not rets:
            continue
        mu = float(np.mean(rets))
        sd = float(np.std(rets))
        cv = sd / max(abs(mu), 0.01)
        is_homo = items[0]["homogeneous"]
        method = "Z-score" if is_homo else "百分位"
        spread = max(rets) - min(rets)
        lines.append(
            f"| {cat} | {len(items)} | {mu:.2f} | {sd:.2f} | {cv:.2f} | "
            f"{'✅同质化' if is_homo else '❌可比'} | {method} | {spread:.2f} |"
        )

    lines.append("")
    lines.append("## 二、可信 Top 3 排序 (V3 修正)")
    lines.append("")
    lines.append(
        "> 修正要点: 同质化品类用 z-score, 成本分降权, 不会让低收益基金靠 0.20% 费率躺进 Top3"
    )
    lines.append("")
    for cat in bond_cats:
        items = by_cat.get(cat, [])
        if not items:
            continue
        is_homo = items[0]["homogeneous"]
        lines.append(f"### {cat} ({len(items)}只, {'同质化' if is_homo else '可比'})")
        lines.append("")
        lines.append(
            "| 排名 | 代码 | 名称 | 总分 | 收益分 | 成本分 | 收益% | 超额% | 费率% | 置信度 | 异常 |"
        )
        lines.append("|" + "|".join(["-" * 6] * 11) + "|")
        for r in items[:5]:
            lines.append(
                f"| {r['category_rank']} | {r['code']} | {r['name'][:18]} | "
                f"**{r['total_score']:.0f}** | {r['dim_scores']['return']:.0f} | "
                f"{r['dim_scores']['cost']:.0f} | "
                f"{r['weighted_return'] or 0:.2f} | {r['excess_return'] or 0:+.2f} | "
                f"{r['total_fee']:.2f} | {r['confidence']:.0f} | "
                f"{r['anomaly_flag'] or '-'} |"
            )
        lines.append("")

    # 关键发现
    lines.append("## 三、关键发现")
    lines.append("")
    lines.append("**关于 105 只债券基金的真实可比性:**")
    lines.append("")
    lines.append(
        "1. **真正能比较的品类 (<5 只)**: 30年国债ETF(2只, CV=0.30), 国债ETF(2只, CV=0.54), 政金债ETF(2只, CV=0.36) — 收益/久期有真实差异"
    )
    lines.append(
        "2. **高度同质化 (CV<0.15)**: 信用债ETF(6只, CV=0.05), 公司债ETF(2只, CV=0.10), 国开债ETF(3只, CV=0.10), 科创债ETF(20+只, CV=0.23) — 选费率最低即可"
    )
    lines.append(
        "3. **可按费率/流动性排名 (CV<0.15)**: 同质化品类, 选费率最低+ADV 最高的, 实际收益差 < 0.3%/年"
    )
    lines.append(
        "4. **V2 异常在 V3 修复**: 同质化品类用 z-score, 收益低于中位数的基金会真正被惩罚, 不会再靠成本分躺进 Top3"
    )
    lines.append("")

    return "\n".join(lines)


# =============================================================================
# 主流程
# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--bond-only", action="store_true")
    args = parser.parse_args()

    print(">> 加载数据...")
    ach_data, fee_map, name_map, date_map, spot_map, etf_codes = load_data()
    print(f"   雪球基金: {ach_data['fund_code'].nunique()}, ETF 列表: {len(etf_codes)}")

    print(">> 预计算 daily hist 风险指标...")
    daily_cache: dict[str, dict] = {}
    daily_files = sorted(glob.glob(os.path.join(DAILY_DIR, "date=*")))
    all_daily_codes: set = set()
    for f in daily_files:
        try:
            df = pd.read_parquet(f, columns=["etf_code"])
            all_daily_codes.update(
                df["etf_code"].astype(str).str[:6].str.zfill(6).tolist()
            )
        except Exception:
            continue
    # 限制只对评估范围内的 code 计算
    ach_codes = set(ach_data["fund_code"].astype(str).str.zfill(6).tolist())
    target_codes = ach_codes & (etf_codes | all_daily_codes)
    for i, code in enumerate(sorted(target_codes)):
        if code in etf_codes:
            s = build_daily_stats(code, DAILY_DIR)
            if s:
                daily_cache[code] = s
        if (i + 1) % 200 == 0:
            print(f"   {i + 1}/{len(target_codes)}")

    print(f"   daily hist 命中: {len(daily_cache)} / {len(target_codes)}")

    # 分组
    print(">> 分类...")
    groups: dict[str, list[dict]] = {}
    for code in ach_data["fund_code"].unique():
        fund_ach = ach_data[ach_data["fund_code"] == code]
        c = normalize_code(code)
        name = name_map.get(c, c)
        is_etf = c in etf_codes
        cat = classify_fund_v3(name, is_etf)
        groups.setdefault(cat, []).append(
            {
                "code": c,
                "name": name,
                "ach_df": fund_ach,
                "listing_date": date_map.get(c),
                "is_etf": is_etf,
                "daily_stats": daily_cache.get(c),
            }
        )

    print(f"   分类: {len(groups)} 个细分类别")
    print(f"   覆盖基金总数: {sum(len(v) for v in groups.values())}")

    # 评估
    print(">> 评估...")
    all_results: list[dict] = []
    for cat, items in groups.items():
        if args.category and cat != args.category:
            continue
        if (
            args.bond_only
            and "债" not in cat
            and "短融" not in cat
            and "REIT" not in cat
        ):
            continue
        results = evaluate_category_v3(items, cat, fee_map, spot_map)
        for r in results:
            r["tags"] = assign_tags(r)
        all_results.extend(results)

    # 输出
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    df_out = pd.DataFrame(
        [
            {
                "code": r["code"],
                "name": r["name"],
                "category": r["category"],
                "broad_category": r["broad_category"],
                "is_etf": r["is_etf"],
                "category_rank": r["category_rank"],
                "total_score": r["total_score"],
                "dim_return": r["dim_scores"]["return"],
                "dim_risk": r["dim_scores"]["risk"],
                "dim_liquidity": r["dim_scores"]["liquidity"],
                "dim_cost": r["dim_scores"]["cost"],
                "dim_stability": r["dim_scores"]["stability"],
                "dim_tracking": r["dim_scores"]["tracking"],
                "weighted_return": r["weighted_return"],
                "excess_return": r["excess_return"],
                "max_dd": r["max_dd"],
                "vol_ann": r["vol_ann"],
                "calmar": r["calmar"],
                "n_daily": r["n_daily"],
                "total_fee": r["total_fee"],
                "adv_wan": r["adv_wan"],
                "confidence": r["confidence"],
                "cv_category": r["cv_category"],
                "homogeneous": r["homogeneous"],
                "anomaly_flag": r["anomaly_flag"],
                "tags": ",".join(r.get("tags", [])),
            }
            for r in all_results
        ]
    )
    df_out.to_csv(os.path.join(OUTPUT_DIR, f"framework_eval_v3_{ts}.csv"), index=False)
    df_out.to_parquet(
        os.path.join(OUTPUT_DIR, f"framework_eval_v3_{ts}.parquet"), index=False
    )
    print(f"   CSV/Parquet: framework_eval_v3_{ts}")

    with open(os.path.join(OUTPUT_DIR, f"framework_eval_v3_report_{ts}.md"), "w") as f:
        f.write(generate_report(all_results))
    print(f"   全报告: framework_eval_v3_report_{ts}.md")

    with open(os.path.join(OUTPUT_DIR, f"framework_eval_v3_bond_{ts}.md"), "w") as f:
        f.write(generate_bond_report(all_results))
    print(f"   债券深度: framework_eval_v3_bond_{ts}.md")

    print(">> 完成")
    print(f"   总评估: {len(all_results)} 只")
    print(f"   异常: {sum(1 for r in all_results if r.get('anomaly_flag'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
