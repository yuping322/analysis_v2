# -*- coding: utf-8 -*-
"""
主动基金品类分类与权重矩阵

框架对齐: docs/etf_fund_evaluation_framework.md 第4.2节

提供:
  - classify_active_fund(name, fund_type, invest_type) → 品类名
  - get_weights(category) → 4维度权重 dict
  - get_active_categories_info() → 品类列表
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# ── 品类分类规则 ──
# (fund_type, invest_type) → 品类名
# 优先级从高到低

ACTIVE_CATEGORY_RULES: List[Tuple[str, str, str]] = [
    # 纯债型: 债券型 + 非指数
    ("债券型", "债券型", "主动债券基金"),
    ("债券型", "稳健增长型", "主动债券基金"),
    ("债券型", "强化收益型", "主动债券基金"),
    ("债券型", "收益型", "主动债券基金"),
    ("债券型", "稳定增值型", "主动债券基金"),
    ("债券型", "增强型", "主动债券基金"),
    ("债券型", "优化增强型", "主动债券基金"),
    ("债券型", "优选增长型", "主动债券基金"),
    # 纯股型: 普通股票型
    ("股票型", "股票型", "主动股混基金"),
    ("股票型", "普通股票型", "主动股混基金"),
    ("股票型", "成长型", "主动股混基金"),
    ("股票型", "积极型", "主动股混基金"),
    # 混合中偏股: 混合型且非偏债/FOF
    ("混合型", "混合型", "灵活配置基金"),
    ("混合型", "灵活配置型", "灵活配置基金"),
    ("混合型", "平衡型", "灵活配置基金"),
    ("混合型", "价值型", "灵活配置基金"),
    ("混合型", "增值型", "灵活配置基金"),
    ("混合型", "平稳型", "灵活配置基金"),
    ("混合型", "稳健增长型", "灵活配置基金"),
    ("混合型", "稳定型", "灵活配置基金"),
    ("混合型", "稳定增值型", "灵活配置基金"),
]

# 需要排除的 fund_type
EXCLUDED_FUND_TYPES = {"货币型", "REITs", "其他"}

# ── 主动基金品类权重矩阵 (4维度: return/risk/cost/stability) ──
ACTIVE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "主动股混基金": {"return": 0.35, "risk": 0.20, "cost": 0.10, "stability": 0.25},
    "主动债券基金": {"return": 0.25, "risk": 0.30, "cost": 0.15, "stability": 0.20},
    "灵活配置基金": {"return": 0.30, "risk": 0.25, "cost": 0.10, "stability": 0.25},
}

DEFAULT_ACTIVE_WEIGHTS = {"return": 0.30, "risk": 0.25, "cost": 0.10, "stability": 0.25}

# ── 品类对应的风险画像 ──
ACTIVE_RISK_PROFILE = {
    "主动股混基金": "equity",
    "灵活配置基金": "equity",
    "主动债券基金": "bond",
}

# ── 品类对应的费率参考 ──
ACTIVE_FEE_RANGES = {
    "主动股混基金": {"mgmt_typical": 1.50, "cust_typical": 0.25},
    "灵活配置基金": {"mgmt_typical": 1.50, "cust_typical": 0.25},
    "主动债券基金": {"mgmt_typical": 0.70, "cust_typical": 0.20},
}


def classify_active_fund(
    name: str,
    fund_type: Optional[str] = None,
    invest_type: Optional[str] = None,
) -> Optional[str]:
    """
    主动基金分类

    Parameters:
        name: 基金名称
        fund_type: 基金类型 (股票型/混合型/债券型/货币型)
        invest_type: 投资类型 (普通股票型/灵活配置型/被动指数型等)

    Returns:
        品类名 或 None (非主动基金/指数基金/ETF等)
    """
    if fund_type is None or fund_type in EXCLUDED_FUND_TYPES:
        return None

    # 排除指数基金 (被动指数型/增强指数型)
    if isinstance(invest_type, str) and invest_type in ("被动指数型", "增强指数型", "增强指数"):
        return None

    # 排除 ETF/LOF/REIT (这些会用 ETF 评价)
    if "ETF" in name or "LOF" in name or "REIT" in name:
        return None

    # 排除 ETF 联接
    if "联接" in name:
        return None

    # 排除 FOF
    if "FOF" in name.upper():
        return None

    # 按规则分类
    if isinstance(fund_type, str) and isinstance(invest_type, str):
        for ft, it, cat in ACTIVE_CATEGORY_RULES:
            if fund_type == ft and invest_type == it:
                return cat

    # fallback: 按 fund_type + name 关键词
    if fund_type == "股票型":
        return "主动股混基金"
    if fund_type == "债券型":
        return "主动债券基金"
    if fund_type == "混合型":
        # 偏债混合判断
        bond_keywords = ["偏债", "稳健回报", "双债", "添利", "丰利", "纯债"]
        if any(kw in name for kw in bond_keywords):
            return "主动债券基金"
        return "灵活配置基金"

    return None


def get_weights(category: str) -> Dict[str, float]:
    """获取品类权重矩阵"""
    return ACTIVE_WEIGHTS.get(category, DEFAULT_ACTIVE_WEIGHTS)


def get_risk_profile(category: str) -> str:
    """获取品类风险画像 (equity/bond)"""
    return ACTIVE_RISK_PROFILE.get(category, "equity")


def get_active_categories_info() -> List[Dict]:
    """返回主动基金品类列表及权重"""
    result = []
    for cat, w in ACTIVE_WEIGHTS.items():
        profile = ACTIVE_RISK_PROFILE.get(cat, "equity")
        fee = ACTIVE_FEE_RANGES.get(cat, {})
        result.append({
            "category": cat,
            "weights": w,
            "risk_profile": profile,
            "typical_mgmt_fee": fee.get("mgmt_typical", 1.0),
            "typical_cust_fee": fee.get("cust_typical", 0.25),
        })
    return result
