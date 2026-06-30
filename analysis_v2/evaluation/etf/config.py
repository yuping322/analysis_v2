"""
评分参数配置 — 参考 docs/etf_fund_evaluation_framework.md 附录 B
"""
from typing import Dict

# ── 收益维度 ──
RETURN_SCORE: Dict = {
    "method": "percentile",
    "weights_multi": {"6m": 0.25, "1y": 0.35, "3m": 0.15, "ytd": 0.25},
    "weights_xq": {"2025": 0.35, "2024": 0.35, "2023": 0.15, "ytd": 0.15},
}

# ── 风险维度 ──
RISK_SCORE: Dict = {
    "mdd_linear": {"x1": 5, "y1": 100, "x2": 40, "y2": 0},
    "vol_linear": {"x1": 10, "y1": 100, "x2": 50, "y2": 0},
    "calmar_tanh_lambda": 2.0,
    "var_linear": {"x1": 5, "y1": 100, "x2": 30, "y2": 0},
    "weights_equity": {"mdd": 0.35, "calmar": 0.25, "vol": 0.25, "var": 0.15},
    "weights_bond": {"mdd": 0.20, "vol": 0.40, "calmar": 0.30, "var": 0.10},
}

# ── 流动性维度 ──
LIQUIDITY_SCORE: Dict = {
    "adv_linear": {"x1": 50, "y1": 0, "x2": 5000, "y2": 100},
    "filters": {"equity": 200, "bond": 100, "cross_border": 200, "reits": 10, "commodity": 200},
}

# ── 成本维度 ──
COST_SCORE: Dict = {
    "fee_linear": {"x1": 0.15, "y1": 100, "x2": 1.0, "y2": 0},
    "premium_linear": {"x1": 0, "y1": 100, "x2": 3, "y2": 0},
}

# ── 稳定性维度 ──
STABILITY_SCORE: Dict = {
    "rank_slope": 1.5,
    "std_penalty_slope": 2.0,
    "max_bonus": 30,
    "manager_tenure_bonus": 10,
    "manager_churn_penalty": 10,
}

# ── 星级阈值 ──
STAR_THRESHOLDS = [
    (0, 30, 0, "回避"),
    (30, 45, 1, "谨慎"),
    (45, 60, 2, "一般"),
    (60, 80, 3, "推荐"),
    (80, 100, 4, "强烈推荐"),
]

# ── 缺失权重(品类外默认) ──
DEFAULT_ETF_WEIGHTS: Dict = {
    "return": 0.25, "risk": 0.25, "liquidity": 0.25,
    "cost": 0.10, "stability": 0.10, "tracking": 0.05,
}
DEFAULT_FUND_WEIGHTS: Dict = {
    "return": 0.35, "risk": 0.20, "liquidity": 0.0,
    "cost": 0.10, "stability": 0.25, "tracking": 0.0,
}

# ── API delay ──
API_DELAY = 0.15
RISK_FREE_RATE = 0.02
