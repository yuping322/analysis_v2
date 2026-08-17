"""ETF评价参数配置"""

from __future__ import annotations

# ── 评分参数 ──
RETURN_WEIGHTS_MULTI_DAY = {"1m": 0.15, "3m": 0.25, "6m": 0.35, "ytd": 0.25}
RETURN_WEIGHTS_ACHIEVEMENT = {"2025": 0.35, "2024": 0.25, "2023": 0.15, "ytd": 0.25}

RISK_PARAMS = {
    "mdd_linear": {"x1": 5, "y1": 100, "x2": 40, "y2": 0},
    "vol_linear": {"x1": 10, "y1": 100, "x2": 50, "y2": 0},
    "calmar_tanh_lambda": 2.0,
    "var_linear": {"x1": 5, "y1": 100, "x2": 30, "y2": 0},
}

LIQUIDITY_PARAMS = {
    "adv_linear": {"x1": 50, "y1": 0, "x2": 5000, "y2": 100},
    "filters": {
        "利率债ETF": 100,
        "信用债ETF": 100,
        "公司债ETF": 100,
        "科创债ETF": 100,
        "可转债ETF": 200,
        "短融ETF": 50,
        "货币ETF": 50,
        "沪深300ETF": 200,
        "中证500ETF": 200,
        "中证1000ETF": 200,
        "A50ETF": 200,
        "A500ETF": 200,
        "上证50ETF": 200,
        "科创板ETF": 200,
        "创业板ETF": 200,
        "红利ETF": 200,
        "SmartBetaETF": 200,
        "港股ETF": 200,
        "美股ETF": 200,
        "跨境ETF": 200,
        "商品ETF": 200,
        "REITs": 10,
        "科技ETF": 200,
        "宏观ETF": 200,
        "增强型ETF": 200,
        "其他ETF": 100,
    },
}

COST_PARAMS = {
    "fee_linear": {"x1": 0.15, "y1": 100, "x2": 1.0, "y2": 0},
    "premium_linear": {"x1": 0, "y1": 100, "x2": 3, "y2": 0},
}

STABILITY_PARAMS = {
    "rank_slope": 1.5,
    "std_penalty_slope": 2.0,
    "max_bonus": 30,
}

SCORE_ADJUSTMENTS = {
    "any_dim_below_10": 0.8,
    "liquidity_grade_D_penalty": 0.5,
}

# ── 星级阈值 ──
STAR_THRESHOLDS = [
    (30, "*", "回避"),
    (45, "**", "谨慎"),
    (60, "***", "一般"),
    (75, "****", "推荐"),
    (101, "*****", "强烈推荐"),
]

# ── 硬性过滤 ──
MIN_TRADING_DAYS = 10
MIN_FUND_SIZE = 0.5  # 5000万
MIN_SINCE_LAUNCH = 180  # 半年
