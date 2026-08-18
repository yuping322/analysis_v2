"""因子→维度映射系统 — 将因子分类到 13 个维度的启发式映射。

映射策略（按优先级）:
  1. alpha101 精确语义映射（仅 evaluation 层使用）
  2. alpha191 前缀匹配（仅 evaluation 层使用）
  3. qlib alpha158 后缀匹配（最长匹配优先，仅 evaluation 层使用）
  4. Category 默认映射（仅 evaluation 层使用）
  5. 关键词启发式匹配（仅 evaluation 层使用）
  6. Fallback → 进攻Alpha(Alpha)（仅 evaluation 层使用）

13 维常量 + 白名单精确映射（`_DIMENSIONS` / `_PRECISE_MAP` / `precise_map_factor`
/ `batch_map_precise` / `get_all_dims`）在 2026-07-31 已下沉到
`analysis_v2.core.dimension_mapping`，本模块保留 re-export 以维持公共 API 不变。
"""

from __future__ import annotations

# 13 维常量 + 白名单精确映射已下沉至 core/dimension_mapping.py。
# 本模块仅保留 re-export 兼容层（见 docs/known_issues.md 维度映射章节）。
from analysis_v2.core.dimension_mapping import (  # noqa: F401
    _DIMENSIONS,
    _PRECISE_MAP,
    batch_map_precise,
    get_all_dims,
    precise_map_factor,
)

# ── 1. alpha101 语义映射 ──

_ALPHA101_MAP: dict[str, list[str]] = {}
_alpha_dims = [
    ["短线题材(Theme)", "进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)", "交易活跃(Activity)"],
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    ["交易活跃(Activity)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["短线题材(Theme)"],
    ["交易活跃(Activity)", "短线题材(Theme)"],
    ["交易活跃(Activity)"],
    ["进攻Alpha(Alpha)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)", "进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["交易活跃(Activity)"],
    ["进攻Alpha(Alpha)", "短线题材(Theme)"],
    ["短线题材(Theme)"],
    ["交易活跃(Activity)"],
    ["交易活跃(Activity)", "技术摆动(Oscillator)"],
    ["短线题材(Theme)"],
    ["进攻Alpha(Alpha)"],
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["技术摆动(Oscillator)", "进攻Alpha(Alpha)"],
    ["技术摆动(Oscillator)"],
    ["技术摆动(Oscillator)"],
    ["技术摆动(Oscillator)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)", "短线题材(Theme)"],
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    ["防御底仓(Defense)"],
    ["技术摆动(Oscillator)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["交易活跃(Activity)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)", "进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)", "防御底仓(Defense)"],
    ["交易活跃(Activity)"],
    ["技术摆动(Oscillator)"],
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["交易活跃(Activity)", "短线题材(Theme)"],
    ["技术摆动(Oscillator)"],
    ["交易活跃(Activity)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)", "短线题材(Theme)"],
]
for i, dims in enumerate(_alpha_dims, start=1):
    _ALPHA101_MAP[f"alpha_{i:03d}"] = dims

# ── 2. alpha191 前缀匹配 ──
_ALPHA191_PREFIX: dict[str, list[str]] = {
    "alpha191_alpha_": ["进攻Alpha(Alpha)"],
    "alpha191_beta_": ["防御底仓(Defense)"],
    "alpha191_": ["进攻Alpha(Alpha)"],
}

# ── 3. qlib alpha158 后缀匹配 ──
_QLIB_ALPHA158_SUFFIX: dict[str, list[str]] = {
    "RSQR": ["技术摆动(Oscillator)"],
    "KAMA": ["技术摆动(Oscillator)"],
    "MA": ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    "VMA": ["交易活跃(Activity)"],
    "WVMA": ["交易活跃(Activity)", "技术摆动(Oscillator)"],
    "MACD": ["技术摆动(Oscillator)"],
    "KDJ": ["技术摆动(Oscillator)"],
    "RSI": ["技术摆动(Oscillator)"],
}

# ── 4. Category → Dimension 默认映射 ──
_CATEGORY_DIM_MAP: dict[str, str] = {
    "defense": "防御底仓(Defense)",
    "alpha": "进攻Alpha(Alpha)",
    "smb": "小盘SMB(SMB)",
    "theme": "短线题材(Theme)",
    "growth": "成长性(Growth)",
    "leverage": "杠杆风险(Leverage)",
    "accounting": "会计质量(Accounting)",
    "activity": "交易活跃(Activity)",
    "oscillator": "技术摆动(Oscillator)",
    "liquidity": "流动性偿债(Liquidity)",
    "efficiency": "运营效率(Efficiency)",
    "cashflow": "现金流质量(CashFlow)",
    "analyst": "分析师预期(Analyst)",
    "momentum": "进攻Alpha(Alpha)",
    "quality": "防御底仓(Defense)",
    "volatility": "技术摆动(Oscillator)",
    "value": "防御底仓(Defense)",
    "size": "小盘SMB(SMB)",
    "style": "进攻Alpha(Alpha)",
    "technical": "技术摆动(Oscillator)",
}

# ── 5. 关键词匹配（降序优先级） ──
_KEYWORD_PRIORITY: list[tuple[str, list[str]]] = [
    ("PE|PB|PS|PCF|股息|分红|div_yield|payout|book_value|面值", ["防御底仓(Defense)"]),
    (
        "ROE|ROA|净利|毛利|营业|资产回报|资本回报|profit_margin",
        ["成长性(Growth)", "运营效率(Efficiency)"],
    ),
    ("流通市值|ln_cap|mid_cap|log_mkt_cap|总市值|market_value", ["小盘SMB(SMB)"]),
    ("换手率|turnover|volume|成交量|成交额|amount", ["交易活跃(Activity)"]),
    ("波动率|volatility|振幅|amplitude|波幅|price_range", ["技术摆动(Oscillator)"]),
    ("分析师|analyst|评级|预期|forecast|目标价|研报", ["分析师预期(Analyst)"]),
    ("北向|资金|主力|大户|money_flow|流入|流出|净买入", ["短线题材(Theme)"]),
    (
        "资产负债|杠杆|负债率|debt|liability|偿债",
        ["杠杆风险(Leverage)", "流动性偿债(Liquidity)"],
    ),
    ("营收|收入|revenue|sales|收入增长", ["成长性(Growth)"]),
    ("现金流|cash_flow|cashflow|经营现金流|自由现金流|fcf", ["现金流质量(CashFlow)"]),
    ("存货|应收|应付|周转|turnover_days", ["运营效率(Efficiency)"]),
    ("会计|审计|商誉|goodwill|减值|impairment", ["会计质量(Accounting)"]),
    ("alpha|Alpha", ["进攻Alpha(Alpha)"]),
    ("beta|Beta", ["防御底仓(Defense)"]),
    ("动量|momentum|Momentum|趋势|trend", ["进攻Alpha(Alpha)"]),
    ("反转|reversal|Reversal|均值回复", ["短线题材(Theme)"]),
    ("RSI|MACD|KDJ|BOLL|布林|威廉|WR|CCI", ["技术摆动(Oscillator)"]),
    (
        "流动性|liquidity|Liquidity|Amihud|非流动性|illiquidity",
        ["流动性偿债(Liquidity)"],
    ),
    ("现金流|cashflow|CashFlow", ["现金流质量(CashFlow)"]),
    ("成长|增长|Growth|growth|yoy|同比", ["成长性(Growth)"]),
    ("质量|quality|Quality|盈利质量|盈余质量", ["防御底仓(Defense)"]),
    ("SUE|surprise|预期差|超预期", ["分析师预期(Analyst)"]),
    ("涨停|跌停|limit|封板|炸板", ["短线题材(Theme)"]),
    ("龙虎榜|dragon|tiger|DT|block_trade|大宗", ["短线题材(Theme)"]),
    ("新闻|新闻|news|sentiment|情绪|情感", ["短线题材(Theme)"]),
    ("行业|industry|sector|板块", ["短线题材(Theme)"]),
]

# ── 6. 前缀 + 后缀默认映射 ──
_PREFIX_MAP: dict[str, list[str]] = {
    ref: ["技术摆动(Oscillator)"]
    for ref in [
        "KDJ_",
        "RSI_",
        "MACD_",
        "BOLL_",
        "WR_",
        "CCI_",
        "TRIX_",
        "VR_",
        "OBV_",
        "ARBR_",
        "CR_",
        "PSY_",
        "EMV_",
        "ROC_",
        "MTM_",
        "DMA_",
        "EXPMA_",
        "WILLR_",
    ]
}
_PREFIX_MAP.update({"MA_": ["防御底仓(Defense)", "技术摆动(Oscillator)"]})

_SUFFIX_SUB_MAP: dict[str, str] = {
    "adjclose": "防御底仓(Defense)",
    "close": "防御底仓(Defense)",
    "open": "防御底仓(Defense)",
    "high": "技术摆动(Oscillator)",
    "low": "技术摆动(Oscillator)",
    "volume": "交易活跃(Activity)",
    "amount": "交易活跃(Activity)",
    "vwap": "交易活跃(Activity)",
    "returns": "进攻Alpha(Alpha)",
    "return": "进攻Alpha(Alpha)",
    "ret": "进攻Alpha(Alpha)",
    "mom": "进攻Alpha(Alpha)",
    "vol": "技术摆动(Oscillator)",
    "maxdrawdown": "防御底仓(Defense)",
    "sharpe": "防御底仓(Defense)",
    "skew": "技术摆动(Oscillator)",
    "kurt": "技术摆动(Oscillator)",
    "autocorr": "技术摆动(Oscillator)",
    "beta": "防御底仓(Defense)",
    "corr": "技术摆动(Oscillator)",
    "cov": "技术摆动(Oscillator)",
    "rank": "进攻Alpha(Alpha)",
    "quantile": "进攻Alpha(Alpha)",
    "zscore": "技术摆动(Oscillator)",
    "norm": "技术摆动(Oscillator)",
    "std": "技术摆动(Oscillator)",
    "max": "技术摆动(Oscillator)",
    "min": "技术摆动(Oscillator)",
    "median": "防御底仓(Defense)",
    "mean": "防御底仓(Defense)",
    "sum": "交易活跃(Activity)",
    "cum": "进攻Alpha(Alpha)",
    "diff": "技术摆动(Oscillator)",
    "pct": "技术摆动(Oscillator)",
}


def classify_factor_to_dimensions(factor_name: str) -> list[str]:
    """将因子名映射到 1-2 个维度。"""
    name = factor_name.strip()
    name_lower = name.lower()

    # 1. alpha101 精确匹配
    if name_lower in _ALPHA101_MAP:
        return _ALPHA101_MAP[name_lower]

    # 2. alpha191 前缀匹配
    if name_lower.startswith("alpha191_"):
        for prefix, dims in _ALPHA191_PREFIX.items():
            if name_lower.startswith(prefix):
                return dims
        return ["进攻Alpha(Alpha)"]

    # 3. qlib alpha158 后缀匹配
    if "qlib_alpha158" in name_lower:
        for suffix, dims in sorted(
            _QLIB_ALPHA158_SUFFIX.items(), key=lambda x: -len(x[0])
        ):
            if name_lower.endswith(suffix.lower()):
                return dims
        return ["技术摆动(Oscillator)"]

    # 4. 精确前缀匹配
    for prefix, dims in sorted(_PREFIX_MAP.items(), key=lambda x: -len(x[0])):
        if name_lower.startswith(prefix.lower()):
            return dims

    # 5. 关键词匹配
    for pattern, dims in _KEYWORD_PRIORITY:
        import re

        if re.search(pattern, name, re.IGNORECASE):
            return dims

    # 6. 后缀子串匹配
    for suffix, dim in sorted(_SUFFIX_SUB_MAP.items(), key=lambda x: -len(x[0])):
        if name_lower.endswith(suffix.lower()):
            return [dim]

    # 7. 下划线分割子词匹配
    parts = re.split(r"[_\-]", name_lower)
    for part in parts:
        if part in _SUFFIX_SUB_MAP:
            return [_SUFFIX_SUB_MAP[part]]
        if part in _CATEGORY_DIM_MAP:
            return [_CATEGORY_DIM_MAP[part]]

    # 8. 后缀消歧（对数量相关关键词）
    suffixes_weight = {"value": 0, "growth": 0, "quality": 0, "momentum": 0}
    for p in parts:
        if p in suffixes_weight:
            suffixes_weight[p] += 1
    if sum(suffixes_weight.values()) > 0:
        top_key = max(suffixes_weight, key=suffixes_weight.__getitem__)
        if top_key == "value":
            return ["防御底仓(Defense)"]
        if top_key == "growth":
            return ["成长性(Growth)"]
        if top_key == "quality":
            return ["防御底仓(Defense)"]
        if top_key == "momentum":
            return ["进攻Alpha(Alpha)"]

    # 9. Fallback
    return ["进攻Alpha(Alpha)"]


def map_factor_to_dimensions(
    factor_name: str, category: str | None = None
) -> list[str]:
    """带 Category 信息的维度映射（比纯命名映射更准）。"""
    # 如果有 Category，先用 Category 映射
    if category:
        cat_lower = category.lower().replace(" ", "_")
        if cat_lower in _CATEGORY_DIM_MAP:
            return [_CATEGORY_DIM_MAP[cat_lower]]

    return classify_factor_to_dimensions(factor_name)


def batch_map(
    factor_names: list[str],
    categories: dict[str, str] | None = None,
    use_precise: bool = False,
) -> dict[str, list[str]]:
    """批量映射多个因子到维度。

    Args:
        factor_names: 因子名列表
        categories: Category 信息 (可选, 旧模式)
        use_precise: 如果 True, 使用白名单精确模式 (PRECISE_MAP)
            不在白名单的因子返回空列表 (丢弃)
            默认 False 保持向后兼容

    Returns:
        {factor_name: [dimension]} 或 {factor_name: []}(丢弃)
    """
    if use_precise:
        return batch_map_precise(factor_names)

    result: dict[str, list[str]] = {}
    for name in factor_names:
        cat = categories.get(name) if categories else None
        dims = map_factor_to_dimensions(name, cat)
        result[name] = dims
    return result
