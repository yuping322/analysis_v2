# 15 维度体系的中心化定义，集中维护分类规则与 dim_ 反查工具。
#
# 职责：
# 1. 15 维度元数据（DIMENSION_DEFS）
# 2. 因子名前缀分类规则（PREFIX_RULES）— 顺序与文档
#    docs/portfolio-dimensions-design.md 第 71-89 行的清单 1-17 项严格一致
# 3. dim_<dim>_<factor> 复合别名反查工具（build/parse/get_factors_by_dim）
#
# PREFIX_RULES 顺序说明：
# - 序号 1-17 对应文档清单中的优先级（数字越小越早匹配）
# - 关键避让点：volatility_ 早于 vol_ma_/vol_ratio_，dividend_ 单独走规则 3
# - ``liquidity_`` 放最前避免被 vol_ 误抓

from __future__ import annotations

from typing import Final, NamedTuple

# ---------------------------------------------------------------------------
# 15 维度元数据
# ---------------------------------------------------------------------------


class DimensionDef(NamedTuple):
    name: str
    display_name: str
    description: str
    order: int
    is_v3_new: bool
    enabled: bool


DIMENSION_DEFS: Final[tuple[DimensionDef, ...]] = (
    DimensionDef("defense", "防御", "好公司+便宜+稳定，质量+价值+低波", 1, False, True),
    DimensionDef(
        "alpha", "进攻", "动量+行业动量+信息不对称+机构+分析师", 2, False, True
    ),
    DimensionDef("theme", "题材", "散户情绪+涨跌停+连板", 3, False, True),
    DimensionDef("smb", "小盘", "市值对数（成熟维度）", 4, False, True),
    DimensionDef(
        "volume_price", "量价", "价格-成交量关系（vwap/cmf/obv/mfi）", 5, False, True
    ),
    DimensionDef(
        "volatility_risk",
        "波动风险",
        "收益波动+Sharpe+Kurtosis+Skew+ATR",
        6,
        False,
        True,
    ),
    DimensionDef("pattern", "形态", "K线 body/shadow/位置", 7, False, True),
    DimensionDef("trend", "趋势", "趋势强度（efficiency/dist/bias）", 8, False, True),
    DimensionDef(
        "volume", "量能", "量/额 数量（vol_ma/dvol/amount_ma）", 9, False, True
    ),
    DimensionDef(
        "technical",
        "技术",
        "基础技术指标（MA/MACD/KDJ/RSI/Bollinger）",
        10,
        False,
        True,
    ),
    DimensionDef("style", "风格", "PE/EP 估值", 11, False, True),
    DimensionDef(
        "dividend", "分红", "分红派现（dv_ttm 100% NaN，数据源阻塞）", 12, False, False
    ),
    DimensionDef(
        "liquidity", "流动性", "换手率+Amihud（与 Volume 区分）", 13, True, True
    ),
    DimensionDef("macro", "宏观", "利率+流动性+通胀 beta", 14, True, True),
    DimensionDef(
        "sector", "行业轮动", "行业轮动强度+分散度+breadth+HHI", 15, True, True
    ),
    DimensionDef("flow", "资金流", "资金净流入+散户vs机构", 16, True, True),
)


DIMENSION_NAMES: Final[tuple[str, ...]] = tuple(d.name for d in DIMENSION_DEFS)
DIMENSION_BY_NAME: Final[dict[str, DimensionDef]] = {d.name: d for d in DIMENSION_DEFS}


# ---------------------------------------------------------------------------
# 15+1 条前缀分类规则
# ---------------------------------------------------------------------------
# 规则顺序与文档清单 1-17 项严格一致。tuple 形式为 (pattern, dim_name)：
#   - pattern 是 str  → name == pattern
#   - pattern 是 tuple → name.startswith(pattern)
# 顺序敏感：必须先匹配谁就先放谁。

PREFIX_RULES: Final[tuple[tuple, ...]] = (
    # 1. Liquidity v3 — 防 vol_ 误抓，放最前
    (("liquidity_", "turnover_", "amihud_", "illiq_"), "liquidity"),
    # 2. Defense — 不含 dividend_，dividend_ 由规则 3 处理
    (("defense_", "value_"), "defense"),
    # 3. Dividend v3 — drill out of Defense
    (("dividend_payable", "dividend_yield", "dividend_"), "dividend"),
    # 4. Alpha
    (
        (
            "momentum_",
            "mom_",
            "vpin_",
            "block_",
            "dt_",
            "return_",
            "log_return_",
            "roc_",
        ),
        "alpha",
    ),
    ("trix", "alpha"),
    # 5. Theme
    (("sent_", "limit_"), "theme"),
    # 6. SMB
    ("size", "smb"),
    # 7. VolumePrice
    (("vwap", "corr_cv", "cmf_", "obv", "mf_net", "mfi_"), "volume_price"),
    # 8. VolatilityRisk — volatility_ 早于 vol_ma_/vol_ratio_ 避让
    (("volatility_", "sharpe_", "kurt_", "skew_", "atr_"), "volatility_risk"),
    ("vol_20", "volatility_risk"),
    # 9. Pattern
    (
        ("body", "body_ratio", "upper_shadow", "lower_shadow", "close_location"),
        "pattern",
    ),
    # 10. Trend
    (
        ("efficiency_ratio_", "dist_high_", "dist_low_", "ma20_bias", "bias_"),
        "trend",
    ),
    # 11. Volume
    (
        (
            "vol_ma_",
            "vma_",
            "dvol_",
            "amount_ma_",
            "volume_ratio",
            "amount_ratio",
            "vol_ratio_",
        ),
        "volume",
    ),
    # 12. Technical
    (
        (
            "ma_",
            "ema_",
            "boll_",
            "macd_",
            "kdj_",
            "rsi_",
            "williams_",
            "cci_",
            "aroon_",
        ),
        "technical",
    ),
    # 13. Style
    (("pe_", "ep"), "style"),
    # 14. Macro v3
    (("macro_", "shibor_", "bond_", "spread_", "agg_corr_"), "macro"),
    # 15. Sector v3
    (("sector_", "industry_", "rotation_", "mom_spread_"), "sector"),
    # 16. Flow v3
    (("flow_", "fund_", "north_", "money_flow_"), "flow"),
    # 17. Other (fallback)
    ((), "other"),
)


# ---------------------------------------------------------------------------
# 核心 API
# ---------------------------------------------------------------------------


def _matches(name: str, pattern) -> bool:
    """单规则匹配：str → 精确等于；tuple → startswith 任意一个。"""
    if isinstance(pattern, str):
        return name == pattern
    return name.startswith(pattern)


def categorize_factor(name: str) -> str:
    """因子名 → 维度名。按 PREFIX_RULES 顺序匹配，未命中返回 ``"other"``。

    与 evaluate_defense_alpha_theme.py 原内联 ``categorize()`` 行为等价，
    仅位置外移以集中维护。
    """
    for pattern, dim_name in PREFIX_RULES:
        if _matches(name, pattern):
            return dim_name
    return "other"


# ---------------------------------------------------------------------------
# dim_<dim>_<factor> 反查工具
# ---------------------------------------------------------------------------

DIM_ALIAS_PREFIX: Final[str] = "dim_"


def build_dim_alias(dim_name: str, factor_name: str) -> str:
    """构造 ``dim_<dim>_<factor>`` 复合别名。

    示例
    ----
    >>> build_dim_alias("alpha", "momentum_20")
    'dim_alpha_momentum_20'
    """
    return f"{DIM_ALIAS_PREFIX}{dim_name}_{factor_name}"


def parse_dim_alias(alias: str) -> tuple[str, str] | None:
    """反查 ``dim_<dim>_<factor>`` → ``(dim_name, factor_name)``。

    支持 factor_name 含下划线：从 ``dim_`` 后切片到 ``dim_name`` 长度，
    剩余部分即为 factor_name。

    返回 ``None`` 表示 alias 不是 dim_ 复合格式。

    示例
    ----
    >>> parse_dim_alias("dim_alpha_momentum_20")
    ('alpha', 'momentum_20')
    >>> parse_dim_alias("dim_alpha_industry_relative_momentum_20")
    ('alpha', 'industry_relative_momentum_20')
    >>> parse_dim_alias("momentum_20") is None
    True
    """
    if not alias.startswith(DIM_ALIAS_PREFIX):
        return None
    body = alias[len(DIM_ALIAS_PREFIX) :]
    for dim_name in DIMENSION_NAMES:
        prefix = f"{dim_name}_"
        if body.startswith(prefix):
            return dim_name, body[len(prefix) :]
    return None


def get_factors_by_dim(dim_name: str) -> tuple:
    """从 ALL_DIMENSIONS[dim_name] 取子因子列表（带 dim_alias 派生）。

    延迟导入 dimensions 以避免循环依赖。
    """
    from .dimensions import ALL_DIMENSIONS

    dim = ALL_DIMENSIONS.get(dim_name)
    if dim is None:
        return ()
    return tuple(dim.sub_factors)


__all__ = [
    "DIMENSION_BY_NAME",
    "DIMENSION_DEFS",
    "DIMENSION_NAMES",
    "DIM_ALIAS_PREFIX",
    "PREFIX_RULES",
    "build_dim_alias",
    "categorize_factor",
    "get_factors_by_dim",
    "parse_dim_alias",
]
