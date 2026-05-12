"""Pre‑defined GA exploration seeds — one per investment theme.

Each seed is an ExploreConfig with a curated set of factor columns
narrow enough for the GA to converge quickly, but broad enough to
allow interesting combinations.
"""

from __future__ import annotations

from analysis_v2.mining.explore.config import ExploreConfig

# ── A: 价值树 (Valuation / Value) ──────────────────────────────

SEED_A1_VALUE = ExploreConfig(
    name="A1_value",
    description="低估值价值: 低PE×低PB×低PS — classic value effect",
    factors=[
        "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
        "book_to_price", "earnings_yield", "sales_to_price_ratio",
        "cash_flow_to_price_ratio", "dividend_yield_trailing",
        "market_cap", "circulating_market_cap",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

SEED_A2_DIVIDEND = ExploreConfig(
    name="A2_dividend",
    description="高股息+现金流: 股息率×现金流健康",
    factors=[
        "dividend_yield_trailing", "cash_flow_to_price_ratio",
        "cash_earnings_to_price_ratio", "cfo_to_ev",
        "net_operate_cash_flow_to_operate_income",
        "net_operate_cash_flow_to_total_liability",
        "debt_to_asset_ratio", "current_ratio", "quick_ratio",
        "ocf_to_revenue", "ocf_to_op_profit",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

SEED_A3_DEEP_VALUE = ExploreConfig(
    name="A3_deep_value",
    description="深度价值破净:  PB<1, 低负债, 高流动性",
    factors=[
        "pb_ratio", "book_to_price", "debt_to_asset_ratio",
        "long_term_debt_to_asset_ratio", "debt_to_equity_ratio",
        "current_ratio", "quick_ratio", "equity_ratio",
        "cash_to_current_liability", "market_cap",
        "roe", "net_profit_margin_pct",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

# ── B: 质量成长树 (Quality / Growth) ───────────────────────────

SEED_B1_QUALITY = ExploreConfig(
    name="B1_quality",
    description="高质量: 高ROE×高毛利×低杠杆",
    factors=[
        "roe", "roe_ttm", "roa_ttm", "roa_ebit_ttm",
        "roic_ttm", "quality_roic_ttm",
        "gross_profit_margin_pct", "net_profit_margin_pct",
        "profit_margin_ttm", "operating_profit_ratio",
        "debt_to_asset_ratio", "long_term_debt_to_asset_ratio",
        "equity_ratio", "asset_turnover_ttm",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

SEED_B2_GROWTH = ExploreConfig(
    name="B2_growth",
    description="成长动量: 营收×利润×资产增长",
    factors=[
        "inc_revenue_yoy", "inc_net_profit_yoy", "inc_op_profit_yoy",
        "revenue_growth", "earnings_growth", "sales_growth",
        "total_asset_growth_rate", "net_profit_growth_rate",
        "operating_profit_growth_rate", "total_profit_growth_rate",
        "np_parent_growth", "sgi",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

SEED_B3_MARGIN = ExploreConfig(
    name="B3_margin",
    description="护城河: 高毛利×高净利×稳定ROE",
    factors=[
        "gross_profit_margin_pct", "net_profit_margin_pct",
        "net_profit_margin_q", "profit_margin_ttm",
        "operating_profit_ratio", "gross_income_ratio",
        "roe", "roe_ttm", "roa_ttm",
        "debt_to_asset_ratio", "current_ratio",
        "operating_profit_to_operating_revenue",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

SEED_B4_CASHFLOW = ExploreConfig(
    name="B4_cashflow",
    description="现金流质量: 经营现金流×应收账款×周转率",
    factors=[
        "net_operate_cash_flow_ttm", "ocf_to_revenue",
        "ocf_to_op_profit", "cfo_to_ev",
        "cash_flow_to_price_ratio", "cash_earnings_to_price_ratio",
        "net_operate_cash_flow_to_operate_income",
        "net_operate_cash_flow_to_total_liability",
        "account_receivable_turnover", "inventory_turnover",
        "inventory_turnover_days", "asset_turnover_ttm",
        "operating_cycle", "fixed_assets_turnover_rate",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

# ── C: 小盘风格树 (Small‑Cap) ─────────────────────────────────

SEED_C1_SMALL_VALUE = ExploreConfig(
    name="C1_small_value",
    description="小市值价值: 市值×估值×盈利",
    factors=[
        "market_cap", "circulating_market_cap",
        "natural_log_of_market_cap", "non_linear_size",
        "pe_ratio", "pb_ratio", "ps_ratio",
        "book_to_price", "earnings_yield",
        "roe", "net_profit_margin_pct",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

SEED_C2_SMALL_GROWTH = ExploreConfig(
    name="C2_small_growth",
    description="小市值成长: 市值×增长率×ROE",
    factors=[
        "market_cap", "circulating_market_cap",
        "natural_log_of_market_cap",
        "inc_revenue_yoy", "inc_net_profit_yoy",
        "revenue_growth", "earnings_growth",
        "roe", "roe_ttm", "gross_profit_margin_pct",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

# ── D: 反转树 (Reversal / Contrarian) ──────────────────────────

SEED_D3_REVERSAL = ExploreConfig(
    name="D3_reversal",
    description="基本面强股价弱: 高增长×深跌幅",
    factors=[
        "inc_net_profit_yoy", "inc_revenue_yoy",
        "inc_op_profit_yoy", "roe_ttm",
        "momentum_20", "bias_20", "bias_60",
        "distance_to_high_20", "close_location_value",
        "max_drawdown_20", "reversal_10",
        "efficiency_ratio_20", "cumulative_range",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

# ── E: 技术趋势树 (Technical / Trend) ─────────────────────────

SEED_E1_MA_TREND = ExploreConfig(
    name="E1_ma_trend",
    description="均线趋势: MA组合×多空排列×价格位置",
    factors=[
        "ma_5", "ma_10", "ma_20", "ma_60", "ma_120",
        "ema_5", "ema_10", "ema_20", "ema_26", "ema_60",
        "bias_5", "bias_10", "bias_20", "bias_60",
        "close_location_value", "ma_multi_align",
        "signal_golden_cross", "signal_ma_cross",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

SEED_E3_BOLL_MACD = ExploreConfig(
    name="E3_boll_macd",
    description="布林+MACD: 布林轨×MACD×RSI×CCI",
    factors=[
        "boll", "boll_up", "boll_down",
        "boll_up_ratio", "boll_down_ratio", "boll_width",
        "macd", "macdc", "dif", "dea", "hist",
        "signal_boll_break", "signal_macd_cross",
        "signal_macd_diverg", "signal_ema_cross",
        "rsi_14", "rsi_20", "cci_20", "cci_15",
        "willr_14",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

# ── F: 资金筹码树 (Capital Flow) ─────────────────────────────

SEED_F1_SHAREHOLDER = ExploreConfig(
    name="F1_shareholder",
    description="筹码集中: 股东户数下降×资金流入×换手率",
    factors=[
        "shareholder_count_change",
        "raw_shareholder_num_shareholders",
        "north_flow_ratio", "north_net_inflow", "north_momentum",
        "money_flow_20",
        "volume_zscore_20",
        "turnover_rate", "share_turnover_monthly",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

# ── H: 复合策略树 (Hybrid) ─────────────────────────────────────

SEED_H1_GARP = ExploreConfig(
    name="H1_garp",
    description="GARP价值成长: 低估值×高增长×高ROE",
    factors=[
        "pe_ratio", "pb_ratio", "ps_ratio",
        "earnings_yield", "book_to_price",
        "inc_net_profit_yoy", "inc_revenue_yoy",
        "operating_profit_growth_rate",
        "roe", "roe_ttm", "gross_profit_margin_pct",
        "net_profit_margin_pct",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

SEED_H3_FUND_TECH = ExploreConfig(
    name="H3_fund_tech",
    description="基本面+技术面: ROE×均线×资金流",
    factors=[
        "roe", "roe_ttm", "net_profit_margin_pct",
        "gross_profit_margin_pct", "inc_net_profit_yoy",
        "ma_20", "ma_60", "bias_20",
        "close_location_value",
        "signal_golden_cross", "signal_ma_cross",
        "rsi_14", "cci_20",
        "volume_zscore_20", "money_flow_20",
    ],
    population_size=150, n_generations=35, max_depth=6, max_symbols=900,
)

# ── All seeds registry ──────────────────────────────────────────

# Ordered by investment theme (A → H)
ALL_SEEDS: list[ExploreConfig] = [
    # A - Value
    SEED_A1_VALUE,
    SEED_A2_DIVIDEND,
    SEED_A3_DEEP_VALUE,
    # B - Quality / Growth
    SEED_B1_QUALITY,
    SEED_B2_GROWTH,
    SEED_B3_MARGIN,
    SEED_B4_CASHFLOW,
    # C - Small Cap
    SEED_C1_SMALL_VALUE,
    SEED_C2_SMALL_GROWTH,
    # D - Reversal
    SEED_D3_REVERSAL,
    # E - Technical
    SEED_E1_MA_TREND,
    SEED_E3_BOLL_MACD,
    # F - Capital Flow
    SEED_F1_SHAREHOLDER,
    # H - Hybrid
    SEED_H1_GARP,
    SEED_H3_FUND_TECH,
]

SEED_LOOKUP = {cfg.name.lower(): cfg for cfg in ALL_SEEDS}


def get_seed(name: str) -> ExploreConfig | None:
    """Look up a seed by name (case‑insensitive, prefix match fallback)."""
    key = name.lower().replace("-", "_").replace(" ", "_")
    if key in SEED_LOOKUP:
        return SEED_LOOKUP[key]
    # Prefix match fallback: "a1" → "a1_value"
    for cfg_key in SEED_LOOKUP:
        if cfg_key.startswith(key):
            return SEED_LOOKUP[cfg_key]
    return None


def list_seeds() -> None:
    """Print all available seeds."""
    print(f"{'Seed Name':30s} {'Description':55s} {'Factors':>7s}")
    print("=" * 95)
    for cfg in ALL_SEEDS:
        n = len(cfg.factors) if cfg.factors else 0
        desc = (cfg.description or "")[:53]
        print(f"{cfg.name:30s} {desc:55s} {n:>6d}")
