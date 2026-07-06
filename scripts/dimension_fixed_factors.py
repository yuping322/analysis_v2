"""
固定因子列表 — 替代 keyword matching。
每个维度手工选择 5-15 个代理因子。

注意：consolidated_merged 格式中，2017-2023 年只有财务因子（~35列），
2024 年起才有技术指标（bbic, boll_*, atr_*, bias_* 等），
2026 年有 1011+ 个非 raw_* 因子（包括 Alpha101）。
因此因子选择需按年份：

- 固定因子（所有年份通用的基础因子）：基于 2017 就存在的列
- 增强因子（2024+ 使用的因子）：基于 2024 新增的列
"""

# ——— 在所有年份（2017-2026）都存在的因子 ———
# 这些是 pre-2024 就有的 35 个非 raw_* 因子
CORE_FACTORS = [
    "adm_exp_ratio",       # 管理费用率
    "altman_z",            # Z-score（破产风险）
    "aqi",                 # 应计质量
    "cash_to_current_liability", # 现金流动负债比
    "delta_caturn",        # 应收账款周转率变化
    "delta_margin",        # 利润率变化
    "delta_turn",          # 周转率变化
    "depi",                # 折旧指数
    "eq_offser",           # 股本发行
    "f_score",             # Piotroski F 分数
    "fix_ratio",           # 固定资产比率
    "growth",              # 增长率
    "growth_composite_score", # 综合成长分数
    "m_score",             # Beneish M 分数
    "market_leverage",     # 市场杠杆
    "moneycap_assets",     # 货币资金/总资产
    "net_asset_growth_rate", # 净资产增长率
    "ocfp",                # 经营现金流/价格
    "price_no_fq",         # 不复权价格
    "roa1",                # ROA1
    "roa2",                # ROA2
    "safexp_operrev",      # 安全支出/营业收入
    "sue",                 # 标准化意外收益
    "tata",                # 总应计/总资产
    "yoy_bps",             # 每股净资产同比
    "yoy_eps",             # 每股收益同比
    "yoy_np_q",            # 净利润同比（季度）
    "yoy_ocfps",           # 每股经营现金流同比
    "yoy_ocfps_q",         # 每股经营现金流同比（季度）
    "yoy_op_q",            # 营业利润同比（季度）
    "yoy_or_q",            # 营业收入同比（季度）
    "yoy_orps",            # 每股营业收入同比
    "yoy_orps_q",          # 每股营业收入同比（季度）
    "yoy_roe",             # ROE 同比
    "yoy_tot_equity",      # 总权益同比
]

# ——— 2024+ 才有的增强因子 ———
ENHANCED_FACTORS_2024 = [
    "bbic",                # 布林带 IC
    "boll_down",           # 布林带下轨
    "boll_up",             # 布林带上轨
    "boll_width",          # 布林带宽度
    "atr_14",              # ATR 14
    "atr_6",               # ATR 6
    "amount_ratio",        # 成交额比率
    "corr_c10_amt20",      # 成交额相关系数
    "corr_c10_turn20",     # 换手率相关系数
    "val_pb_amt_corr",     # PB-成交额相关系数
    "xa_qvix500_mom10_amt_corr", # 动量-成交额相关
    "llr_low_corr_amt",    # 最低价-成交额相关
    "liquidity_amihud",    # Amihud 非流动性
    "defense_accrual_proxy",
    "defense_price_stability",
    "defense_profitability",
    "defense_quality_raw",
    "dim_quality",
    "flow_net_mom_20",     # 资金流向动量
    "log_return_1",        # 对数收益
    "price_1m",            # 1个月价格
    "rank_1m",             # 1个月排名
    "reversal_2y",         # 2年反转
    "v34a_simple",         # 波动率因子
    "close_max_div_min_1m", # 月度振幅
    "val_pb_corr_only",    # PB 相关系数
]

# ——— 维度 → 因子映射 ——
# key: dimension name, value: list of (factor_name, category)
# category: "core" = 所有年份可用, "enhanced" = 2024+ 可用

DIMENSION_FACTORS: dict[str, list[tuple[str, str]]] = {
    "防御底仓(Defense)": [
        # 核心：估值、质量、稳定性
        ("market_leverage", "core"),
        ("altman_z", "core"),
        ("fix_ratio", "core"),
        ("f_score", "core"),
        ("growth_composite_score", "core"),
        ("ocfp", "core"),
        # 增强
        ("bbic", "enhanced"),
        ("defense_accrual_proxy", "enhanced"),
        ("defense_price_stability", "enhanced"),
        ("defense_profitability", "enhanced"),
        ("defense_quality_raw", "enhanced"),
        ("dim_quality", "enhanced"),
    ],
    "进攻Alpha(Alpha)": [
        ("price_no_fq", "core"),
        ("sue", "core"),
        ("growth_composite_score", "core"),
        # 增强
        ("log_return_1", "enhanced"),
        ("price_1m", "enhanced"),
        ("rank_1m", "enhanced"),
        ("reversal_2y", "enhanced"),
        ("flow_net_mom_20", "enhanced"),
        ("close_max_div_min_1m", "enhanced"),
    ],
    "小盘SMB(SMB)": [
        ("yoy_bps", "core"),
        ("net_asset_growth_rate", "core"),
    ],
    "短线题材(Theme)": [
        ("growth", "core"),
        # 增强
        ("corr_c10_amt20", "enhanced"),
        ("corr_c10_turn20", "enhanced"),
        ("val_pb_amt_corr", "enhanced"),
        ("xa_qvix500_mom10_amt_corr", "enhanced"),
        ("llr_low_corr_amt", "enhanced"),
        ("flow_net_mom_20", "enhanced"),
        ("val_pb_corr_only", "enhanced"),
    ],
    "成长性(Growth)": [
        ("growth", "core"),
        ("growth_composite_score", "core"),
        ("net_asset_growth_rate", "core"),
        ("sue", "core"),
        ("yoy_eps", "core"),
        ("yoy_np_q", "core"),
        ("yoy_ocfps", "core"),
        ("yoy_roe", "core"),
        ("yoy_orps", "core"),
        ("yoy_bps", "core"),
    ],
    "杠杆风险(Leverage)": [
        ("market_leverage", "core"),
        ("fix_ratio", "core"),
        ("moneycap_assets", "core"),
        ("cash_to_current_liability", "core"),
    ],
    "会计质量(Accounting)": [
        ("adm_exp_ratio", "core"),
        ("aqi", "core"),
        ("depi", "core"),
        ("eq_offser", "core"),
        ("tata", "core"),
        ("f_score", "core"),
        ("m_score", "core"),
        ("safexp_operrev", "core"),
        ("altman_z", "core"),
        ("dim_quality", "enhanced"),
        ("defense_accrual_proxy", "enhanced"),
    ],
    "交易活跃(Activity)": [
        # 增强（2017-2023 年这个维度无可用因子）
        ("amount_ratio", "enhanced"),
        ("liquidity_amihud", "enhanced"),
        ("corr_c10_amt20", "enhanced"),
        ("corr_c10_turn20", "enhanced"),
        ("log_return_1", "enhanced"),
    ],
    "技术摆动(Oscillator)": [
        # 全部增强（2017-2023 年无可用因子）
        ("bbic", "enhanced"),
        ("boll_down", "enhanced"),
        ("boll_up", "enhanced"),
        ("boll_width", "enhanced"),
        ("log_return_1", "enhanced"),
        ("price_1m", "enhanced"),
        ("rank_1m", "enhanced"),
    ],
    "流动性偿债(Liquidity)": [
        ("cash_to_current_liability", "core"),
        ("market_leverage", "core"),
        ("fix_ratio", "core"),
        ("moneycap_assets", "core"),
        # 增强
        ("liquidity_amihud", "enhanced"),
        ("amount_ratio", "enhanced"),
    ],
    "运营效率(Efficiency)": [
        ("delta_turn", "core"),
        ("delta_caturn", "core"),
        ("delta_margin", "core"),
        ("growth_composite_score", "core"),
        ("net_asset_growth_rate", "core"),
        ("yoy_orps", "core"),
        ("yoy_bps", "core"),
    ],
    "现金流质量(CashFlow)": [
        ("ocfp", "core"),
        ("yoy_ocfps", "core"),
        ("yoy_ocfps_q", "core"),
        ("cash_to_current_liability", "core"),
        ("fix_ratio", "core"),
        ("altman_z", "core"),
    ],
    "分析师预期(Analyst)": [
        ("yoy_eps", "core"),
        ("yoy_orps", "core"),
        ("growth_composite_score", "core"),
        ("sue", "core"),
    ],
}

DIMENSION_NAMES: dict[str, str] = {d: d for d in DIMENSION_FACTORS}

DIMENSIONS = list(DIMENSION_FACTORS.keys())


def get_factors_for_year(dim: str, year: int, avail_cols: list[str]) -> list[str]:
    """根据年份获取某维度可用的因子列表。"""
    from_year = DIMENSION_FACTORS.get(dim, [])
    result = []
    for factor, category in from_year:
        # 增强因子仅在 2024+ 可用
        if category == "enhanced" and year < 2024:
            continue
        if factor in avail_cols:
            result.append(factor)
    return result
