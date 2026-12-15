"""
因子加载模块 — 从 Parquet 缓存加载因子，按维度映射分组。

核心 API:
- load_dimensions(): 加载指定维度列表的所有因子面板
- get_preset(): 获取预设维度列表
- match_available_factors(): 匹配实际可用的因子列

与 fast_batch_evaluator._load_cached_factors 复用相同的 Parquet 扫描逻辑，
但返回 dict[dimension, dict[factor_name, DataFrame]] 格式。
"""

from __future__ import annotations

import glob
import hashlib
import logging
import time
from pathlib import Path

# ── Factor fallback from market_data ──
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── 维度→因子映射表（基准定义，使用实际缓存的列名）──
# 每个维度包含:
#   factors: 因子名列表（或前缀匹配模式）
#   invert: 需要反向的因子名（值越高越差，如波动率）
#   min_factors: 维度有效所需的最低因子数
DIMENSION_FACTOR_MAP: dict[str, dict[str, Any]] = {
    # ═══ 4 核心维度 ═══
    "Defense": {
        # Quality 因子（ACCRUAL, retained_earnings, peg_ratio）不在缓存中
        # Dividend 稳定性（dividend_consistency_3y）不在缓存中
        # 25-champions 增强: 新增 atr_6 (#23 短期波动率簇代表, 296 成员)
        "factors": [
            # Value — 估值便宜（生产级 5500+ stocks）
            "pb_ratio",
            "pe_ratio",
            "ps_ratio",
            "dividend_yield_ratio",
            "close_max_div_min_1m",
            # LowVol — 低波动（生产级 5500+ stocks）
            "volatility_20",
            "volatility_60",
            "downside_risk",
            "var_95_20",
            "max_drawdown_20",
            # 25-champions: ATR 短期波动率族代表 (#23)
            "atr_6",
        ],
        "invert": [
            "volatility_20",
            "volatility_60",
            "downside_risk",
            "var_95_20",
            "max_drawdown_20",
            "atr_6",
        ],
        "min_factors": 3,
    },
    "Alpha": {
        # momentum / mom_1y 在生产文件中有列名但 0 notna（数据流水线未填充）
        # price_1y / vpin_20 不可用。机构行为/分析师预期/聪明钱因子未接入。
        # 当前 Alpha 为纯价格动量维度
        "factors": [
            # 价格动量（生产级 4300+ stocks）
            "price_1m",
            "price_3m",
            "plrc_6",
            "plrc_12",
            "plrc_24",
            "bbic",
            "bull_power",
        ],
        "invert": [],
        "min_factors": 3,
    },
    "SMB": {
        # 25-champions: raw_valuation_market_cap_lag0 计划新增但未单独注册, 暂不加入
        # 保留原有 3 个 SMB 因子 (natural_log_of_market_cap, non_linear_size, cube_of_size)
        "factors": [
            "natural_log_of_market_cap",
            "non_linear_size",
            "cube_of_size",
        ],
        "invert": ["natural_log_of_market_cap", "non_linear_size", "cube_of_size"],
        "min_factors": 1,
    },
    "Theme": {
        # obv_slope（109 notna）和 vmacd（7 notna）覆盖过低，移除
        # 25-champions 增强: 新增 corr_close_turnover (#2 singleton, 量价共振强度)
        "factors": [
            # 情绪指标（生产级 4300+ stocks）
            "ar",
            "br",
            "psy",
            "vr",
            # 资金博弈（生产级 5500+ stocks）
            "cmf_20",
            "force_index",
            "money_flow_20",
            "wvad",
            "mawvad",
            "volume_ratio_20",
            # K线形态（生产级 5500+ stocks）
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_location_value",
            # 25-champions: 量价共振 singleton (#2, IC=+0.120, IR=+2.087)
            "corr_close_turnover",
        ],
        "invert": [],
        "min_factors": 3,
    },
    # ═══ 扩展维度（8D/15D 补充） ═══
    "CashFlow": {
        "factors": [
            "cash_flow_to_price_ratio",
            "cfp",
            "ocfp",
            "cash_and_equivalents_per_share",
            "cash_to_current_liability",
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Leverage": {
        "factors": [
            "debt_asset_ratio",
            "debt_to_equity_ratio",
            "leverage",
            "market_leverage",
            "current_ratio",
            "quick_ratio",
            "long_term_debt_ratio",
        ],
        "invert": [
            "debt_asset_ratio",
            "debt_to_equity_ratio",
            "leverage",
            "market_leverage",
            "long_term_debt_ratio",
        ],
        "min_factors": 1,
    },
    "Efficiency": {
        # NOTE: batch 落盘时把因子列名小写化, 所以这里要用小写
        "factors": [
            "turnover_ratio",
            "capitalization",
            "operating_assets",
            "safexp_operrev",
            "delta_turn",  # registered as DELTA_TURN, persisted as delta_turn
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Liquidity": {
        # Amihud illiquidity + turnover + market-adjusted liquidity
        "factors": [
            "liquidity_amihud",
            "liquidity_barra",
            "liquidity",
            "turnover_mean_1m",
            "corr_close_turnover",
            "dlta_liquid",  # registered as DLTA_LIQUID, persisted as dlta_liquid
            "average_share_turnover_quarterly",
        ],
        "invert": ["liquidity_amihud"],
        "min_factors": 1,
    },
    "VolumePrice": {
        "factors": [
            "close_open_ratio",
            "high_low_ratio",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "VolatilityRisk": {
        # 25-champions 增强: 加 atr_6 (#23 cluster 296 代表) + vol_10 (#18 短窗口) + gs_average_drawdown (#17 风险补偿)
        "factors": [
            "volatility_20",
            "var_95_20",
            "max_drawdown_20",
            # 25-champions 风险溢价反向族代表
            "atr_6",
            "vol_10",
            "gs_average_drawdown",
        ],
        "invert": [
            "volatility_20",
            "var_95_20",
            "max_drawdown_20",
            "atr_6",
            "vol_10",
            "gs_average_drawdown",
        ],
        "min_factors": 2,
    },
    "Trend": {
        # 25-champions 增强: 加 talib_adx_14 (#21) + talib_dx_21 (#14) 趋势强度两族代表
        "factors": [
            "momentum",
            "mom_1y",
            "price_1m",
            "price_3m",
            "plrc_6",
            "plrc_12",
            "plrc_24",
            "bbic",
            "bull_power",
            "relative_strength",
            "cumulative_range",
            "gs_ret_std_20",
            # 25-champions 趋势强度族
            "talib_ADX_14",  # persisted as uppercase per talib naming
            "talib_DX_21",
        ],
        "invert": [],
        "min_factors": 3,
    },
    "Pattern": {
        "factors": [
            "close_open_ratio",
            "high_low_ratio",
            "close_location_value",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "Dividend": {
        "factors": [
            "dividend_yield_ratio",
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Growth": {
        "factors": [
            "yoy_or_q",
            "yoy_op_q",
            "yoy_np_q",
            "yoy_eps",
            "yoy_roe",
            "total_asset_growth_rate",
            "net_asset_growth_rate",
            "yoy_total_assets",
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Macro": {
        "factors": [],  # 无宏观因子可用（CPI/PPI/GDP 未接入）
        "invert": [],
        "min_factors": 0,
    },
    "Sector": {
        # NOTE: 申万一级行业, 28 个英文 key (factors_industry.parquet 实际列名)
        # 已通过 factor-batch --categories industry 跑通
        "factors": [
            "agriculture_forestry_fishery",  # 农林牧渔
            "mining",  # 采掘
            "chemical",  # 化工
            "steel",  # 钢铁
            "nonferrous_metals",  # 有色金属
            "electronics",  # 电子
            "automobile",  # 汽车
            "household_appliances",  # 家用电器
            "food_beverage",  # 食品饮料
            "textile_apparel",  # 纺织服装
            "light_manufacturing",  # 轻工制造
            "building_materials",  # 建筑材料
            "building_decoration",  # 建筑装饰
            "power_equipment",  # 电力设备
            "machinery",  # 机械设备
            "national_defense",  # 国防军工
            "computer",  # 计算机
            "media",  # 传媒
            "communications",  # 通信
            "banking",  # 银行
            "nonbank_finance",  # 非银金融
            "real_estate",  # 房地产
            "utilities",  # 公用事业
            "transportation",  # 交通运输
            "retail_trade",  # 商业贸易
            "pharmaceutical_biotech",  # 医药生物
            "social_services",  # 社会服务
            "environmental_protection",  # 环保
        ],
        "invert": [],
        "min_factors": 5,
    },
    "Flow": {
        # 25-champions 增强: 加 6 个成交量放量反转族代表
        #   - amt_1m_3m    (#5  1月/3月成交量比, IC=-0.077 IR=-1.846)
        #   - davol_5     (#12 5日量比, IC=-0.045)
        #   - davol_20    (#15 20日量比, IC=-0.033)
        #   - volume_zscore_20 (#13 量异常 z-score, IC=-0.037)
        #   - tvstd_6     (#16 6日成交量标准差, IC=-0.052, cluster 131 成员代表)
        #   - vema_26     (#20 26日成交量 EMA, IC=-0.047)
        #   - ln_volume_mean_1m (#8 对数成交量反向, IC=-0.070 IR=-1.502)
        "factors": [
            "force_index",
            "money_flow_20",
            "cmf_20",
            "mawvad",
            "wvad",
            "volume_ratio_20",
            # 25-champions 成交量族代表 (全部高值→跑输, 进 invert)
            "amt_1m_3m",
            "davol_5",
            "davol_20",
            "volume_zscore_20",
            "tvstd_6",
            "vema_26",
            "ln_volume_mean_1m",
        ],
        "invert": [
            "amt_1m_3m",
            "davol_5",
            "davol_20",
            "volume_zscore_20",
            "tvstd_6",
            "vema_26",
            "ln_volume_mean_1m",
        ],
        "min_factors": 2,
    },
    # ═══ 25-champions 新增维度（宏观经济 + 短期反转 + BAB，三族真空补缺） ═══
    "MacroLink": {
        # 25-champions §3.1: gold_ts_momentum (#1) + shibor_ts_momentum (#6) 两 singleton 强效宏观信号
        #   - gold_ts_momentum    IC=-0.121 IR=-3.197 (singleton, 25 报告 IR 最强)
        #   - shibor_ts_momentum  IC=-0.087 IR=-1.701 (singleton)
        # 经济先验: 黄金/SHIBOR 上行 → 避险情绪/流动性收紧 → A 股跑输
        # 高值→跑输, 进 invert 让"高值=好"统一语义, ReversalShort / BetaRisk 同理
        "factors": [
            "gold_ts_momentum",
            "shibor_ts_momentum",
        ],
        "invert": ["gold_ts_momentum", "shibor_ts_momentum"],
        "min_factors": 1,
    },
    "ReversalShort": {
        # 25-champions §3.2/#4: A 股短期反转族, 与 Alpha 动量互斥
        #   - reverse_1m         IC=-0.061 IR=-1.161 (cluster 6, 短期反转 JT1993)
        #   - return_max_1m      IC=-0.070 IR=-1.537 (cluster 27, 涨幅极值反转)
        #   - clo_5d_60d         IC=-0.081 IR=-2.097 (cluster 62, 5/60 日均线对比)
        #   - distance_to_low_20 IC=-0.034 IR=-0.213 (cluster 29, bias/dis 族代表)
        "factors": [
            "reverse_1m",
            "return_max_1m",
            "clo_5d_60d",
            "distance_to_low_20",
        ],
        "invert": ["reverse_1m", "return_max_1m", "clo_5d_60d", "distance_to_low_20"],
        "min_factors": 1,
    },
    "BetaRisk": {
        # 25-champions §3.1 #9: BAB 低 beta 异常 (Frazzini-Pedersen 2014)
        #   - beta_raw_extra    IC=-0.085 IR=-1.338 (cluster 13, coverage 91%)
        # 高 beta → 跑输 (CAPM 反例), 高值进 invert
        "factors": [
            "beta_raw_extra",
        ],
        "invert": ["beta_raw_extra"],
        "min_factors": 1,
    },
    # ── 新增空维度（用于 18d 预设完整性） ──
    "Analyst": {
        "comment": "分析师预期数据未接入，18d预设占位",
        "factors": [],
        "invert": [],
        "min_factors": 0,
    },
}

# ── 预设维度集 ──
PRESETS: dict[str, list[str]] = {
    "4d": ["Defense", "Alpha", "SMB", "Theme"],
    "8d": [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "VolumePrice",
        "VolatilityRisk",
        "Pattern",
        "Flow",
    ],
    "15d": [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "VolumePrice",
        "VolatilityRisk",
        "Pattern",
        "Flow",
        "Dividend",
        "Sector",
        "CashFlow",
        "Leverage",
        "Efficiency",
        "Trend",
        "Growth",
    ],
    "18d": [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "VolumePrice",
        "VolatilityRisk",
        "Pattern",
        "Flow",
        "Dividend",
        "Sector",
        "CashFlow",
        "Leverage",
        "Efficiency",
        "Growth",
        "Trend",
        "Liquidity",
        "Macro",
        "Analyst",
        # 25-champions 新增 3 维度 (决策 II: 直接扩 18d)
        "MacroLink",
        "ReversalShort",
        "BetaRisk",
    ],
    "all": [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "VolumePrice",
        "VolatilityRisk",
        "Pattern",
        "Flow",
        "Dividend",
        "Sector",
        "CashFlow",
        "Leverage",
        "Efficiency",
        "Growth",
        "Trend",
        "Liquidity",
        "Macro",
        "Analyst",
        # 25-champions 新增 3 维度
        "MacroLink",
        "ReversalShort",
        "BetaRisk",
    ],
    "active": [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "VolumePrice",
        "VolatilityRisk",
        "Pattern",
        "Flow",
        "Dividend",
        "Sector",
        "CashFlow",
        "Leverage",
        "Efficiency",
        "Growth",
        "Trend",
        "Liquidity",
        # 25-champions 新增 3 维度 (active 默认全收, 实际能否跑看 cache 检测)
        "MacroLink",
        "ReversalShort",
        "BetaRisk",
    ],
}


def get_preset(name: str = "4d") -> list[str]:
    """获取预设维度列表。"""
    name = name.lower()
    if name not in PRESETS:
        valid = ", ".join(PRESETS.keys())
        raise ValueError(f"Unknown preset '{name}'. Valid: {valid}")
    return list(PRESETS[name])


def list_available_presets() -> dict[str, list[str]]:
    """列出所有可用的预设维度集。"""
    return {k: list(v) for k, v in PRESETS.items()}


# ── 核心加载逻辑 ──


def _find_factor_files(
    cache_dir: str = "data_cache",
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[Path]:
    """扫描 Parquet 因子缓存，返回符合条件的文件路径列表。"""
    base = Path(cache_dir) / "factors"
    if not base.exists():
        logger.warning("Factor cache not found at %s", base)
        return []

    # FactorCache.list_available_with_dates 不返回文件路径，故此处仍用 glob 收集
    # allowlisted: legacy 多源因子文件发现（cache.list_available 只暴露 factor name + 时间区间）
    patterns = ["**/factors.parquet", "**/factors_*.parquet"]
    all_fp: list[str] = []
    for pat in patterns:
        all_fp.extend(glob.glob(str(base / pat), recursive=True))

    if not all_fp:
        logger.warning("No factor files found under %s", base)
        return []

    if start_date and end_date:
        s_dt = pd.to_datetime(start_date)
        e_dt = pd.to_datetime(end_date)
        filtered: list[str] = []
        for fp in all_fp:
            try:
                fdate = pd.to_datetime(Path(fp).parent.name)
                if s_dt <= fdate <= e_dt:
                    filtered.append(fp)
            except Exception:
                filtered.append(fp)
        all_fp = filtered

    return sorted(Path(f) for f in all_fp)


def _load_factor_panels(
    cache_dir: str = "data_cache",
    start_date: str | None = None,
    end_date: str | None = None,
    skip_quality_checks: bool = True,
) -> pd.DataFrame:
    """
    加载所有因子面板，返回 {factor_name: DataFrame(date × symbol)}。

    按日期目录合并各 factors_*.parquet，避免跨文件 concat 导致的 NaN 问题。
    自动处理多源文件混合场景：
      - 5500-stock 文件 (factors_financial, factors_risk_factors, factors_sentiment,
        factors_technical, factors_volume) 与 46-stock 批处理文件混合时退出
      - 避免 dtype 不匹配导致的 merge 失败 (date 的 object vs datetime64[ns])
    """
    t0 = time.time()
    base = Path(cache_dir) / "factors"
    if not base.exists():
        logger.warning("Factor cache not found at %s", base)
        return {}

    # Collect date directories — only scan relevant years
    s_dt = pd.to_datetime(start_date) if start_date else pd.Timestamp("2000-01-01")
    e_dt = pd.to_datetime(end_date) if end_date else pd.Timestamp("2030-12-31")
    target_years = list(range(s_dt.year, e_dt.year + 1))

    all_dirs: list[Path] = []
    for yr in target_years:
        year_dir = base / str(yr)
        if not year_dir.is_dir():
            continue
        for subdir in sorted(year_dir.iterdir()):
            if not subdir.is_dir():
                continue
            try:
                dt = pd.to_datetime(subdir.name)
                if s_dt <= dt <= e_dt:
                    all_dirs.append(subdir)
            except Exception:
                pass

    if not all_dirs:
        logger.warning(
            "No factor date dirs found in years %s for %s → %s",
            target_years,
            start_date,
            end_date,
        )
        return {}

    logger.info(
        "Loading %d date directories from %d year(s) (%s → %s)...",
        len(all_dirs),
        len(target_years),
        start_date,
        end_date,
    )

    # NOTE: merge ALL files (batch + production). Batch files have 5779 rows of real
    # factor data (momentum, volatility, alpha101, barra, etc.). Production files add
    # 220+ columns of their own. Overlapping columns are deduped in merge below.
    # The old PRODUCTION_FILES filter was removed because it threw away batch files,
    # leaving most factor panels empty NaN (see handoff_20260702 for root cause).

    merged_dfs = []
    for d in all_dirs:
        date_str = d.name
        parquets = sorted(d.glob("*.parquet"))
        if not parquets:
            continue

        # 1. Read all files, normalize dtypes, skip raw_* columns
        date_dfs: list[pd.DataFrame] = []
        for fp in parquets:
            try:
                # allowlisted: 多源因子文件合并（factors_financial/sentiment/volume/technical 各源 schema 不同；
                # FactorCache.get_many 不覆盖此容错合并逻辑，参见 handoff_20260702）
                df = pd.read_parquet(fp)
                if "date" not in df.columns or "symbol" not in df.columns or df.empty:
                    logger.debug("  Skipping empty/invalid file: %s", fp.name)
                    continue
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                if "symbol" in df.columns:
                    df["symbol"] = df["symbol"].astype(str).str.lower()
                # raw_* columns kept; they may contain valuation data
                date_dfs.append(df)
            except Exception as e:
                logger.debug("  Error reading %s: %s", fp.name, e)

        if not date_dfs:
            logger.debug("  Skipping %s: no readable files", date_str)
            continue

        # ── Filter out small-universe partitions (e.g. 300-stock HS300-only output) ──
        # When batch factor computation is interrupted or partially run, a date may
        # have only factors_financial with ~300 stocks. Including such a partition
        # inflates NaN ratio for the whole universe (5400/5700 NaN) and corrupts
        # cross-sectional ranking for that date. Threshold matches returns filter
        # (MIN_SYMBOLS_RET = 500).
        max_stocks = max(
            (df["symbol"].nunique() for df in date_dfs if "symbol" in df.columns),
            default=0,
        )
        if max_stocks < 500:
            logger.warning(
                "Skipping %s: small factor partition (%d stocks < 500), likely partial batch run",
                date_str,
                max_stocks,
            )
            continue

        # Sort by row count descending so full-universe files are merged FIRST.
        # This prevents 942-symbol files (e.g. factors_alpha) from taking priority
        # over 5513-symbol files (e.g. factors_momentum) via alphabetical ordering.
        date_dfs.sort(key=len, reverse=True)
        logger.debug(
            "  Merging factor files for %s: %s",
            date_str,
            [f"{len(df)} rows" for df in date_dfs],
        )
        # 3. Merge all files for this date
        try:
            merged = date_dfs[0]
            for df in date_dfs[1:]:
                # Coerce dtypes before merge (e.g. datetime64[ns] vs [us], string vs object)
                for col in ("date", "symbol"):
                    if (
                        col in merged.columns
                        and col in df.columns
                        and merged[col].dtype != df[col].dtype
                    ):
                        try:
                            df[col] = df[col].astype(merged[col].dtype)
                        except (ValueError, TypeError):
                            merged[col] = merged[col].astype(df[col].dtype)
                # Drop overlapping columns from incoming df to avoid _x/_y suffixes
                # BUT: compare absolute non-NaN count — keep the version with more valid rows.
                # Using NaN ratio caused a bug: small batch files (46 rows, 0% NaN) would
                # "beat" large production files (5537 rows, 13% NaN), dropping 4800+ valid
                # values in favor of just 46. Absolute count prefers the source with more
                # usable data regardless of file size.
                existing = set(merged.columns) - {"date", "symbol"}
                incoming = set(df.columns) - {"date", "symbol"}
                overlap = existing & incoming
                if overlap:
                    bad_in_incoming = [
                        c
                        for c in overlap
                        if merged[c].notna().sum() >= df[c].notna().sum()
                    ]
                    bad_in_merged = [
                        c
                        for c in overlap
                        if df[c].notna().sum() > merged[c].notna().sum()
                    ]
                    if bad_in_merged:
                        merged = merged.drop(columns=bad_in_merged)
                    if bad_in_incoming:
                        df = df.drop(columns=bad_in_incoming)
                merged = merged.merge(df, on=["date", "symbol"], how="outer")
            merged_dfs.append(merged)
        except Exception as e:
            logger.warning("  Skipping %s: merge error. %s", date_str, e)
            continue

    if not merged_dfs:
        logger.warning("No readable factor data loaded")
        return {}

    raw = pd.concat(merged_dfs, ignore_index=True)
    raw["symbol"] = raw["symbol"].str.lower()
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values(["date", "symbol"])

    logger.info(
        "Loaded %d rows, %d symbols, %d dates (%.1fs)",
        len(raw),
        raw["symbol"].nunique(),
        raw["date"].nunique(),
        time.time() - t0,
    )

    # 1. 检测并移除平板日期（V2: 逐个parquet源独立检测内容哈希）
    if not skip_quality_checks:
        flat = _detect_flat_dates_raw_v2(all_dirs)
        if flat:
            logger.warning(
                "Removing %d flat dates: %s .. %s", len(flat), flat[0], flat[-1]
            )
            raw = raw[~raw["date"].isin(pd.to_datetime(flat))]

        # 2. 检测并移除全零日期（从原始数据逐日检查所有数值列）
        zero = _detect_zero_dates_v2(raw)
        if zero:
            logger.warning("Removing %d zero dates: %s", len(zero), zero)
            raw = raw[~raw["date"].isin(pd.to_datetime(zero))]

    # 3. Build panels by dimension factors (~194 instead of all 1027)
    dim_factor_set: set[str] = set()
    for _cfg in DIMENSION_FACTOR_MAP.values():
        dim_factor_set.update(_cfg.get("factors", []))
    panels = _build_factor_panels(raw, factor_cols=list(dim_factor_set))
    if not skip_quality_checks:
        clone_dates = _find_clone_dates_in_panels(panels)
        if clone_dates:
            logger.warning("Removing %d clone dates from panels", len(clone_dates))
            for key in list(panels.keys()):
                panels[key] = panels[key][
                    ~panels[key].index.isin(pd.to_datetime(clone_dates))
                ]
            logger.info(
                "After clone removal: %d dates remaining",
                len(panels[next(iter(panels))]) if panels else 0,
            )

    # 4. 填补缺失因子的日期 — 从 market_data OHLCV 计算基本因子
    gap_dates = _check_market_data_gaps(
        all_dirs, cache_dir, start_date=start_date, end_date=end_date
    )
    # Filter gaps to analysis date range only
    if gap_dates:
        gap_dates = {
            ds: files
            for ds, files in gap_dates.items()
            if s_dt <= pd.to_datetime(ds) <= e_dt
        }
    # ── 4b. Detect partial gaps: dates where <40% of OHLCV-derivable factors
    #       have valid data. These can be backfilled from market_data OHLCV.
    if panels:
        _PARTIAL_GAP_CHECK = {
            "volatility_20",
            "volatility_60",
            "downside_risk",
            "var_95_20",
            "max_drawdown_20",
            "price_1m",
            "price_3m",
            "plrc_6",
            "plrc_12",
            "plrc_24",
            "bull_power",
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_open_ratio",
            "high_low_ratio",
            "close_location_value",
            "cmf_20",
            "money_flow_20",
            "force_index",
            "volume_ratio_20",
            "ar",
            "br",
            "psy",
        }
        available_ohlcv = [f for f in _PARTIAL_GAP_CHECK if f in panels]
        if len(available_ohlcv) > 5:
            new_gaps = 0
            for d in all_dirs:
                ds = d.name
                dt = pd.to_datetime(ds)
                if not (s_dt <= dt <= e_dt):
                    continue
                if ds in gap_dates:
                    continue
                valid_count = 0
                for fname in available_ohlcv:
                    panel = panels[fname]
                    if dt in panel.index:
                        row = panel.loc[dt]
                        if row.notna().any():
                            valid_count += 1
                ratio = valid_count / len(available_ohlcv)
                if ratio < 0.4:
                    new_gaps += 1
                    logger.info(
                        "Partial gap: %s has %d/%d OHLCV factors (%.0f%%), queueing backfill",
                        ds,
                        valid_count,
                        len(available_ohlcv),
                        ratio * 100,
                    )
                    gap_dates[ds] = []
            if new_gaps:
                logger.warning(
                    "Partial gap detection: %d dates with <40%% OHLCV factor coverage added for backfill",
                    new_gaps,
                )
    if gap_dates:
        missing_dates = sorted(gap_dates.keys())
        logger.warning(
            "Factor cache gaps: %d dates with market_data but no factor cache: %s .. %s",
            len(missing_dates),
            missing_dates[0],
            missing_dates[-1],
        )
        fallback_panels = _compute_missing_factor_panels(missing_dates, cache_dir)
        if fallback_panels:
            n_merged = 0
            for fname, fb_panel in fallback_panels.items():
                if fb_panel.empty:
                    continue
                if fname in panels:
                    existing = panels[fname]
                    # keep="first": preserve existing factor cache values; only fill dates
                    # that are truly missing. With keep="last" the fallback (24 OHLCV-derived
                    # factors) would overwrite values that already exist in factors_financial
                    # etc., clobbering valuation/size factors that fallback cannot recompute.
                    merged = pd.concat([existing, fb_panel])
                    merged = merged[~merged.index.duplicated(keep="first")]
                    merged = merged.sort_index()
                    panels[fname] = merged
                else:
                    panels[fname] = fb_panel
                n_merged += 1
            logger.info(
                "Fallback integrated: %d factor panels for %d dates from OHLCV",
                n_merged,
                len(missing_dates),
            )
    # ── Data quality tracking ──
    _DATA_QUALITY_CACHE.clear()
    # Define before use
    _dq_factors = [
        f
        for cfg in DIMENSION_FACTOR_MAP.values()
        for f in cfg["factors"]
        if f in panels
    ]
    _dq_panels = {k: panels[k] for k in _dq_factors}
    _DATA_QUALITY_CACHE["n_total_dates"] = _compute_median_dates_count(_dq_panels)
    _DATA_QUALITY_CACHE["n_total_factors"] = len(_dq_factors)
    _DATA_QUALITY_CACHE["n_symbols_cross_section"] = _compute_median_symbol_count(
        _dq_panels
    )
    nan_ratios = {}
    for f in _dq_factors:
        valid = panels[f].notna().mean().mean()
        nan_ratios[f] = float(1.0 - valid)
    _DATA_QUALITY_CACHE["nan_ratios"] = nan_ratios

    # Number of factors with NaN > 50%
    high_nan = [k for k, v in nan_ratios.items() if v > 0.5]
    _DATA_QUALITY_CACHE["high_nan_factors"] = high_nan
    if high_nan:
        logger.warning(
            "Data quality: %d/%d key factors have >50%% NaN: %s",
            len(high_nan),
            len(nan_ratios),
            high_nan[:10],
        )

    return panels


def _check_market_data_gaps(
    factor_dirs: list[Path],
    cache_dir: str = "data_cache",
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, list[str]]:
    """
    Find dates where market_data exists but factor cache is missing.
    Returns {date_str: [parquet_file_paths]}
    """
    gaps: dict[str, list[str]] = {}
    factor_dates = {d.name for d in factor_dirs}
    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        return gaps

    # Instead of scanning all 3000+ partitions and filtering (10s+),
    # generate partition paths only for dates in the analysis window.
    s_dt = pd.to_datetime(start_date) if start_date else pd.Timestamp("2000-01-01")
    e_dt = pd.to_datetime(end_date) if end_date else pd.Timestamp("2030-12-31")

    # Build list of date partition paths for our window
    # Iterate over dates in [s_dt, e_dt] range, check partition dirs
    # Better approach: directly iterate dates in [s_dt, e_dt] range
    # by checking which partition dirs exist
    current = s_dt
    while current <= e_dt:
        ds = current.strftime("%Y-%m-%d")
        pdir = base / f"date={ds}"
        if pdir.is_dir():
            if ds not in factor_dates:
                first_parquet = next(pdir.glob("*.parquet"), None)
                if first_parquet is not None:
                    gaps[ds] = [str(first_parquet)]
        current += pd.Timedelta(days=1)
    return gaps


def _detect_flat_dates_raw_v2(
    all_date_dirs: list[Path],
    n_consecutive: int = 3,
) -> list[str]:
    """
    V2: Check each factor parquet source file individually for flat sequences.

    For each source (financial, risk_factors, sentiment, volume, technical):
      1. Compute hash of daily cross-sectional means for ALL numeric columns
      2. Check if consecutive dates have identical hashes
      3. Flag block if >= n_consecutive identical dates

    Also flags dates where a source has < 100 rows (corruption).

    A date is only removed when >=2 dimension-relevant sources (financial,
    sentiment, volume) are simultaneously flat — prevents flagging dates where
    only the risk or technical source is briefly flat (rare but possible).

    Solves the original issue: old detection mixed volatile columns (risk,
    technical) with flat ones (financial, sentiment, volume), so the fraction
    of identical columns never reached threshold.
    """
    parquet_sources = [
        "factors_financial.parquet",
        "factors_risk_factors.parquet",
        "factors_sentiment.parquet",
        "factors_volume.parquet",
        "factors_technical.parquet",
    ]

    source_flat_dates: dict[str, set[str]] = {s: set() for s in parquet_sources}
    source_has_data: dict[str, dict[str, str]] = {s: {} for s in parquet_sources}
    source_row_counts: dict[str, dict[str, int]] = {s: {} for s in parquet_sources}

    # Step 1: Compute hash of cross-sectional means per source per date
    # allowlisted: 因子数据质量诊断——对每个 parquet 源在每个日期做 hash，检测"扁平日"（数据流水线故障）。
    # 这是 meta-analysis，需要扫描 parquet 文件而非读因子；FactorCache 不暴露此接口。
    for d in all_date_dirs:
        ds = d.name
        for src in parquet_sources:
            fp = d / src
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(fp)
                num_cols = [
                    c
                    for c in df.columns
                    if df[c].dtype in ("float64", "float32", "int64", "int32")
                    and c
                    not in (
                        "symbol",
                        "date",
                        "__fragment_index",
                        "__batch_index",
                        "__last_in_fragment",
                        "__filename",
                    )
                ]
                if not num_cols:
                    continue
                means_tuple = tuple(
                    round(float(df[c].dropna().mean()), 8) for c in num_cols
                )
                h = hashlib.md5(str(means_tuple).encode()).hexdigest()
                source_has_data[src][ds] = h
                source_row_counts[src][ds] = len(df)
            except Exception:
                continue

    # Step 2: Find flat blocks per source (groups of consecutive identical hashes)
    for src in parquet_sources:
        daily = source_has_data[src]
        row_cnt = source_row_counts[src]
        sorted_dates = sorted(daily.keys())
        # Group consecutive dates with identical hash → flat block
        # Flag the entire block if size >= n_consecutive (the first date IS flat too)
        groups: list[list[str]] = []
        cur_group: list[str] = []
        prev_h = None
        for ds in sorted_dates:
            curr_h = daily[ds]
            # Also flag corrupted: < 100 rows
            if row_cnt.get(ds, 0) < 100:
                source_flat_dates[src].add(ds)
            if prev_h is not None and curr_h == prev_h:
                cur_group.append(ds)
            else:
                if cur_group:
                    groups.append(cur_group)
                cur_group = [ds]
            prev_h = curr_h
        if cur_group:
            groups.append(cur_group)
        # Flag entire group if size >= n_consecutive
        for g in groups:
            if len(g) >= n_consecutive:
                source_flat_dates[src].update(g)

    # Step 4: Combine — flag if >= 2 dimension-relevant sources flat
    dimension_sources = {
        "factors_financial.parquet",
        "factors_sentiment.parquet",
        "factors_volume.parquet",
    }
    all_flagged = set()
    for d in all_date_dirs:
        ds = d.name
        n_dim = sum(
            1 for s in dimension_sources if ds in source_flat_dates.get(s, set())
        )
        n_all = sum(1 for s in parquet_sources if ds in source_flat_dates.get(s, set()))
        if n_dim >= 2 or n_all >= 3:
            all_flagged.add(ds)

    result = sorted(all_flagged)
    if result:
        for src in parquet_sources:
            flagged = [ds for ds in result if ds in source_flat_dates.get(src, set())]
            if flagged:
                logger.warning(
                    "  %s: %d flat dates (e.g. %s)", src, len(flagged), flagged[0]
                )
        logger.warning(
            "V2 flat detection: %d dates flagged: %s .. %s",
            len(result),
            result[0],
            result[-1],
        )
    return result


def _detect_zero_dates_v2(
    raw: pd.DataFrame,
    zero_eps: float = 1e-12,
) -> list[str]:
    """
    从原始数据检测全零日期（某天所有数值列对所有股票都约等于 0）。

    对每个日期，检查所有数值列的截面均值。如果超过 90% 的列的
    截面平均值绝对值 < zero_eps，判定为全零日期。

    Typical case: 数据 pipeline 中某天数据写入失败，所有因子值为 0
    （如 2026-05-19 全零）。

    Returns:
        [date_str, ...] 如 ["2026-05-19"]
    """
    cols = [c for c in raw.columns if c not in ("date", "symbol")]
    if len(cols) < 5:
        return []

    # Daily cross-sectional mean for each column
    daily_means = raw.groupby("date")[cols].mean(numeric_only=True)
    max_abs_daily = daily_means.abs().max(axis=1)

    zero_dates = list(max_abs_daily[max_abs_daily < zero_eps].index.astype(str))

    if zero_dates:
        logger.warning(
            "Zero date detection (raw): %d zero dates: %s", len(zero_dates), zero_dates
        )

    return zero_dates


def _detect_zero_dates(
    panels: dict[str, pd.DataFrame],
    zero_eps: float = 1e-12,
) -> list[str]:
    """
    从因子面板检测全零日期（某天所有因子面板的值都约等于 0）。

    Returns:
        [date_str, ...]
    """
    if not panels:
        return []

    all_dates = pd.DatetimeIndex([])
    for _fname, panel in panels.items():
        all_dates = all_dates.union(panel.index)
    all_dates = all_dates.sort_values()

    zero_dates: list[str] = []
    for dt in all_dates:
        is_zero = True
        n_checked = 0
        for _fname, panel in panels.items():
            if dt not in panel.index:
                continue
            vals = panel.loc[dt].dropna().values
            if len(vals) == 0:
                continue
            max_abs = float(np.nanmax(np.abs(vals.astype(float))))
            if max_abs > zero_eps:
                is_zero = False
                break
            n_checked += 1
        if is_zero and n_checked >= 3:
            zero_dates.append(str(dt.date()))

    if zero_dates:
        logger.warning(
            "Zero date detection (panel): %d zero dates: %s",
            len(zero_dates),
            zero_dates,
        )

    return zero_dates


def match_available_factors(
    panels: dict[str, pd.DataFrame],
    dim_config: dict[str, dict] | None = None,
) -> dict[str, dict[str, list[str]]]:
    """
    将面板中的因子与维度映射匹配，返回实际可用的因子。

    Returns:
        {dim_name: {"matched": [factor_names], "missing": [factor_names]}}
    """
    if dim_config is None:
        dim_config = DIMENSION_FACTOR_MAP

    available = set(panels.keys())
    result: dict[str, dict[str, list[str]]] = {}

    for dim, cfg in dim_config.items():
        wanted = cfg["factors"]
        matched = [f for f in wanted if f in available]
        missing = [f for f in wanted if f not in matched]
        result[dim] = {
            "matched": matched,
            "missing": missing,
        }

    return result


def load_dimensions(
    dims: list[str],
    cache_dir: str = "data_cache",
    start_date: str = "2026-01-01",
    end_date: str = "2026-07-01",
    dim_config: dict[str, dict] | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    加载指定维度的因子面板。

    Args:
        dims: 维度名称列表
        cache_dir: 数据缓存根目录
        start_date, end_date: 日期范围
        dim_config: 维度配置，默认 DIMENSION_FACTOR_MAP

    Returns:
        {维度名: {因子名: DataFrame(date × symbol)}}
    """
    if dim_config is None:
        dim_config = DIMENSION_FACTOR_MAP

    unknown = [d for d in dims if d not in dim_config]
    if unknown:
        logger.warning(
            "Unknown dimensions: %s. Available: %s", unknown, list(dim_config.keys())
        )

    all_panels = _load_factor_panels_cached(cache_dir, start_date, end_date)
    available = set(all_panels.keys())

    result: dict[str, dict[str, pd.DataFrame]] = {}
    for dim in dims:
        if dim not in dim_config:
            continue

        cfg = dim_config[dim]
        wanted = cfg["factors"]
        matched = [f for f in wanted if f in available]

        dim_panels: dict[str, pd.DataFrame] = {}
        for fname in matched:
            dim_panels[fname] = all_panels[fname]

        n_available = len(dim_panels)
        min_needed = cfg["min_factors"]
        if n_available < min_needed:
            logger.warning(
                "Dimension '%s': only %d/%d factors available (min %d needed)",
                dim,
                n_available,
                len(wanted),
                min_needed,
            )

        result[dim] = dim_panels

    return result


def _scan_factor_columns(
    cache_dir: str = "data_cache",
    start_date: str | None = None,
    end_date: str | None = None,
    max_dates_scan: int = 5,
) -> set[str]:
    """轻量扫描因子列名——只读最近几个日期的 Parquet schema，不加载数据。

    替代 _load_factor_panels_cached 做可用性检查，速度快 100x+。
    """
    base = Path(cache_dir) / "factors"
    if not base.exists():
        return set()

    s_dt = pd.to_datetime(start_date) if start_date else pd.Timestamp("2000-01-01")
    e_dt = pd.to_datetime(end_date) if end_date else pd.Timestamp("2030-12-31")

    # Filter to only relevant year directories to avoid sibling dirs (consolidated, etc.)
    target_years = list(range(s_dt.year, e_dt.year + 1))

    candidates: list[Path] = []
    for yr in target_years:
        yr_dir = base / str(yr)
        if not yr_dir.is_dir():
            continue
        for sub in sorted(yr_dir.iterdir(), reverse=True):
            try:
                dt = pd.to_datetime(sub.name)
                if s_dt <= dt <= e_dt:
                    candidates.append(sub)
            except Exception:
                pass

    candidates = sorted(candidates, reverse=True)[:max_dates_scan]

    colset: set[str] = set()
    for ddir in candidates:
        for fp in sorted(ddir.glob("factors_*.parquet")):
            try:
                import pyarrow.parquet as pq

                pf = pq.ParquetFile(fp)
                cols = [c for c in pf.schema.names if c not in ("date", "symbol")]
                colset.update(cols)
            except Exception:
                continue

    return colset


def summarize_availability(
    dims: list[str] | None = None,
    cache_dir: str = "data_cache",
    start_date: str = "2026-01-01",
    end_date: str = "2026-07-01",
) -> dict:
    """总结因子可用性，返回每个维度的匹配/缺失情况。

    使用轻量列名扫描（不加载数据），相比旧实现 _load_factor_panels_cached 快 100x+。
    """
    if dims is None:
        dims = get_preset("4d")

    available = _scan_factor_columns(cache_dir, start_date, end_date)

    summary: dict[str, dict] = {}
    for dim in dims:
        if dim not in DIMENSION_FACTOR_MAP:
            continue
        cfg = DIMENSION_FACTOR_MAP[dim]
        wanted = cfg["factors"]
        matched = [f for f in wanted if f in available]
        missing = [f for f in wanted if f not in available]
        summary[dim] = {
            "wanted": len(wanted),
            "matched": len(matched),
            "missing": len(missing),
            "matched_factors": matched,
            "missing_factors": missing,
            "invert": cfg["invert"],
            "min_factors": cfg["min_factors"],
        }

    return summary


def get_data_quality_report() -> dict:
    """返回最近一次因子加载的数据质量报告。"""
    return dict(_DATA_QUALITY_CACHE)


# ── Market Data Factor Fallback ──

_FACTOR_FALLBACK_CACHE: dict[str, dict[str, pd.DataFrame]] = {}


def _load_ohlcv_for_dates(
    dates: list[str],
    cache_dir: str = "data_cache",
) -> pd.DataFrame:
    """Load OHLCV data for specific dates and compute daily returns."""
    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        return pd.DataFrame()

    # 走 FactorCache.load_market_panel（统一入口，避免遍历 date= 分区）
    from analysis_v2.core import FactorCache

    cache = FactorCache(cache_dir=cache_dir)
    start = min(dates) if dates else "2020-01-01"
    end = max(dates) if dates else pd.Timestamp.now().strftime("%Y-%m-%d")
    ohlcv = cache.load_market_panel(
        start,
        end,
        columns=["open", "high", "low", "close", "pre_close", "volume", "amount"],
        # 本函数是「抢救稀疏 OHLCV」的兜底路径，不套用 load_market_panel
        # 面向全市场面板的 500 只最低广度过滤。
        min_symbols=1,
    )
    if not ohlcv or "close" not in ohlcv:
        return pd.DataFrame()
    if "close" in ohlcv and "pre_close" in ohlcv:
        change_pct = (
            (ohlcv["close"] - ohlcv["pre_close"])
            / ohlcv["pre_close"].replace(0, np.nan)
            * 100
        )
        ohlcv["change_pct"] = change_pct
    records = []
    ohlcv_cols = list(ohlcv.keys())
    for ds in dates:
        if ds not in ohlcv["close"].index:
            continue
        row = pd.DataFrame({col: ohlcv[col].loc[ds] for col in ohlcv_cols})
        row.index.name = "symbol"
        row = row.reset_index()
        row["date"] = ds
        row["symbol"] = row["symbol"].astype(str).str.lower()
        records.append(row)
    if not records:
        return pd.DataFrame()

    raw = pd.concat(records, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    return raw.set_index(["date", "symbol"])


def _compute_factors_from_ohlcv(
    ohlcv: pd.DataFrame,
    window_vol: int = 20,
    window_mom_1: int = 21,
    window_mom_3: int = 63,
) -> pd.DataFrame:
    """
    Compute basic factors from OHLCV for a single day of data.

    Requires at least `window_vol` days of lookback data to compute
    volatility factors. Returns a DataFrame with symbols as index.

    Computed factors:
      - volatility_20, volatility_60, downside_risk, var_95_20, max_drawdown_20
      - price_1m, price_3m, plrc_6/12/24, bbic, bull_power
      - body_ratio, upper/lower_shadow_ratio, close_open_ratio, high_low_ratio
      - close_location_value
      - cmf_20, mawvad, wvad, money_flow_20, volume_ratio_20
      - ar, br, psy, force_index
    """
    if ohlcv.empty:
        return pd.DataFrame()

    symbols = ohlcv.index.get_level_values("symbol").unique()
    result = {}

    for sym in symbols:
        try:
            sdf = ohlcv.xs(sym, level="symbol").sort_index()
        except (KeyError, ValueError):
            continue

        if len(sdf) < 5:
            continue

        # Provide last available price
        close = sdf["close"].iloc[-1]
        vol = sdf["volume"].iloc[-1] if "volume" in sdf.columns else 0

        # Daily returns from change_pct (already in %)
        daily_ret = sdf["change_pct"].dropna().values

        # — Risk Factors —
        vol20 = float(np.nanstd(daily_ret[-20:])) if len(daily_ret) >= 20 else np.nan
        vol60 = float(np.nanstd(daily_ret[-60:])) if len(daily_ret) >= 60 else np.nan

        # downside_risk: semi-deviation
        neg_rets = daily_ret[daily_ret < 0]
        dr = (
            float(np.nanstd(neg_rets[-20:]))
            if len(neg_rets) >= 5 and len(daily_ret) >= 20
            else np.nan
        )

        # VaR 95% over 20d
        var95 = (
            float(np.percentile(daily_ret[-20:], 5)) if len(daily_ret) >= 20 else np.nan
        )

        # Max drawdown over 20d
        if len(daily_ret) >= 20:
            cum_ret = np.cumprod(1 + daily_ret[-20:] / 100)
            running_max = np.maximum.accumulate(cum_ret)
            dd = cum_ret / running_max - 1
            mdd = float(np.min(dd))
        else:
            mdd = np.nan

        # — Price Momentum —
        closes = sdf["close"].values
        price_1m = (
            float((closes[-1] / closes[max(0, len(closes) - 22)] - 1) * 100)
            if len(closes) >= 22
            else np.nan
        )
        price_3m = (
            float((closes[-1] / closes[max(0, len(closes) - 63)] - 1) * 100)
            if len(closes) >= 63
            else np.nan
        )

        # plrc: simple linear regression slope over windows
        def _slope(vals, w):
            if len(vals) < w:
                return np.nan
            x = np.arange(w)
            y = vals[-w:]
            return float(np.polyfit(x, y, 1)[0])

        plrc_6 = _slope(closes, min(125, len(closes)))  # ~6 months
        plrc_12 = _slope(closes, min(250, len(closes)))  # ~12 months
        plrc_24 = _slope(closes, min(500, len(closes)))  # ~24 months

        # bull_power = high - EMA(close, 13)
        ema13 = float(np.mean(closes[-13:])) if len(closes) >= 13 else close
        bp = float(sdf["high"].iloc[-1] - ema13) if "high" in sdf.columns else np.nan

        # — Candlestick / Technical —
        o = sdf["open"].iloc[-1]
        h = sdf["high"].iloc[-1]
        l = sdf["low"].iloc[-1]
        c = close
        # NaN input → propagate NaN (avoid fallback defaults like 1.0, 0.0, 0.5)
        if any(pd.isna(x) for x in (o, h, l, c)):
            body_ratio_val = np.nan
            usr = np.nan
            lsr = np.nan
            close_open = np.nan
            high_low = np.nan
            close_loc = np.nan
        else:
            body = abs(c - o)
            total_range = h - l
            body_ratio_val = float(body / total_range) if total_range > 0 else 1.0
            usr = float((h - max(c, o)) / total_range) if total_range > 0 else 0.0
            lsr = float((min(c, o) - l) / total_range) if total_range > 0 else 0.0
            close_open = float(c / o - 1) * 100 if o > 0 else 0.0
            high_low = float(h / l - 1) * 100 if l > 0 else 0.0
            close_loc = float((c - l) / (h - l)) if (h - l) > 0 else 0.5

        # — Volume factors —
        volumes = sdf["volume"].values if "volume" in sdf.columns else np.array([0])
        amounts = sdf["amount"].values if "amount" in sdf.columns else np.array([0])

        # cmf_20
        if len(sdf) >= 20 and "high" in sdf.columns:
            if any(pd.isna(x) for x in (c, h, l, vol)):
                cmf = np.nan
            else:
                mf_multiplier = ((c - l) - (h - c)) / (h - l) if (h - l) > 0 else 0
                mf_volume = mf_multiplier * vol
                vol_20 = np.mean(volumes[-20:]) if len(volumes) >= 20 else vol
                cmf = float(mf_volume / vol_20) if vol_20 > 0 else 0
        else:
            cmf = np.nan

        # volume_ratio_20
        vol_ratio = (
            float(vol / np.mean(volumes[-20:]))
            if len(volumes) >= 20 and np.mean(volumes[-20:]) > 0
            else np.nan
        )

        # force_index = (close - prev_close) * volume
        fi = float((c - sdf["close"].iloc[-2]) * vol) if len(sdf) >= 2 else np.nan

        # — Sentiment (simplified) —
        psy_val = (
            float(np.mean(daily_ret[-12:] > 0) * 100)
            if len(daily_ret) >= 12
            else np.nan
        )

        # AR = (sum(high - open) / sum(open - low)) * 100 over N days
        if (
            len(sdf) >= 26
            and "high" in sdf.columns
            and "open" in sdf.columns
            and "low" in sdf.columns
        ):
            ar_val = float(
                np.sum(sdf["high"].values[-26:] - sdf["open"].values[-26:])
                / max(np.sum(sdf["open"].values[-26:] - sdf["low"].values[-26:]), 1)
                * 100
            )
        else:
            ar_val = np.nan

        # BR = (sum(high - prev_close) / sum(prev_close - low)) * 100
        if len(sdf) >= 26 and "high" in sdf.columns and "low" in sdf.columns:
            prev_close = np.roll(sdf["close"].values, 1)
            prev_close[0] = prev_close[1]  # handle first element
            br_val = float(
                np.sum(sdf["high"].values[-26:] - prev_close[-26:])
                / max(np.sum(prev_close[-26:] - sdf["low"].values[-26:]), 1)
                * 100
            )
        else:
            br_val = np.nan

        result[sym] = {
            "volatility_20": vol20,
            "volatility_60": vol60,
            "downside_risk": dr,
            "var_95_20": var95,
            "max_drawdown_20": mdd,
            "price_1m": price_1m,
            "price_3m": price_3m,
            "plrc_6": plrc_6,
            "plrc_12": plrc_12,
            "plrc_24": plrc_24,
            "bull_power": bp,
            "body_ratio": body_ratio_val,
            "upper_shadow_ratio": usr,
            "lower_shadow_ratio": lsr,
            "close_open_ratio": close_open,
            "high_low_ratio": high_low,
            "close_location_value": close_loc,
            "cmf_20": cmf,
            "money_flow_20": float(np.mean(amounts[-20:]))
            if len(amounts) >= 20
            else np.nan,
            "force_index": fi,
            "volume_ratio_20": vol_ratio,
            "psy": psy_val,
            "ar": ar_val,
            "br": br_val,
        }

    return pd.DataFrame.from_dict(result, orient="index")


def _compute_missing_factor_panels(
    missing_dates: list[str],
    cache_dir: str = "data_cache",
    ohlcv_lookback_days: int = 130,
) -> pd.DataFrame:
    """
    For dates where factor cache is missing but market_data exists:
    load OHLCV, compute basic factors, return factor panels.

    Returns {factor_name: DataFrame(date × symbol)} merged with existing panels.
    """
    if not missing_dates:
        return {}

    # Load OHLCV for missing dates + lookback
    earliest = pd.to_datetime(min(missing_dates)) - pd.Timedelta(
        days=ohlcv_lookback_days
    )
    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"

    # Collect all needed dates
    all_date_strs = set(missing_dates)
    current = earliest
    while current <= pd.to_datetime(max(missing_dates)):
        all_date_strs.add(current.strftime("%Y-%m-%d"))
        current += pd.Timedelta(days=1)

    # Load OHLCV for all needed dates
    # 走 FactorCache.load_market_panel
    from analysis_v2.core import FactorCache

    cache = FactorCache(cache_dir=cache_dir)
    all_date_strs = sorted(all_date_strs)
    start = all_date_strs[0] if all_date_strs else "2020-01-01"
    end = (
        all_date_strs[-1] if all_date_strs else pd.Timestamp.now().strftime("%Y-%m-%d")
    )
    ohlcv = cache.load_market_panel(
        start,
        end,
        columns=["open", "high", "low", "close", "pre_close", "volume", "amount"],
        # 这里是从原始 OHLCV 兜底计算基本因子，目的就是抢救稀疏/窄口径数据，
        # 不套用 load_market_panel 面向全市场面板的 500 只最低广度过滤。
        min_symbols=1,
    )
    if not ohlcv or "close" not in ohlcv:
        logger.warning(
            "No OHLCV data found for missing factor dates: %s", missing_dates
        )
        return {}
    if "close" in ohlcv and "pre_close" in ohlcv:
        change_pct = (
            (ohlcv["close"] - ohlcv["pre_close"])
            / ohlcv["pre_close"].replace(0, np.nan)
            * 100
        )
        ohlcv["change_pct"] = change_pct
    all_ohlcv_records = []
    ohlcv_cols = list(ohlcv.keys())
    for ds in all_date_strs:
        if ds not in ohlcv["close"].index:
            continue
        row = pd.DataFrame({col: ohlcv[col].loc[ds] for col in ohlcv_cols})
        row.index.name = "symbol"
        row = row.reset_index()
        row["date"] = ds
        row["symbol"] = row["symbol"].astype(str).str.lower()
        all_ohlcv_records.append(row)
    if not all_ohlcv_records:
        logger.warning(
            "No OHLCV data found for missing factor dates: %s", missing_dates
        )
        return {}

    ohlcv_raw = pd.concat(all_ohlcv_records, ignore_index=True)
    ohlcv_raw["date"] = pd.to_datetime(ohlcv_raw["date"])

    # Compute factors for each missing date using all available history up to that date
    panels: dict[str, pd.DataFrame] = {}

    for ds in sorted(missing_dates):
        dt = pd.to_datetime(ds)
        # Lookback history
        hist = ohlcv_raw[ohlcv_raw["date"] <= dt].copy()
        if hist.empty:
            continue

        hist = hist.set_index(["date", "symbol"])
        factor_df = _compute_factors_from_ohlcv(hist)

        if factor_df.empty:
            continue

        # Convert to panel format
        for col in factor_df.columns:
            if col not in panels:
                panels[col] = pd.DataFrame()
            row = factor_df[col].dropna()
            if len(row) > 0:
                row_df = pd.DataFrame({dt: row}).T
                row_df.index = [dt]
                panels[col] = pd.concat([panels[col], row_df])

    n_panels = len(panels)
    n_filled_dates = len(missing_dates)
    if n_panels > 0:
        logger.warning(
            "Fallback: computed %d factor panels for %d dates from market_data OHLCV",
            n_panels,
            n_filled_dates,
        )

    return panels


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stdout,
    )

    print("=" * 60)
    print("因子可用性总结 (4D) — 2026-01-01 → 2026-07-01")
    print("=" * 60)
    summary = summarize_availability(
        ["Defense", "Alpha", "SMB", "Theme"],
        start_date="2026-01-01",
        end_date="2026-07-01",
    )
    for dim, info in summary.items():
        print(f"\n{dim}: {info['matched']}/{info['wanted']} factors matched")
        print(f"  Matched: {info['matched_factors']}")
        print(f"  Missing: {info['missing_factors']}")
        print(f"  Invert:  {info['invert']}")

    print("\n\n" + "=" * 60)
    print("因子平板日期检测")
    print("=" * 60)
    panels = _load_factor_panels_cached(start_date="2026-01-01", end_date="2026-07-01")  # noqa: F821
    print(f"  Total factor panels: {len(panels)}")
    if panels:
        first_key = next(iter(panels))
        print(f"  Panel dates: {len(panels[first_key])}")
        print(
            f"  Date range: {panels[first_key].index[0].date()} → {panels[first_key].index[-1].date()}"
        )

# ── Module-level cache to avoid double-loading ──
_FACTOR_PANELS_CACHE: dict[str, dict[str, pd.DataFrame]] = {}
_DATA_QUALITY_CACHE: dict[str, any] = {}


def _clear_cache() -> None:
    """Clear the factor panels cache (for testing)."""
    _FACTOR_PANELS_CACHE.clear()


def _load_factor_panels_cached(
    cache_dir: str = "data_cache",
    start_date: str | None = None,
    end_date: str | None = None,
    skip_quality_checks: bool = True,
) -> pd.DataFrame:
    """Cached version of _load_factor_panels.

    Caches by (cache_dir, start_date, end_date) tuple.
    Subsequent calls with the same parameters return the cached result instantly.
    """
    key = f"{cache_dir}|{start_date}|{end_date}"
    if key in _FACTOR_PANELS_CACHE:
        logger.debug(
            "Using cached factor panels (%d factors)", len(_FACTOR_PANELS_CACHE[key])
        )
        return _FACTOR_PANELS_CACHE[key]

    panels = _load_factor_panels(
        cache_dir, start_date, end_date, skip_quality_checks=skip_quality_checks
    )
    _FACTOR_PANELS_CACHE[key] = panels
    return panels


def _build_factor_panels(
    raw: pd.DataFrame, factor_cols: list[str] | None = None
) -> dict[str, pd.DataFrame]:
    """从合并后的原始数据构建因子面板字典 {因子名: DataFrame(date × symbol)}.

    性能优化（2026-07-04）：
     - 移除 panel.apply(pd.to_numeric, ...)，数据已是 float64
     - 接受 factor_cols 参数，只构建指定列的面板（默认 194 而非 1027）
     - 移除 panel.index = pd.to_datetime(...)，索引已为 datetime

    回退: 如果 unstack 因重复索引失败，降级到原 pivot_table 方式。
    """
    if raw.empty or "date" not in raw.columns or "symbol" not in raw.columns:
        return {}

    if factor_cols is None:
        factor_cols = [c for c in raw.columns if c not in ("date", "symbol")]
    else:
        available = set(raw.columns)
        factor_cols = [
            c for c in factor_cols if c in available and c not in ("date", "symbol")
        ]

    panels: dict[str, pd.DataFrame] = {}

    # Try fast path: single set_index + per-column unstack
    # Deduplicate before fast path to prevent unstack failures on duplicates
    raw = raw.drop_duplicates(subset=["date", "symbol"])
    keep_cols = ["date", "symbol", *factor_cols]
    raw = raw[keep_cols]
    try:
        indexed = raw.set_index(["date", "symbol"])
        for col in factor_cols:
            try:
                series = indexed[col]
                if not pd.api.types.is_numeric_dtype(series):
                    series = pd.to_numeric(series, errors="coerce")
                panel = series.unstack("symbol")
                panel = panel.sort_index()
                panels[col] = panel
            except (ValueError, TypeError, KeyError) as _e:
                logger.warning("Fast panel build failed for '%s': %s", col, _e)
                continue

        if len(panels) > 0:
            return panels
    except Exception as _outer_e:
        logger.warning("Fast panel build outer exception: %s", _outer_e)
        panels.clear()

    # Fallback: per-column pivot_table (handles duplicates via aggfunc="first")
    logger.info(
        "Fast panel build: 0/%d panels via unstack, falling back to pivot_table method",
        len(factor_cols),
    )
    for col in factor_cols:
        try:
            panel = raw.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            panel = panel.sort_index()
            panels[col] = panel
        except Exception:
            continue

    return panels


def _compute_median_symbol_count(panels: dict[str, pd.DataFrame]) -> int:
    """Compute median symbol count across all factor panels."""
    if not panels:
        return 0
    counts = [len(p.columns) for p in panels.values() if p is not None and not p.empty]
    if not counts:
        return 0
    # Use median to avoid being misled by sparse sector dummies
    from statistics import median

    return int(median(counts))


def _compute_median_dates_count(panels: dict[str, pd.DataFrame]) -> int:
    """Compute median date count across all factor panels."""
    if not panels:
        return 0
    counts = [len(p) for p in panels.values() if p is not None and not p.empty]
    if not counts:
        return 0
    from statistics import median

    return int(median(counts))


def _find_clone_dates_in_panels(
    panels: dict[str, pd.DataFrame],
    match_frac: float = 0.95,
) -> list[str]:
    """
    在已构建的因子面板中检测克隆日期。

    仅检查连续日期对（避免跨日期误报）。
    如果 >match_frac (default 95%%) 的因子面板在连续两个日期的截面均值完全一致，
    判定后一个日期为克隆。

    Returns:
        [date_str, ...] 应被移除的日期（较晚的克隆日期）
    """
    if not panels:
        return []

    # Collect all dates from the first panel
    first_key = next(iter(panels))
    all_dates = panels[first_key].index.sort_values()
    if len(all_dates) < 2:
        return []

    clone_dates: list[str] = []

    # Only check consecutive dates
    for i in range(len(all_dates) - 1):
        dt_curr = all_dates[i]
        dt_next = all_dates[i + 1]
        n_matched = 0
        n_checked = 0

        for _fname, panel in panels.items():
            if dt_curr not in panel.index or dt_next not in panel.index:
                continue
            curr_mean = float(panel.loc[dt_curr].dropna().mean())
            next_mean = float(panel.loc[dt_next].dropna().mean())
            n_checked += 1
            if abs(curr_mean - next_mean) < 1e-10:
                n_matched += 1

        if n_checked >= 5 and (n_matched / max(n_checked, 1)) >= match_frac:
            clone_dates.append(str(dt_next.date()))

    result = sorted(set(clone_dates))
    if result:
        logger.warning(
            "Panel-level clone detection: %d clone dates (consecutive only): %s",
            len(result),
            result,
        )
    return result


def forward_fill_factor_panels(
    dim_factors: dict[str, dict[str, pd.DataFrame]],
    target_dates: pd.DatetimeIndex | list,
    max_gap_days: int = 5,
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Forward-fill factor panels with gap guard.

    1. reindex to target_dates
    2. forward-fill
    3. mask filled values where gap > max_gap_days (gap guard)
    Prevents stale factor data from bleeding across large gaps.

    Args:
        dim_factors: {dim_name: {factor_name: DataFrame(date x symbol)}}
        target_dates: target date sequence (DatetimeIndex or list)
        max_gap_days: max forward-fill days (default 5, gaps longer are masked)

    Returns:
        filled dim_factors dict with over-limit gaps set to NaN
    """
    import numpy as np
    import pandas as pd

    target = pd.DatetimeIndex(sorted(target_dates))
    _ = sum(len(p) for dim in dim_factors.values() for p in dim.values())
    total_filled = 0
    total_masked = 0

    for _dim, panels in dim_factors.items():
        for fname in list(panels.keys()):
            panel = panels[fname]
            if panel.empty:
                continue

            # Skip non-DatetimeIndex panels (e.g. integer range index)
            # — they cannot be unioned with DatetimeIndex target dates
            if not isinstance(panel.index, pd.DatetimeIndex):
                panels[fname] = panel.reindex(target)
                continue

            n_existing = len(panel)
            # Reindex to union of panel dates and target dates,
            # so forward-fill works even when panel dates don't overlap with target dates
            all_dates = panel.index.union(target)
            filled = panel.reindex(all_dates)

            # Vectorized gap guard — replaces per-column Python loop
            # Track positions that were originally non-NaN (before ffill)
            valid_before = filled.notna().values

            # Forward-fill
            filled = filled.ffill()

            # Build date matrix: each cell = date of that row
            n_rows, n_cols = filled.shape
            if n_rows >= 2 and n_cols > 0:
                row_dates = np.broadcast_to(
                    np.array(all_dates, dtype="datetime64[ns]").reshape(-1, 1),
                    (n_rows, n_cols),
                )
                # Only keep dates where originally valid; forward-fill along axis 0
                last_valid = np.where(valid_before, row_dates, np.datetime64("NaT"))
                # Forward-fill NaT-valid array using int64 maximum.accumulate
                # (dates increase downward; we want the MOST-recent valid date)
                i8_view = last_valid.view("i8")
                i8_min = np.iinfo(np.int64).min
                np.maximum.accumulate(
                    np.where(np.isnat(last_valid), i8_min, i8_view),
                    axis=0,
                    out=i8_view,
                )
                last_valid = last_valid.view("datetime64[ns]")
                # Calendar days since last valid
                gap = (row_dates - last_valid).astype("timedelta64[ns]").astype("i8")
                gap = gap / (24 * 3600 * 10**9)  # nanoseconds → days
                over_limit = (gap > max_gap_days) & ~np.isnat(last_valid)
                n_over = int(over_limit.sum())
                if n_over > 0:
                    filled = filled.where(
                        ~pd.DataFrame(
                            over_limit, index=filled.index, columns=filled.columns
                        ),
                        np.nan,
                    )
                    total_masked += n_over

            # Select only target dates for output
            panels[fname] = filled.reindex(target)
            total_filled += len(filled) - n_existing

    logger.info(
        "Forward-filled factor panels: %d new entries, %d masked (max_gap=%d)",
        total_filled,
        total_masked,
        max_gap_days,
    )
    return dim_factors


# BUGFIX: always return pd.DataFrame, never dict
def load_daily_returns(
    cache_dir: str = "data_cache",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """
    加载每日收益率（change_pct），返回 {factor_name: DataFrame(date × symbol)} 格式。

    从 market_data/daily/stock_daily/ 分区读取 change_pct 列。
    输出格式与_load_factor_panels 相同，可直接用于 compute_factor_long_short_return。

    Returns:
        DataFrame(index=date, columns=symbol, values=daily return in %)
        或空 DataFrame（无数据时）
    """
    t0 = time.time()
    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        logger.warning("Market data not found at %s", base)
        return pd.DataFrame()

    s_dt = pd.to_datetime(start_date) if start_date else pd.Timestamp("2000-01-01")
    e_dt = pd.to_datetime(end_date) if end_date else pd.Timestamp("2030-12-31")

    # Scan partition dirs: format date=YYYY-MM-DD/ or coarse *.parquet
    partition_dirs = sorted(base.glob("date=*"))
    coarse_files = sorted(
        f for f in base.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")
    )
    if not partition_dirs and not coarse_files:
        logger.warning("No partition dirs or parquet files found in %s", base)
        return pd.DataFrame()

    # 走 FactorCache.load_market_panel 加载 close + pre_close
    # stock_daily schema: open/high/low/close/pre_close/amplitude/volume/amount/turnover_rate
    # 没有 change_pct 列，需要从 close & pre_close 计算
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(
        start_date, end_date, columns=["close", "pre_close"]
    )
    if not ohlcv or "close" not in ohlcv or "pre_close" not in ohlcv:
        logger.warning(
            "No close/pre_close data for %s → %s; trying close-only fallback",
            start_date,
            end_date,
        )
        # 最后兜底：仅用 close 的链式 returns
        close_ohlcv = cache.load_market_panel(start_date, end_date, columns=["close"])
        if not close_ohlcv or "close" not in close_ohlcv:
            logger.warning("No close data either for %s → %s", start_date, end_date)
            return pd.DataFrame()
        close_panel = (
            close_ohlcv["close"].apply(pd.to_numeric, errors="coerce").sort_index()
        )
        dates = close_panel.index.sort_values()
        ret_rows = []
        for i in range(1, len(dates)):
            dt_curr = dates[i]
            dt_prev = dates[i - 1]
            prev_close = close_panel.loc[dt_prev]
            curr_close = close_panel.loc[dt_curr]
            ret_pct = (curr_close - prev_close) / prev_close * 100
            ret_rows.append(ret_pct.to_frame(dt_curr).T)
        if not ret_rows:
            return pd.DataFrame()
        ret_panel = pd.concat(ret_rows)
        ret_panel.index.name = "date"
        logger.info("Computed returns from close chain: %d dates", len(ret_panel))
        return ret_panel

    # 标准路径：用 close/pre_close 直接计算 returns（更精确，包含除权场景）
    close_panel = ohlcv["close"].apply(pd.to_numeric, errors="coerce").sort_index()
    pre_panel = ohlcv["pre_close"].apply(pd.to_numeric, errors="coerce").sort_index()
    # 公式：ret_pct = (close - pre_close) / pre_close * 100
    # 仅当 pre_close > 0 时计算（防 0 除）
    safe_pre = pre_panel.where(pre_panel > 0)
    ret_panel = (close_panel - safe_pre) / safe_pre * 100
    ret_panel = ret_panel.where(
        (ret_panel >= -50) & (ret_panel <= 50)
    )  # 滤掉涨跌停外的异常值
    ret_panel.index.name = "date"
    logger.info(
        "Computed returns from close/pre_close: %d dates, %d symbols",
        len(ret_panel),
        len(ret_panel.columns),
    )
    # 数据质量过滤
    MIN_SYMBOLS_RET = 500
    MIN_UNIQUE_PCT = 50
    bad_dates = []
    for dt in ret_panel.index:
        row = ret_panel.loc[dt].dropna()
        if len(row) < MIN_SYMBOLS_RET or row.nunique() < MIN_UNIQUE_PCT:
            bad_dates.append(dt)
    if bad_dates:
        logger.warning(
            "Return data quality: removing %d/%d dates with < %d symbols or < %d unique returns",
            len(bad_dates),
            len(ret_panel),
            MIN_SYMBOLS_RET,
            MIN_UNIQUE_PCT,
        )
        ret_panel = ret_panel.drop(index=bad_dates)
    return ret_panel

    logger.info(
        "Loaded daily returns: %d dates, %d symbols (%.1fs)",
        len(ret_panel),
        len(ret_panel.columns),
        time.time() - t0,
    )
    return ret_panel
