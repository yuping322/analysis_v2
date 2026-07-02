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
import logging
import time
from pathlib import Path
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
        "factors": [
            # Quality — 质量
            "ACCRUAL",
            "retained_earnings",
            "PEG",
            # Value — 估值便宜
            "pb_ratio",
            "pe_ratio",
            "ps_ratio",
            "dividend_yield_ratio",
            "close_max_div_min_1m",
            # LowVol — 低波动
            "volatility_20",
            "volatility_60",
            "volatility_120",
            "downside_risk",
            "var_95_20",
            "beta_raw_extra",
            "max_drawdown_20",
            # Dividend — 分红
            "dividend_consistency_3y",
        ],
        "invert": [
            "volatility_20", "volatility_60", "volatility_120",
            "downside_risk", "var_95_20",
            "beta_raw_extra", "max_drawdown_20",
        ],
        "min_factors": 3,
    },
    "Alpha": {
        "factors": [
            # Momentum — 价格动量
            "momentum",
            "price_1m",
            "price_3m",
            "price_1y",
            "factor_momentum",
            "plrc_6",
            "plrc_12",
            "plrc_24",
            "trix_5",
            "trix_10",
            "bbic",
            "bull_power",
            "cr_20",
            "mom_1y",
            # Return derived
            "price_momentum_strength",
            "momentum_acceleration",
            # SmartMoney
            "vpin_20",
        ],
        "invert": [],
        "min_factors": 3,
    },
    "SMB": {
        "factors": [
            "size",
            "natural_log_of_market_cap",
            "non_linear_size",
            "cube_of_size",
            "non_linear_size_cs",
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Theme": {
        "factors": [
            # Sentiment
            "ar", "br",
            "psy", "vr",
            # Volume/Flow
            "cmf_20",
            "force_index",
            "obv_slope",
            "money_flow_20",
            "wvad", "vmacd",
            "volume_ratio_20",
            "mawvad",
            # Pattern
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_location_value",
        ],
        "invert": [],
        "min_factors": 3,
    },
    # ═══ 扩展维度（8D/15D 补充） ═══
    "CashFlow": {
        "factors": [
            "ACCRUAL",
            "close_open_ratio",
            "liquidity",
            "liquidity_barra",
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Leverage": {
        "factors": [
            "DELTA_LEVER",
            "DLTA_LIQUID",
            "financial_assets",
            "capitalization",
        ],
        "invert": ["DELTA_LEVER", "DLTA_LIQUID"],
        "min_factors": 1,
    },
    "Efficiency": {
        "factors": [
            "efficiency_ratio_20",
            "breakout_strength_20",
            "kama_ratio_20",
            "relative_strength",
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Liquidity": {
        "factors": [
            "circulating_market_cap",
            "turnover_ratio",
            "turnover_mean_1m",
            "average_share_turnover_quarterly",
            "amt_1m_3m",
            "ln_volume_mean_1m",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "VolumePrice": {
        "factors": [
            "price_vwma_ratio",
            "tvma_20",
            "vwma_20",
            "volume_ma_ratio",
            "volume_zscore_20",
            "amount_ratio",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "VolatilityRisk": {
        "factors": [
            "variance_20", "variance_60", "variance_120",
            "kurtosis_20", "kurtosis_60", "kurtosis_120",
            "skewness_20", "skewness_60", "skewness_120",
            "garman_klass_vol_20",
            "parkinson_vol_20",
            "vol_expand_ratio",
            "atr_norm",
            "consolidation_60",
        ],
        "invert": [
            "variance_20", "variance_60", "variance_120",
            "kurtosis_20", "kurtosis_60", "kurtosis_120",
            "garman_klass_vol_20", "parkinson_vol_20",
            "vol_expand_ratio", "atr_norm",
            "consolidation_60",
        ],
        "min_factors": 3,
    },
    "Trend": {
        "factors": [
            "ma_5", "ma_10", "ma_20", "ma_60", "ma_120",
            "ema_10", "ema_12", "ema_20", "ema_26",
            "emac_5", "emac_10", "emac_12", "emac_20", "emac_60", "emac_120",
            "a_ema_5",
            "ma_multi_align",
            "boll_pct_b",
            "boll_width",
        ],
        "invert": [],
        "min_factors": 3,
    },
    "Pattern": {
        "factors": [
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_location_value",
            "close_open_ratio",
            "high_low_ratio",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "Dividend": {
        "factors": [
            "dividend_yield_ratio",
            "dividend_consistency_3y",
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Growth": {
        "factors": [
            "PEG",
            "retained_earnings",
            "mom_1y",
            "relative_strength",
        ],
        "invert": [],
        "min_factors": 1,
    },
    "Macro": {
        "factors": [
            "fx_beta",
            "fx_vol",
            "gold_beta",
            "gold_change_pct",
            "gold_ts_momentum",
            "liquidity_beta",
            "shibor_ts_momentum",
        ],
        "invert": ["fx_beta", "fx_vol", "gold_beta"],
        "min_factors": 1,
    },
    "Sector": {
        "factors": [
            "agriculture_forestry_fishery",
            "automobile", "banking", "building_decoration",
            "building_materials", "chemical", "communications", "computer",
            "defense_industry", "electrical_equipment", "electronics",
            "environmental_protection", "food_beverage", "healthcare",
            "household_appliances", "leisure_services", "light_manufacturing",
            "materials", "media", "medical_biology", "non_bank_financial",
            "nonferrous_metals", "oil_petrochemical", "other",
            "public_utilities", "real_estate", "retail_trade",
            "steel", "textile_apparel", "transportation",
        ],
        "invert": [],
        "min_factors": 5,
    },
    "Flow": {
        "factors": [
            "force_index",
            "obv_slope",
            "money_flow_20",
            "cmf_20",
            "mawvad",
            "wvad",
            "volume_ratio_20",
            "volume_zscore_20",
        ],
        "invert": [],
        "min_factors": 2,
    },
}

# ── 预设维度集 ──
PRESETS: dict[str, list[str]] = {
    "4d": ["Defense", "Alpha", "SMB", "Theme"],
    "8d": [
        "Defense", "Alpha", "SMB", "Theme",
        "CashFlow", "Leverage", "Efficiency", "Liquidity",
    ],
    "15d": [
        "Defense", "Alpha", "SMB", "Theme",
        "VolumePrice", "VolatilityRisk", "Pattern", "Trend",
        "Dividend", "Growth", "Macro", "Sector", "Flow", "Liquidity",
    ],
}

# 已废弃的维度
DEPRECATED_DIMS = {"CashFlow", "Leverage", "Efficiency"}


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
) -> dict[str, pd.DataFrame]:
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

    # Collect date directories
    all_dirs = sorted(base.glob("*/20*/"))
    if start_date and end_date:
        s_dt = pd.to_datetime(start_date)
        e_dt = pd.to_datetime(end_date)
        filtered = []
        for d in all_dirs:
            try:
                dt = pd.to_datetime(d.name.split("/")[-1])
                if s_dt <= dt <= e_dt:
                    filtered.append(d)
            except:
                pass
        all_dirs = filtered

    if not all_dirs:
        logger.warning("No factor date dirs found")
        return {}

    logger.info("Loading %d date directories...", len(all_dirs))

    # NOTE: merge ALL files (batch + production). Batch files have 5779 rows of real
    # factor data (momentum, volatility, alpha101, barra, etc.). Production files add
    # 220+ columns of their own. Overlapping columns are deduped in merge below.
    # The old PRODUCTION_FILES filter was removed because it threw away batch files,
    # leaving most factor panels empty NaN (see handoff_20260702 for root cause).

    merged_dfs = []
    for d in all_dirs:
        date_str = d.name
        parquets = sorted(d.glob("factors_*.parquet"))
        if not parquets:
            continue

        # 1. Read all files, normalize dtypes, skip raw_* columns
        date_dfs: list[pd.DataFrame] = []
        for fp in parquets:
            try:
                df = pd.read_parquet(fp)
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

        # 3. Merge all files for this date
        try:
            merged = date_dfs[0]
            for df in date_dfs[1:]:
                # Drop overlapping columns from incoming df to avoid _x/_y suffixes
                existing = set(merged.columns) - {"date", "symbol"}
                incoming = set(df.columns) - {"date", "symbol"}
                overlap = existing & incoming
                if overlap:
                    df = df.drop(columns=list(overlap))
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
        len(raw), raw["symbol"].nunique(), raw["date"].nunique(),
        time.time() - t0,
    )

    # ── 数据质量过滤 ──
    # 1. 检测并移除平板日期（连续 N 天因子值完全相同）
    flat = _detect_flat_dates_raw(raw)
    if flat:
        logger.warning("Removing %d flat dates: %s .. %s",
                       len(flat), flat[0], flat[-1])
        raw = raw[~raw["date"].isin(pd.to_datetime(flat))]

    # Build panels for each factor column (skip raw_*)
    panels: dict[str, pd.DataFrame] = {}
    factor_cols = [c for c in raw.columns
                   if c not in ("date", "symbol")]

    for col in factor_cols:
        try:
            panel = raw.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            panel = panel.apply(pd.to_numeric, errors="coerce")
            panel.index = pd.to_datetime(panel.index)
            panel = panel.sort_index()
            panels[col] = panel
        except Exception:
            continue

    logger.info("Built %d factor panels (%.1fs)", len(panels), time.time() - t0)
    return panels


def _detect_flat_dates_raw(
    raw: pd.DataFrame,
    n_consecutive: int = 4,
    threshold: float = 0.6,
    sample_cols: int = 200,
) -> list[str]:
    """
    检测原始数据中的平板日期（连续多天 >60% 因子值完全相同）。

    原理：对每个日期，计算与前一日相比有多少比例的因子列的截面均值完全相同。
    如果连续 n_consecutive+ 天该比例 > threshold，判定为平板日期。

    典型场景: data pipeline 中因子计算未运行，同一组因子重复写入了多个日期
    （如 2026-05-25 → 05-29 共 5 天 >64% 列完全相同）。
    """
    cols = [c for c in raw.columns if c not in ("date", "symbol")]
    if len(cols) < 5:
        return []

    # Sample columns for efficiency
    step = max(1, len(cols) // sample_cols)
    sampled = cols[::step][:sample_cols]

    # Daily cross-sectional mean for each sampled column
    daily_means = raw.groupby("date")[sampled].mean(numeric_only=True)

    # Fraction of columns with identical mean vs previous date
    diff = daily_means.diff().abs()
    same_frac = (diff < 1e-10).mean(axis=1)

    # Find streaks where same_frac > threshold for n_consecutive+ dates
    is_suspect = (same_frac > threshold).astype(int)
    result: list[str] = []
    in_streak = False
    streak_dates: list[str] = []

    for dt, flag in is_suspect.items():
        if flag:
            streak_dates.append(str(dt.date()))
            in_streak = True
        else:
            if in_streak and len(streak_dates) >= n_consecutive:
                result.extend(streak_dates)
            streak_dates = []
            in_streak = False

    if in_streak and len(streak_dates) >= n_consecutive:
        result.extend(streak_dates)

    return sorted(set(result))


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
        logger.warning("Unknown dimensions: %s. Available: %s",
                       unknown, list(dim_config.keys()))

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
                dim, n_available, len(wanted), min_needed,
            )

        result[dim] = dim_panels

    return result


def summarize_availability(
    dims: list[str] | None = None,
    cache_dir: str = "data_cache",
    start_date: str = "2026-01-01",
    end_date: str = "2026-07-01",
) -> dict:
    """总结因子可用性，返回每个维度的匹配/缺失情况。"""
    if dims is None:
        dims = get_preset("4d")

    panels = _load_factor_panels_cached(cache_dir, start_date, end_date)
    available = set(panels.keys())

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
    panels = _load_factor_panels_cached(start_date="2026-01-01", end_date="2026-07-01")
    print(f"  Total factor panels: {len(panels)}")
    if panels:
        first_key = next(iter(panels))
        print(f"  Panel dates: {len(panels[first_key])}")
        print(f"  Date range: {panels[first_key].index[0].date()} → {panels[first_key].index[-1].date()}")

# ── Module-level cache to avoid double-loading ──
_FACTOR_PANELS_CACHE: dict[str, dict[str, pd.DataFrame]] = {}


def _clear_cache() -> None:
    """Clear the factor panels cache (for testing)."""
    _FACTOR_PANELS_CACHE.clear()


def _load_factor_panels_cached(
    cache_dir: str = "data_cache",
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Cached version of _load_factor_panels.
    
    Caches by (cache_dir, start_date, end_date) tuple.
    Subsequent calls with the same parameters return the cached result instantly.
    """
    key = f"{cache_dir}|{start_date}|{end_date}"
    if key in _FACTOR_PANELS_CACHE:
        logger.debug("Using cached factor panels (%d factors)", len(_FACTOR_PANELS_CACHE[key]))
        return _FACTOR_PANELS_CACHE[key]
    
    panels = _load_factor_panels(cache_dir, start_date, end_date)
    _FACTOR_PANELS_CACHE[key] = panels
    return panels
