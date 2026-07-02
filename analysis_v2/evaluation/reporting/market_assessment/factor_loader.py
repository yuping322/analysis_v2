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
        # Quality 因子（ACCRUAL, retained_earnings, peg_ratio）不在缓存中
        # Dividend 稳定性（dividend_consistency_3y）不在缓存中
        # volatility_120 仅批处理（46 stocks），beta_raw_extra 仅 5 notna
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
        ],
        "invert": [
            "volatility_20", "volatility_60",
            "downside_risk", "var_95_20",
            "max_drawdown_20",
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
        # size / non_linear_size_cs 在生产层不可用；
        # 使用 natural_log_of_market_cap / non_linear_size / cube_of_size
        # 作为市值代理（5500+ stocks，全覆盖）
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
        "factors": [
            # 情绪指标（生产级 4300+ stocks）
            "ar", "br",
            "psy", "vr",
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
        ],
        "invert": [],
        "min_factors": 3,
    },
    # ═══ 扩展维度（8D/15D 补充） ═══
    "CashFlow": {
        "factors": [],
        "invert": [],
        "min_factors": 1,
    },
    "Leverage": {
        "factors": [],
        "invert": [],
        "min_factors": 1,
    },
    "Efficiency": {
        "factors": [],
        "invert": [],
        "min_factors": 1,
    },
    "Liquidity": {
        "factors": [],
        "invert": [],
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
        "factors": [
            "volatility_20",
            "var_95_20",
            "max_drawdown_20",
        ],
        "invert": [
            "volatility_20",
            "var_95_20",
            "max_drawdown_20",
        ],
        "min_factors": 2,
    },
    "Trend": {
        "factors": [],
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
        "factors": [],
        "invert": [],
        "min_factors": 1,
    },
    "Macro": {
        "factors": [],
        "invert": [],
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
            "money_flow_20",
            "cmf_20",
            "mawvad",
            "wvad",
            "volume_ratio_20",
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
# 废弃维度 — 因子仅在批处理文件中有数据，每日覆盖不足
# CashFlow/Leverage/Efficiency/Liquidity/Trend/Growth/Macro/Sector
# 的因子仅对8-46只股票有值，无法用于日频截面分析
DEPRECATED_DIMS = {"CashFlow", "Leverage", "Efficiency", "Liquidity", "Trend", "Growth", "Macro", "Sector"}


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
        logger.warning("No factor date dirs found in years %s for %s → %s",
                       target_years, start_date, end_date)
        return {}

    logger.info("Loading %d date directories from %d year(s) (%s → %s)...",
                len(all_dirs), len(target_years), start_date, end_date)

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

    # 2. 检测并移除全零日期（从原始数据逐日检查所有数值列）
    zero = _detect_zero_dates_v2(raw)
    if zero:
        logger.warning("Removing %d zero dates: %s", len(zero), zero)
        raw = raw[~raw["date"].isin(pd.to_datetime(zero))]

    # 3. Rebuild panels and check for clone dates (panel-level duplicate detection)
    panels = _build_factor_panels(raw)
    clone_dates = _find_clone_dates_in_panels(panels)
    if clone_dates:
        logger.warning("Removing %d clone dates from panels", len(clone_dates))
        for key in list(panels.keys()):
            panels[key] = panels[key][~panels[key].index.isin(pd.to_datetime(clone_dates))]
        logger.info("After clone removal: %d dates remaining", len(panels[next(iter(panels))]) if panels else 0)
    # ── Data quality tracking ──
    _DATA_QUALITY_CACHE.clear()
    # Define before use
    _dq_factors = [f for cfg in DIMENSION_FACTOR_MAP.values() for f in cfg["factors"] if f in panels]
    _dq_panels = {k: panels[k] for k in _dq_factors}
    _DATA_QUALITY_CACHE["n_total_dates"] = _compute_median_dates_count(_dq_panels)
    _DATA_QUALITY_CACHE["n_total_factors"] = len(_dq_factors)
    _DATA_QUALITY_CACHE["n_symbols_cross_section"] = _compute_median_symbol_count(_dq_panels)
    nan_ratios = {}
    for f in _dq_factors:
        valid = panels[f].notna().mean().mean()
        nan_ratios[f] = float(1.0 - valid)
    _DATA_QUALITY_CACHE["nan_ratios"] = nan_ratios
    
    # Number of factors with NaN > 50%
    high_nan = [k for k, v in nan_ratios.items() if v > 0.5]
    _DATA_QUALITY_CACHE["high_nan_factors"] = high_nan
    if high_nan:
        logger.warning("Data quality: %d/%d key factors have >50%% NaN: %s",
                       len(high_nan), len(nan_ratios), high_nan[:10])

    return panels



def _detect_flat_dates_raw(
    raw: pd.DataFrame,
    n_consecutive: int = 3,
    threshold: float = 0.99,
    sample_cols: int = 200,
) -> list[str]:
    """
    检测原始数据中的平板日期（重复因子值）。

    增强版本 — 两种检测方法：
      1. 序列检测：连续 n 天 >threshold% 的因子截面均值与前一天完全一致
      2. 成对克隆检测：某一天的因子均值向量与更早的某天 >threshold% 一致

    典型场景: data pipeline 中因子计算未运行，同一组因子重复写入了多个日期
    （如 2026-05-22 到 05-29 共 6 天存在克隆数据）。
    """
    cols = [c for c in raw.columns if c not in ("date", "symbol")]
    if len(cols) < 5:
        return []

    # Sample columns for efficiency
    sampled = cols[:min(sample_cols, len(cols))]

    # Daily cross-sectional mean for each sampled column
    daily_means = raw.groupby("date")[sampled].mean(numeric_only=True)

    # ── Method 1: Sequential streak detection ──
    diff_seq = daily_means.diff().abs()
    same_frac_seq = (diff_seq < 1e-10).mean(axis=1)

    # ── Method 2: Pairwise exact-match (clone) detection ──
    is_clone = pd.Series(False, index=daily_means.index)
    dates_list = list(daily_means.index)
    for i in range(1, len(dates_list)):
        dt_i = dates_list[i]
        for j in range(0, i):
            dt_j = dates_list[j]
            same_cols = (abs(daily_means.loc[dt_i] - daily_means.loc[dt_j]) < 1e-10).sum()
            pct = same_cols / len(sampled)
            if pct > threshold:
                is_clone.loc[dt_i] = True
                break

    # Combine both methods
    flagged = (same_frac_seq > threshold) | is_clone

    # Sequential streak detection (require n_consecutive+)
    result: list[str] = []
    is_suspect = flagged.astype(int)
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

    # Always include pairwise clone dates (even if < n_consecutive)
    for dt, is_cl in is_clone.items():
        if is_cl and str(dt.date()) not in result:
            result.append(str(dt.date()))

    result = sorted(set(result))

    if result:
        logger.warning("Flat date detection: %d dates flagged: %s .. %s",
                       len(result), result[0], result[-1])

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
        logger.warning("Zero date detection (raw): %d zero dates: %s", len(zero_dates), zero_dates)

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
    for fname, panel in panels.items():
        all_dates = all_dates.union(panel.index)
    all_dates = all_dates.sort_values()

    zero_dates: list[str] = []
    for dt in all_dates:
        is_zero = True
        n_checked = 0
        for fname, panel in panels.items():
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
        logger.warning("Zero date detection (panel): %d zero dates: %s", len(zero_dates), zero_dates)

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



def get_data_quality_report() -> dict:
    """返回最近一次因子加载的数据质量报告。"""
    return dict(_DATA_QUALITY_CACHE)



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
_DATA_QUALITY_CACHE: dict[str, any] = {}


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

def _build_factor_panels(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """从合并后的原始数据构建因子面板字典 {因子名: DataFrame(date × symbol)}。"""
    panels: dict[str, pd.DataFrame] = {}
    factor_cols = [c for c in raw.columns if c not in ("date", "symbol")]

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
    match_frac: float = 0.6,
) -> list[str]:
    """
    在已构建的因子面板中检测克隆日期（两个不同日期的因子截面均值完全一致）。

    对每对相邻日期，检查所有因子面板的截面均值。如果 >match_frac 比例的因子面板
    在两个日期上的均值完全相同（abs diff < 1e-10），判定为克隆。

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
    n_panels = len(panels)

    # Compare each pair of consecutive dates
    for i in range(len(all_dates)):
        dt_curr = all_dates[i]
        for j in range(i + 1, len(all_dates)):
            dt_next = all_dates[j]
            n_matched = 0
            n_checked = 0

            for fname, panel in panels.items():
                if dt_curr not in panel.index or dt_next not in panel.index:
                    continue
                curr_mean = float(panel.loc[dt_curr].dropna().mean())
                next_mean = float(panel.loc[dt_next].dropna().mean())
                n_checked += 1
                if abs(curr_mean - next_mean) < 1e-10:
                    n_matched += 1

            if n_checked >= 5 and (n_matched / max(n_checked, 1)) >= 0.95:
                # dt_next is a clone of dt_curr
                clone_dates.append(str(dt_next.date()))
                break  # No need to check more dates for this dt_next

    result = sorted(set(clone_dates))
    if result:
        logger.warning("Panel-level clone detection: %d clone dates: %s",
                       len(result), result)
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
    import pandas as pd
    import numpy as np

    target = pd.DatetimeIndex(sorted(target_dates))
    total_before = sum(len(p) for dim in dim_factors.values() for p in dim.values())
    total_filled = 0
    total_masked = 0

    for dim, panels in dim_factors.items():
        for fname in list(panels.keys()):
            panel = panels[fname]
            if panel.empty:
                continue

            n_existing = len(panel)
            filled = panel.reindex(target)

            # Track which positions were originally non-NaN (before ffill)
            valid_locations = filled.notna()

            # Forward-fill
            filled = filled.ffill()

            # Gap guard: mask values where ffill gap > max_gap_days
            target_series = target.to_series()
            for col in filled.columns:
                col_valid = valid_locations[col]
                if not col_valid.any():
                    continue
                # Last valid date for each position (ffilled on dates themselves)
                last_valid = target_series.where(col_valid).ffill()
                # Calendar days since last valid observation
                gap_days = (target_series - last_valid).dt.days.fillna(max_gap_days + 1)
                gap_days[col_valid] = 0
                over_limit = gap_days > max_gap_days
                n_over = int(over_limit.sum())
                if n_over > 0:
                    filled.loc[over_limit, col] = np.nan
                    total_masked += n_over

            panels[fname] = filled
            total_filled += len(filled) - n_existing

    logger.info(
        "Forward-filled factor panels: %d new entries, %d masked (max_gap=%d)",
        total_filled, total_masked, max_gap_days,
    )
    return dim_factors


def load_daily_returns(
    cache_dir: str = "data_cache",
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, pd.DataFrame]:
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
        return {}

    s_dt = pd.to_datetime(start_date) if start_date else pd.Timestamp("2000-01-01")
    e_dt = pd.to_datetime(end_date) if end_date else pd.Timestamp("2030-12-31")

    # Scan partition dirs: format date=YYYY-MM-DD/
    partition_dirs = sorted(base.glob("date=*"))
    if not partition_dirs:
        logger.warning("No partition dirs found in %s", base)
        return {}

    records = []
    n_read = 0
    for pdir in partition_dirs:
        try:
            dt_str = pdir.name.replace("date=", "")
            dt = pd.to_datetime(dt_str)
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue

        parquets = list(pdir.glob("*.parquet"))
        for fp in parquets:
            try:
                df = pd.read_parquet(fp, columns=["symbol", "change_pct"])
                df["date"] = dt
                df["symbol"] = df["symbol"].str.lower()
                records.append(df[["date", "symbol", "change_pct"]])
                n_read += 1
                break  # Only one parquet per partition
            except Exception:
                continue

    if not records:
        logger.warning("No return data loaded from %s (%s → %s)",
                       base, start_date, end_date)
        return {}

    raw = pd.concat(records, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])

    # Build panel (date × symbol)
    ret_panel = raw.pivot_table(
        index="date", columns="symbol", values="change_pct", aggfunc="first",
    )
    ret_panel = ret_panel.apply(pd.to_numeric, errors="coerce")
    ret_panel = ret_panel.sort_index()

    # ── Data quality: filter corrupted dates ──
    # Some dates may have only 1 row or very few unique change_pct values
    # due to incomplete data sync. Remove those to avoid misleading results.
    MIN_SYMBOLS_RET = 500
    MIN_UNIQUE_PCT = 50
    bad_dates = []
    for dt in ret_panel.index:
        row = ret_panel.loc[dt].dropna()
        n_symbols = len(row)
        n_unique = row.nunique()
        if n_symbols < MIN_SYMBOLS_RET or n_unique < MIN_UNIQUE_PCT:
            bad_dates.append((dt, n_symbols, n_unique))

    if bad_dates:
        logger.warning(
            "Return data quality: removing %d/%d dates with < %d symbols or < %d unique returns",
            len(bad_dates), len(ret_panel), MIN_SYMBOLS_RET, MIN_UNIQUE_PCT,
        )
        for dt, ns, nu in bad_dates:
            logger.info("  Removed %s: %d symbols, %d unique change_pct", dt.date(), ns, nu)
        ret_panel = ret_panel.drop(index=[dt for dt, _, _ in bad_dates])


    logger.info(
        "Loaded daily returns: %d dates, %d symbols (%.1fs)",
        len(ret_panel), len(ret_panel.columns), time.time() - t0,
    )

    return ret_panel
