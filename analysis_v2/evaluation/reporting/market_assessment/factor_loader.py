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

import numpy as np
import pandas as pd

# ── Factor fallback from market_data ──
from typing import Any
import hashlib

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
        "VolumePrice", "VolatilityRisk", "Pattern", "Flow",
    ],
    "15d": [
        "Defense", "Alpha", "SMB", "Theme",
        "VolumePrice", "VolatilityRisk", "Pattern", "Flow",
        "Dividend", "Sector",
        "CashFlow", "Leverage", "Efficiency", "Trend", "Growth",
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

    # 1. 检测并移除平板日期（V2: 逐个parquet源独立检测内容哈希）
    flat = _detect_flat_dates_raw_v2(all_dirs)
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

    # 4. 填补缺失因子的日期 — 从 market_data OHLCV 计算基本因子
    gap_dates = _check_market_data_gaps(all_dirs, cache_dir)
    # Filter gaps to analysis date range only
    if gap_dates:
        gap_dates = {
            ds: files for ds, files in gap_dates.items()
            if s_dt <= pd.to_datetime(ds) <= e_dt
        }
    if gap_dates:
        missing_dates = sorted(gap_dates.keys())
        logger.warning(
            "Factor cache gaps: %d dates with market_data but no factor cache: %s .. %s",
            len(missing_dates), missing_dates[0], missing_dates[-1],
        )
        fallback_panels = _compute_missing_factor_panels(missing_dates, cache_dir)
        if fallback_panels:
            n_merged = 0
            for fname, fb_panel in fallback_panels.items():
                if fb_panel.empty:
                    continue
                if fname in panels:
                    existing = panels[fname]
                    merged = pd.concat([existing, fb_panel])
                    merged = merged[~merged.index.duplicated(keep="last")]
                    merged = merged.sort_index()
                    panels[fname] = merged
                else:
                    panels[fname] = fb_panel
                n_merged += 1
            logger.info("Fallback integrated: %d factor panels for %d dates from OHLCV", n_merged, len(missing_dates))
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



def _check_market_data_gaps(factor_dirs: list[Path], cache_dir: str = "data_cache") -> dict[str, list[str]]:
    """
    Find dates where market_data exists but factor cache is missing.
    Returns {date_str: [parquet_file_paths]}
    """
    gaps: dict[str, list[str]] = {}
    factor_dates = {d.name for d in factor_dirs}
    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        return gaps
    for pdir in sorted(base.iterdir()):
        if not pdir.is_dir():
            continue
        try:
            ds = pdir.name.replace("date=", "")
            pd.to_datetime(ds)
        except Exception:
            continue
        if ds not in factor_dates:
            parquets = list(pdir.glob("*.parquet"))
            if parquets:
                gaps[ds] = [str(p) for p in parquets]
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
    for d in all_date_dirs:
        ds = d.name
        for src in parquet_sources:
            fp = d / src
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(fp)
                num_cols = [c for c in df.columns
                            if df[c].dtype in ('float64', 'float32', 'int64', 'int32')
                            and c not in ('symbol', 'date', '__fragment_index',
                                         '__batch_index', '__last_in_fragment', '__filename')]
                if not num_cols:
                    continue
                means_tuple = tuple(round(float(df[c].dropna().mean()), 8) for c in num_cols)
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
    dimension_sources = {'factors_financial.parquet', 'factors_sentiment.parquet', 'factors_volume.parquet'}
    all_flagged = set()
    for d in all_date_dirs:
        ds = d.name
        n_dim = sum(1 for s in dimension_sources if ds in source_flat_dates.get(s, set()))
        n_all = sum(1 for s in parquet_sources if ds in source_flat_dates.get(s, set()))
        if n_dim >= 2 or n_all >= 3:
            all_flagged.add(ds)

    result = sorted(all_flagged)
    if result:
        for src in parquet_sources:
            flagged = [ds for ds in result if ds in source_flat_dates.get(src, set())]
            if flagged:
                logger.warning("  %s: %d flat dates (e.g. %s)", src, len(flagged), flagged[0])
        logger.warning("V2 flat detection: %d dates flagged: %s .. %s",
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
    
    records = []
    for ds in dates:
        pdir = base / f"date={ds}"
        if not pdir.exists():
            continue
        fp = list(pdir.glob("*.parquet"))
        if not fp:
            continue
        try:
            df = pd.read_parquet(fp[0], columns=["symbol", "open", "high", "low", "close", "volume", "amount", "change_pct"])
            df["date"] = ds
            df["symbol"] = df["symbol"].str.lower()
            records.append(df)
        except Exception:
            continue
    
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
        dr = float(np.nanstd(neg_rets[-20:])) if len(neg_rets) >= 5 and len(daily_ret) >= 20 else np.nan
        
        # VaR 95% over 20d
        var95 = float(np.percentile(daily_ret[-20:], 5)) if len(daily_ret) >= 20 else np.nan
        
        # Max drawdown over 20d
        if len(daily_ret) >= 20:
            cum_ret = np.cumprod(1 + daily_ret[-20:] / 100)
            running_max = np.maximum.accumulate(cum_ret)
            dd = (cum_ret / running_max - 1)
            mdd = float(np.min(dd))
        else:
            mdd = np.nan
        
        # — Price Momentum —
        closes = sdf["close"].values
        price_1m = float((closes[-1] / closes[max(0, len(closes)-22)] - 1) * 100) if len(closes) >= 22 else np.nan
        price_3m = float((closes[-1] / closes[max(0, len(closes)-63)] - 1) * 100) if len(closes) >= 63 else np.nan
        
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
        vol_ratio = float(vol / np.mean(volumes[-20:])) if len(volumes) >= 20 and np.mean(volumes[-20:]) > 0 else np.nan
        
        # force_index = (close - prev_close) * volume
        fi = float((c - sdf["close"].iloc[-2]) * vol) if len(sdf) >= 2 else np.nan
        
        # — Sentiment (simplified) —
        psy_val = float(np.mean(daily_ret[-12:] > 0) * 100) if len(daily_ret) >= 12 else np.nan
        
        # AR = (sum(high - open) / sum(open - low)) * 100 over N days
        if len(sdf) >= 26 and "high" in sdf.columns and "open" in sdf.columns and "low" in sdf.columns:
            ar_val = float(np.sum(sdf["high"].values[-26:] - sdf["open"].values[-26:]) / 
                          max(np.sum(sdf["open"].values[-26:] - sdf["low"].values[-26:]), 1) * 100)
        else:
            ar_val = np.nan
        
        # BR = (sum(high - prev_close) / sum(prev_close - low)) * 100
        if len(sdf) >= 26 and "high" in sdf.columns and "low" in sdf.columns:
            prev_close = np.roll(sdf["close"].values, 1)
            prev_close[0] = prev_close[1]  # handle first element
            br_val = float(np.sum(sdf["high"].values[-26:] - prev_close[-26:]) /
                          max(np.sum(prev_close[-26:] - sdf["low"].values[-26:]), 1) * 100)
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
            "money_flow_20": float(np.mean(amounts[-20:])) if len(amounts) >= 20 else np.nan,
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
) -> dict[str, pd.DataFrame]:
    """
    For dates where factor cache is missing but market_data exists:
    load OHLCV, compute basic factors, return factor panels.
    
    Returns {factor_name: DataFrame(date × symbol)} merged with existing panels.
    """
    if not missing_dates:
        return {}
    
    # Load OHLCV for missing dates + lookback
    earliest = pd.to_datetime(min(missing_dates)) - pd.Timedelta(days=ohlcv_lookback_days)
    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"
    
    # Collect all needed dates
    all_date_strs = set(missing_dates)
    current = earliest
    while current <= pd.to_datetime(max(missing_dates)):
        all_date_strs.add(current.strftime("%Y-%m-%d"))
        current += pd.Timedelta(days=1)
    
    # Load OHLCV for all needed dates
    all_ohlcv_records = []
    for ds in sorted(all_date_strs):
        pdir = base / f"date={ds}"
        if not pdir.exists():
            continue
        fp = list(pdir.glob("*.parquet"))
        if not fp:
            continue
        try:
            df = pd.read_parquet(fp[0], columns=["symbol", "open", "high", "low", "close", "volume", "amount", "change_pct"])
            df["date"] = ds
            df["symbol"] = df["symbol"].str.lower()
            all_ohlcv_records.append(df)
        except Exception:
            continue
    
    if not all_ohlcv_records:
        logger.warning("No OHLCV data found for missing factor dates: %s", missing_dates)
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
            n_panels, n_filled_dates,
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

        for fname, panel in panels.items():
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
        logger.warning("Panel-level clone detection: %d clone dates (consecutive only): %s",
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
    _ = sum(len(p) for dim in dim_factors.values() for p in dim.values())
    total_filled = 0
    total_masked = 0

    for dim, panels in dim_factors.items():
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

            # Track which positions were originally non-NaN (before ffill)
            valid_locations = filled.notna()

            # Forward-fill
            filled = filled.ffill()

            # Gap guard: mask values where ffill gap > max_gap_days
            all_series = pd.Series(index=all_dates, data=all_dates)
            for col in filled.columns:
                col_valid = valid_locations[col]
                if not col_valid.any():
                    continue
                # Last valid date for each position (ffilled on dates themselves)
                last_valid = all_series.where(col_valid).ffill()
                # Calendar days since last valid observation
                gap_days = (all_series - last_valid).dt.days.fillna(max_gap_days + 1)
                gap_days[col_valid] = 0
                over_limit = gap_days > max_gap_days
                n_over = int(over_limit.sum())
                if n_over > 0:
                    filled.loc[over_limit, col] = np.nan
                    total_masked += n_over

            # Select only target dates for output
            panels[fname] = filled.reindex(target)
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
