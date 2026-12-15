"""Data adapter — bridge between old factors_cache/ parquet format and platform.

Provides uniform data loading used by both old scripts (via deprecation wrappers)
and new platform components for parity testing.

Usage::

    from analysis_v2.ml.platform.data.data_adapter import (
        compute_all_factors_b,
        compute_all_factors_b_cached,
        load_factors_from_cache,
        load_raw_market_data,
    )

    # Load pre-computed factors from parquet cache:
    close, factors = load_factors_from_cache("scripts/strategy_b/factors_cache")
    print(factors["corr_c10_amt20"])

    # Compute factors from raw market data (matching strategy_b/compute_factors.py):
    panels = load_raw_market_data()
    factor_panels = compute_all_factors_b(panels)

    # Or load cached panels via FactorCache (no in-place recompute):
    cached_panels = compute_all_factors_b_cached("2026-01-01", "2026-07-01")
"""

from __future__ import annotations

import glob as _glob
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import CACHE_DIR, MARKET_DATA_DIR
from analysis_v2.factors.cross_section_ops import (
    build_composite,
    safe_rank,
)

logger = logging.getLogger(__name__)


# ── Old-style Cache Loading ─────────────────────────────────────────────
def load_factors_from_cache(
    cache_dir: str,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load all parquet files from a factors_cache directory.

    Matches scripts/strategy_a/lib/common.py::load_factors_extended().

    Returns:
        (close_panel, factor_dict)
    """
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache directory not found: {cache_dir}")

    close = pd.read_parquet(cache_path / "close.parquet").sort_index()
    factors: dict[str, pd.DataFrame] = {}
    for parquet_file in sorted(cache_path.glob("*.parquet")):
        name = parquet_file.stem
        if name == "close":
            continue
        factors[name] = pd.read_parquet(parquet_file).sort_index()
    return close, factors


def load_factors_baseline_from_cache(
    cache_dir: str,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load only baseline factors (matching common.py::load_factors_baseline).

    Returns:
        (close_panel, factor_dict)
    """
    close = pd.read_parquet(Path(cache_dir) / "close.parquet").sort_index()
    factors: dict[str, pd.DataFrame] = {}
    baseline = [
        "yoy_eps_q",
        "defense_profitability",
        "dim_quality",
        "liquidity_amihud",
        "flow_net_mom_20",
    ]
    for name in baseline:
        path = Path(cache_dir) / f"{name}.parquet"
        if path.exists():
            factors[name] = pd.read_parquet(path).sort_index()
    return close, factors


# ── Raw Market Data Loading ─────────────────────────────────────────────
# Matches scripts/strategy_b/compute_factors.py::load_all_raw()
def _to_panel(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Pivot long DataFrame to wide (date × symbol) panel."""
    return df.pivot_table(index="date", columns="symbol", values=value_col).sort_index()


def _ensure_lower(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase 'symbol' column for consistent matching."""
    if "symbol" in df.columns:
        df = df.copy()
        df["symbol"] = df["symbol"].str.lower()
    return df


def _load_daily(
    subdir: str, start_ymd: str = "2023-10-01", end_ymd: str = "2026-07-03"
) -> pd.DataFrame:
    """Load daily parquet data partitioned by date=YYYY-MM-DD.

    Matches scripts/strategy_b/compute_factors.py::_load_daily.
    """
    base = MARKET_DATA_DIR / "daily" / subdir
    coarse_files = sorted(
        f for f in _glob.glob(str(base / "*.parquet")) if not f.endswith(".tmp")
    )
    files = sorted(_glob.glob(str(base / "date=*/data.parquet")))
    if not files and not coarse_files:
        raise FileNotFoundError(f"No data found in {base}")
    parts = []
    for cf in coarse_files:
        df_part = pd.read_parquet(cf)
        if not df_part.empty:
            parts.append(df_part)
    for f in files:
        date_str = Path(f).parent.name.replace("date=", "")
        date_compact = date_str.replace("-", "")
        # Skip files outside the date range to avoid loading unnecessary data
        if start_ymd and date_compact < start_ymd.replace("-", ""):
            continue
        if end_ymd and date_compact > end_ymd.replace("-", ""):
            continue
        df_part = pd.read_parquet(f)
        df_part["date"] = date_str
        parts.append(df_part)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if start_ymd:
        df = df[df["date"] >= start_ymd]
    if end_ymd:
        df = df[df["date"] <= end_ymd]
    return df


def load_raw_market_data(
    start_ymd: str = "2023-10-01",
    end_ymd: str = "2026-07-03",
    csi1000_only: bool = False,
) -> dict[str, Any]:
    """Load raw market data panels (matching strategy_b/compute_factors.py).

    Args:
        start_ymd: Start date inclusive.
        end_ymd: End date inclusive.
        csi1000_only: Restrict to CSI1000 constituents.

    Returns:
        Dict with keys: close, high, low, volume, amount, pb, circ_mv,
        turnover_rate_f, large_net_inflow, industry_df, close_index.
    """
    logger.info("Loading raw market data from %s to %s...", start_ymd, end_ymd)

    sdf = _load_daily("stock_daily", start_ymd, end_ymd)
    sdf = _ensure_lower(sdf)

    bdf = _load_daily("daily_basic", start_ymd, end_ymd)
    bdf = _ensure_lower(bdf)

    mdf = _load_daily("money_flow", start_ymd, end_ymd)
    mdf = _ensure_lower(mdf)

    vdf = _load_daily("stock_valuation", start_ymd, end_ymd)
    vdf = _ensure_lower(vdf)

    idf = _load_daily("index_daily", start_ymd, end_ymd)
    # index_daily uses "index_code" not "symbol"
    idf = _ensure_lower(idf)

    ind_files = sorted(
        _glob.glob(
            str(MARKET_DATA_DIR / "meta" / "industry" / "fetch_date=*" / "*.parquet")
        )
        + [
            f
            for f in _glob.glob(str(MARKET_DATA_DIR / "meta" / "industry" / "*.parquet"))
            if not f.endswith(".tmp")
        ]
    )
    if ind_files:
        ind_df = pd.read_parquet(ind_files[-1])
        ind_df = _ensure_lower(ind_df)
        if "industry_code" not in ind_df.columns and "industry_l1" in ind_df.columns:
            ind_df = ind_df.rename(columns={"industry_l1": "industry_code"})
        if "industry_code" in ind_df.columns:
            ind_df["industry_code"] = ind_df["industry_code"].astype(str)
    else:
        ind_df = pd.DataFrame(columns=["symbol", "industry_code"])

    # Build panels
    close = _to_panel(sdf, "close")
    high = _to_panel(sdf, "high")
    low = _to_panel(sdf, "low")
    volume = _to_panel(sdf, "volume")
    amount = _to_panel(sdf, "amount")
    pb = _to_panel(bdf, "pb")
    circ_mv = _to_panel(bdf, "circ_mv")
    turnover_rate_f = _to_panel(bdf, "turnover_rate_f")
    large_net_inflow = _to_panel(mdf, "large_net_inflow")
    dv_ttm = _to_panel(vdf, "dv_ttm")
    pe_ratio = _to_panel(vdf, "pe_ratio")

    # CSI500 close → qvix_500 substitute
    csi500 = idf[idf["index_code"].str.upper() == "000905.SH"].copy()
    close_index: pd.Series | pd.DataFrame = csi500.set_index("date")["close"]
    close_index = close_index.reindex(close.index).ffill()

    panels = {
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "amount": amount,
        "pb": pb,
        "circ_mv": circ_mv,
        "turnover_rate_f": turnover_rate_f,
        "large_net_inflow": large_net_inflow,
        "dv_ttm": dv_ttm,
        "pe_ratio": pe_ratio,
        "industry_df": ind_df,
        "close_index": close_index,
    }

    if csi1000_only:
        snap_path = (
            CACHE_DIR
            / "market_data"
            / "snapshot"
            / "index_components"
            / "date=2025-12-31"
            / "data.parquet"
        )
        if snap_path.exists():
            snap = pd.read_parquet(snap_path)
            snap = _ensure_lower(snap)
            csi1000 = set(snap[snap["index_code"] == "000906.SH"]["symbol"].unique())
            common = sorted(set(close.columns) & csi1000)
            logger.info("CSI1000 ∩ universe: %d stocks", len(common))
            for name in panels:
                # 绑成局部变量：isinstance 的类型收窄在重复下标访问上不生效，
                # mypy 会把 panels[name] 重新当成联合类型
                panel = panels[name]
                if isinstance(panel, pd.DataFrame) and not panel.empty:
                    panels[name] = panel.reindex(columns=common)
        else:
            logger.warning("CSI1000 snapshot not found at %s", snap_path)

    return panels


# ── Factor Computation ──────────────────────────────────────────────────
def compute_all_factors_b(
    panels: dict[str, Any],
    factor_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute all strategy B factors from raw market data panels.

    Delegates to platform's strategy_b_factors module.
    Matches scripts/strategy_b/compute_factors.py exactly.

    Args:
        panels: Output of load_raw_market_data().
        factor_names: Subset of factors to compute; None=all 8.

    Returns:
        Factor name -> wide panel dict.
    """
    # late import to break circular dependency
    from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
        FACTOR_PANEL_DEPS,
        STRATEGY_B_FACTORS,
    )

    if factor_names is None:
        factor_names = list(STRATEGY_B_FACTORS.keys())

    results: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        fn = STRATEGY_B_FACTORS.get(name)
        if fn is None:
            logger.warning("Unknown factor: %s", name)
            continue

        deps = FACTOR_PANEL_DEPS.get(name, [])
        kwargs: dict[str, Any] = {}
        for dep in deps:
            if dep in panels:
                kwargs[dep] = panels[dep]
            elif dep == "industry_df":
                kwargs[dep] = panels.get("industry_df")
            elif dep == "close_index":
                kwargs[dep] = panels.get("close_index")
            else:
                logger.warning("Missing dependency '%s' for factor '%s'", dep, name)

        try:
            result = fn(**kwargs)
            results[name] = result
        except Exception as e:
            logger.error("Failed to compute factor '%s': %s", name, e)

    return results


def compute_all_factors_b_cached(
    start: str,
    end: str,
    factor_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load all strategy B factors via FactorCache (cached parquet variants).

    Unlike :func:`compute_all_factors_b` which re-computes from raw panels,
    this reads pre-computed factor panels from ``data_cache/factors/`` via
    :class:`FactorCache.get`. Use this when you just need the cached values
    without re-running the in-place computation.

    Args:
        start: Start date inclusive (YYYY-MM-DD).
        end: End date inclusive (YYYY-MM-DD).
        factor_names: Subset of cached factor names to load; None = all 8.
            Names use the ``*_cached`` convention from
            :data:`CACHED_VARIANT_FACTORS`.

    Returns:
        Factor name -> wide panel dict (only non-empty panels included).
    """
    from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
        CACHED_VARIANT_FACTORS,
    )

    if factor_names is None:
        factor_names = list(CACHED_VARIANT_FACTORS.keys())

    results: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        fn = CACHED_VARIANT_FACTORS.get(name)
        if fn is None:
            logger.warning("Unknown cached factor: %s", name)
            continue
        try:
            result = fn(start, end)
            if result is not None and not result.empty:
                results[name] = result
        except Exception as e:
            logger.error("Failed to load cached factor '%s': %s", name, e)
    return results


__all__ = [
    "build_composite",
    "compute_all_factors_b",
    "compute_all_factors_b_cached",
    "load_factors_baseline_from_cache",
    "load_factors_from_cache",
    "load_raw_market_data",
    "safe_rank",
]
