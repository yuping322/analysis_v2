"""Factor panel builder — build GA-ready factor panel from parquet cache."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import FACTOR_CACHE_DIR

logger = logging.getLogger(__name__)

FACTORS_TO_EXCLUDE = {
    "date",
    "symbol",
}


def build_factor_panel(
    start_date: str,
    end_date: str,
    cache_dir: str | None = None,
    max_symbols: int | None = None,
    return_horizon: int = 1,
    winsorize: bool = True,
    standardize: bool = True,
) -> pd.DataFrame:
    """Build a factor panel from cached parquet files suitable for GA mining.

    Returns a MultiIndex DataFrame (date, symbol) with:
      - One column per base factor
      - One "returns" column for forward return (T+return_horizon)

    Args:
        start_date: Start date (inclusive), format YYYY-MM-DD.
        end_date: End date (inclusive), format YYYY-MM-DD.
        cache_dir: Factor cache directory. Defaults to FACTOR_CACHE_DIR.
        max_symbols: If set, keep only top N symbols by market_cap.
        return_horizon: Forward return horizon in trading days (default 1 = T+1).
        winsorize: Whether to winsorize factor values cross-sectionally.
        standardize: Whether to standardize factor values cross-sectionally.

    Returns:
        DataFrame with MultiIndex (date, symbol) and factor columns + 'returns'.
    """
    cache_root = Path(cache_dir or FACTOR_CACHE_DIR)
    if not cache_root.exists():
        raise FileNotFoundError(f"Factor cache not found: {cache_root}")

    # ── Step 1: Read all factor parquet files for the date range ──────
    logger.info(
        "Reading factor data from %s to %s from %s",
        start_date,
        end_date,
        cache_root,
    )

    factor_dfs = []
    factor_cols: set[str] = set()
    years = set()
    for y in range(int(start_date[:4]), int(end_date[:4]) + 1):
        years.add(str(y))

    for year in sorted(years):
        year_dir = cache_root / year
        if not year_dir.exists():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            d = date_dir.name
            if d < start_date or d > end_date:
                continue
            parquet_path = date_dir / "factors.parquet"
            if not parquet_path.exists():
                continue
            try:
                df = pd.read_parquet(parquet_path)
                if df.empty:
                    continue
                factor_dfs.append(df)
                factor_cols.update(df.columns)
            except Exception as e:
                logger.warning("Failed to read %s: %s", parquet_path, e)

    if not factor_dfs:
        raise ValueError(f"No factor data found between {start_date} and {end_date}")

    # ── Step 2: Select columns with sufficient coverage ───────────────
    n_dates = len(factor_dfs)
    col_coverage: dict[str, int] = {}
    for cols in (set(df.columns) for df in factor_dfs):
        for c in cols:
            col_coverage[c] = col_coverage.get(c, 0) + 1

    # Keep columns present in at least 80% of dates (strict intersection too aggressive)
    coverage_threshold = max(0.8 * n_dates, 2)
    selected_cols = {c for c, cnt in col_coverage.items() if cnt >= coverage_threshold}
    selected_cols -= FACTORS_TO_EXCLUDE

    if not selected_cols:
        raise ValueError(
            "No factor columns meet coverage threshold "
            f"{coverage_threshold:.0f}/{n_dates} dates"
        )

    lost = set(col_coverage) - selected_cols - FACTORS_TO_EXCLUDE
    if lost:
        logger.warning(
            "Dropped %d columns below 80%% coverage threshold: %s",
            len(lost),
            sorted(lost)[:10],
        )

    factor_names = sorted(selected_cols)
    logger.info(
        "Selected %d factor columns (threshold: %.0f/%d dates, "
        "%d/%d unique columns kept)",
        len(factor_names),
        coverage_threshold,
        n_dates,
        len(selected_cols),
        len(col_coverage),
    )

    # ── Step 3: Concatenate all dates, filling missing columns with NaN ─
    frames = []
    for df in factor_dfs:
        cols = ["date", "symbol"] + [c for c in factor_names if c in df.columns]
        if cols:
            frames.append(df[cols].copy())
    if not frames:
        raise ValueError("No dates have the selected factor columns")
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])

    del factor_dfs

    # ── Step 4: Add forward returns from market data ──────────────────
    panel = _add_forward_returns(
        panel, cache_root, start_date, end_date, return_horizon
    )

    # ── Step 5: Set MultiIndex ────────────────────────────────────────
    panel = panel.set_index(["date", "symbol"]).sort_index()

    # ── Step 6: Limit symbols if requested ────────────────────────────
    if (
        max_symbols is not None
        and max_symbols < panel.index.get_level_values("symbol").nunique()
    ):
        if "market_cap" in panel.columns:
            median_cap = (
                panel["market_cap"]
                .groupby(level="symbol")
                .median()
                .sort_values(ascending=False)
            )
            top_symbols = set(median_cap.head(max_symbols).index)
            panel = panel.loc[panel.index.get_level_values("symbol").isin(top_symbols)]
            logger.info("Limited to top %d symbols by market_cap", max_symbols)
        else:
            symbols = panel.index.get_level_values("symbol").unique()
            chosen = set(
                np.random.choice(symbols, min(max_symbols, len(symbols)), replace=False)
            )
            panel = panel.loc[panel.index.get_level_values("symbol").isin(chosen)]
            logger.info("Randomly sampled %d symbols", max_symbols)

    # ── Step 7: Winsorize + standardize ───────────────────────────────
    factor_only = [c for c in factor_names if c in panel.columns]
    if winsorize:
        _winsorize_panel(panel, factor_only)
    if standardize:
        _standardize_panel(panel, factor_only)

    # ── Step 8: Drop fully-null rows, fill sparse nulls ──────────────
    panel = panel.dropna(subset=factor_only, how="all")
    # Fill remaining NaN up to 30% threshold per column
    for col in factor_only:
        null_ratio = panel[col].isna().mean()
        if null_ratio > 0.3:
            logger.warning(
                "  Column '%s' has %.0f%% NaN, consider excluding",
                col,
                null_ratio * 100,
            )
    logger.info(
        "Final panel shape: %s, symbols: %d, dates: %d",
        panel.shape,
        panel.index.get_level_values("symbol").nunique(),
        panel.index.get_level_values("date").nunique(),
    )

    return panel


def _add_forward_returns(
    panel: pd.DataFrame,
    cache_root: Path,
    start_date: str,
    end_date: str,
    horizon: int,
) -> pd.DataFrame:
    """Compute forward returns and add as 'returns' column. Returns modified panel."""
    market_base = _find_market_data_dir(cache_root)
    if market_base is None:
        logger.error("Cannot find market data, returns will be NaN")
        panel["returns"] = np.nan
        return panel

    dates_in_panel = sorted(panel["date"].unique())
    extra_end = pd.Timestamp(end_date) + pd.Timedelta(days=horizon * 5 + 10)
    fetch_end = extra_end.strftime("%Y-%m-%d")

    logger.info("Reading market data for forward returns (up to %s)...", fetch_end)

    try:
        year_dirs = sorted(market_base.iterdir())
        filtered_dirs = [
            d
            for d in year_dirs
            if d.is_dir() and start_date <= d.name.replace("date=", "") <= fetch_end
        ]

        if not filtered_dirs:
            logger.error("No market data found")
            panel["returns"] = np.nan
            return panel

        paths = []
        for d in filtered_dirs:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))

        if not paths:
            logger.error("No parquet files found in market data")
            panel["returns"] = np.nan
            return panel

        conn = duckdb.connect()
        path_list = ", ".join(
            f"'{p.replace(chr(39), chr(39) + chr(39))}'" for p in paths
        )
        close_df = conn.execute(
            f"SELECT symbol, date, close FROM read_parquet([{path_list}], union_by_name=true) "
            f"WHERE close IS NOT NULL ORDER BY symbol, date"
        ).fetchdf()
        conn.close()

        if close_df.empty:
            logger.error("Empty market data")
            panel["returns"] = np.nan
            return panel

        close_df["date"] = pd.to_datetime(close_df["date"])

        close_df.sort_values(["symbol", "date"], inplace=True)
        close_df["close_fwd"] = close_df.groupby("symbol")["close"].shift(-horizon)
        close_df["returns"] = close_df["close_fwd"] / close_df["close"] - 1.0
        close_df.replace([np.inf, -np.inf], np.nan, inplace=True)

        panel = panel.merge(
            close_df[["symbol", "date", "returns"]],
            on=["symbol", "date"],
            how="left",
        )
    except Exception as e:
        logger.error("Failed to compute forward returns: %s", e)
        panel["returns"] = np.nan

    return panel


def _find_market_data_dir(cache_root: Path) -> Path | None:
    """Locate the market data stock_daily directory."""
    candidates = [
        cache_root.parent / "market_data" / "daily" / "stock_daily",
        cache_root.parents[1] / "data_cache" / "market_data" / "daily" / "stock_daily",
        cache_root.parents[2] / "data_cache" / "market_data" / "daily" / "stock_daily",
        Path(__file__).resolve().parent.parent.parent
        / "data_cache"
        / "market_data"
        / "daily"
        / "stock_daily",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _winsorize_panel(panel: pd.DataFrame, factor_cols: list[str]) -> None:
    """Cross-sectional winsorization (MAD-based, 3-sigma)."""
    for col in factor_cols:
        if col not in panel.columns:
            continue
        for date_val, group in panel.groupby("date"):
            vals = panel.loc[group.index, col]
            med = vals.median()
            mad = (vals - med).abs().median()
            if mad < 1e-12:
                continue
            upper = med + 3.0 * mad * 1.4826
            lower = med - 3.0 * mad * 1.4826
            panel.loc[group.index, col] = vals.clip(lower, upper)


def _standardize_panel(panel: pd.DataFrame, factor_cols: list[str]) -> None:
    """Cross-sectional z-score standardization."""
    for col in factor_cols:
        if col not in panel.columns:
            continue
        for date_val, group in panel.groupby("date"):
            vals = panel.loc[group.index, col]
            mean = vals.mean()
            std = vals.std()
            if std < 1e-12:
                panel.loc[group.index, col] = 0.0
            else:
                panel.loc[group.index, col] = (vals - mean) / std


def list_available_factors_in_range(
    start_date: str,
    end_date: str,
    cache_dir: str | None = None,
) -> list[str]:
    """List factor columns consistently available in a date range."""
    cache_root = Path(cache_dir or FACTOR_CACHE_DIR)
    col_sets = []
    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        year_dir = cache_root / str(year)
        if not year_dir.exists():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            d = date_dir.name
            if d < start_date or d > end_date:
                continue
            parquet_path = date_dir / "factors.parquet"
            if not parquet_path.exists():
                continue
            try:
                df = pd.read_parquet(parquet_path)
                col_sets.append(set(df.columns) - FACTORS_TO_EXCLUDE)
            except Exception:
                continue
    if not col_sets:
        return []
    common = sorted(set.intersection(*col_sets))
    return common
