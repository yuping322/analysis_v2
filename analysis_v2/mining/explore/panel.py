"""Build an exploration factor panel — factors + OHLCV from production cache or ML data.

Data source (read-only): data_cache/factors/ + data_cache/market_data/daily/stock_daily/
Or: data_cache/ml_data/factors_weekly/ for ML factor mining.
Output: in-memory MultiIndex DataFrame (never written to disk).
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import FACTOR_CACHE_DIR, MARKET_DATA_DIR

logger = logging.getLogger(__name__)

# OHLCV columns to pull from market data (always available)
OHLCV_COLUMNS = ["close", "volume", "high", "low", "open", "amount"]

FACTORS_TO_EXCLUDE = {"date", "symbol"}

# Default ML factor data directory
ML_FACTOR_DATA_DIR = Path("data_cache/ml_data/factors_weekly")


def build_explore_panel(
    start_date: str,
    end_date: str,
    factors: list[str] | None = None,
    max_symbols: int = 500,
    return_horizon: int = 1,
    winsorize: bool = True,
    standardize: bool = True,
) -> pd.DataFrame:
    """Build an exploration factor panel combining production factors + OHLCV.

    This function reads from the PRODUCTION factor cache (data_cache/factors/)
    and market data (data_cache/market_data/daily/stock_daily/). It does NOT
    write anything to disk — the resulting panel is held in memory.

    Args:
        start_date: Start date (inclusive), YYYY-MM-DD.
        end_date: End date (inclusive), YYYY-MM-DD.
        factors: List of factor column names to use. None = auto-select by
                 80% coverage threshold across dates.
        max_symbols: Max symbols to keep in panel (top by median market_cap).
        return_horizon: Forward return horizon in trading days (default 1 = T+1).
        winsorize: Cross-sectional winsorization (MAD 3-sigma).
        standardize: Cross-sectional z-score standardization.

    Returns:
        MultiIndex (date, symbol) DataFrame with factor columns, OHLCV columns,
        and a "returns" column for forward returns.
    """
    cache_dir = Path(FACTOR_CACHE_DIR)
    market_dir = Path(MARKET_DATA_DIR) / "daily" / "stock_daily"

    if not cache_dir.exists():
        raise FileNotFoundError(f"Factor cache not found: {cache_dir}")

    # ── Step 1: Load factor parquet files ─────────────────────────────
    logger.info("Reading factors from %s (%s → %s)", cache_dir, start_date, end_date)
    panel = _load_factor_panel(cache_dir, start_date, end_date, factors)

    if panel.empty:
        raise ValueError(f"No factor data found between {start_date} and {end_date}")

    logger.info(
        "Factor panel: %s rows, %d symbols, %d dates",
        len(panel),
        panel.index.get_level_values("symbol").nunique(),
        panel.index.get_level_values("date").nunique(),
    )

    # ── Step 2: Load OHLCV columns from market data ───────────────────
    panel = _merge_ohlcv(panel, market_dir, start_date, end_date)

    # ── Step 2b: Deduplicate index (market data or factor cache may have duplicates) ──
    dup_count = panel.index.duplicated().sum()
    if dup_count:
        logger.warning("Removed %d duplicate (date, symbol) rows from panel", dup_count)
        panel = panel[~panel.index.duplicated(keep="last")]

    # ── Step 3: Limit symbols ────────────────────────────────────────
    if max_symbols is not None:
        panel = _limit_symbols(panel, max_symbols)

    # ── Step 4: Winsorize + standardize factor columns ─────────────────
    all_factor_cols = [
        c for c in panel.columns if c not in {"date", "symbol", "returns"}
    ]
    if winsorize:
        _winsorize_panel(panel, all_factor_cols)
    if standardize:
        _standardize_panel(panel, all_factor_cols)

    # ── Step 5: Add forward returns ───────────────────────────────────
    panel = _add_forward_returns(
        panel, market_dir, start_date, end_date, return_horizon
    )

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dates = panel.index.get_level_values("date").nunique()
    logger.info(
        "Final explore panel: %s, %d symbols, %d dates, %d columns",
        panel.shape,
        n_sym,
        n_dates,
        len(panel.columns),
    )
    return panel


def _load_factor_panel(
    cache_dir: Path,
    start_date: str,
    end_date: str,
    factors: list[str] | None,
) -> pd.DataFrame:
    """Load factor parquet files into a MultiIndex DataFrame."""
    factor_dfs = []
    col_coverage: dict[str, int] = {}

    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        year_dir = cache_dir / str(year)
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
                for c in set(df.columns):
                    col_coverage[c] = col_coverage.get(c, 0) + 1
            except Exception as e:
                logger.warning("Failed to read %s: %s", parquet_path, e)

    if not factor_dfs:
        return pd.DataFrame()

    n_dates = len(factor_dfs)
    # Use integer threshold to avoid edge-of-bin issues (e.g. 19/24 = 79.2% vs 80%)
    coverage_threshold = max(int(0.8 * n_dates), 2)

    # Determine which columns to keep
    if factors is not None:
        # User-specified factor list: be more lenient — accept columns
        # that exist in at least half the dates (user knows what they need)
        user_set = set(factors)
        user_threshold = max(int(0.5 * n_dates), 1)
        selected = {
            c
            for c, cnt in col_coverage.items()
            if c in user_set and cnt >= user_threshold
        }
    else:
        # Auto-select by coverage
        selected = {c for c, cnt in col_coverage.items() if cnt >= coverage_threshold}
    selected -= FACTORS_TO_EXCLUDE

    available = sorted(selected)
    logger.info(
        "Factor coverage: %d columns pass threshold (≥%d/%d dates)",
        len(available),
        coverage_threshold if factors is None else int(0.5 * n_dates),
        n_dates,
    )

    frames = []
    for df in factor_dfs:
        keep_cols = ["date", "symbol"] + [c for c in available if c in df.columns]
        if len(keep_cols) > 2:  # must have at least date + symbol + 1 factor
            frames.append(df[keep_cols].copy())

    if not frames:
        return pd.DataFrame()

    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.set_index(["date", "symbol"]).sort_index()
    return panel


def _merge_ohlcv(
    panel: pd.DataFrame,
    market_dir: Path,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Merge OHLCV columns from market data into the panel."""
    if not market_dir.exists():
        logger.warning(
            "Market data not found at %s — skipping OHLCV columns", market_dir
        )
        return panel

    extra_end = pd.Timestamp(end_date) + pd.Timedelta(days=60)
    fetch_end = extra_end.strftime("%Y-%m-%d")

    try:
        year_dirs = sorted(market_dir.iterdir())
        filtered = [
            d
            for d in year_dirs
            if d.is_dir() and start_date <= d.name.replace("date=", "") <= fetch_end
        ]
        if not filtered:
            logger.warning(
                "No market data files found in range %s → %s", start_date, fetch_end
            )
            return panel

        paths = []
        for d in filtered:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))

        if not paths:
            logger.warning("No parquet files in market data range")
            return panel

        conn = duckdb.connect()
        path_list = ", ".join(
            f"'{p.replace(chr(39), chr(39) + chr(39))}'" for p in paths
        )
        ohlcv_df = conn.execute(
            f"SELECT symbol, date, {', '.join(OHLCV_COLUMNS)} "
            f"FROM read_parquet([{path_list}], union_by_name=true) "
            f"WHERE date >= '{start_date}' AND date <= '{end_date}' "
            f"ORDER BY symbol, date"
        ).fetchdf()
        conn.close()

        if ohlcv_df.empty:
            logger.warning("Empty OHLCV result from market data")
            return panel

        ohlcv_df["date"] = pd.to_datetime(ohlcv_df["date"])
        ohlcv_df = ohlcv_df.set_index(["date", "symbol"]).sort_index()

        # Deduplicate index — market data can have duplicate (date, symbol) rows
        dup_count = ohlcv_df.index.duplicated().sum()
        if dup_count:
            logger.warning(
                "Removed %d duplicate (date, symbol) rows in OHLCV data", dup_count
            )
            ohlcv_df = ohlcv_df[~ohlcv_df.index.duplicated(keep="last")]

        # Only keep OHLCV columns that actually exist in market data
        ohlcv_actual = [c for c in OHLCV_COLUMNS if c in ohlcv_df.columns]
        ohlcv_df = ohlcv_df[ohlcv_actual]

        # Avoid column name clashes: if panel already has OHLCV-named columns
        # (e.g. from factor cache), suffix market data columns with "_raw".
        overlap = [c for c in ohlcv_actual if c in panel.columns]
        if overlap:
            rename_map = {c: f"{c}_raw" for c in overlap}
            ohlcv_df = ohlcv_df.rename(columns=rename_map)
            ohlcv_actual_renamed = [rename_map.get(c, c) for c in ohlcv_actual]
            logger.info(
                "OHLCV column overlap detected — renamed %d columns with _raw suffix",
                len(overlap),
            )
        else:
            ohlcv_actual_renamed = ohlcv_actual

        # Merge (safe now since both sides have unique indices)
        combined = panel.join(ohlcv_df, how="left")
        logger.info("Merged OHLCV: %d columns added", len(ohlcv_actual_renamed))
        return combined

    except Exception as e:
        logger.warning("Failed to load OHLCV columns: %s — continuing without them", e)
        return panel


def _limit_symbols(panel: pd.DataFrame, max_symbols: int) -> pd.DataFrame:
    """Limit to top N symbols by median market_cap."""
    n_unique = panel.index.get_level_values("symbol").nunique()
    if n_unique <= max_symbols:
        return panel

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

    return panel


def _winsorize_panel(panel: pd.DataFrame, factor_cols: list[str]) -> None:
    """Cross-sectional winsorization (MAD-based, 3-sigma). Modifies panel in-place.

    Uses groupby.transform for C-accelerated per-date operations — 100x+ faster
    than manual MultiIndex assignment for large column counts.
    """
    cols = [c for c in factor_cols if c in panel.columns]
    if not cols:
        return
    for col in cols:

        def _clip(series: pd.Series) -> pd.Series:
            med = series.median()
            mad = (series - med).abs().median()
            if mad < 1e-12:
                return series
            upper = med + 3.0 * mad * 1.4826
            lower = med - 3.0 * mad * 1.4826
            return series.clip(lower, upper)

        panel[col] = panel.groupby("date")[col].transform(_clip)


def _standardize_panel(panel: pd.DataFrame, factor_cols: list[str]) -> None:
    """Cross-sectional z-score standardization. Modifies panel in-place."""
    cols = [c for c in factor_cols if c in panel.columns]
    if not cols:
        return
    for col in cols:

        def _zscore(series: pd.Series) -> pd.Series:
            mean = series.mean()
            std = series.std()
            if std < 1e-12:
                return pd.Series(0.0, index=series.index)
            return (series - mean) / std

        panel[col] = panel.groupby("date")[col].transform(_zscore)


def _add_forward_returns(
    panel: pd.DataFrame,
    market_dir: Path,
    start_date: str,
    end_date: str,
    horizon: int,
) -> pd.DataFrame:
    """Add forward returns column to panel using market data."""
    if not market_dir.exists():
        logger.error("Market data not found — returns will be NaN")
        panel["returns"] = np.nan
        return panel

    extra_end = pd.Timestamp(end_date) + pd.Timedelta(days=horizon * 5 + 10)
    fetch_end = extra_end.strftime("%Y-%m-%d")

    try:
        year_dirs = sorted(market_dir.iterdir())
        filtered = [
            d
            for d in year_dirs
            if d.is_dir() and start_date <= d.name.replace("date=", "") <= fetch_end
        ]
        if not filtered:
            logger.error("No market data for forward returns")
            panel["returns"] = np.nan
            return panel

        paths = []
        for d in filtered:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))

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
            panel["returns"] = np.nan
            return panel

        close_df["date"] = pd.to_datetime(close_df["date"])
        close_df.sort_values(["symbol", "date"], inplace=True)

        # Deduplicate — market data can have duplicate (symbol, date) rows
        # which would cause panel rows to multiply on merge and later break
        # unstack() in the GA evaluator.
        before = len(close_df)
        close_df = close_df.drop_duplicates(subset=["symbol", "date"], keep="last")
        if len(close_df) < before:
            logger.warning(
                "Removed %d duplicate rows from close_df", before - len(close_df)
            )

        close_df["close_fwd"] = close_df.groupby("symbol")["close"].shift(-horizon)
        close_df["returns"] = close_df["close_fwd"] / close_df["close"] - 1.0
        close_df.replace([np.inf, -np.inf], np.nan, inplace=True)

        panel = panel.reset_index()
        panel = panel.merge(
            close_df[["symbol", "date", "returns"]],
            on=["symbol", "date"],
            how="left",
        )
        panel = panel.set_index(["date", "symbol"]).sort_index()

        # Final safety dedup — any remaining duplicates break GA fitness eval
        dup_count = panel.index.duplicated().sum()
        if dup_count:
            logger.warning("Removed %d duplicate rows from final panel", dup_count)
            panel = panel[~panel.index.duplicated(keep="last")]
    except Exception as e:
        logger.error("Failed to compute forward returns: %s", e)
        panel["returns"] = np.nan

    return panel


def list_available_factors(
    start_date: str,
    end_date: str,
    cache_dir: Path | None = None,
) -> list[str]:
    """List factor columns available in the production cache for a date range."""
    cache_dir = cache_dir or Path(FACTOR_CACHE_DIR)
    col_sets = []
    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        year_dir = cache_dir / str(year)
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
    return sorted(set.intersection(*col_sets))


def build_ml_explore_panel(
    start_date: str,
    end_date: str,
    factors: list[str] | None = None,
    factor_coverage: float = 0.5,
    max_symbols: int = 500,
    return_horizon: int = 1,
    winsorize: bool = True,
    standardize: bool = True,
    ml_factor_dir: Path | None = None,
) -> pd.DataFrame:
    """Build an exploration factor panel using ML weekly factor CSV data.

    This function reads from ML weekly factor CSV files (data_cache/ml_data/factors_weekly/)
    and market data. It does NOT write anything to disk.

    Args:
        start_date: Start date (inclusive), YYYY-MM-DD.
        end_date: End date (inclusive), YYYY-MM-DD.
        factors: List of factor column names to use. None = auto-select by coverage.
        factor_coverage: Coverage threshold (0.0-1.0). Default 0.5 means factor must
                        exist in at least 50% of dates.
        max_symbols: Max symbols to keep in panel (top by median market_cap).
        return_horizon: Forward return horizon in trading days (default 1 = T+1).
        winsorize: Cross-sectional winsorization (MAD 3-sigma).
        standardize: Cross-sectional z-score standardization.
        ml_factor_dir: Path to ML factor data directory. Default: data_cache/ml_data/factors_weekly/

    Returns:
        MultiIndex (date, symbol) DataFrame with factor columns, OHLCV columns,
        and a "returns" column for forward returns.
    """
    import re

    ml_dir = ml_factor_dir or ML_FACTOR_DATA_DIR
    if not ml_dir.exists():
        raise FileNotFoundError(f"ML factor data not found: {ml_dir}")

    market_dir = Path(MARKET_DATA_DIR) / "daily" / "stock_daily"

    # ── Step 1: Load weekly factor CSV files ──────────────────────────────
    logger.info("Reading ML factors from %s (%s → %s)", ml_dir, start_date, end_date)

    csv_files = sorted(ml_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {ml_dir}")

    # Filter to date range and load
    frames = []
    col_coverage: dict[str, int] = {}
    dates_loaded = set()

    for csv_path in csv_files:
        # Parse date from filename: factors_YYYYMMDD_all.csv or factors_YYYY-MM-DD_all.csv
        match = re.search(r"(\d{4}-\d{2}-\d{2}|\d{8})", csv_path.name)
        if not match:
            continue
        raw_date = match.group(1)
        # Normalize to YYYY-MM-DD
        if len(raw_date) == 8:
            file_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
        else:
            file_date = raw_date
        if not (start_date <= file_date <= end_date):
            continue

        try:
            df = pd.read_csv(csv_path)
            if df.empty:
                continue

            # Standardize column names
            # CSV uses stock_id; rename to symbol for consistency
            if "stock_id" in df.columns:
                df = df.rename(columns={"stock_id": "symbol"})
            if "symbol" in df.columns and "date" not in df.columns:
                df["date"] = file_date

            frames.append(df)
            dates_loaded.add(file_date)

            # Count coverage
            for c in set(df.columns) - FACTORS_TO_EXCLUDE:
                col_coverage[c] = col_coverage.get(c, 0) + 1
        except Exception as e:
            logger.warning("Failed to read %s: %s", csv_path, e)
            continue

    if not frames:
        raise ValueError(f"No ML factor data found between {start_date} and {end_date}")

    n_dates = len(frames)
    logger.info("Loaded %d weekly factor files covering %d dates", len(frames), n_dates)

    # ── Step 2: Determine which columns to keep ────────────────────────────
    coverage_threshold = max(int(factor_coverage * n_dates), 1)

    if factors is not None:
        user_set = set(factors)
        selected = {
            c
            for c, cnt in col_coverage.items()
            if c in user_set and cnt >= max(int(0.5 * n_dates), 1)
        }
    else:
        selected = {c for c, cnt in col_coverage.items() if cnt >= coverage_threshold}
    selected -= FACTORS_TO_EXCLUDE

    # Remove date/symbol from selected
    available = sorted(selected)
    logger.info(
        "Factor coverage: %d columns pass threshold (≥%d/%d dates)",
        len(available),
        coverage_threshold,
        n_dates,
    )

    # ── Step 3: Build panel ───────────────────────────────────────────────
    panel_frames = []
    for df in frames:
        keep_cols = ["date", "symbol"] + [c for c in available if c in df.columns]
        if len(keep_cols) > 2:
            panel_frames.append(df[keep_cols].copy())

    if not panel_frames:
        raise ValueError("No valid factor columns found in ML data")

    panel = pd.concat(panel_frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.set_index(["date", "symbol"]).sort_index()

    # ── Step 4: Deduplicate index ─────────────────────────────────────────
    dup_count = panel.index.duplicated().sum()
    if dup_count:
        logger.warning("Removed %d duplicate (date, symbol) rows from panel", dup_count)
        panel = panel[~panel.index.duplicated(keep="last")]

    logger.info(
        "ML Factor panel: %s rows, %d symbols, %d dates",
        len(panel),
        panel.index.get_level_values("symbol").nunique(),
        panel.index.get_level_values("date").nunique(),
    )

    # ── Step 5: Merge OHLCV ───────────────────────────────────────────────
    panel = _merge_ohlcv(panel, market_dir, start_date, end_date)

    # ── Step 6: Use pchg as forward return (for ML weekly data) ─────────
    # ML weekly factor CSV already contains `pchg` = next week return
    # Rename to `returns` for GA fitness evaluation
    if "pchg" in panel.columns:
        panel["returns"] = panel["pchg"]
        panel = panel.drop(columns=["pchg"])
    elif "returns" not in panel.columns:
        panel["returns"] = np.nan

    # ── Step 7: Limit symbols ─────────────────────────────────────────────
    if max_symbols is not None:
        panel = _limit_symbols(panel, max_symbols)

    # ── Step 8: Winsorize + standardize ────────────────────────────────────
    all_factor_cols = [
        c for c in panel.columns if c not in {"date", "symbol", "returns"}
    ]
    if winsorize:
        _winsorize_panel(panel, all_factor_cols)
    if standardize:
        _standardize_panel(panel, all_factor_cols)

    # ── Step 9: Final cleanup ────────────────────────────────────────────
    panel = panel.drop(columns=["pchg"], errors="ignore")

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dt = panel.index.get_level_values("date").nunique()
    logger.info(
        "Final ML explore panel: %s, %d symbols, %d dates, %d columns",
        panel.shape,
        n_sym,
        n_dt,
        len(panel.columns),
    )
    return panel


def list_available_ml_factors(
    start_date: str,
    end_date: str,
    ml_factor_dir: Path | None = None,
) -> list[str]:
    """List factor columns available in ML weekly factor data for a date range."""
    import re

    ml_dir = ml_factor_dir or ML_FACTOR_DATA_DIR
    if not ml_dir.exists():
        return []

    csv_files = sorted(ml_dir.glob("*.csv"))
    col_sets = []

    for csv_path in csv_files:
        match = re.search(r"(\d{4}-\d{2}-\d{2}|\d{8})", csv_path.name)
        if not match:
            continue
        raw_date = match.group(1)
        if len(raw_date) == 8:
            file_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
        else:
            file_date = raw_date
        if not (start_date <= file_date <= end_date):
            continue

        try:
            df = pd.read_csv(csv_path, nrows=1)
            col_sets.append(set(df.columns) - FACTORS_TO_EXCLUDE)
        except Exception:
            continue

    if not col_sets:
        return []

    # Union of all columns (ML factors may vary over time)
    all_cols = set()
    for cols in col_sets:
        all_cols.update(cols)
    return sorted(all_cols)
