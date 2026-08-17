"""factors_all 面板加载器 — 从 CSV 拼装 (date × symbol) 面板。"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import ML_FACTORS_ALL_DIR, TEMP_ALPHA_LAB_CACHE_DIR

logger = logging.getLogger(__name__)


META_COLS = frozenset(
    {
        "instrument",
        "trade_date",
        "close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "is_suspended",
        "is_st",
        "is_limit",
        "risk_flag",
        "price_no_fq",
        "future_return_1d",
    }
)


def _cache_path(years: tuple[int, ...], min_coverage: float) -> Path:
    years_str = "_".join(str(y) for y in sorted(years))
    return (
        TEMP_ALPHA_LAB_CACHE_DIR
        / f"factor_panel_{years_str}_cov{min_coverage:.2f}.parquet"
    )


def list_available_factors(
    years: tuple[int, ...],
    factors_root: Path | None = None,
) -> list[str]:
    """快速列出所有年份都存在的因子列名（不读全部数据）。

    只读每年第一天的 CSV 收集列名取交集。
    """
    root = Path(factors_root or ML_FACTORS_ALL_DIR)
    col_sets: list[set[str]] = []
    for year in years:
        year_dir = root / str(year)
        if not year_dir.exists():
            logger.warning("Year dir missing: %s", year_dir)
            continue
        sample = next(iter(sorted(year_dir.glob("factors_*.csv"))), None)
        if sample is None:
            continue
        try:
            df = pd.read_csv(sample, nrows=5)
            col_sets.append(set(df.columns))
        except Exception as e:
            logger.warning("Failed to read %s: %s", sample, e)
    if not col_sets:
        return []
    common = set.intersection(*col_sets) - set(META_COLS)
    return sorted(common)


def load_factor_panel(
    years: tuple[int, ...],
    factor_cols: list[str] | None = None,
    min_coverage: float = 0.6,
    cache_to_parquet: bool = True,
    factors_root: Path | None = None,
    include_close: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """从 factors_all/{YYYY}/factors_YYYYMMDD.csv 加载面板。

    Args:
        years: 要加载的年份，例如 (2024, 2025, 2026)。
        factor_cols: 要保留的因子列；None=全部自动检测。
        min_coverage: 列在多少比例的天里有值才保留（默认 0.6）。
        cache_to_parquet: 是否缓存到 parquet 加速二次启动。
        factors_root: factors_all 根目录，默认 ML_FACTORS_ALL_DIR。
        include_close: 是否同时返回 close 面板（用于回测）。

    Returns:
        (factor_panel, returns_panel, close_panel_or_None)
        均为 MultiIndex (date, symbol)：
            - factor_panel: 列 = 因子名
            - returns_panel: 列 = ["future_return_1d"]
            - close_panel: 列 = ["close"] (若 include_close=True 且有 close 列)
    """
    root = Path(factors_root or ML_FACTORS_ALL_DIR)
    cache_file = _cache_path(years, min_coverage)

    if cache_to_parquet and cache_file.exists():
        try:
            logger.info("Loading cached panel from %s", cache_file)
            cached = pd.read_parquet(cache_file)
            if "future_return_1d" in cached.columns:
                returns_panel = cached[["future_return_1d"]].copy()
            else:
                returns_panel = pd.DataFrame(index=cached.index)
                returns_panel["future_return_1d"] = pd.NA
            close_panel = (
                cached[["close"]].copy() if "close" in cached.columns else None
            )
            drop_cols = [
                c for c in ("future_return_1d", "close") if c in cached.columns
            ]
            factor_panel = cached.drop(columns=drop_cols)
            if not include_close:
                close_panel = None
            return factor_panel, returns_panel, close_panel
        except Exception as e:
            logger.warning("Failed to read cache %s: %s, reloading", cache_file, e)

    if factor_cols is None:
        factor_cols = list_available_factors(years, factors_root=root)
        logger.info("Auto-detected %d factor columns", len(factor_cols))

    all_frames: list[pd.DataFrame] = []
    for year in years:
        year_dir = root / str(year)
        if not year_dir.exists():
            logger.warning("Year dir missing: %s, skipping", year_dir)
            continue
        csv_files = sorted(year_dir.glob("factors_*.csv"))
        if not csv_files:
            logger.warning("No CSV files in %s", year_dir)
            continue
        logger.info("Loading %d files from year %s", len(csv_files), year)
        for fp in csv_files:
            try:
                df = pd.read_csv(fp)
                if df.empty:
                    continue
                all_frames.append(df)
            except Exception as e:
                logger.debug("Skip %s: %s", fp, e)

    if not all_frames:
        raise FileNotFoundError(f"No CSV data found in {root} for years {years}")

    logger.info("Concatenating %d daily frames", len(all_frames))
    raw = pd.concat(all_frames, ignore_index=True, sort=False)

    raw["trade_date"] = pd.to_datetime(raw["trade_date"], errors="coerce")
    raw = raw.dropna(subset=["trade_date", "instrument"])

    keep_cols = ["trade_date", "instrument"] + [
        c for c in factor_cols if c in raw.columns
    ]
    if "close" in raw.columns:
        keep_cols.append("close")
    if "future_return_1d" in raw.columns:
        keep_cols.append("future_return_1d")
    raw = raw[keep_cols].copy()

    n_dates = raw["trade_date"].nunique()
    coverage_threshold = max(int(min_coverage * n_dates), 2)
    col_coverage = raw.notna().sum()
    selected = [
        c
        for c in keep_cols
        if c not in {"trade_date", "instrument"}
        and col_coverage.get(c, 0) >= coverage_threshold
    ]
    dropped = [
        c
        for c in keep_cols
        if c not in selected and c not in {"trade_date", "instrument"}
    ]
    if dropped:
        logger.info(
            "Dropped %d columns below coverage %.0f%% (have %d dates)",
            len(dropped),
            min_coverage * 100,
            n_dates,
        )

    raw = raw[["trade_date", "instrument", *selected]]
    raw = raw.set_index(["trade_date", "instrument"])
    raw = raw.rename_axis(index={"trade_date": "date"})
    raw = raw.sort_index()

    has_close = "close" in raw.columns
    has_returns = "future_return_1d" in raw.columns

    if has_returns:
        returns_panel = raw[["future_return_1d"]].copy()
    else:
        returns_panel = pd.DataFrame(index=raw.index)
        returns_panel["future_return_1d"] = pd.NA

    close_panel = raw[["close"]].copy() if has_close else None

    drop_cols = [c for c in ("future_return_1d", "close") if c in raw.columns]
    factor_panel = raw.drop(columns=drop_cols)

    factor_panel = factor_panel.dropna(how="all")
    returns_panel = returns_panel.reindex(factor_panel.index)
    if close_panel is not None:
        close_panel = close_panel.reindex(factor_panel.index)
    logger.info(
        "Final panel: %s, %d dates, %d symbols, %d factors",
        factor_panel.shape,
        factor_panel.index.get_level_values(0).nunique(),
        factor_panel.index.get_level_values(1).nunique(),
        factor_panel.shape[1],
    )

    if cache_to_parquet:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            to_save = factor_panel.copy()
            to_save["future_return_1d"] = returns_panel["future_return_1d"]
            if close_panel is not None:
                to_save["close"] = close_panel["close"]
            to_save.to_parquet(cache_file)
            logger.info(
                "Cached panel to %s (%.1f MB)",
                cache_file,
                cache_file.stat().st_size / 1e6,
            )
        except Exception as e:
            logger.warning("Failed to cache panel: %s", e)

    if not include_close:
        close_panel = None
    return factor_panel, returns_panel, close_panel
