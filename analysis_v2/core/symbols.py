"""Shared symbol utilities.

Functions for loading and resolving stock symbol lists.
Used by both data_download (downloading) and factor_compute (computing).
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

from .config import ALL_SYMBOLS_FILE, CACHE_DIR, LOOKBACK_DAYS

logger = logging.getLogger(__name__)


def get_commercial_symbols() -> list[str]:
    """Get stock symbols from the central all_symbols.txt list.

    Reads from analysis_v2/core/all_symbols.txt,
    one symbol per line in the format 000001.SZ / 600000.SH.
    """
    sym_file = ALL_SYMBOLS_FILE
    if not sym_file.exists():
        logger.warning("all_symbols.txt not found, falling back to market data")
        return [
            s["symbol"]
            for s in _get_symbols_with_data(str(CACHE_DIR / "market_data"), min_days=60)
        ]

    with open(sym_file) as f:
        syms = sorted(
            line.strip() for line in f if line.strip() and not line.startswith("#")
        )
    logger.info("Symbol count: %d", len(syms))
    return syms


def _get_symbols_with_data(data_dir: str, min_days: int = LOOKBACK_DAYS) -> list[dict]:
    base = str(Path(data_dir) / "daily" / "stock_daily")
    if not Path(base).exists():
        logger.warning("stock_daily directory not found: %s", base)
        return []
    con = duckdb.connect()
    safe_base = _escape_sql_str(base)
    query = f"""
        SELECT symbol, MIN(date) as first_date, MAX(date) as last_date,
               COUNT(DISTINCT date) as num_dates
        FROM '{safe_base}/**/*.parquet'
        GROUP BY symbol
        HAVING num_dates >= {min_days}
        ORDER BY num_dates DESC
    """
    rows = con.execute(query).fetchall()
    con.close()
    return [
        {
            "symbol": r[0],
            "first_date": str(r[1]),
            "last_date": str(r[2]),
            "num_dates": r[3],
        }
        for r in rows
    ]


def _escape_sql_str(s: str) -> str:
    return s.replace("'", "''")


def resolve_symbol_scope(scope: str) -> list[str]:
    """Resolve a predefined symbol scope to a list of symbols.

    Supported scopes:
      - '900': 900 stocks from factors_20240102.csv
      - 'commercial': commercial symbols list (default)
      - 'all': all symbols with market data
    """
    if scope == "commercial":
        return get_commercial_symbols()

    if scope == "900":
        sym_file = CACHE_DIR / "ml_data" / "factors" / "2024" / "factors_20240102.csv"
        if not sym_file.exists():
            logger.warning(
                "900 symbols file not found: %s, falling back to commercial", sym_file
            )
            return get_commercial_symbols()
        symbols = []
        with open(sym_file) as f:
            next(f)  # skip header
            for line in f:
                sym = (
                    line.split(",")[0]
                    .strip()
                    .replace(".XSHE", ".SZ")
                    .replace(".XSHG", ".SH")
                )
                symbols.append(sym)
        logger.info("Scope '900': %d symbols", len(symbols))
        return symbols

    if scope == "all":
        return [
            s["symbol"]
            for s in _get_symbols_with_data(str(CACHE_DIR / "market_data"), min_days=60)
        ]

    logger.warning("Unknown scope '%s', falling back to commercial", scope)
    return get_commercial_symbols()
