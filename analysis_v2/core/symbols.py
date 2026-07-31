"""Shared symbol utilities.

Functions for loading and resolving stock symbol lists.
Used by both data_download (downloading) and factor_compute (computing).
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

from .config import ALL_SYMBOLS_FILE, CACHE_DIR, LOOKBACK_DAYS, MARKET_DATA_DIR

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Stock Pool System
# ═══════════════════════════════════════════════════════════════════════════════

STOCK_POOL_CONFIG: dict[str, dict] = {
    "HS300": {
        "type": "index",
        "index_codes": ["000300.SH"],
        "desc": "沪深300",
    },
    "ZZ500": {
        "type": "index",
        "index_codes": ["000905.SH"],
        "desc": "中证500",
    },
    "ZZ800": {
        "type": "index",
        "index_codes": ["000906.SH"],
        "desc": "中证800",
    },
    "SZ50": {
        "type": "index",
        "index_codes": ["000016.SH"],
        "desc": "上证50",
    },
    "ZZ1000": {
        "type": "index",
        "index_codes": ["000852.SH"],
        "desc": "中证1000",
    },
    "KC50": {
        "type": "index",
        "index_codes": ["000688.SH"],
        "desc": "科创50",
    },
    "CYBZ": {
        "type": "index",
        "index_codes": ["399006.SZ"],
        "desc": "创业板指",
    },
    "CYBZ_ALL": {
        "type": "index",
        "index_codes": ["399102.SZ"],
        "desc": "创业板综",
    },
    "ZXBZ": {
        "type": "index",
        "index_codes": ["399005.SZ"],
        "desc": "中小板指",
    },
    "A": {
        "type": "filtered",
        "index_codes": ["000002.SH", "399107.SZ"],
        "exclude_prefixes": ["68", "4", "8"],
        "desc": "全A（剔除科创板/三板/北交所）",
    },
    "AA": {
        "type": "filtered",
        "index_codes": ["000985.SH"],
        "exclude_prefixes": ["3", "68", "4", "8"],
        "desc": "中证全指（剔除创业板/科创板/三板/北交所）",
    },
    "SMALL": {
        "type": "filtered",
        "index_codes": ["399101.SZ"],
        "exclude_prefixes": ["68", "4", "8"],
        "desc": "中小盘（中小板综指，剔除科创板/三板/北交所）",
    },
    "GZ2000": {
        "type": "index",
        "index_codes": ["399303.SZ"],
        "desc": "国证2000",
    },
}


def get_known_pools() -> list[str]:
    """Return list of known stock pool names."""
    return list(STOCK_POOL_CONFIG)


def get_stock_pool(pool_name: str, date: str | None = None) -> list[str]:
    """Resolve a named stock pool to a list of stock symbols.

    Fetches index constituents dynamically from the active data source,
    then applies any configured filters (exchange prefix, market cap).

    Args:
        pool_name: Pool name (case-insensitive). See STOCK_POOL_CONFIG.
        date: Date string YYYY-MM-DD. Passed to data source for constituent resolution.

    Returns:
        List of stock symbols with .SH/.SZ suffix.

    Raises:
        ValueError: If pool_name is unknown.
    """
    name = pool_name.upper()
    config = STOCK_POOL_CONFIG.get(name)
    if config is None:
        known = ", ".join(STOCK_POOL_CONFIG)
        msg = f"Unknown stock pool '{pool_name}'. Known pools: {known}"
        raise ValueError(msg)

    # Lazy import to avoid circular dependency
    from analysis_v2.data import get_index_components as _gic  # noqa: PLC0415

    date_str = date or ""

    # Step 1: fetch constituents from all configured index codes
    all_raw: list[str] = []
    for idx_code in config["index_codes"]:
        raw = _gic(idx_code, date_str)
        # 兼容 list(契约)与 DataFrame(adapter fallback):用 len() 而非真值测试,
        # 否则空 DataFrame 会抛 "truth value of a DataFrame is ambiguous"。
        if raw is not None and len(raw) > 0:
            all_raw.extend(raw)

    if not all_raw:
        _msg = "No constituents found for pool '%s' (index: %s)"
        logger.warning(_msg, name, config["index_codes"])
        return []

    # Step 2: add market suffix + deduplicate
    symbols = sorted({_add_market_suffix(s) for s in all_raw})

    # Step 3: exchange-prefix filter
    exclude = config.get("exclude_prefixes")
    if exclude:
        symbols = _filter_by_prefix(symbols, exclude)

    # Step 4: market-cap filter (small_25 etc.)
    if config.get("type") == "market_cap":
        symbols = _filter_by_market_cap(
            symbols, date_str, config["max_market_cap"], config["top_n"]
        )

    logger.info("Pool '%s': %d symbols", name, len(symbols))
    return symbols


def _add_market_suffix(code: str) -> str:
    """Add market suffix to a raw stock code.

    6xxxxx -> .SH, everything else -> .SZ.
    Safe for codes that already carry a suffix (e.g. 000001.SZ -> 000001.SZ).
    """
    raw = code.split(".", maxsplit=1)[0]
    return f"{raw}.SH" if raw.startswith("6") else f"{raw}.SZ"


def _filter_by_prefix(symbols: list[str], exclude_prefixes: list[str]) -> list[str]:
    """Exclude symbols whose raw 6-digit code starts with any of the given prefixes."""
    return [
        s
        for s in symbols
        if not any(s.split(".")[0].startswith(p) for p in exclude_prefixes)
    ]


def _filter_by_market_cap(
    symbols: list[str], date: str, max_cap: float, top_n: int
) -> list[str]:
    """Filter symbols by market cap, return top N by circulating market cap.

    1. Query market_cap from stored valuation parquet for *date*.
    2. Keep symbols where market_cap < max_cap.
    3. Sort by circulating_market_cap ascending.
    4. Return top_n.

    Falls back to unfiltered list if valuation data is unavailable for that date.
    """
    val_dir = MARKET_DATA_DIR / "daily" / "stock_valuation"
    partition_dir = val_dir / f"date={date}"
    if not partition_dir.exists():
        return symbols
    parquet_files = list(partition_dir.glob("*.parquet"))
    if not parquet_files:
        logger.warning(
            "Valuation data not found in %s, skipping market-cap filter", partition_dir
        )
        return symbols
    path = parquet_files[0]

    con = duckdb.connect()
    try:
        placeholders = ", ".join("?" for _ in symbols)
        _tbl = f"read_parquet('{path}')"
        _cond = f"symbol IN ({placeholders})"
        # ruff: noqa: S608
        sql = (
            f"SELECT symbol, market_cap, circulating_market_cap "
            f"FROM {_tbl} "
            f"WHERE {_cond} "
            f"AND market_cap IS NOT NULL "
            f"AND market_cap < ? "
            f"ORDER BY circulating_market_cap ASC "
            f"LIMIT ?"
        )
        rows = con.execute(sql, [*symbols, max_cap, top_n]).fetchall()
        return [r[0] for r in rows]
    except Exception:
        logger.warning("Failed to query market-cap data for %s", date)
        return symbols
    finally:
        con.close()


# ═══════════════════════════════════════════════════════════════════════════════
# Default symbol loading
# ═══════════════════════════════════════════════════════════════════════════════


def _read_all_symbols_txt() -> list[str]:
    """Read symbols from all_symbols.txt, with market-data fallback."""
    if not ALL_SYMBOLS_FILE.exists():
        logger.warning("all_symbols.txt not found, falling back to market data")
        return [
            s["symbol"]
            for s in _get_symbols_with_data(str(CACHE_DIR / "market_data"), min_days=60)
        ]
    with open(ALL_SYMBOLS_FILE) as f:
        return sorted(
            line.strip() for line in f if line.strip() and not line.startswith("#")
        )


def get_commercial_symbols() -> list[str]:
    """Get stock symbols via the SMALL pool, falling back to all_symbols.txt."""
    syms = get_stock_pool("SMALL")
    if not syms:
        syms = _read_all_symbols_txt()
    logger.info("Commercial symbols: %d", len(syms))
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
      - 'commercial': SMALL pool with all_symbols.txt fallback (default)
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


def normalize_stock_symbol(raw: str) -> str:
    """标准化股票代码为 ``000001.SZ`` / ``600000.SH`` 格式（与股票池后缀一致）。"""
    from .field_mapping import normalize_symbol

    s = str(raw).strip()
    if s.isdigit() and len(s) < 6:
        s = s.zfill(6)
    return normalize_symbol(s)


# ═══════════════════════════════════════════════════════════════════════════════
# Universe Resolver — used by auto_update / fill_gaps instead of hardcoded checks
# ═══════════════════════════════════════════════════════════════════════════════


def _read_codes_from_meta(list_dirs: list, code_cols: tuple[str, ...]) -> list[str]:
    """Read entity codes from meta list tables (union across dirs).

    Each dir is a Hive-partitioned meta table (e.g. etf_list); the first
    matching code column per dir is used.
    """
    import pandas as pd

    codes: set[str] = set()
    for list_dir in list_dirs:
        if not list_dir.exists():
            continue
        parquet_files = list(list_dir.rglob("*.parquet"))
        if not parquet_files:
            continue
        df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
        for col in code_cols:
            if col in df.columns:
                codes.update(df[col].dropna().unique())
                break
    return sorted(codes)


SUPPORTED_UNIVERSES: frozenset[str] = frozenset(
    {"stocks", "indices", "futures", "etf", "fund", "cbond", "all", "all_symbols"}
)


def get_symbols_for_universe(
    universe: str,
    max_symbols: int | None = None,
) -> list[str]:
    """Resolve symbol list for a given universe type.

    Args:
        universe: Universe type string (e.g., 'stocks', 'etf', 'fund', 'cbond', 'futures', 'indices')
        max_symbols: If set, truncate to this many symbols (used by backfill_runner legacy)

    Returns:
        List of symbol codes appropriate for this universe.
        Empty list when the universe's meta list table has no data yet
        (caller should sync fund_list/etf_list/convert_bond_list first).
    """
    from .config import (
        ALL_SYMBOLS_FILE,
        INDICES,
        COMMODITY_FUTURES_AKS_CODES,
        MARKET_DATA_DIR,
    )

    if universe == "stocks":
        if ALL_SYMBOLS_FILE.exists():
            symbols = [
                s.strip()
                for s in ALL_SYMBOLS_FILE.read_text().splitlines()
                if s.strip() and not s.startswith("#")
            ]
        else:
            # 与 data_download.config.DEFAULT_SYMBOLS 一致；core 不得反向依赖
            # data_download（tach 边界），故在此内联
            symbols = ["002001.SZ", "002415.SZ", "002594.SZ"]
        if max_symbols is not None:
            symbols = symbols[:max_symbols]
        return symbols

    if universe == "indices":
        return list(INDICES)

    if universe == "futures":
        return list(COMMODITY_FUTURES_AKS_CODES)

    if universe == "etf":
        return _read_codes_from_meta(
            [MARKET_DATA_DIR / "meta" / "etf_list"], ("etf_code", "ts_code")
        )

    if universe == "fund":
        # ETF 也是基金：fund_nav/fund_portfolio 的 universe 取两表并集
        return _read_codes_from_meta(
            [
                MARKET_DATA_DIR / "meta" / "fund_list",
                MARKET_DATA_DIR / "meta" / "etf_list",
            ],
            ("fund_code", "etf_code", "ts_code"),
        )

    if universe == "cbond":
        return _read_codes_from_meta(
            [MARKET_DATA_DIR / "meta" / "convert_bond_list"], ("bond_code",)
        )

    if universe in ("all", "all_symbols"):
        return get_symbols_for_universe("stocks", max_symbols=max_symbols)

    logger.warning(
        "Unknown universe '%s' (supported: %s), falling back to stocks",
        universe,
        sorted(SUPPORTED_UNIVERSES),
    )
    return get_symbols_for_universe("stocks", max_symbols=max_symbols)
