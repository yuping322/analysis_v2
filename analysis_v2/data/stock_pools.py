"""股票池解析。

2026-07-31 从 `analysis_v2.core.symbols` 下沉到 `analysis_v2.data`，以消除
`core → data` 的反向依赖（`get_stock_pool()` 当时要拉指数成份股，只能走
`analysis_v2.data` 的便捷 API）。P6（2026-08-07）搬回 `core/`：
`get_index_components` 现在通过 `data.context.DataSourceContext`
直接拿（同属 Layer 0，不再需要绕道 `analysis_v2.data` 包），当初搬去
`data/` 的理由已经不存在，继续留在那里反而是"骨架搬了、地基没跟着搬"。

本文件包含以下 6 个函数连同它们的私有 helper：

  - `get_stock_pool`              池名 → 股票列表（拉指数字段）
  - `get_commercial_symbols`      SMALL 池 + 全量 TXT 回落
  - `resolve_symbol_scope`        预设 scope（'commercial' / '900' / 'all'）
  - `_add_market_suffix`          6xxxxx 加 .SH，否则 .SZ
  - `_filter_by_prefix`           按前缀排除股票
  - `_filter_by_market_cap`       按市值过滤（小盘 25 等）

`STOCK_POOL_CONFIG` / `get_known_pools` / `_read_all_symbols_txt` /
`_get_symbols_with_data` / `_escape_sql_str` 这些纯元数据 / 纯本地 IO 留在
`core.symbols`，本文件 `from .symbols import ...` 消费（同一层内部依赖）。

`analysis_v2/data/stock_pools.py` 保留 re-export，11 处
`from analysis_v2.data.stock_pools import ...`/`from analysis_v2.data
import get_stock_pool` 等调用点不需要跟着改。
"""

from __future__ import annotations

import logging
from typing import Any

import duckdb

from analysis_v2.core.symbols import (
    CACHE_DIR,
    MARKET_DATA_DIR,
    STOCK_POOL_CONFIG,
    _get_symbols_with_data,
    _read_all_symbols_txt,
)

logger = logging.getLogger(__name__)


def get_stock_pool(
    pool_name: str, date: str | None = None, *, source: Any = None
) -> list[str]:
    """Resolve a named stock pool to a list of stock symbols.

    Fetches index constituents dynamically from the active data source,
    then applies any configured filters (exchange prefix, market cap).

    Args:
        pool_name: Pool name (case-insensitive). See STOCK_POOL_CONFIG.
        date: Date string YYYY-MM-DD. Passed to data source for constituent resolution.
        source: 显式传入的数据源（默认 None，用
            `DataSourceContext.get_data_source()` 取当前默认源）。
            `_default_session_factory_impl` 必须显式传——它本身就是
            `DataSourceContext.get_data_source()` 在没有已缓存数据源时的
            懒加载兜底，如果这里再去调用 `DataSourceContext.get_data_source()`
            会在数据源还没缓存前重新触发同一个懒加载工厂，死循环。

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

    if source is not None:
        ds = source
    else:
        from .context import DataSourceContext  # noqa: PLC0415

        ds = DataSourceContext.get_data_source()
    date_str = date or ""

    # Step 1: fetch constituents from all configured index codes
    all_raw: list[str] = []
    for idx_code in config["index_codes"]:
        raw = ds.get_index_components(idx_code, date_str)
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


def get_commercial_symbols(*, source: Any = None) -> list[str]:
    """Get stock symbols via the SMALL pool, falling back to all_symbols.txt.

    `source`: 见 `get_stock_pool` 的同名参数——`_default_session_factory_impl`
    必须显式传，避免懒加载工厂调用期间重新触发
    `DataSourceContext.get_data_source()` 死循环。
    """
    syms = get_stock_pool("SMALL", source=source)
    if not syms:
        syms = _read_all_symbols_txt()
    logger.info("Commercial symbols: %d", len(syms))
    return syms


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
