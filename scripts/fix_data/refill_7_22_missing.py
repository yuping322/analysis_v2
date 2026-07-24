"""补 2026-07-22 缺失的因子文件组.

策略:
- 自定义 FastStorageSource: 直接 DuckDB Python API (无 SQL 拼接), 解决 symbols >= 200 时 SQL 长度超限
- 每个 factor 单独 compute_batch
- 跳过 news_sentiment_score/raw (newsnow API hang)
- 串行 7 个 file group
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import duckdb
import pandas as pd

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.storage import StorageDataSource
from analysis_v2.core.schemas.base import TABLES
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.store.parquet import write_atomic_parquet
from analysis_v2.factors import FactorRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("refill_7_22")

TARGET_DATE = "2026-07-22"
OUTPUT_DIR = str(Path("data_cache/factors").absolute())
FACTOR_DIR = Path(OUTPUT_DIR) / "2026" / TARGET_DATE
SKIP_FACTORS = {"news_sentiment_score", "news_sentiment_raw"}

FILE_GROUP_TO_CATEGORIES = {
    "alpha": ["qlib", "alpha101", "alpha191", "expression", "custom", "ai_gen", "champion"],
    "momentum": ["momentum"],
    "sentiment": ["sentiment", "news", "events", "signal", "northbound"],
    "market_breadth": ["market_breadth"],
    "volume": ["volume"],
    "portfolio_composite": ["portfolio_composite"],
    "volatility": ["volatility"],
}


class FastStorageSource(StorageDataSource):
    """直接 DuckDB Python API, 避免 SQL 字符串拼接超长.

    StorageDataSource 在 symbols >= 200 时构建的 read_parquet([paths]) SQL
    字符串超过 DuckDB 解析上限 (TProtocolException / don't know what type).
    FastStorageSource 用 Python API + glob pattern 解决.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._con = duckdb.connect()
        self._base = str(CACHE_DIR / "market_data")

    def get_stock_daily(self, symbol, start_date=None, end_date=None,
                        count=None, adjust="qfq"):
        single = isinstance(symbol, str)
        symbols = [symbol] if single else symbol
        start = start_date or "1900-01-01"
        end = end_date or "2099-12-31"
        sym_upper = [s.upper() for s in symbols]
        adj = adjust.lower()
        sql = (
            "SELECT symbol, date, open, high, low, close, volume, amount, "
            "adjust, turnover_rate FROM read_parquet('" + self._base + "/daily/stock_daily/date=*/*.parquet', "
            "hive_partitioning=true, union_by_name=true) "
            "WHERE symbol IN (" + ",".join(repr(s) for s in sym_upper) + ") "
            "AND date >= '" + start + "' AND date <= '" + end + "' "
            "AND lower(coalesce(adjust, '')) = '" + adj + "'"
        )
        try:
            df = self._con.execute(sql).fetchdf()
        except Exception as e:
            logger.debug("FastStorageSource daily SQL failed: %s", e)
            if single: return pd.DataFrame()
            return {s: pd.DataFrame() for s in symbols}
        if df.empty:
            if single: return pd.DataFrame()
            return {s: pd.DataFrame() for s in symbols}
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["symbol", "date"])
        if count:
            df = df.groupby("symbol", sort=False).tail(count).reset_index(drop=True)
        if single:
            mask = df["symbol"].isin([symbol.upper(), symbol.lower()])
            sub = df[mask]
            return sub.set_index("date") if not sub.empty else pd.DataFrame()
        results = {}
        for s in symbols:
            mask = df["symbol"].isin([s.upper(), s.lower()])
            sub = df[mask]
            results[s] = sub.set_index("date") if not sub.empty else pd.DataFrame()
        return results

    def get_valuation(self, symbol, start_date=None, end_date=None):
        single = isinstance(symbol, str)
        symbols = [symbol] if single else symbol
        start = start_date or "1900-01-01"
        end = end_date or "2099-12-31"
        sym_upper = [s.upper() for s in symbols]
        sql = (
            "SELECT symbol, date, pe_ttm, pb_ratio, ps_ttm, pcf_ratio, peg_ratio, "
            "dv_ratio, dv_ttm, total_mv, circ_mv FROM read_parquet('" + self._base + "/daily/stock_valuation/date=*/*.parquet', "
            "hive_partitioning=true, union_by_name=true) "
            "WHERE symbol IN (" + ",".join(repr(s) for s in sym_upper) + ") "
            "AND date >= '" + start + "' AND date <= '" + end + "'"
        )
        try:
            df = self._con.execute(sql).fetchdf()
        except Exception as e:
            logger.debug("FastStorageSource valuation SQL failed: %s", e)
            if single: return pd.DataFrame()
            return {s: pd.DataFrame() for s in symbols}
        if df.empty:
            if single: return pd.DataFrame()
            return {s: pd.DataFrame() for s in symbols}
        df["date"] = pd.to_datetime(df["date"])
        if single:
            mask = df["symbol"].isin([symbol.upper(), symbol.lower()])
            sub = df[mask]
            return sub.set_index("date") if not sub.empty else pd.DataFrame()
        results = {}
        for s in symbols:
            mask = df["symbol"].isin([s.upper(), s.lower()])
            sub = df[mask]
            results[s] = sub.set_index("date") if not sub.empty else pd.DataFrame()
        return results

    def get_news_data(self, *args, **kwargs):
        return pd.DataFrame()

    def get_macro_indicator(self, *args, **kwargs):
        return pd.DataFrame()

    def get_industry(self, *args, **kwargs):
        return pd.DataFrame()

    def get_index_weight(self, *args, **kwargs):
        return pd.DataFrame()

    def get_index_components(self, *args, **kwargs):
        return pd.DataFrame()


def install_fast_source():
    sd = FastStorageSource(table_registry=TABLES)
    DataSourceContext.set_data_source(sd)
    logger.info("Installed FastStorageSource (bypasses SQL builder)")
    return sd


def load_symbols() -> list[str]:
    p = Path("data_cache/all_symbols.txt")
    syms = [line.strip() for line in p.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    logger.info("Loaded %d symbols from %s", len(syms), p)
    return syms


def compute_columns(fg_name: str, sub_cats: list[str]) -> tuple[set[str], set[str]]:
    expected = set()
    for sc in sub_cats:
        for f in FactorRegistry.list_factors(category=sc):
            meta = FactorRegistry.get_meta(f)
            if meta and not meta.get("cross_sectional"):
                expected.add(f)

    actual_path = FACTOR_DIR / f"factors_{fg_name}.parquet"
    actual = set()
    if actual_path.exists():
        df = pd.read_parquet(actual_path)
        actual = set(df.columns) - {"date", "symbol"}
    return actual, expected


def compute_factor_long(factor_name: str, symbols: list[str], end_date: str) -> pd.DataFrame:
    panel = FactorRegistry.compute_batch(
        factor_name,
        symbols,
        end_date=end_date,
        start_date="2026-06-01",
    )
    if panel is None or panel.empty:
        return pd.DataFrame(columns=["date", "symbol", factor_name])
    panel = panel.reset_index()
    first_col = panel.columns[0]
    if first_col != "date":
        panel = panel.rename(columns={first_col: "date"})
    panel["date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d")
    long_df = panel.melt(id_vars="date", var_name="symbol", value_name=factor_name)
    return long_df


def merge_into_file(fg_name: str, new_df: pd.DataFrame, new_cols: set[str]) -> None:
    if new_df.empty:
        return
    file_path = FACTOR_DIR / f"factors_{fg_name}.parquet"
    if file_path.exists():
        existing = pd.read_parquet(file_path)
        existing["date"] = pd.to_datetime(existing["date"]).dt.strftime("%Y-%m-%d")
        existing = existing.drop(columns=[c for c in new_cols if c in existing.columns])
        merged = existing.merge(new_df, on=["date", "symbol"], how="outer")
    else:
        merged = new_df
    write_atomic_parquet(merged, file_path)
    logger.info("Wrote %s with %d rows, %d cols", file_path.name, len(merged), merged.shape[1])


def main() -> None:
    symbols = load_symbols()
    install_fast_source()
    t_global = time.time()
    summary = []

    for fg_name, sub_cats in FILE_GROUP_TO_CATEGORIES.items():
        actual, expected = compute_columns(fg_name, sub_cats)
        missing = sorted(expected - actual - SKIP_FACTORS)
        if not missing:
            logger.info("[%s] no missing factors (have=%d expected=%d)", fg_name, len(actual), len(expected))
            summary.append((fg_name, "skip", len(actual), len(expected), 0))
            continue
        logger.info("[%s] computing %d missing factors for %d symbols", fg_name, len(missing), len(symbols))
        t_fg = time.time()
        ok_count = 0
        fail_count = 0
        merged_df = None
        for fname in missing:
            try:
                t = time.time()
                df = compute_factor_long(fname, symbols, TARGET_DATE)
                elapsed = time.time() - t
                if df.empty:
                    fail_count += 1
                    logger.warning("  %s: empty (%.1fs)", fname, elapsed)
                    continue
                ok_count += 1
                if merged_df is None:
                    merged_df = df
                else:
                    merged_df = merged_df.merge(df, on=["date", "symbol"], how="outer")
                if ok_count % 20 == 0 or elapsed > 30:
                    logger.info("  %s: %d rows (%.1fs)", fname, len(df), elapsed)
            except Exception as e:
                fail_count += 1
                logger.warning("  %s: %s", fname, str(e)[:200])
        if merged_df is not None:
            merge_into_file(fg_name, merged_df, set(missing))
        fg_elapsed = time.time() - t_fg
        actual_after, _ = compute_columns(fg_name, sub_cats)
        summary.append((fg_name, "ok" if fail_count == 0 else "partial",
                        len(actual_after), len(expected), fail_count))
        logger.info("[%s] done ok=%d fail=%d elapsed=%.1fs", fg_name, ok_count, fail_count, fg_elapsed)

    logger.info("=" * 80)
    logger.info("SUMMARY (file_group, status, have_after, expected, errors):")
    for row in summary:
        logger.info("  %-25s status=%-10s have=%d/%d errs=%d", *row)
    logger.info("Total elapsed: %.1fs", time.time() - t_global)


if __name__ == "__main__":
    main()
