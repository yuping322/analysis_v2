#!/usr/bin/env python3
"""
下载所有缺失表 — V2 综合版。

直接使用 Tushare Pro / ThemeLocalProvider 下载缺失表，
绕过 DataFetcher 的 _auto_handler 路由问题。

策略:
  1. AKShare 当前 EastMoney 连接异常，跳过依赖 AKShare 的表
  2. 优先 Tushare Pro（已付费）, 其次本地 Provider
  3. 需要迭代 symbol 的表，逐个股 + 频率限制
  4. 每张表产出后立刻写入 parquet
  5. 最后给出完整汇总
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("download_v2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import dotenv
dotenv.load_dotenv()

import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

from analysis_v2.core.schemas.base import TABLES, CacheTable

MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"

MISSING = [
    "fina_indicator", "dividend_detail", "stock_pledge_detail",
    "macro_series", "theme_meta", "theme_stock",
    "interactive_qa", "policy_news",
    "call_auction", "index_minute", "share_structure",
    "stock_hot_rank", "stock_news", "news_flash", "stock_minute",
]

# ── helpers ──────────────────────────────────────────────────

def ct(table: str) -> CacheTable:
    return TABLES.get(table)

def table_dir(table: str) -> Path:
    c = ct(table)
    return MARKET_DATA / c.storage_layer / table

def exists(table: str) -> bool:
    td = table_dir(table)
    if not td.exists():
        return False
    parts = [p for p in td.iterdir() if p.is_dir() and "=" in p.name]
    if not parts:
        # Check for non-partitioned files
        return any(td.glob("*.parquet"))
    return any(parts[0].glob("*.parquet"))

def _write_partitioned(df: pd.DataFrame, table: str, partition_col: str | None, pk_col: str | None = None):
    """Write df to parquet with hive partitioning. Merge into existing."""
    td = table_dir(table)
    if partition_col and partition_col in df.columns:
        for pval, grp in df.groupby(partition_col):
            if isinstance(pval, pd.Timestamp):
                pval_str = pval.strftime("%Y-%m-%d")
            else:
                pval_str = str(pval)
            pdir = td / f"{partition_col}={pval_str}"
            pdir.mkdir(parents=True, exist_ok=True)

            out = grp.drop(columns=[partition_col], errors="ignore")
            existing = list(pdir.glob("*.parquet"))
            if existing and pk_col and pk_col in out.columns:
                try:
                    old = pd.read_parquet(existing[0])
                    pk_vals = set(out[pk_col].dropna().unique())
                    if pk_vals:
                        old = old[~old[pk_col].isin(pk_vals)] if pk_col in old.columns else old
                    out = pd.concat([old, out], ignore_index=True).drop_duplicates(subset=[pk_col] if pk_col else None)
                except Exception:
                    pass
            out.to_parquet(pdir / "data.parquet", index=False)
    else:
        td.mkdir(parents=True, exist_ok=True)
        existing = list(td.glob("*.parquet"))
        if existing:
            try:
                old = pd.read_parquet(existing[0])
                df = pd.concat([old, df], ignore_index=True).drop_duplicates()
            except Exception:
                pass
        df.to_parquet(td / "data.parquet", index=False)

# ── Rate limiting ────────────────────────────────────────────
_last_call_time = 0.0
_RATE_LIMIT = 0.05  # ~20 calls/sec

def _rate_limit():
    global _last_call_time
    now = time.time()
    sleep = _RATE_LIMIT - (now - _last_call_time)
    if sleep > 0:
        time.sleep(sleep)
    _last_call_time = time.time()

# ── Tushare init ─────────────────────────────────────────────
_pro = None
def ts_pro():
    global _pro
    if _pro is not None:
        return _pro
    import tushare as ts
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN") or os.environ.get("TUSHARE_TOKEN", "")
    if token:
        ts.set_token(token)
    _pro = ts.pro_api()
    return _pro

def get_stock_list() -> list[str]:
    """Get all A-share stock symbols as ts_code."""
    pro = ts_pro()
    try:
        df = pro.stock_basic(exchange="", list_status="L", fields="ts_code")
        if df is not None and not df.empty:
            return df["ts_code"].tolist()
    except Exception as e:
        logger.warning(f"get_stock_list failed: {e}")
    return []

# ── Download functions ───────────────────────────────────────

def download_fina_indicator():
    """财务指标 — Tushare Pro per-symbol"""
    logger.info("  fina_indicator: starting...")
    pro = ts_pro()
    symbols = get_stock_list()
    logger.info(f"  fina_indicator: {len(symbols)} stocks")
    rows_buffer = []

    for i, sym in enumerate(symbols):
        _rate_limit()
        try:
            df = pro.fina_indicator(ts_code=sym, start_date="20180101", end_date=datetime.now().strftime("%Y%m%d"))
            if df is not None and not df.empty:
                df = df.copy()
                if "ts_code" in df.columns:
                    df["symbol"] = df["ts_code"]
                if "end_date" in df.columns:
                    df["report_date"] = pd.to_datetime(df["end_date"], errors="coerce")
                    df = df.dropna(subset=["report_date"])
                rows_buffer.append(df)
            if (i + 1) % 300 == 0:
                nrows = sum(len(r) for r in rows_buffer)
                logger.info(f"  fina_indicator: {i+1}/{len(symbols)} ({nrows} rows)")
                if rows_buffer and nrows > 0:
                    combined = pd.concat(rows_buffer, ignore_index=True)
                    _write_partitioned(combined, "fina_indicator", "report_date", pk_col="symbol")
                    rows_buffer = []
        except Exception:
            pass

    if rows_buffer:
        combined = pd.concat(rows_buffer, ignore_index=True)
        _write_partitioned(combined, "fina_indicator", "report_date", pk_col="symbol")

    ok = exists("fina_indicator")
    logger.info(f"  fina_indicator: ✅ {ok}")
    return ok

def download_dividend_detail():
    """分红送转明细 — Tushare Pro per-symbol"""
    logger.info("  dividend_detail: starting...")
    pro = ts_pro()
    symbols = get_stock_list()
    col_map = {"stk_div": "stock_div", "stk_bo_rate": "transfer_div", "stk_co_rate": "bonus_distribution", "div_proc": "div_describe"}
    rows_buffer = []

    for i, sym in enumerate(symbols):
        _rate_limit()
        try:
            df = pro.dividend(ts_code=sym)
            if df is not None and not df.empty:
                df = df.copy()
                if "ts_code" in df.columns:
                    df["symbol"] = df["ts_code"]
                df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
                if "ex_date" in df.columns:
                    df["ex_date"] = pd.to_datetime(df["ex_date"], errors="coerce")
                    df = df.dropna(subset=["ex_date"])
                rows_buffer.append(df)
            if (i + 1) % 300 == 0:
                nrows = sum(len(r) for r in rows_buffer)
                logger.info(f"  dividend_detail: {i+1}/{len(symbols)} ({nrows} rows)")
                if rows_buffer and nrows > 0:
                    combined = pd.concat(rows_buffer, ignore_index=True)
                    _write_partitioned(combined, "dividend_detail", "ex_date", pk_col="symbol")
                    rows_buffer = []
        except Exception:
            pass

    if rows_buffer:
        combined = pd.concat(rows_buffer, ignore_index=True)
        _write_partitioned(combined, "dividend_detail", "ex_date", pk_col="symbol")

    ok = exists("dividend_detail")
    logger.info(f"  dividend_detail: ✅ {ok}")
    return ok

def download_stock_pledge_detail():
    """股权质押明细 — Tushare Pro per-symbol (pledge_stat — 汇总数据)"""
    logger.info("  stock_pledge_detail: starting...")
    pro = ts_pro()
    symbols = get_stock_list()
    rows_buffer = []

    for i, sym in enumerate(symbols):
        _rate_limit()
        try:
            df = pro.pledge_stat(ts_code=sym)
            if df is not None and not df.empty:
                df = df.copy()
                if "ts_code" in df.columns:
                    df["symbol"] = df["ts_code"]
                # pledge_stat has: ts_code, end_date, pledge_count, unrest_pledge, rest_pledge, total_share, pledge_ratio
                # Schema expects: symbol, announce_date, pledgor, pledgee, pledge_shares, pledge_ratio, total_shares_pledged, total_shares
                if "end_date" in df.columns:
                    df["announce_date"] = pd.to_datetime(df["end_date"], errors="coerce")
                if "rest_pledge" in df.columns:
                    df["pledge_shares"] = df["rest_pledge"]
                if "pledge_ratio" in df.columns:
                    df["pledge_ratio"] = df["pledge_ratio"].astype(float)
                if "total_share" in df.columns:
                    df["total_shares"] = df["total_share"]
                if "rest_pledge" in df.columns:
                    df["total_shares_pledged"] = df["rest_pledge"]
                rows_buffer.append(df)
            if (i + 1) % 300 == 0:
                nrows = sum(len(r) for r in rows_buffer)
                logger.info(f"  stock_pledge_detail: {i+1}/{len(symbols)} ({nrows} rows)")
                if rows_buffer and nrows > 0:
                    combined = pd.concat(rows_buffer, ignore_index=True)
                    _write_partitioned(combined, "stock_pledge_detail", "announce_date", pk_col="symbol")
                    rows_buffer = []
        except Exception:
            pass

    if rows_buffer:
        combined = pd.concat(rows_buffer, ignore_index=True)
        _write_partitioned(combined, "stock_pledge_detail", "announce_date", pk_col="symbol")

    ok = exists("stock_pledge_detail")
    logger.info(f"  stock_pledge_detail: ✅ {ok}")
    return ok

def download_theme_meta():
    """主题列表 — 本地 ThemeLocalProvider"""
    logger.info("  theme_meta: starting...")
    try:
        from analysis_v2.data.theme_provider import ThemeLocalProvider
        provider = ThemeLocalProvider()
        themes = provider.get_themes()
        if not themes:
            logger.warning("  theme_meta: no themes")
            return False
        df = pd.DataFrame(themes)
        if "symbols" in df.columns:
            df = df.drop(columns=["symbols"])
        if "name" not in df.columns:
            return False
        if "descrip" in df.columns:
            df = df.rename(columns={"descrip": "description"})
        if "keywords" not in df.columns:
            df["keywords"] = ""
        if "source" not in df.columns:
            df["source"] = "tushare"
        keep = [c for c in df.columns if c in {"name", "description", "keywords", "source"}]
        df = df[keep]
        _write_partitioned(df, "theme_meta", partition_col=None)
        ok = table_dir("theme_meta").exists() and any(table_dir("theme_meta").glob("*.parquet"))
        logger.info(f"  theme_meta: ✅ ({len(df)} rows)")
        return ok
    except Exception as e:
        logger.warning(f"  theme_meta: ❌ {e}")
        return False

def download_theme_stock():
    """主题成分股 — 本地 ThemeLocalProvider"""
    logger.info("  theme_stock: starting...")
    try:
        from analysis_v2.data.theme_provider import ThemeLocalProvider
        provider = ThemeLocalProvider()
        baskets = provider.get_theme_baskets()
        if not baskets:
            logger.warning("  theme_stock: no baskets")
            return False
        rows = []
        for theme_name, symbols in baskets.items():
            if symbols:
                rows.append(pd.DataFrame({"theme_name": theme_name, "symbol": symbols, "weight": 1.0}))
        if not rows:
            return False
        combined = pd.concat(rows, ignore_index=True)
        _write_partitioned(combined, "theme_stock", partition_col=None)
        ok = table_dir("theme_stock").exists() and any(table_dir("theme_stock").glob("*.parquet"))
        logger.info(f"  theme_stock: ✅ ({len(combined)} rows)")
        return ok
    except Exception as e:
        logger.warning(f"  theme_stock: ❌ {e}")
        return False

def download_macro_series():
    """宏观经济 — 多个 Tushare API 调用"""
    logger.info("  macro_series: starting...")
    pro = ts_pro()
    rows_all = []

    tasks = [
        ("cpi", lambda: pro.cpi(start_month="201801", end_month="202607")),
        ("ppi", lambda: pro.ppi(start_month="201801", end_month="202607")),
        ("pmi", lambda: pro.pmi(start_month="201801", end_month="202607")),
        ("m2", lambda: pro.m2(start_month="201801", end_month="202607")),
        ("gdp", lambda: pro.gdp(start_year="2018", end_year="2026")),
        ("gold", lambda: pro.gold(start_date="20180101", end_date="20260704")),
        ("crude_oil", lambda: pro.crude_oil(start_date="20180101", end_date="20260704")),
    ]

    for ind_key, api_fn in tasks:
        try:
            df = api_fn()
            if df is not None and not df.empty:
                df = df.copy()
                df["indicator"] = ind_key
                # Find date column
                date_col = None
                for col in df.columns:
                    if "date" in col.lower() or "month" in col.lower() or "year" in col.lower():
                        try:
                            df["date"] = pd.to_datetime(df[col])
                            date_col = col
                            break
                        except:
                            continue
                if date_col is None:
                    df["date"] = pd.Timestamp.now().normalize()
                rows_all.append(df)
                logger.info(f"  macro_series {ind_key}: {len(df)} rows")
        except Exception as e:
            logger.warning(f"  macro_series {ind_key}: {e}")

    if not rows_all:
        return False
    combined = pd.concat(rows_all, ignore_index=True)
    # Keep: date, indicator, and any remaining value columns
    keep = ["date", "indicator"] + [c for c in combined.columns if c not in ("date", "indicator", "ts_code", "end_date", "start_date")]
    keep = [c for c in keep if c in combined.columns]
    combined = combined[keep]
    _write_partitioned(combined, "macro_series", "date")
    ok = exists("macro_series")
    logger.info(f"  macro_series: ✅ {ok}")
    return ok

def download_interactive_qa():
    """互动问答 — Tushare Pro 「interactive」API 不可用"""
    logger.info("  interactive_qa: Tushare `interactive` API 不可用, 跳过")
    return False

def download_policy_news():
    """政策新闻 — Tushare Pro npr API"""
    logger.info("  policy_news: starting...")
    pro = ts_pro()
    try:
        df = pro.npr(start_date="20240101", end_date="20260704")
        if df is not None and not df.empty:
            df = df.copy()
            if "pub_date" in df.columns:
                df["pub_date"] = pd.to_datetime(df["pub_date"], errors="coerce")
                df = df.dropna(subset=["pub_date"])
            _write_partitioned(df, "policy_news", "pub_date")
            ok = exists("policy_news")
            logger.info(f"  policy_news (tushare): ✅ ({len(df)} rows)")
            return ok
    except Exception as e:
        logger.warning(f"  policy_news (tushare): {e}")
    logger.info("  policy_news: ❌ Tushare npr API 不可用")
    return False

def download_share_structure():
    logger.info("  share_structure: SKIP — AKShare 连接异常")
    return False

def download_stock_hot_rank():
    logger.info("  stock_hot_rank: SKIP — AKShare 连接异常")
    return False

def download_stock_news():
    logger.info("  stock_news: SKIP — AKShare 连接异常")
    return False

def download_news_flash():
    logger.info("  news_flash: SKIP — AKShare 连接异常")
    return False

def download_stock_minute():
    logger.info("  stock_minute: SKIP — AKShare 连接异常")
    return False

def skip_no_api():
    return False

# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

TABLE_HANDLERS = {
    "fina_indicator":       download_fina_indicator,
    "dividend_detail":      download_dividend_detail,
    "stock_pledge_detail":  download_stock_pledge_detail,
    "theme_meta":           download_theme_meta,
    "theme_stock":          download_theme_stock,
    "macro_series":         download_macro_series,
    "interactive_qa":       download_interactive_qa,
    "policy_news":          download_policy_news,
    "call_auction":         skip_no_api,
    "index_minute":         skip_no_api,
    "share_structure":      download_share_structure,
    "stock_hot_rank":       download_stock_hot_rank,
    "stock_news":           download_stock_news,
    "news_flash":           download_news_flash,
    "stock_minute":         download_stock_minute,
}

def main():
    logger.info("=" * 60)
    logger.info("Download Missing Tables — V2 Comprehensive")
    logger.info("=" * 60)

    results = {}

    # Priority order: Tushare bulk first (slow), then fast locals, then skip-with-note
    priority = [
        "theme_meta", "theme_stock", "macro_series",  # Fast
        "fina_indicator", "dividend_detail", "stock_pledge_detail",  # Tushare bulk
        "policy_news",  # Might work
        "interactive_qa", "call_auction", "index_minute",
        "share_structure", "stock_hot_rank", "stock_news", "news_flash", "stock_minute",
    ]

    for table in priority:
        if exists(table):
            logger.info(f"\n{'='*40}\n{table}: already exists, skip\n{'='*40}")
            results[table] = "EXISTS"
            continue

        fn = TABLE_HANDLERS.get(table)
        if not fn:
            results[table] = "NO_HANDLER"
            continue

        logger.info(f"\n{'='*40}\n{table}: downloading...\n{'='*40}")
        t0 = time.time()
        try:
            ok = fn()
            elapsed = time.time() - t0
            results[table] = "OK" if ok else "FAILED"
            logger.info(f"  {table}: {'✅' if ok else '❌'} ({elapsed:.1f}s)")
        except Exception as e:
            elapsed = time.time() - t0
            results[table] = "ERROR"
            logger.error(f"  {table}: ❌ ERROR: {e} ({elapsed:.1f}s)")
            import traceback
            traceback.print_exc()

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Download Summary:")
    logger.info("=" * 60)
    ok_all = 0
    for tbl, status in results.items():
        icon = "✅" if status in ("EXISTS", "OK") else "❌"
        logger.info(f"  {icon} {tbl}: {status}")
        if status in ("EXISTS", "OK"):
            ok_all += 1

    logger.info(f"\nTotal: {ok_all}/{len(results)} OK\n")

    # Write summary
    report_dir = PROJECT_ROOT / "data_cache" / "temp" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = {"timestamp": datetime.now().isoformat(), "results": results, "ok": ok_all, "total": len(results)}
    rp = report_dir / f"download_missing_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    rp.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Summary: {rp}")

if __name__ == "__main__":
    main()
