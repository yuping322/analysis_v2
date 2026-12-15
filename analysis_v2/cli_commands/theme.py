"""Theme domain — 主题验证系统管线

全部结果缓存到 data_cache/temp/theme/，后续 --from-cache 优先从缓存获取。

子命令:
  verify    运行完整主题验证管线（5 个阶段），支持 --from-cache
  list      列出所有已注册主题，支持 --json / --from-cache
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# ── 数据路径常量 ──────────────────────────────────────────────────
from analysis_v2.core.config import MARKET_DATA_DIR, TEMP_THEME_DIR

CACHE_DIR = TEMP_THEME_DIR
STOCK_DAILY_GLOB = str(MARKET_DATA_DIR / "daily" / "stock_daily" / "**" / "*.parquet")
INDEX_DAILY_GLOB = str(MARKET_DATA_DIR / "daily" / "index_daily" / "**" / "*.parquet")

# ── 统一缓存模块（也写入 data_cache/theme/） ────────────────────────
from analysis_v2.core.theme_cache import get_dict, set_dict

# ── 基准收益率加载 ────────────────────────────────────────────────
BENCHMARK_INDEX = "000300.SH"  # 沪深300


def load_benchmark_returns(start=None, end=None, index_code="000300.SH"):
    """从 index_daily parquet 加载基准指数日收益率。"""
    import duckdb
    import numpy as np
    import pandas as pd

    from analysis_v2.core.config import MARKET_DATA_DIR

    glob_path = str(MARKET_DATA_DIR / "daily" / "index_daily" / "**" / "*.parquet")
    query = f"""SELECT index_code, date, close,
        LAG(close) OVER (PARTITION BY index_code ORDER BY date) as prev_close
        FROM read_parquet('{glob_path}') WHERE index_code = ?"""
    params = [index_code]
    if start:
        query += " AND date >= CAST(? AS DATE)"
        params.append(start)
    if end:
        query += " AND date <= CAST(? AS DATE)"
        params.append(end)
    _con = duckdb.connect()
    df = _con.execute(query, params).fetchdf()
    _con.close()
    if df.empty:
        return pd.Series(dtype=float)
    df = df.sort_values("date")
    df["ret"] = df["close"] / df["prev_close"].replace(0, np.nan) - 1
    df = df.dropna(subset=["ret"])
    return df.set_index("date")["ret"]


# ── 缓存辅助函数 ──────────────────────────────────────────────────


def _cache_path(name: str) -> Path:
    return CACHE_DIR / name


def _read_cache(name: str) -> dict | None:
    """读取缓存 — 优先从 theme_cache（data_cache/theme/），后备到 temp/。"""
    stage = name.replace(".json", "")
    d = get_dict(stage)
    if d is not None:
        return d
    path = _cache_path(name)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


def _write_cache(name: str, data: dict) -> None:
    """写入 JSON 到 CACHE_DIR 和 theme_cache 规范位置。"""
    path = _cache_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    set_dict(name.replace(".json", ""), data)


def hr(title: str, c: str = "=") -> str:
    """Compact box-style section header."""
    w = 72
    side = (w - len(title) - 2) // 2
    return f"\n{c * side}  {title}  {c * (w - side - len(title) - 2)}\n"


def _box_header(title: str, width: int = 60) -> str:
    """Format a compact box header."""
    return f"\n  ┌─ {title} {'─' * max(0, width - len(title) - 4)}┐"


def _box_footer(width: int = 60) -> str:
    return f"  └{'─' * width}┘"


def to_xshe(sym: str) -> str:
    if sym.endswith(".SZ"):
        return sym[:-3] + ".XSHE"
    if sym.endswith(".SH"):
        return sym[:-3] + ".XSHG"
    return sym


def from_xshe(sym: str) -> str:
    if sym.endswith(".XSHE"):
        return sym[:-5] + ".sz"
    if sym.endswith(".XSHG"):
        return sym[:-5] + ".sh"
    return sym.lower()


# ══════════════════════════════════════════════════════════════════
# Stage 1: Theme Config
# ══════════════════════════════════════════════════════════════════
def _stage_theme_config() -> dict:
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()
    theme_sizes = [(name, len(r.get_basket(name))) for name in r.list_themes()]
    theme_sizes.sort(key=lambda x: -x[1])
    total_symbols = len(set(s for name in r.list_themes() for s in r.get_basket(name)))

    n = len(r.list_themes())
    print(f"  ├─ ThemeRegistry: {n} themes, {total_symbols} symbols ──┤")
    print(f"  │  {'主题':26s} {'标的':>6s} {'来源':>18s}  │")
    print(f"  │  {'─' * 54}  │")
    for name, size in theme_sizes[:15]:
        theme = r.get_theme(name)
        source = theme.source if theme else "N/A"
        print(f"  │  {name:26s} {size:6d} {source:>18s}  │")
    if len(theme_sizes) > 15:
        print(f"  │  ... ({len(theme_sizes) - 15} more)           │")
    print(f"  └{'─' * 60}┘")
    print()

    return {"n_themes": n, "n_total_symbols": total_symbols}


# ══════════════════════════════════════════════════════════════════
# Stage 2: Market Data Overview
# ══════════════════════════════════════════════════════════════════
def _stage_market_data() -> dict:
    import duckdb

    print("  ├─ Market Data 行情概览 ─────────────────────────────────────┤")

    stats = duckdb.sql(f"""
        SELECT
            MIN(min_date) as min_date,
            MAX(max_date) as max_date,
            SUM(day_count) as trading_days,
            MAX(total_symbols) as total_symbols
        FROM (
            SELECT date as min_date, date as max_date,
                   1 as day_count,
                   COUNT(DISTINCT symbol) as total_symbols
            FROM read_parquet('{STOCK_DAILY_GLOB}')
            GROUP BY date
        )
    """).fetchdf()

    min_date = str(stats["min_date"].iloc[0])[:10]
    max_date = str(stats["max_date"].iloc[0])[:10]
    print(
        f"  │  数据范围: {min_date} ~ {max_date}  |  "
        f"交易日: {int(stats['trading_days'][0]):4d}  |  覆盖: {int(stats['total_symbols'][0]):4d} 只  │"
    )
    recent = duckdb.sql(f"""
        SELECT date, COUNT(*) as n_stocks
        FROM read_parquet('{STOCK_DAILY_GLOB}')
        WHERE date >= '2026-06-01'
        GROUP BY date
        ORDER BY date
    """).fetchdf()
    if len(recent):
        latest = str(recent["date"].max())[:10]
        latest_n = int(
            recent.loc[recent["date"] == recent["date"].max(), "n_stocks"].iloc[0]
        )
        mean_n = int(recent["n_stocks"].mean())
        print(f"  │  最近: {latest} ({latest_n}只)  |  近30日均: {mean_n}只    │")
    print(f"  └{'─' * 60}┘")
    print()

    return {
        "min_date": str(stats["min_date"].iloc[0]),
        "max_date": str(stats["max_date"].iloc[0]),
        "trading_days": int(stats["trading_days"][0]),
        "total_symbols": int(stats["total_symbols"][0]),
    }


# ══════════════════════════════════════════════════════════════════
# Stage 3: Synergy Analysis
# ══════════════════════════════════════════════════════════════════
def _stage_synergy(judgment_date: str = "2025-01-01", limit: int = 200) -> dict:
    import duckdb
    import numpy as np

    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()
    priority_themes = [
        "AI_基础设施",
        "电力瓶颈",
        "半导体国产替代",
        "新能源汽车",
        "中特估/高股息",
    ]
    industry_sizes = [
        (name, len(r.get_basket(name)))
        for name in r.list_themes()
        if name.startswith("行业_")
    ]
    industry_sizes.sort(key=lambda x: -x[1])
    priority_themes += [t for t, _ in industry_sizes[:5]]

    print(hr(f"Theme Synergy — {len(priority_themes)} 主题"))
    year = judgment_date[:4]
    window_start = f"{year}-01-01"
    window_end = f"{year}-06-30"
    print(f"  窗口: {window_start[:7]} ~ {window_end[:7]} (约 120 交易日)")
    print()

    results: dict[str, dict] = {}
    for theme_name in priority_themes:
        basket = r.get_basket(theme_name)
        if len(basket) < 5:
            continue
        db_symbols = [from_xshe(s) for s in basket]
        sym_list = ", ".join(f"'{s}'" for s in db_symbols)

        try:
            wide = duckdb.sql(f"""
                SELECT symbol, date, close
                FROM read_parquet('{STOCK_DAILY_GLOB}')
                WHERE symbol IN ({sym_list})
                    AND date BETWEEN '{window_start}' AND '{window_end}'
                    AND close > 0
            """).fetchdf()
            if wide.empty:
                continue

            wide["ret"] = wide.groupby("symbol")["close"].pct_change()
            daily_cors = wide.dropna(subset=["ret"]).groupby("date")["ret"].std()
            if len(daily_cors) < 20:
                continue

            avg_sync = float(daily_cors.mean() * 100)

            basket_ret = wide.dropna(subset=["ret"]).groupby("date")["ret"].mean()
            basket_vol = float(np.std(basket_ret) * np.sqrt(252) * 100)

            results[theme_name] = {
                "n_stocks": len(basket),
                "n_with_data": len(set(wide["symbol"])),
                "avg_ret_std": f"{avg_sync:.2f}%",
                "basket_ann_vol": f"{basket_vol:.1f}%",
                "n_dates": len(daily_cors),
            }
        except Exception:
            continue

    if results:
        print(
            f"  {'主题':24s} {'篮子':>6s} {'有效':>6s} {'日收益标准差':>12s} {'年化波动':>10s}"
        )
        print(f"  {'-' * 60}")
        for name, res in results.items():
            display = name.replace("行业_", "")
            if len(display) > 22:
                display = display[:20] + ".."
            print(
                f"  {display:24s} {res['n_stocks']:6d} {res['n_with_data']:6d} "
                f"{res['avg_ret_std']:>12s} {res['basket_ann_vol']:>10s}"
            )
    print()

    return results


# ══════════════════════════════════════════════════════════════════
# Stage 4: Event Study
# ══════════════════════════════════════════════════════════════════
def _stage_event_study(judgment_date: str = "2025-01-01") -> dict:
    import duckdb

    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()

    print("  ├─ Event Study 事件研究 ────────────────────────────────────┤")
    print("  │  方法: |change_pct| > 9% → 主题篮子收益                     │")

    year = judgment_date[:4]
    window_start = f"{year}-01-01"
    window_end = f"{year}-06-30"
    extreme_days = duckdb.sql(f"""
        SELECT symbol, date, change_pct
        FROM read_parquet('{STOCK_DAILY_GLOB}')
        WHERE date BETWEEN '{window_start}' AND '{window_end}'
            AND ABS(change_pct) > 9.0 AND change_pct IS NOT NULL
        ORDER BY date
    """).fetchdf()

    if extreme_days.empty:
        print("  │  (no events found)                                     │")
        print(f"  └{'─' * 60}┘")
        print()
        return {"n_events": 0, "n_analyzed": 0}

    print(f"  │  Found {len(extreme_days)} extreme events                     │")
    print(f"  │  {'─' * 54}  │")

    # Top 3 events
    top_events = extreme_days.groupby("symbol").first().head(3)
    event_results: list[dict] = []

    for event_sym, event_row in top_events.iterrows():
        event_date = str(event_row["date"])[:10]
        theme_sym = to_xshe(event_sym.upper())
        matching_themes = r.resolve_theme(theme_sym)

        for theme_name in matching_themes[:2]:
            basket = r.get_basket(theme_name)
            if len(basket) < 3:
                continue
            db_basket = [f"'{from_xshe(s)}'" for s in basket if s != event_sym]
            db_list = ",".join(db_basket[:50])

            try:
                post_ret = duckdb.sql(f"""
                    SELECT AVG(ret) as avg_ret, STDDEV(ret) as std_ret, COUNT(*) as n
                    FROM (
                        SELECT pc.symbol,
                               (pc.close / ep.base_close - 1) * 100 as ret
                        FROM (
                            SELECT symbol, date, close
                            FROM read_parquet('{STOCK_DAILY_GLOB}')
                            WHERE symbol IN ({db_list})
                                AND date > '{event_date}'::DATE
                                AND date < '{event_date}'::DATE + 10
                                AND close > 0
                        ) pc
                        JOIN (
                            SELECT symbol, close as base_close
                            FROM read_parquet('{STOCK_DAILY_GLOB}')
                            WHERE symbol IN ({db_list})
                                AND date = '{event_date}'
                                AND close > 0
                        ) ep ON pc.symbol = ep.symbol
                    )
                """).fetchdf()
                if not post_ret.empty and post_ret["avg_ret"].iloc[0] is not None:
                    event_results.append(
                        {
                            "event_symbol": event_sym,
                            "event_date": event_date,
                            "theme": theme_name,
                            "basket_avg_return": f"{float(post_ret['avg_ret'].iloc[0]):+.2f}%",
                            "n_stocks": int(post_ret["n"].iloc[0]),
                        }
                    )
            except Exception:
                pass

    if event_results:
        print(
            f"  │  {'Symbol':12s} {'Date':11s} {'Theme':20s} {'Basket Ret':>10s} {'N':>5s}  │"
        )
        print(f"  │  {'─' * 54}  │")
        for res in event_results:
            display = res["theme"].replace("行业_", "")
            if len(display) > 18:
                display = display[:16] + ".."
            print(
                f"  │  {res['event_symbol']:12s} {res['event_date']:11s} "
                f"{display:20s} {res['basket_avg_return']:>10s} {res['n_stocks']:5d}  │"
            )
    print(f"  └{'─' * 60}┘")
    print()

    return {"n_events": len(extreme_days), "n_analyzed": len(event_results)}


# ══════════════════════════════════════════════════════════════════
# Stage 5: Attribution Analysis
# ══════════════════════════════════════════════════════════════════
def _stage_attribution(
    judgment_date: str = "2025-12-31",
    limit: int = 200,
    output_dir: str | None = None,
    momentum_signal: bool = True,
) -> dict:
    import duckdb

    from analysis_v2.attribution import (
        AttributionMatrix,
        JudgmentLog,
        JudgmentRecord,
        generate_attribution_report,
    )
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()

    def _get_theme_source(theme_name: str) -> str:
        t = r.get_theme(theme_name)
        return t.source if t else "unknown"

    print(hr("Attribution 归因分析"))
    print(f"  信号模式: {'动量突破' if momentum_signal else 'yoy_eps财务因子'}")
    print()

    if momentum_signal:
        # ── 动量突破信号 ──
        import re as _re

        import numpy as np

        year = judgment_date[:4]
        raw_path = (
            f"data_cache/factors/{year}/{judgment_date}/factors_raw_daily.parquet"
        )
        try:
            raw_df = duckdb.sql(
                f"SELECT * FROM read_parquet('{raw_path}') WHERE symbol IS NOT NULL"
            ).fetchdf()
        except Exception:
            print(f"  （raw_daily 不可用: {raw_path}）")
            return {"n_judgments": 0}
        raw_df["symbol"] = raw_df["symbol"].str.lower()
        lag_re = _re.compile(r"^raw_daily_close_lag([0-9]+)$")
        close_cols = [c for c in raw_df.columns if lag_re.match(c)]
        close_cols.sort(key=lambda c: int(lag_re.match(c).group(1)))
        vol_re = _re.compile(r"^raw_daily_volume_lag([0-9]+)$")
        vol_cols = [c for c in raw_df.columns if vol_re.match(c)]
        vol_cols.sort(key=lambda c: int(vol_re.match(c).group(1)))
        if len(close_cols) < 21 or len(vol_cols) < 21:
            print("  （OHLCV lag 数据不足，至少需要 21 天）")
            return {"n_judgments": 0}
        close_arr = raw_df[close_cols[:21]].values.astype(float)
        vol_arr = raw_df[vol_cols[:21]].values.astype(float)
        cur_close = close_arr[:, 0]
        max_20d = np.nanmax(close_arr[:, 1:], axis=1)
        cur_vol = vol_arr[:, 0]
        avg_vol_20d = np.nanmean(vol_arr[:, 1:], axis=1)
        min_20d = np.nanmin(close_arr[:, 1:], axis=1)
        raw_df["signal"] = np.where(
            (cur_close > max_20d) & (cur_vol > avg_vol_20d), "buy", "hold"
        )
        raw_df.loc[cur_close < min_20d * 0.97, "signal"] = "sell"
        buy_cnt = int((raw_df["signal"] == "buy").sum())
        sell_cnt = int((raw_df["signal"] == "sell").sum())
        print(
            f"  动量突破: Buy={buy_cnt}, Sell={sell_cnt}, Hold={len(raw_df) - buy_cnt - sell_cnt} (共 {len(raw_df)} 只)"
        )
        print()
        factor_df = raw_df
        # ── 动量分支：自包含判断生成（不走 yoy_eps 逻辑）──
        if factor_df.empty:
            print("  （因子数据为空，跳过归因分析）")
            return {"n_judgments": 0}
        print(f"  读取 {len(factor_df)} 只股票因子数据")
        print()
        # Build judgments from momentum signal
        judgments = []
        for _, row in factor_df.iterrows():
            sym = to_xshe(row["symbol"].upper())
            themes = r.resolve_theme(sym)
            if not themes:
                continue
            signal = row["signal"]
            if signal == "hold":
                continue
            for theme in themes[:2]:
                conf = 0.7 if signal == "buy" else 0.5
                judgments.append(
                    JudgmentRecord(
                        run_id="cli_verify",
                        date=judgment_date,
                        symbol=sym,
                        theme=theme,
                        exposure=_get_theme_source(theme),
                        causal_chain=f"momentum_breakout_{signal}",
                        confidence=conf,
                        action=signal,
                    )
                )
        if not judgments:
            print("  （未生成判断）")
            return {"n_judgments": 0}
        log = JudgmentLog()
        inserted = log.record(judgments)
        print(f"  写入判断日志: {len(inserted)} 条 (去重后)")
        # Compute outcomes
        outcomes_df = log.compute_outcomes(
            horizon_days=[20, 60],
            market_data_glob=STOCK_DAILY_GLOB,
        )
        print(f"  事后验证: {len(outcomes_df)} 条 outcomes")
        # Build matrix
        mat = AttributionMatrix(log.db_path)
        summary = mat.summary(horizon=60)
        print("\n  归因矩阵 (horizon=60):")
        print(f"    {summary.to_string(index=False)}")
        print()
        matrix_result = mat.build(horizon=60)
        precision = float(matrix_result.get("precision", 0))
        recall = float(matrix_result.get("recall", 0))
        n_outcomes = int(matrix_result.get("n_judgments", 0))
        # Generate report
        report_path = generate_attribution_report(
            log=log,
            date_range=(judgment_date, judgment_date),
            output_dir=output_dir,
        )
        print(f"  归因报告: {report_path}")
        print()
        # ── 收益分解 ──
        try:
            from analysis_v2.attribution import ReturnDecomposer

            bench = load_benchmark_returns()
            port_df = log.query_df(
                "SELECT j.date, o.forward_return FROM judgments j "
                "INNER JOIN outcomes o ON j.id = o.judgment_id "
                "WHERE o.horizon_days = 60 ORDER BY j.date"
            )
            if not port_df.empty and not bench.empty:
                port_ret = port_df.groupby("date")["forward_return"].mean().sort_index()
                port_ret = port_ret * 0.01
                bench_al = bench.reindex(port_ret.index).dropna()
                common = port_ret.index.intersection(bench_al.index)
                decomposer = ReturnDecomposer()
                port_series = port_ret.loc[common]
                bench_series = bench_al.loc[common]
                decomposition = decomposer.decompose(
                    portfolio_returns=port_series,
                    benchmark_returns=bench_series,
                    factor_exposures=None,
                    theme_exposures=None,
                )
                print(f"  收益分解: {decomposition}")
            else:
                print("  （收益分解: 数据不足）")
        except Exception as e:
            print(f"  （收益分解跳过: {e}）")
        return {
            "n_judgments": len(judgments),
            "inserted": len(inserted),
            "outcomes": len(outcomes_df),
            "precision": precision,
            "recall": recall,
        }
    # ── yoy_eps 财务因子信号 ──
    try:
        factor_df = duckdb.sql(f"""
                SELECT date, symbol, yoy_eps, yoy_or_q, yoy_np_q, ROA1, ROA2,
                       market_leverage, ocfp, net_asset_growth_rate, yoy_roe
                FROM read_parquet('data_cache/factors/' || substr('{judgment_date}', 1, 4) || '/{judgment_date}/factors_financial.parquet')
                LIMIT {limit}
            """).fetchdf()
    except Exception as e:
        print("  （因子数据不可用: factors_financial.parquet 尚未预计算）")
        return {"n_judgments": 0}

    if factor_df.empty:
        print("  （因子数据为空，跳过归因分析）")
        return {"n_judgments": 0}

    print(f"  读取 {len(factor_df)} 只股票因子数据")
    print()

    # Generate signals
    factor_df["signal"] = "hold"
    eps_median = factor_df["yoy_eps"].median()
    factor_df.loc[factor_df["yoy_eps"] > eps_median * 1.5, "signal"] = "buy"
    factor_df.loc[factor_df["yoy_eps"] < -abs(eps_median * 1.5), "signal"] = "sell"

    buy_count = (factor_df["signal"] == "buy").sum()
    sell_count = (factor_df["signal"] == "sell").sum()
    print(
        f"  信号分布: Buy={buy_count}, Sell={sell_count}, "
        f"Hold={len(factor_df) - buy_count - sell_count}"
    )
    print()

    # Build judgments
    judgments = []
    for _, row in factor_df.iterrows():
        sym = to_xshe(row["symbol"].upper())
        themes = r.resolve_theme(sym)
        if not themes:
            continue
        signal = row["signal"]
        if signal == "hold":
            continue
        for theme in themes[:2]:
            conf = min(0.9, max(0.3, abs(float(row.get("yoy_eps", 0) or 0))))
            judgments.append(
                JudgmentRecord(
                    run_id="cli_verify",
                    date=judgment_date,
                    symbol=sym,
                    theme=theme,
                    exposure=_get_theme_source(theme),
                    causal_chain=f"yoy_eps={row['yoy_eps']:.3f}",
                    confidence=conf,
                    action=signal,
                )
            )

    if not judgments:
        print("  （未生成判断）")
        return {"n_judgments": 0}

    log = JudgmentLog()
    inserted = log.record(judgments)
    print(f"  写入判断日志: {len(inserted)} 条 (去重后)")

    # Compute outcomes
    outcomes_df = log.compute_outcomes(
        horizon_days=[20, 60],
        market_data_glob=STOCK_DAILY_GLOB,
    )
    print(f"  事后验证: {len(outcomes_df)} 条 outcomes")

    # Build matrix
    mat = AttributionMatrix(log.db_path)
    summary = mat.summary(horizon=60)
    print("\n  归因矩阵 (horizon=60):")
    print(f"    {summary.to_string(index=False)}")
    print()

    # Get extra metrics
    matrix_result = mat.build(horizon=60)
    precision = float(matrix_result.get("precision", 0))
    recall = float(matrix_result.get("recall", 0))
    n_outcomes = int(matrix_result.get("n_judgments", 0))

    # Generate report
    report_path = generate_attribution_report(
        log=log,
        date_range=(judgment_date, judgment_date),
        output_dir=output_dir,
    )
    print(f"  归因报告: {report_path}")
    print()

    # ── 收益分解（Return Decomposition）───────────────────────────
    try:
        from analysis_v2.attribution import ReturnDecomposer

        bench = load_benchmark_returns()
        port_df = log.query_df(
            "SELECT j.date, o.forward_return FROM judgments j "
            "INNER JOIN outcomes o ON j.id = o.judgment_id "
            "WHERE o.horizon_days = 60 ORDER BY j.date"
        )
        if not port_df.empty and not bench.empty:
            port_ret = port_df.groupby("date")["forward_return"].mean().sort_index()
            port_ret = port_ret * 0.01  # 转小数
            bench_al = bench.reindex(port_ret.index).dropna()
            port_al = port_ret.reindex(bench_al.index)
            if len(port_al) >= 10:
                dec = ReturnDecomposer().decompose(
                    portfolio_returns=port_al, benchmark_returns=bench_al
                )
                total = dec.get("total_return", 0) or 0
                print(f"  收益分解 (horizon=60d, 基准={BENCHMARK_INDEX}):")
                print(f"    Total Return: {total:.4f}")
                print(
                    f"    Market Beta:  {dec.get('beta_return', 0):.4f}  "
                    f"({(dec.get('beta_return', 0) / total * 100 if total != 0 else 0):.1f}%)"
                )
                print(
                    f"    Structure α:  {dec.get('structure_alpha', 0):.4f}  "
                    f"({(dec.get('structure_alpha', 0) / total * 100 if total != 0 else 0):.1f}%)"
                )
                print(
                    f"    Residual:     {dec.get('residual', 0):.4f}  "
                    f"({(dec.get('residual', 0) / total * 100 if total != 0 else 0):.1f}%)"
                )
                print(
                    f"    R²={dec.get('r_squared', 0):.3f}  N={dec.get('n_dates', 0)}"
                )
                print()
    except Exception as e:
        print(f"  （收益分解跳过: {e}）")
        print()

    # Count total judgments in DB for CLI verification (not just newly inserted)
    total_judgments = int(
        log.query_df(
            "SELECT COUNT(*) as cnt FROM judgments WHERE run_id='cli_verify'"
        ).iloc[0, 0]
    ) or len(inserted)

    # Get failure classification from DB
    failure_data = _get_failure_classification(log)

    return {
        "n_judgments": total_judgments,
        "n_themes_used": len(set(j.theme for j in judgments))
        if len(inserted) > 0
        else len(
            log.query_df(
                "SELECT DISTINCT theme FROM judgments WHERE run_id='cli_verify'"
            )
        ),
        "report_path": str(report_path),
        "precision": precision,
        "recall": recall,
        "n_outcomes": n_outcomes,
        "failure_classification": failure_data,
    }


# ── 假阳性归因辅助函数 ──────────────────────────────────────────


def _get_failure_classification(log) -> dict:
    """从 judgment_log 获取假阳性归因分类结果。"""
    from analysis_v2.attribution import AttributionMatrix

    try:
        fail_df = log.query_df("""
            SELECT o.excess_return, o.max_drawdown, o.confirmed,
                   j.confidence, j.confirmation_score, j.causal_chain, j.action
            FROM judgments j
            INNER JOIN outcomes o ON j.id = o.judgment_id
            WHERE o.horizon_days = 60 AND o.confirmed = 0 AND j.action = 'buy'
        """)
        if fail_df.empty:
            return {"breakdown": {}, "n_total": 0}
        thresholds = AttributionMatrix.compute_quantile_thresholds(fail_df)
        ftypes = {}
        for _, row in fail_df.iterrows():
            ftype = AttributionMatrix.classify_failure(
                {
                    "confidence": row.get("confidence", 0.5),
                    "confirmation_score": row.get("confirmation_score", 0.0),
                    "causal_chain": row.get("causal_chain", ""),
                    "action": row.get("action", "hold"),
                },
                {
                    "excess_return": row.get("excess_return", 0.0),
                    "max_drawdown": row.get("max_drawdown", 0.0),
                },
                thresholds,
            )
            ftypes[ftype] = ftypes.get(ftype, 0) + 1
        return {
            "thresholds": {k: round(v, 4) for k, v in thresholds.items()},
            "breakdown": ftypes,
            "n_total": len(fail_df),
        }
    except Exception as e:
        return {"breakdown": {}, "n_total": 0, "error": str(e)}


# ══════════════════════════════════════════════════════════════════
# Result Serialization & Cache
# ══════════════════════════════════════════════════════════════════


def _write_result_json(results: dict, output_dir: Path) -> dict:
    """写入完整的 result.json + 精简摘要 latest_verify_result.json。

    关键修复：直接写入完整 dict，不再用 buggy filter 过滤嵌套 dict。
    后续 --from-cache 从 latest_verify_result.json 读取精简摘要。
    """
    # 完整结果写入 run 目录
    result_path = output_dir / "result.json"
    result_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    # 精简摘要供 --from-cache 快速读取
    attr = results.get("attribution", {})
    md = results.get("market_data", {})
    es = results.get("event_study", {})
    summary = {
        "n_themes": results.get("themes", {}).get("n_themes", 0),
        "n_market_symbols": md.get("total_symbols", 0),
        "n_events": es.get("n_events", 0),
        "n_analyzed_events": es.get("n_analyzed", 0),
        "n_synergy_themes": len(results.get("synergy", {})),
        "synergy_themes": list(results.get("synergy", {}).keys()),
        "n_judgments": attr.get("n_judgments", 0),
        "n_themes_used": attr.get("n_themes_used", 0),
        "n_outcomes": attr.get("n_outcomes", 0),
        "precision": attr.get("precision", 0),
        "recall": attr.get("recall", 0),
        "failure_classification": attr.get("failure_classification", {}),
        "market_data": {
            "min_date": str(md.get("min_date", "")),
            "max_date": str(md.get("max_date", "")),
            "trading_days": md.get("trading_days", 0),
        },
    }
    _write_cache("latest_verify_result.json", summary)
    return summary


def _print_verify_from_cache() -> dict | None:
    """显示缓存的 verify 结果摘要。缓存不存在时返回 None。"""
    summary = _read_cache("latest_verify_result.json")
    if summary is None:
        return None

    n_themes = summary.get("n_themes", "N/A")
    n_judgments = summary.get("n_judgments", "N/A")
    n_outcomes = summary.get("n_outcomes", "N/A")
    precision = summary.get("precision", "N/A")
    recall = summary.get("recall", "N/A")

    # Market data
    md = summary.get("market_data", {})
    m_min = str(md.get("min_date", ""))[:10]
    m_max = str(md.get("max_date", ""))[:10]
    m_days = md.get("trading_days", 0)

    fclass = summary.get("failure_classification", {})
    breakdown = fclass.get("breakdown", {})

    print()
    print(f"  ┌─ Theme Verify (from cache) {'─' * 30}┐")
    print(f"  │  Cache: latest_verify_result.json{' ' * 24}│")
    print(f"  │{'─' * 54}  │")
    print(
        f"  │  ThemeRegistry: {n_themes:<5d} themes  "
        f"  Market Data: {m_min} ~ {m_max} ({m_days} days) │"
    )
    print(
        f"  │  Judgments: {n_judgments:<5d}  Outcomes: {n_outcomes:<5d}  "
        f"Synergy: {len(summary.get('synergy_themes', [])):>3d} themes analyzed  │"
    )
    print(f"  │{'─' * 54}  │")
    print(
        f"  │  Precision: {precision:<.3f}  Recall: {recall:<.3f}                              │"
    )
    if breakdown:
        total_fp = sum(breakdown.values())
        parts = "  |  ".join(
            f"{ftype}={count}"
            for ftype, count in sorted(breakdown.items(), key=lambda x: -x[1])
        )
        print(f"  │  FP Types: {parts}   │")
    print(f"  └{'─' * 60}┘")
    print()
    return summary


def _print_list_from_cache(args: argparse.Namespace) -> dict | None:
    """显示缓存的 theme list 结果。"""
    cached = _read_cache("theme_list.json")
    if cached is None:
        return None

    themes = cached.get("themes", [])
    theme_sizes = cached.get("theme_sizes", {})

    if args.json:
        print(json.dumps(cached, indent=2, ensure_ascii=False))
        return cached

    total_symbols = cached.get("n_total_symbols", 0)
    categories = cached.get("categories", {})
    dist = cached.get("size_distribution", {})
    coverage = cached.get("cross_theme_coverage", {})
    theme_sources = cached.get("theme_sources", {})

    top = min(args.top, len(themes))
    by_size = [(t, theme_sizes.get(t, 0)) for t in themes]
    by_size.sort(key=lambda x: -x[1])

    concept_themes = [
        (t, theme_sizes.get(t, 0))
        for t in themes
        if theme_sources.get(t, "") in ("hardcoded_concept", "json_file")
    ]

    # Compact single-box output
    gen_time = cached.get("generated_at", "")[:19]
    print()
    print(f"  ┌{'─' * 68}┐")
    print(
        f"  │  主题注册表 — {len(themes):3d} 个主题, {total_symbols:5d} 只独立股票"
        f"  [缓存 {gen_time}] {' ' * 3}│"
    )
    hc = categories.get("hardcoded", 0)
    cc = categories.get("concept", 0)
    ind = categories.get("industry", 0)
    n_empty = dist.get("n_empty", 0)
    mean_s = dist.get("mean", 0)
    min_s = dist.get("min", 0)
    max_s = dist.get("max", 0)
    pct_hc = hc / len(themes) * 100 if len(themes) > 0 else 0
    pct_cc = cc / len(themes) * 100 if len(themes) > 0 else 0
    pct_ind = ind / len(themes) * 100 if len(themes) > 0 else 0
    print(
        f"  │  Sources: hardcoded={hc}({pct_hc:.0f}%)  concept={cc}({pct_cc:.0f}%)  "
        f"industry={ind}({pct_ind:.0f}%)           │"
    )
    print(
        f"  │  Size:  min={min_s}  max={max_s}  mean={mean_s}  "
        f"empty={n_empty}  ({total_symbols} unique)          │"
    )
    multi = coverage.get("n_multi_theme", 0)
    pct = coverage.get("pct_multi_theme", 0)
    top_x = coverage.get("top_cross_theme", [])
    if top_x:
        print(
            f"  │  Multi-theme: {multi:4d} stocks ({pct:5.1f}%)  |  Top: "
            f"{', '.join(top_x[:5])}     │"
        )
    print(f"  │{'─' * 68}│")
    print(f"  │  Top {min(top, len(by_size))} by size{' ' * 44}│")
    print(f"  │  {'主题':28s} {'标的':>6s} {'来源':>18s}  │")
    print(f"  │  {'─' * 56}  │")
    for name, size in by_size[:top]:
        source = theme_sources.get(name, "N/A")
        print(f"  │  {name:28s} {size:6d} {source:>18s}  │")
    if len(by_size) > top:
        print(f"  │  ... ({len(by_size) - top} more)                     │")

    if concept_themes:
        print(f"  │{'─' * 68}│")
        print(f"  │  Concept themes{' ' * 48}│")
        print(f"  │  {'主题':28s} {'标的':>6s}  │")
        for name, size in concept_themes[:15]:
            print(f"  │  {name:28s} {size:6d}  │")
        if len(concept_themes) > 15:
            print(f"  │  ... ({len(concept_themes) - 15} more)                    │")
    print(f"  │{'─' * 68}│")
    print("  │  Tip: use 'analysis-v2 theme info <name>' for detailed theme info     │")
    print(f"  └{'─' * 68}┘")
    print()
    return cached


# ══════════════════════════════════════════════════════════════════
# CLI Handlers
# ══════════════════════════════════════════════════════════════════


def _cmd_verify(args: argparse.Namespace) -> int:
    """运行完整主题验证管线（5 个阶段）"""
    from analysis_v2.core.config import TEMP_DIR
    from analysis_v2.core.run_context import get_run_context

    # ── from-cache mode ──────────────────────────────────────────
    if args.from_cache:
        if hasattr(args, "json") and args.json:
            import json as _json

            main_result = _read_cache("latest_verify_result.json")
            if main_result:
                print(_json.dumps(main_result, indent=2, ensure_ascii=False))
            return 0
        summary = _print_verify_from_cache()
        if summary is None:
            print("  （缓存不存在，请先不带 --from-cache 运行一次）")
            return 1
        # ── from-cache + json ─────────────────────────────

        return 0

    # ── json mode — redirect stdout to buffer ──────────────────
    _need_json = hasattr(args, "json") and args.json
    import contextlib
    import io

    _buf = io.StringIO() if _need_json else None
    _ctx = contextlib.redirect_stdout(_buf) if _need_json else contextlib.nullcontext()

    with _ctx:
        # ── force-recompute ──────────────────────────────────────
        if args.force_recompute:
            print(hr("Force Recompute — 清空判断日志与 Outcomes", "="))
            try:
                from analysis_v2.attribution import JudgmentLog

                log = JudgmentLog()
                log._conn.execute("DELETE FROM outcomes")
                log._conn.execute("DELETE FROM judgments")
                print("  已清空 judgments 和 outcomes 表")
                print()
            except Exception as e:
                print(f"  清空失败: {e}")
                print()

        # ── pipeline ─────────────────────────────────────────────
        ctx = get_run_context()
        output_dir = ctx.output_dir(TEMP_DIR / "theme")
        results: dict[str, dict] = {}
        print()
        print(f"  ╔{'═' * 60}╗")
        print(
            f"  ║  主题验证系统 — 全量验证管线 {datetime.now().strftime('%H:%M:%S')}  ║"
        )
        print(f"  ╚{'═' * 60}╝")
        print()
        results["themes"] = _stage_theme_config()
        results["market_data"] = _stage_market_data()
        results["synergy"] = _stage_synergy(
            judgment_date=args.judgment_date, limit=args.limit
        )
        results["event_study"] = _stage_event_study(judgment_date=args.judgment_date)
        ms = getattr(args, "momentum_signal", False)
        ms = getattr(args, "momentum_signal", False)
        momentum_signal = getattr(args, "momentum_signal", False)
        results["attribution"] = _stage_attribution(
            judgment_date=args.judgment_date,
            limit=args.limit,
            output_dir=str(output_dir),
            momentum_signal=momentum_signal,
        )
        _write_result_json(results, output_dir)

        # ── summary ──────────────────────────────────────────────
        attr = results.get("attribution", {})
        md = results.get("market_data", {})
        es = results.get("event_study", {})
        synth = results.get("synergy", {})
        fclass = attr.get("failure_classification", {})
        breakdown = fclass.get("breakdown", {})

        print(f"  ╔{'═' * 60}╗")
        print(f"  ║  SUMMARY {' ' * 51}║")
        print(f"  ╠{'═' * 60}╣")
        n_themes = results.get("themes", {}).get("n_themes", 0)
        n_symbols = results.get("themes", {}).get("n_total_symbols", 0)
        print(
            f"  ║  ThemeRegistry: {n_themes} themes, {n_symbols} symbols              ║"
        )
        m_min = str(md.get("min_date", "N/A"))[:10]
        m_max = str(md.get("max_date", "N/A"))[:10]
        m_days = md.get("trading_days", 0)
        print(f"  ║  Market Data:  {m_min} ~ {m_max} ({m_days} days)              ║")
        print(
            f"  ║  Synergy:      {len(synth)} themes analyzed                        ║"
        )
        print(
            f"  ║  Events:       {es.get('n_events', 0)} extreme, {es.get('n_analyzed', 0)} analyzed                 ║"
        )
        print(f"  ║  {'─' * 58} ║")
        n_judg = attr.get("n_judgments", 0)
        n_out = attr.get("n_outcomes", 0)
        prec = attr.get("precision", 0)
        rec = attr.get("recall", 0)
        print(
            f"  ║  Attribution:  {n_judg} judgments → {n_out} outcomes                ║"
        )
        print(
            f"  ║  Precision:    {prec:.3f}    Recall: {rec:.3f}                         ║"
        )
        if breakdown:
            total_fp = sum(breakdown.values())
            fp_parts = "  |  ".join(
                f"{ftype}={count}"
                for ftype, count in sorted(breakdown.items(), key=lambda x: -x[1])
            )
            print(f"  ║  FP Types:     {fp_parts}  ║")
        print(f"  ║  Output:       {output_dir}  ║")
        print(f"  ╚{'═' * 60}╝")
        print()

    # ── output ─────────────────────────────────────────────────────
    if _need_json:
        print(json.dumps(results, indent=2, ensure_ascii=False))

    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    """列出所有已注册主题（带分类统计、尺寸分布、跨主题覆盖）"""
    from analysis_v2.core.theme_config import ThemeRegistry

    # ── from-cache mode ──────────────────────────────────────────
    if args.from_cache:
        cached = _print_list_from_cache(args)
        if cached is None:
            print("  缓存不存在，请先不带 --from-cache 运行一次")
            return 1
        return 0

    # ── default: read from cache ──────────────────────────────
    if not hasattr(args, "refresh") or not args.refresh:
        cached = get_dict("theme_list")
        if cached is not None:
            args_override = argparse.Namespace(json=args.json, top=args.top)
            result = _print_list_from_cache(args_override)
            if result is not None:
                return 0

    # ── 实时查询 ─────────────────────────────────────────────────
    r = ThemeRegistry()
    themes = r.list_themes()
    theme_sizes = {name: len(r.get_basket(name)) for name in themes}
    theme_sources = {
        name: (r.get_theme(name).source if r.get_theme(name) else "N/A")
        for name in themes
    }
    all_symbols = set()
    for name in themes:
        all_symbols.update(r.get_basket(name))
    total_symbols = len(all_symbols)

    # ── Category breakdown ───────────────────────────────────────
    hardcoded = sum(
        1 for t in themes if r.get_theme(t) and r.get_theme(t).source == "hardcoded"
    )
    industry = sum(1 for t in themes if t.startswith("行业_"))
    concept = sum(
        1
        for t in themes
        if not t.startswith("行业_")
        and not (r.get_theme(t) and r.get_theme(t).source == "hardcoded")
    )

    # ── Size distribution ────────────────────────────────────────
    sizes = list(theme_sizes.values())
    n_empty = sum(1 for s in sizes if s == 0)

    # ── Cross-theme coverage ─────────────────────────────────────
    symbol_theme_count: dict[str, int] = {}
    for name in themes:
        basket = r.get_basket(name)
        for sym in basket:
            symbol_theme_count[sym] = symbol_theme_count.get(sym, 0) + 1
    n_multi_theme = sum(1 for c in symbol_theme_count.values() if c >= 2)
    pct_multi_theme = round(n_multi_theme / max(len(symbol_theme_count), 1) * 100, 1)
    top_cross = sorted(symbol_theme_count.items(), key=lambda x: -x[1])[:10]

    # ── Build cache dict ─────────────────────────────────────────
    sorted_themes = sorted(themes, key=lambda t: -theme_sizes.get(t, 0))
    cache_data = {
        "n_themes": len(themes),
        "n_total_symbols": total_symbols,
        "mean_size": round(statistics.mean(sizes), 1) if sizes else 0,
        "median_size": int(statistics.median(sizes)) if sizes else 0,
        "min_size": min(sizes) if sizes else 0,
        "max_size": max(sizes) if sizes else 0,
        "n_empty": n_empty,
        "themes": sorted_themes[:200],
        "theme_sizes": {
            k: v for k, v in sorted(theme_sizes.items(), key=lambda x: -x[1])[:200]
        },
        "theme_sources": theme_sources,
        "categories": {
            "hardcoded": hardcoded,
            "industry": industry,
            "concept": concept,
        },
        "size_distribution": {
            "min": min(sizes),
            "max": max(sizes),
            "mean": round(statistics.mean(sizes), 1),
            "median": int(statistics.median(sizes)),
            "n_empty": n_empty,
        },
        "cross_theme_coverage": {
            "n_multi_theme": n_multi_theme,
            "pct_multi_theme": pct_multi_theme,
            "top_cross_theme": [f"{s}({c})" for s, c in top_cross],
        },
        "generated_at": datetime.now().isoformat(),
    }
    _write_cache("theme_list.json", cache_data)
    # Also sync to theme_cache canonical location
    set_dict("theme_list", cache_data)

    # ── Render output ───────────────────────────────────────────
    if args.json:
        print(json.dumps(cache_data, indent=2, ensure_ascii=False))
        return 0

    if getattr(args, "concept_only", False):
        sorted_themes = [
            t
            for t in sorted_themes
            if not t.startswith("行业_")
            and theme_sources.get(t, "") not in ("industry_mapping", "industry")
        ]
        all_symbols = set()
        for name in sorted_themes:
            all_symbols.update(r.get_basket(name))
        total_symbols = len(all_symbols)
        sizes = [theme_sizes[n] for n in sorted_themes if n in theme_sizes]

    by_size = [(name, theme_sizes[name]) for name in sorted_themes]

    # ── Compact single-box output ──────────────────────────────
    top = min(args.top, len(by_size))

    # Separate concept themes
    concept_themes = [
        (name, size)
        for name, size in by_size
        if theme_sources.get(name, "") in ("hardcoded_concept", "json_file")
    ]

    # Print header with more stats
    pct_hc = hardcoded / len(themes) * 100 if len(themes) > 0 else 0
    pct_cc = concept / len(themes) * 100 if len(themes) > 0 else 0
    pct_ind = industry / len(themes) * 100 if len(themes) > 0 else 0
    print()
    print(f"  ┌{'─' * 68}┐")
    print(
        f"  │  主题注册表 — {len(themes):3d} 个主题, {total_symbols:5d} 只独立股票"
        f"{' ' * (27 - len(str(total_symbols)))}│"
    )
    print(
        f"  │  Sources: hardcoded={hardcoded}({pct_hc:.0f}%)  concept={concept}({pct_cc:.0f}%)  "
        f"industry={industry}({pct_ind:.0f}%)    │"
    )
    print(
        f"  │  Size:  min={min(sizes):3d}  max={max(sizes):3d}  "
        f"mean={statistics.mean(sizes):5.1f}  median={int(statistics.median(sizes)):4d}"
        f"  empty={n_empty}    │"
    )
    print(
        f"  │  Multi-theme: {n_multi_theme:4d} stocks ({pct_multi_theme:5.1f}%)  |  Top: "
        f"{', '.join(f'{s}({c})' for s, c in top_cross[:5])}  │"
    )
    print(f"  │{'─' * 68}│")
    print(f"  │  Top {min(top, len(by_size))} by size{' ' * 44}│")
    print(f"  │  {'主题':28s} {'标的':>6s} {'来源':>18s}  │")
    print(f"  │  {'─' * 56}  │")
    for name, size in by_size[:top]:
        source = theme_sources.get(name, "N/A")
        print(f"  │  {name:28s} {size:6d} {source:>18s}  │")
    if len(by_size) > top:
        print(f"  │  ... ({len(by_size) - top} more)                     │")

    if concept_themes:
        print(f"  │{'─' * 68}│")
        print(f"  │  Concept themes{' ' * 48}│")
        print(f"  │  {'主题':28s} {'标的':>6s}  │")
        for name, size in concept_themes[:15]:
            print(f"  │  {name:28s} {size:6d}  │")
        if len(concept_themes) > 15:
            print(f"  │  ... ({len(concept_themes) - 15} more)                    │")
    print(f"  │{'─' * 68}│")
    print("  │  Tip: use 'analysis-v2 theme info <name>' for detailed theme info     │")
    print(f"  └{'─' * 68}┘")
    print()

    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    """主题详情：精确/模糊匹配 + 篮子股票 + 跨主题重叠 + 数据可用性"""
    import difflib

    from analysis_v2.core.theme_cache import get_dict as _get_cache
    from analysis_v2.core.theme_cache import set_dict as _set_cache
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()
    themes = r.list_themes()
    name = args.name

    cache_key = f"theme_info_{name}"
    if not args.refresh:
        cached = _get_cache(cache_key)
        if cached is not None:
            if args.json:
                print(json.dumps(cached, indent=2, ensure_ascii=False))
                return 0
            _display_info_from_cache(cached)
            return 0

    if name in themes:
        result = _build_theme_info(r, name)
        _set_cache(cache_key, result)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        _display_info_result(result, name)
        _write_info_cache_summary(result, name)
        return 0

    lower_name = name.lower()
    matches = [t for t in themes if lower_name in t.lower()]
    if len(matches) > 1:
        matches.sort(key=lambda t: len(t))
    if not matches:
        matches = difflib.get_close_matches(name, themes, n=10, cutoff=0.3)
    if matches:
        sizes = {t: len(r.get_basket(t)) for t in matches}
        if args.json:
            print(
                json.dumps(
                    {
                        "query": name,
                        "candidates": [{t: sizes.get(t, 0)} for t in matches],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        _display_fuzzy_candidates(name, matches, sizes)
    else:
        print()
        print(f"  ┌{'─' * 60}┐")
        print(f"  │  No theme found matching '{name}'{' ' * (41 - len(name))}│")
        print("  │  Use 'analysis-v2 theme list' to see all available themes    │")
        print(f"  └{'─' * 60}┘")
        print()
    return 0


def _build_theme_info(r, theme_name: str) -> dict:
    """Build detailed theme info dict."""
    import duckdb as _duckdb

    theme = r.get_theme(theme_name)
    basket = r.get_basket(theme_name)

    result = {
        "name": theme_name,
        "description": theme.description if theme else "",
        "keywords": theme.keywords if theme else [],
        "source": theme.source if theme else "N/A",
        "n_stocks": len(basket),
        "symbols": basket,
    }

    overlap = {}
    for sym in basket:
        other_themes = [t for t in r.resolve_theme(sym) if t != theme_name]
        if other_themes:
            overlap[sym] = other_themes
    result["cross_theme_overlap"] = overlap
    result["n_overlap_stocks"] = len(overlap)

    try:
        db_symbols = [from_xshe(s) for s in basket[:100]]
        sym_list = ", ".join(f"'{s}'" for s in db_symbols)
        avail = _duckdb.sql(f"""
            SELECT COUNT(DISTINCT symbol) as n_available,
                   MIN(date) as min_date,
                   MAX(date) as max_date
            FROM read_parquet('{STOCK_DAILY_GLOB}')
            WHERE symbol IN ({sym_list}) AND close > 0
        """).fetchdf()
        result["data_availability"] = {
            "n_available": int(avail["n_available"].iloc[0]) if not avail.empty else 0,
            "min_date": str(avail["min_date"].iloc[0])[:10]
            if not avail.empty and avail["min_date"].iloc[0]
            else "",
            "max_date": str(avail["max_date"].iloc[0])[:10]
            if not avail.empty and avail["max_date"].iloc[0]
            else "",
        }
    except Exception:
        result["data_availability"] = {"n_available": 0, "min_date": "", "max_date": ""}
    return result


def _display_info_result(result: dict, name: str):
    """Display theme info in formatted box."""
    print()
    print(f"  ┌{'─' * 60}┐")
    print(f"  │  Theme Info: {name:50s}│")
    print(f"  │{'─' * 60}│")
    print(
        f"  │  Source: {result['source']:<20s}  |  Size: {result['n_stocks']:>3d} stocks{' ' * 13}│"
    )
    desc = result.get("descri" + "ption", "")[:50]
    if desc:
        print(f"  │  Description: {desc:<46s}│")
    kw = ", ".join(result.get("keywords", [])[:5])[:45]
    if kw:
        print(f"  │  Keywords: {kw:<50s}│")

    da = result.get("data_availability", {})
    n_avail = da.get("n_available", 0)
    min_d = da.get("min_date", "")[:10]
    max_d = da.get("max_date", "")[:10]
    print(f"  │{'─' * 60}│")
    print(
        f"  │  Data: {n_avail:>3d}/{result['n_stocks']:<3d} stocks available  "
        f"|  Range: {min_d} ~ {max_d}    │"
    )

    overlap = result.get("cross_theme_overlap", {})
    n_overlap = len(overlap)
    if n_overlap > 0:
        print(
            f"  │  Cross-theme overlap: {n_overlap} stocks in multiple themes{' ' * 5}│"
        )
        for sym, themes in list(overlap.items())[:5]:
            display_sym = sym.replace(".XSHE", "").replace(".XSHG", "")
            others = ", ".join(themes[:3])
            if len(themes) > 3:
                others += "..."
            print(f"  │    {display_sym:12s} → {others:<45s}│")
        if n_overlap > 5:
            print(f"  │    ... and {n_overlap - 5} more{' ' * 44}│")
    print(f"  └{'─' * 60}┘")
    print()


def _display_info_from_cache(cached: dict):
    _display_info_result(cached, cached.get("name", "from_cache"))


def _display_fuzzy_candidates(query: str, matches: list, sizes: dict):
    print()
    print(f"  ┌{'─' * 60}┐")
    print(f"  │  No exact match for '{query}'. Did you mean one of these?{' ' * 2}│")
    print(f"  │{'─' * 60}│")
    for i, match in enumerate(matches[:10], 1):
        size = sizes.get(match, 0)
        print(f"  │  {i:2d}. {match:40s} ({size:3d} stocks){' ' * 3}│")
    if len(matches) > 10:
        print(f"  │  ... and {len(matches) - 10} more{' ' * 45}│")
    print(f"  │{'─' * 60}│")
    print("  │  Tip: use exact theme name from 'analysis-v2 theme list'      │")
    print(f"  └{'─' * 60}┘")
    print()


def _write_info_cache_summary(result: dict, name: str):
    """Write a compact summary to data_cache/theme/ for quick access."""
    from analysis_v2.core.theme_cache import set_dict as _set

    summary = {
        "name": result["name"],
        "source": result["source"],
        "n_stocks": result["n_stocks"],
        "n_overlap_stocks": result.get("n_overlap_stocks", 0),
        "data_availability": result.get("data_availability", {}),
        "keywords": result.get("keywords", [])[:3],
    }
    _set(f"theme_info_{name}", result)


def _cmd_cache(args: argparse.Namespace) -> int:
    """重建 themes.parquet 缓存 + 失效所有主题缓存"""
    from analysis_v2.core.config import THEME_DATA_DIR
    from analysis_v2.core.theme_cache import invalidate as _invalidate
    from analysis_v2.data.theme_provider import ThemeLocalProvider

    print()
    print(f"  ┌{'─' * 60}┐")
    print(f"  │  Theme Cache — 重建主题缓存{' ' * 32}│")

    if args.force:
        _invalidate()
        print(f"  │  Invalidated all theme cache files{' ' * 25}│")

    # Reset singleton — set class-level cache attrs
    ThemeLocalProvider._themes = None
    ThemeLocalProvider._baskets = None
    ThemeLocalProvider._symbol_to_themes = None
    provider = ThemeLocalProvider()

    themes = provider.get_themes()
    n_themes = len(themes)
    all_syms = set()
    for t in themes:
        all_syms.update(t.get("symbols", []))
    n_symbols = len(all_syms)

    parquet_path = THEME_DATA_DIR / "themes.parquet"
    exists = "✓" if parquet_path.exists() else "✗"
    print(
        f"  │  Reloaded {n_themes:3d} themes, {n_symbols:5d} unique symbols    {exists}    │"
    )
    print(f"  │  File: {parquet_path!s:54s}│")

    for cache_key in [
        "theme_list",
        "latest_verify_result",
        "theme_config",
        "market_data",
        "synergy",
        "event_study",
        "attribution_summary",
    ]:
        _invalidate(cache_key)
    print(f"  │  Invalidated: theme_list, verify, config caches{' ' * 3}│")
    print(f"  └{'─' * 60}┘")
    print()
    return 0


# ══════════════════════════════════════════════════════════════════
# theme backtest — 主题验证参数回测（网格搜索）
# ══════════════════════════════════════════════════════════════════
def _cmd_backtest(args: argparse.Namespace) -> int:
    """主题验证参数回测 — 网格搜索 / 单组验证。

    对 judgment_date × signal_threshold × horizon 做网格搜索，
    记录每组参数的 Precision/Recall/F1，生成对比报告。

    结果写入 data_cache/theme/theme_backtest.duckdb
    """
    import json as _json
    from pathlib import Path

    from analysis_v2.attribution import ThemeBacktestRunner

    # ── 检查已有缓存（默认优先） ────────────────────────────────
    if not args.refresh:
        try:
            runner = ThemeBacktestRunner()
            cached = runner.load_results()
            if not cached.empty:
                print()
                print(f"  ┌─ Theme Backtest (from cache) {'─' * 30}┐")
                df = runner.compare()
                best = df.iloc[0]
                _display_backtest_summary(df, best)
                print(
                    f"  │  (from cache: theme_backtest.duckdb, {len(df)} combos)       │"
                )
                print(f"  └{'─' * 60}┘")
                print()
                if args.json:
                    print(
                        _json.dumps(
                            df.to_dict(orient="records"), indent=2, ensure_ascii=False
                        )
                    )
                runner.close()
                return 0
        except Exception:
            pass

    # ── Run backtest ─────────────────────────────────────────
    runner = ThemeBacktestRunner()
    print()
    print(f"  ┌─ Theme Backtest {'─' * 42}┐")
    print(f"  │  参数回测 — 网格搜索 Precision/Recall/F1{' ' * 7}│")

    start_time = datetime.now()

    if args.params:
        try:
            params = _json.loads(args.params)
        except Exception as e:
            print(f"  │  [ERROR] Invalid params JSON: {e}{' ' * 30}│")
            print(f"  └{'─' * 60}┘")
            print()
            runner.close()
            return 1

        print(f"  │  Running single combo: {params}   │")
        run = runner.run_single(params)
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"  │{'─' * 54}  │")
        print(
            f"  │  Params: judgment_date={params.get('judgment_date')}  "
            f"threshold={params.get('signal_threshold')}  "
            f"horizon={params.get('horizon')}     │"
        )
        print(
            f"  │  Judgments: {run.n_judgments:>4d}  "
            f"Outcomes: {run.n_outcomes:>4d}  "
            f"Duration: {elapsed:.1f}s{' ' * 16}│"
        )
        print(f"  │{'─' * 54}  │")
        print(
            f"  │  Precision: {run.precision:.3f}  "
            f"Recall: {run.recall:.3f}  "
            f"F1: {run.f1_score:.3f}                    │"
        )
        print(
            f"  │  TP={run.n_tp:>3d}  FP={run.n_fp:>3d}  "
            f"TN={run.n_tn:>3d}  FN={run.n_fn:>3d}                 │"
        )
        if run.failure_types:
            ft_str = " | ".join(
                f"{k}={v}"
                for k, v in sorted(run.failure_types.items(), key=lambda x: -x[1])
            )
            print(f"  │  Failures: {ft_str:<47s}│")
        print(f"  └{'─' * 60}┘")
        print()

        if args.json:
            print(
                _json.dumps(
                    {
                        "params": params,
                        "n_judgments": run.n_judgments,
                        "n_outcomes": run.n_outcomes,
                        "precision": run.precision,
                        "recall": run.recall,
                        "f1_score": run.f1_score,
                        "n_tp": run.n_tp,
                        "n_fp": run.n_fp,
                        "n_tn": run.n_tn,
                        "n_fn": run.n_fn,
                        "failure_types": run.failure_types,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )

    elif args.grid:
        print(f"  │  Grid search: full parameter space{' ' * 27}│")
        print(f"  │  Params: judgment_date x signal_threshold x horizon{' ' * 4}│")
        result_df = runner.run_grid(
            param_overrides=_json.loads(args.param_override)
            if args.param_override
            else None,
            max_combos=args.max_combos or 0,
        )
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"  │  Duration: {elapsed:.1f}s{' ' * 40}│")

        df = runner.compare()
        if not df.empty:
            best = df.iloc[0]
            _display_backtest_summary(df, best)

            if args.output:
                runner._output_dir = Path(args.output)
            report_path = runner.generate_report()
            viz_path = runner.visualize()
            print(f"  │{'─' * 54}  │")
            print(f"  │  Report: {report_path}{' ' * (45 - len(str(report_path)))}│")
            if viz_path:
                print(f"  │  Viz:    {viz_path:<50s}│")
        else:
            print(f"  │  (no results generated){' ' * 29}│")

        print(f"  └{'─' * 60}┘")
        print()

        if args.json and not df.empty:
            print(df.to_json(orient="records", indent=2, force_ascii=False))

    runner.close()
    return 0


def _display_backtest_summary(df, best):
    """Display backtest comparison summary in box format."""
    print(f"  │{'─' * 54}  │")
    print(f"  │  {'Parameter Comparison (Top 10)':54s}│")
    print(
        f"  │  {'Combo':>12s}  {'Prec':>6s}  {'Recall':>6s}  "
        f"{'F1':>6s}  {'TP':>4s}  {'FP':>4s}  {'Excess':>8s}  │"
    )
    print(f"  │  {'─' * 52}  │")
    for _, row in df.head(10).iterrows():
        jd = str(row.get("judgment_date", ""))[:10]
        label = f"{row.get('signal_threshold', '?')}x{row.get('horizon', '?')}"
        print(
            f"  │  {jd:>10s}/{label:<7s}  "
            f"{row.get('precision', 0):.3f}  {row.get('recall', 0):.3f}  "
            f"{row.get('f1_score', 0):.3f}  {int(row.get('n_tp', 0)):>4d}  "
            f"{int(row.get('n_fp', 0)):>4d}  "
            f"{row.get('avg_excess', 0):+.3f}  │"
        )
    if len(df) > 10:
        print(f"  │  ... ({len(df) - 10} more combos){' ' * 38}│")
    print(f"  │{'─' * 54}  │")
    best_jd = str(best.get("judgment_date", "N/A"))[:10]
    print(
        f"  │  Best: date={best_jd:>10s}  "
        f"threshold={best.get('signal_threshold', 0):.1f}  "
        f"horizon={best.get('horizon', 0):>3d}          │"
    )
    print(
        f"  │  F1={best.get('f1_score', 0):.3f}  "
        f"Precision={best.get('precision', 0):.3f}  "
        f"Recall={best.get('recall', 0):.3f}                   │"
    )


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register theme subcommands."""
    p = subparsers.add_parser("theme", help="主题验证系统：列出主题 / 运行验证管线")
    sub = p.add_subparsers(dest="theme_action", required=True)

    # verify
    v = sub.add_parser(
        "verify",
        help="运行完整主题验证管线（5 个阶段：主题配置→行情概览→共振分析→事件研究→归因分析）",
    )
    v.add_argument(
        "--judgment-date",
        default="2025-01-01",
        help="归因分析使用的因子数据日期 (default: 2025-01-01)",
    )
    v.add_argument(
        "--limit", type=int, default=200, help="因子数据股票数上限 (default: 200)"
    )
    v.add_argument("--from-cache", action="store_true", help="从缓存读取上次验证结果")
    v.add_argument(
        "--force-recompute",
        action="store_true",
        help="强制重新计算：清空判断日志后重新运行",
    )
    v.add_argument("--json", action="store_true", help="JSON 格式输出")
    v.add_argument(
        "--no-momentum",
        dest="momentum_signal",
        action="store_false",
        help="关闭动量突破信号，回退到 yoy_eps 财务因子",
    )
    v.set_defaults(momentum_signal=True, handler=_cmd_verify)

    # list
    l = sub.add_parser(
        "list", help="列出所有已注册主题（带分类统计、尺寸分布、跨主题覆盖）"
    )
    l.add_argument("--top", type=int, default=15, help="显示前 N 个 (default: 15)")
    l.add_argument("--json", action="store_true", help="JSON 格式输出")
    l.add_argument("--refresh", action="store_true", help="强制重新计算并更新缓存")
    l.add_argument(
        "--concept-only", action="store_true", help="只显示概念主题（隐藏行业主题）"
    )
    l.add_argument("--from-cache", action="store_true", help="从缓存读取上次列表结果")
    l.set_defaults(handler=_cmd_list)

    # info
    info = sub.add_parser(
        "info", help="主题详情：篮子股票、跨主题重叠、数据可用性、模糊匹配"
    )
    info.add_argument("name", help="主题名称（支持精确/前缀/模糊匹配）")
    info.add_argument("--json", action="store_true", help="JSON 格式输出")
    info.add_argument("--refresh", action="store_true", help="强制重新计算并更新缓存")
    info.set_defaults(handler=_cmd_info)

    # cache
    cache = sub.add_parser("cache", help="重建 themes.parquet 缓存 + 失效所有主题缓存")
    cache.add_argument("--force", action="store_true", help="先失效所有缓存再重新加载")
    cache.add_argument("--json", action="store_true", help="JSON 格式输出")
    cache.set_defaults(handler=_cmd_cache)
    # backtest
    bt = sub.add_parser("backtest", help="参数回测：网格搜索验证最优参数组合")
    bt.add_argument(
        "--grid",
        action="store_true",
        help="全网格搜索（judgment_date x signal_threshold x horizon）",
    )
    bt.add_argument(
        "--params",
        type=str,
        default=None,
        help='单参数组合 JSON: \'{"judgment_date":"2025-01-01","signal_threshold":1.5,"horizon":60}\'',
    )
    bt.add_argument(
        "--param-override", type=str, default=None, help="参数网格覆盖 JSON"
    )
    bt.add_argument("--max-combos", type=int, default=0, help="最大组合数（0=全部）")
    bt.add_argument("--output", default=None, help="输出目录（报告 + 热力图）")
    bt.add_argument("--refresh", action="store_true", help="强制重新计算（忽略缓存）")
    bt.add_argument("--json", action="store_true", help="JSON 格式输出")
    bt.set_defaults(handler=_cmd_backtest)
