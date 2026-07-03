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
CACHE_DIR = Path("data_cache") / "temp" / "theme"
STOCK_DAILY_GLOB = "data_cache/market_data/daily/stock_daily/*/*.parquet"
INDEX_DAILY_GLOB = "data_cache/market_data/daily/index_daily/*/*.parquet"


# ── 缓存辅助函数 ──────────────────────────────────────────────────

def _cache_path(name: str) -> Path:
    return CACHE_DIR / name


def _read_cache(name: str) -> dict | None:
    """从 CACHE_DIR 读取缓存 JSON。不存在或损坏返回 None。"""
    path = _cache_path(name)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


def _write_cache(name: str, data: dict) -> None:
    """写入 JSON 到 CACHE_DIR。"""
    path = _cache_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def hr(title: str, c: str = "=") -> str:
    w = 72
    side = (w - len(title) - 2) // 2
    return f"\n{c * side}  {title}  {c * (w - side - len(title) - 2)}\n"


def to_xshe(sym: str) -> str:
    if sym.endswith(".SZ"):
        return sym[:-3] + ".XSHE"
    elif sym.endswith(".SH"):
        return sym[:-3] + ".XSHG"
    return sym


def from_xshe(sym: str) -> str:
    if sym.endswith(".XSHE"):
        return sym[:-5] + ".sz"
    elif sym.endswith(".XSHG"):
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

    print(hr(f"ThemeRegistry — {len(r.list_themes())} 主题"))
    print(f"  总主题数: {len(r.list_themes())}")
    print(f"  覆盖股票总数: {total_symbols}")
    print()
    print(f"  {'主题':24s} {'标的数':>6s} {'来源':>15s}")
    print(f"  {'-'*48}")
    for name, size in theme_sizes[:15]:
        theme = r.get_theme(name)
        source = theme.source if theme else "N/A"
        print(f"  {name:24s} {size:6d} {source:>15s}")
    if len(theme_sizes) > 15:
        print(f"  ... ({len(theme_sizes) - 15} more themes)")
    print()

    return {"n_themes": len(r.list_themes()), "n_total_symbols": total_symbols}


# ══════════════════════════════════════════════════════════════════
# Stage 2: Market Data Overview
# ══════════════════════════════════════════════════════════════════
def _stage_market_data() -> dict:
    import duckdb
    import pandas as pd

    print(hr("Market Data 行情数据概览"))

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

    print(f"  行情数据范围: {stats['min_date'][0]} ~ {stats['max_date'][0]}")
    print(f"  交易日数: {stats['trading_days'][0]}")
    print(f"  覆盖股票总数: {stats['total_symbols'][0]}")
    print()

    # Recent activity
    recent = duckdb.sql(f"""
        SELECT date, COUNT(*) as n_stocks
        FROM read_parquet('{STOCK_DAILY_GLOB}')
        WHERE date >= '2026-06-01'
        GROUP BY date
        ORDER BY date
    """).fetchdf()
    if len(recent):
        latest = recent["date"].max()
        latest_n = recent.loc[recent["date"] == latest, "n_stocks"].iloc[0]
        print(f"  最近交易日: {latest} ({latest_n} 只股票)")
        print(f"  近 30 日日均: {int(recent['n_stocks'].mean())} 只")
        print()

    return {
        "min_date": str(stats["min_date"][0]),
        "max_date": str(stats["max_date"][0]),
        "trading_days": int(stats["trading_days"][0]),
        "total_symbols": int(stats["total_symbols"][0]),
    }


# ══════════════════════════════════════════════════════════════════
# Stage 3: Synergy Analysis
# ══════════════════════════════════════════════════════════════════
def _stage_synergy(limit: int = 200) -> dict:
    import duckdb
    import numpy as np
    import pandas as pd
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()
    priority_themes = [
        "AI_基础设施", "电力瓶颈", "半导体国产替代", "新能源汽车", "中特估/高股息",
    ]
    industry_sizes = [
        (name, len(r.get_basket(name)))
        for name in r.list_themes() if name.startswith("行业_")
    ]
    industry_sizes.sort(key=lambda x: -x[1])
    priority_themes += [t for t, _ in industry_sizes[:5]]

    print(hr(f"Theme Synergy — {len(priority_themes)} 主题"))
    print(f"  窗口: 2025-01 ~ 2025-06 (约 120 交易日)")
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
                    AND date BETWEEN '2025-01-01' AND '2025-06-30'
                    AND close > 0
            """).fetchdf()
            if wide.empty:
                continue

            wide["ret"] = wide.groupby("symbol")["close"].pct_change()
            daily_cors = wide.dropna(subset=["ret"]).groupby("date")["ret"].std()
            if len(daily_cors) < 20:
                continue

            avg_sync = float(daily_cors.mean() * 100)

            basket_ret = wide.groupby("date")["close"].apply(
                lambda x: x.mean() / x.iloc[0] - 1
            )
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
        print(f"  {'主题':24s} {'篮子':>6s} {'有效':>6s} {'日收益标准差':>12s} {'年化波动':>10s}")
        print(f"  {'-'*60}")
        for name, res in results.items():
            display = name.replace("行业_", "")
            if len(display) > 22:
                display = display[:20] + ".."
            print(f"  {display:24s} {res['n_stocks']:6d} {res['n_with_data']:6d} "
                  f"{res['avg_ret_std']:>12s} {res['basket_ann_vol']:>10s}")
    print()

    return results


# ══════════════════════════════════════════════════════════════════
# Stage 4: Event Study
# ══════════════════════════════════════════════════════════════════
def _stage_event_study() -> dict:
    import duckdb
    import pandas as pd
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()

    print(hr("Event Study 事件研究"))
    print("  方法: 极端涨跌日 (|change_pct| > 9%) → 同主题篮子收益")
    print()

    extreme_days = duckdb.sql(f"""
        SELECT symbol, date, change_pct
        FROM read_parquet('{STOCK_DAILY_GLOB}')
        WHERE date BETWEEN '2025-01-01' AND '2025-06-30'
            AND ABS(change_pct) > 9.0 AND change_pct IS NOT NULL
        ORDER BY date
    """).fetchdf()

    if extreme_days.empty:
        print("  （未找到极端事件）")
        return {"n_events": 0, "n_analyzed": 0}

    print(f"  找到 {len(extreme_days)} 个极端涨跌事件")
    print()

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
                    event_results.append({
                        "event_symbol": event_sym,
                        "event_date": event_date,
                        "theme": theme_name,
                        "basket_avg_return": f"{float(post_ret['avg_ret'].iloc[0]):+.2f}%",
                        "n_stocks": int(post_ret["n"].iloc[0]),
                    })
            except Exception:
                pass

    if event_results:
        print(f"  {'Event Symbol':16s} {'Date':12s} {'Theme':24s} {'Basket Ret':>12s} {'N':>6s}")
        print(f"  {'-'*72}")
        for res in event_results:
            display = res["theme"].replace("行业_", "")
            if len(display) > 22:
                display = display[:20] + ".."
            print(f"  {res['event_symbol']:16s} {res['event_date']:12s} "
                  f"{display:24s} {res['basket_avg_return']:>12s} {res['n_stocks']:6d}")
    print()

    return {"n_events": len(extreme_days), "n_analyzed": len(event_results)}


# ══════════════════════════════════════════════════════════════════
# Stage 5: Attribution Analysis
# ══════════════════════════════════════════════════════════════════
def _stage_attribution(judgment_date: str = "2025-01-01", limit: int = 200,
                       output_dir: str | None = None) -> dict:
    import duckdb
    import pandas as pd
    from analysis_v2.core.theme_config import ThemeRegistry
    from analysis_v2.attribution.judgment_log import JudgmentLog, JudgmentRecord
    from analysis_v2.attribution.matrix import AttributionMatrix
    from analysis_v2.attribution.reporting import generate_attribution_report

    r = ThemeRegistry()

    print(hr("Attribution 归因分析"))
    print("  数据源: data_cache/factors/... factors_financial.parquet")
    print()

    # Read factor data
    factor_df = duckdb.sql(f"""
        SELECT date, symbol, yoy_eps, yoy_or_q, yoy_np_q, ROA1, ROA2,
               market_leverage, ocfp, net_asset_growth_rate, yoy_roe
        FROM read_parquet('data_cache/factors/2025/{judgment_date}/factors_financial.parquet')
        LIMIT {limit}
    """).fetchdf()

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
    print(f"  信号分布: Buy={buy_count}, Sell={sell_count}, "
          f"Hold={len(factor_df)-buy_count-sell_count}")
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
            judgments.append(JudgmentRecord(
                run_id="cli_verify",
                date=judgment_date,
                symbol=sym,
                theme=theme,
                exposure="long" if signal == "buy" else "short",
                causal_chain=f"yoy_eps={row['yoy_eps']:.3f}",
                confidence=conf,
                action=signal,
            ))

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
    print(f"\n  归因矩阵 (horizon=60):")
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

    # Count total judgments in DB for CLI verification (not just newly inserted)
    total_judgments = int(log.query_df(
        "SELECT COUNT(*) as cnt FROM judgments WHERE run_id='cli_verify'"
    ).iloc[0, 0]) or len(inserted)

    # Get failure classification from DB
    failure_data = _get_failure_classification(log)

    return {
        "n_judgments": total_judgments,
        "n_themes_used": len(set(j.theme for j in judgments)) if len(inserted) > 0
            else len(log.query_df("SELECT DISTINCT theme FROM judgments WHERE run_id='cli_verify'")),
        "report_path": str(report_path),
        "precision": precision,
        "recall": recall,
        "n_outcomes": n_outcomes,
        "failure_classification": failure_data,
    }



# ── 假阳性归因辅助函数 ──────────────────────────────────────────

def _get_failure_classification(log) -> dict:
    """从 judgment_log 获取假阳性归因分类结果。"""
    from analysis_v2.attribution.matrix import AttributionMatrix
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
                {"confidence": row.get("confidence", 0.5),
                 "confirmation_score": row.get("confirmation_score", 0.0),
                 "causal_chain": row.get("causal_chain", ""),
                 "action": row.get("action", "hold")},
                {"excess_return": row.get("excess_return", 0.0),
                 "max_drawdown": row.get("max_drawdown", 0.0)},
                thresholds,
            )
            ftypes[ftype] = ftypes.get(ftype, 0) + 1
        return {"thresholds": {k: round(v, 4) for k, v in thresholds.items()},
                "breakdown": ftypes, "n_total": len(fail_df)}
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
        "n_themes":           results.get("themes", {}).get("n_themes", 0),
        "n_market_symbols":   md.get("total_symbols", 0),
        "n_events":           es.get("n_events", 0),
        "n_analyzed_events":  es.get("n_analyzed", 0),
        "n_synergy_themes":   len(results.get("synergy", {})),
        "synergy_themes":     list(results.get("synergy", {}).keys()),
        "n_judgments":        attr.get("n_judgments", 0),
        "n_themes_used":      attr.get("n_themes_used", 0),
        "n_outcomes":         attr.get("n_outcomes", 0),
        "precision":          attr.get("precision", 0),
        "recall":             attr.get("recall", 0),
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

    print(hr("From Cache — latest_verify_result.json", "="))
    print(f"  主题数:              {summary.get('n_themes', 'N/A')}")
    print(f"  行情覆盖股票数:      {summary.get('n_market_symbols', 'N/A')}")
    print(f"  归因判断数:          {summary.get('n_judgments', 'N/A')}")
    print(f"  主题数（已使用）:    {summary.get('n_themes_used', 'N/A')}")
    print(f"  极端事件数:          {summary.get('n_events', 'N/A')}")
    print(f"  分析事件数:          {summary.get('n_analyzed_events', 'N/A')}")
    print(f"  共振分析主题数:      {summary.get('n_synergy_themes', 'N/A')}")
    print(f"  Precision:           {summary.get('precision', 'N/A')}")
    print(f"  Recall:              {summary.get('recall', 'N/A')}")
    print(f"  Outcomes:            {summary.get('n_outcomes', 'N/A')}")

    # ── 假阳性归因细分 ──
    fclass = summary.get("failure_classification", {})
    breakdown = fclass.get("breakdown", {})
    if breakdown:
        print()
        print(f"  假阳性归因 ({fclass.get('n_total', 0)} FP):")
        total_fp = sum(breakdown.values())
        for ftype, count in sorted(breakdown.items(), key=lambda x: -x[1]):
            print(f"    {ftype:16s}: {count:4d} ({count/total_fp*100:.1f}%)")
        print()

    synergy_themes = summary.get("synergy_themes", [])
    if synergy_themes:
        print(f"  共振分析主题 ({len(synergy_themes)}):")
        for t in synergy_themes[:10]:
            print(f"    - {t}")
        if len(synergy_themes) > 10:
            print(f"    ... ({len(synergy_themes) - 10} more)")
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
    print(f"  Total themes: {len(themes)},  Total unique symbols: {total_symbols}")
    print()

    top = min(args.top, len(themes))
    by_size = [(t, theme_sizes.get(t, 0)) for t in themes]
    by_size.sort(key=lambda x: -x[1])

    print(f"  Top {top} themes (by stock count):")
    print(f"  {'Theme':28s} {'Stocks':>8s} {'Source':>15s}")
    print(f"  {'-'*53}")
    for name, size in by_size[:top]:
        source = cached.get("theme_sources", {}).get(name, "N/A")
        print(f"  {name:28s} {size:8d} {source:>15s}")
    if len(themes) > top:
        print(f"  ... ({len(themes) - top} more)")

    # Category breakdown
    categories = cached.get("categories", {})
    print()
    print(f"  Breakdown: {categories.get('hardcoded', 0)} hardcoded "
          f"+ {categories.get('industry', 0)} industry "
          f"+ {categories.get('concept', 0)} concept")

    # Size distribution
    dist = cached.get("size_distribution", {})
    if dist:
        print()
        print(f"  Size distribution:")
        print(f"    min={dist.get('min', '?')}, max={dist.get('max', '?')}, "
              f"mean={dist.get('mean', '?')}, median={dist.get('median', '?')}, "
              f"empty={dist.get('n_empty', '?')}")

    # Cross-theme coverage
    coverage = cached.get("cross_theme_coverage", {})
    if coverage:
        multi = coverage.get("n_multi_theme", 0)
        pct = coverage.get("pct_multi_theme", 0)
        top_cross = coverage.get("top_cross_theme", [])
        print()
        print(f"  Cross-theme coverage:")
        print(f"    {multi} stocks ({pct}%) belong to 2+ themes")
        if top_cross:
            print(f"    Most covered: {', '.join(top_cross[:5])}")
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
        summary = _print_verify_from_cache()
        if summary is None:
            print("  （缓存不存在，请先不带 --from-cache 运行一次）")
            return 1
        return 0

    # ── force-recompute mode ─────────────────────────────────────
    if args.force_recompute:
        print(hr("Force Recompute — 清空判断日志与 Outcomes", "="))
        try:
            from analysis_v2.attribution.judgment_log import JudgmentLog
            log = JudgmentLog()
            log._conn.execute("DELETE FROM outcomes")
            log._conn.execute("DELETE FROM judgments")
            print("  已清空 judgments 和 outcomes 表")
            print()
        except Exception as e:
            print(f"  清空失败: {e}")
            print()

    # ── 管线执行 ─────────────────────────────────────────────────
    ctx = get_run_context()
    output_dir = ctx.output_dir(TEMP_DIR / "theme")

    results: dict[str, dict] = {}

    print(hr("主题验证系统 — 全量验证管线", "="))

    print("=" * 72)
    results["themes"] = _stage_theme_config()
    print("=" * 72)
    results["market_data"] = _stage_market_data()
    print("=" * 72)
    results["synergy"] = _stage_synergy(limit=args.limit)
    print("=" * 72)
    results["event_study"] = _stage_event_study()
    print("=" * 72)
    results["attribution"] = _stage_attribution(
        judgment_date=args.judgment_date, limit=args.limit,
        output_dir=str(output_dir),
    )

    # Write result.json + cache
    _write_result_json(results, output_dir)

    # Summary section
    print(hr("SUMMARY"))
    attr = results.get("attribution", {})
    md = results.get("market_data", {})
    es = results.get("event_study", {})
    print(f"  {'指标':28s} {'值':>20s}")
    print(f"  {'-'*48}")
    print(f"  主题总数:                {results.get("themes", {}).get("n_themes", 0):>20}")
    print(f"  覆盖股票数:              {results.get('themes', {}).get('n_total_symbols', 'N/A'):>20}")
    print(f"  行情数据范围:            {str(md.get('min_date', 'N/A'))[:10]:>20} ~ "
          f"{str(md.get('max_date', 'N/A'))[:10]}")
    print(f"  交易日数:                {md.get('trading_days', 'N/A'):>20}")
    print(f"  共振分析主题数:          {len(results.get('synergy', {})):>20}")
    print(f"  极端事件数:              {es.get('n_events', 'N/A'):>20}")
    print(f"  分析事件数:              {es.get('n_analyzed', 'N/A'):>20}")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  归因判断数:              {attr.get('n_judgments', 'N/A'):>20}")
    print(f"  归因使用主题数:          {attr.get('n_themes_used', 'N/A'):>20}")
    print(f"  Precision:               {attr.get('precision', 0):>20.3f}")
    print(f"  Recall:                  {attr.get('recall', 0):>20.3f}")
    print(f"  Outcomes:                {attr.get('n_outcomes', 'N/A'):>20}")
    
    # ── 假阳性归因细分 ──
    fclass = attr.get("failure_classification", {})
    breakdown = fclass.get("breakdown", {})
    if breakdown:
        print(f"  ─────────────────────────────────────────────────")
        total_fp = sum(breakdown.values())
        for ftype, count in sorted(breakdown.items(), key=lambda x: -x[1]):
            print(f"  FP-{ftype:12s}: {count:>4d} ({count/total_fp*100:>5.1f}%)")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  输出目录:                {output_dir}")
    print()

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
    hardcoded = sum(1 for t in themes if r.get_theme(t) and r.get_theme(t).source == "hardcoded")
    industry = sum(1 for t in themes if t.startswith("行业_"))
    concept = sum(1 for t in themes if not t.startswith("行业_") and not (
        r.get_theme(t) and r.get_theme(t).source == "hardcoded"
    ))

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
        "theme_sizes": {k: v for k, v in sorted(theme_sizes.items(), key=lambda x: -x[1])[:200]},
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

    # ── Render output ───────────────────────────────────────────
    if args.json:
        print(json.dumps(cache_data, indent=2, ensure_ascii=False))
        return 0

    by_size = [(name, theme_sizes[name]) for name in sorted_themes]
    print(f"  Total themes: {len(themes)},  Total unique symbols: {total_symbols}")
    print()

    top = min(args.top, len(by_size))
    print(f"  Top {top} themes (by stock count):")
    print(f"  {'Theme':28s} {'Stocks':>8s} {'Source':>15s}")
    print(f"  {'-'*53}")
    for name, size in by_size[:top]:
        source = theme_sources.get(name, "N/A")
        print(f"  {name:28s} {size:8d} {source:>15s}")
    if len(by_size) > top:
        print(f"  ... ({len(by_size) - top} more)")

    # Category breakdown
    print()
    print(f"  Breakdown: {hardcoded} hardcoded + {industry} industry + {concept} concept")

    # Size distribution
    print()
    print(f"  Size distribution:")
    print(f"    min={min(sizes)}, max={max(sizes)}, mean={statistics.mean(sizes):.1f}, "
          f"median={int(statistics.median(sizes))}, empty={n_empty}")

    # Cross-theme coverage
    print()
    print(f"  Cross-theme coverage:")
    print(f"    {n_multi_theme} stocks ({pct_multi_theme}%) belong to 2+ themes")
    print(f"    Top covered stocks: {', '.join(f'{s}({c})' for s, c in top_cross[:5])}")
    print()

    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    """重建主题数据 parquet 缓存。"""
    import time
    from pathlib import Path as _Path
    from analysis_v2.core.config import THEME_DATA_DIR

    print("=== Theme Cache - 重建主题 parquet 缓存 ===\n")

    json_path = _Path(THEME_DATA_DIR) / "theme_definitions.json"
    parquet_path = _Path(THEME_DATA_DIR) / "themes.parquet"

    if not json_path.exists():
        print(f"  源文件不存在: {json_path}")
        print("  请先同步数据")
        return 1

    t0 = time.time()

    # Load from JSON
    import json
    with open(json_path) as f:
        themes = json.load(f)
    print(f"  读取 {len(themes)} 个主题定义 ({time.time()-t0:.2f}s)")

    # Build parquet
    import pandas as pd
    rows = []
    for t in themes:
        rows.append({
            "name": t["name"],
            "symbols": ",".join(t.get("symbols", [])),
            "description": t.get("description", ""),
            "keywords": ",".join(t.get("keywords", [])),
            "source": t.get("source", "json_file"),
        })
    df = pd.DataFrame(rows)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    print(f"  写入 {len(df)} 行 → {parquet_path} ({time.time()-t0:.2f}s)")

    # Stats
    n_symbols = sum(len(t.get("symbols", [])) for t in themes)
    print(f"\n  缓存摘要:")
    print(f"    主题数:     {len(themes)}")
    print(f"    股票数量:   {n_symbols}")

    # Category stats
    industry = sum(1 for t in themes if t.get("name", "").startswith("行业_"))
    concept = len(themes) - industry
    print(f"    行业主题:   {industry}")
    print(f"    概念主题:   {concept}")

    # Size stats
    sizes = [len(t.get("symbols", [])) for t in themes]
    if sizes:
        from statistics import mean, median
        print(f"    篮子大小:   min={min(sizes)}, max={max(sizes)}, "
              f"mean={mean(sizes):.1f}, median={median(sizes):.0f}")
        print(f"    空篮子数:   {sum(1 for s in sizes if s == 0)}")

    print(f"\n  缓存就绪，耗时 {time.time()-t0:.2f}s")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register theme subcommands."""
    p = subparsers.add_parser("theme", help="主题验证系统：列出主题 / 运行验证管线 / 重建缓存")
    sub = p.add_subparsers(dest="theme_action", required=True)

    # verify
    v = sub.add_parser("verify", help="运行完整主题验证管线（5 个阶段：主题配置→行情概览→共振分析→事件研究→归因分析）")
    v.add_argument("--judgment-date", default="2025-01-01",
                   help="归因分析使用的因子数据日期 (default: 2025-01-01)")
    v.add_argument("--limit", type=int, default=200,
                   help="因子数据股票数上限 (default: 200)")
    v.add_argument("--from-cache", action="store_true",
                   help="从缓存读取上次验证结果")
    v.add_argument("--force-recompute", action="store_true",
                   help="强制重新计算：清空判断日志后重新运行")
    v.set_defaults(handler=_cmd_verify)

    # list
    l = sub.add_parser("list", help="列出所有已注册主题（带分类统计、尺寸分布、跨主题覆盖）")
    l.add_argument("--top", type=int, default=15, help="显示前 N 个 (default: 15)")
    l.add_argument("--json", action="store_true", help="JSON 格式输出")
    l.add_argument("--from-cache", action="store_true",
                   help="从缓存读取上次列表结果")
    l.set_defaults(handler=_cmd_list)

    # cache
    c = sub.add_parser("cache", help="重建主题数据 parquet 缓存（从 theme_definitions.json 生成）")
    c.set_defaults(handler=_cmd_cache)
