"""Theme domain — 主题验证系统管线

子命令:
  verify    运行完整主题验证管线（5 个阶段）
  list      列出所有已注册主题
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# ── 数据路径常量 ──────────────────────────────────────────────────
STOCK_DAILY_GLOB = "data_cache/market_data/daily/stock_daily/*/*.parquet"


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
    print("  方法: 极端涨跌日 (|return| > 9%) → 同主题篮子收益")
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

    # Generate report
    report_path = generate_attribution_report(
        log=log,
        date_range=(judgment_date, judgment_date),
        output_dir=output_dir,
    )
    print(f"  归因报告: {report_path}")
    print()

    return {
        "n_judgments": len(inserted),
        "n_themes_used": len(set(j.theme for j in judgments)),
        "report_path": report_path,
    }


# ══════════════════════════════════════════════════════════════════
# CLI Handlers
# ══════════════════════════════════════════════════════════════════

def _cmd_verify(args: argparse.Namespace) -> int:
    """运行完整主题验证管线（5 个阶段）"""
    from analysis_v2.core.config import TEMP_DIR
    from analysis_v2.core.run_context import get_run_context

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

    # Write result.json
    result_path = output_dir / "result.json"
    serializable = {
        k: {
            sk: sv for sk, sv in v.items()
            if not isinstance(sv, dict) or not any(
                isinstance(subv, dict) for subv in sv.values()
            )
        }
        for k, v in results.items()
    }
    result_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False))

    # Summary
    print(hr("SUMMARY"))
    print(f"  主题数:                  {results.get('themes', {}).get('n_themes', 'N/A')}")
    print(f"  覆盖股票数:              {results.get('themes', {}).get('n_total_symbols', 'N/A')}")
    print(f"  行情数据范围:            {results.get('market_data', {}).get('min_date', 'N/A')} ~ "
          f"{results.get('market_data', {}).get('max_date', 'N/A')}")
    print(f"  交易日数:                {results.get('market_data', {}).get('trading_days', 'N/A')}")
    print(f"  主题共振分析主题数:      {len(results.get('synergy', {}))}")
    print(f"  极端事件数:              {results.get('event_study', {}).get('n_events', 'N/A')}")
    print(f"  归因分析判断数:          {results.get('attribution', {}).get('n_judgments', 'N/A')}")
    print(f"  输出目录:                {output_dir}")
    print()

    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    """列出所有已注册主题"""
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()
    themes = r.list_themes()
    theme_sizes = [(name, len(r.get_basket(name))) for name in themes]
    theme_sizes.sort(key=lambda x: -x[1])

    total_symbols = len(set(
        sym for name in themes for sym in r.get_basket(name)
    ))

    print(f"  Total themes: {len(themes)},  Total unique symbols: {total_symbols}")
    print()

    top = min(args.top, len(theme_sizes))
    print(f"  Top {top} themes (by stock count):")
    print(f"  {'Theme':28s} {'Stocks':>8s} {'Source':>15s}")
    print(f"  {'-'*53}")
    for name, size in theme_sizes[:top]:
        theme = r.get_theme(name)
        source = theme.source if theme else "N/A"
        print(f"  {name:28s} {size:8d} {source:>15s}")
    if len(theme_sizes) > top:
        print(f"  ... ({len(theme_sizes) - top} more)")

    # Group by category
    hardcoded = sum(1 for t in themes if r.get_theme(t) and r.get_theme(t).source == "hardcoded")
    industry = sum(1 for t in themes if t.startswith("行业_"))
    concept = sum(1 for t in themes if not t.startswith("行业_") and not (
        r.get_theme(t) and r.get_theme(t).source == "hardcoded"
    ))
    print()
    print(f"  Breakdown: {hardcoded} hardcoded + {industry} industry + {concept} concept")

    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register theme subcommands."""
    p = subparsers.add_parser("theme", help="主题验证系统：列出主题 / 运行验证管线")
    sub = p.add_subparsers(dest="theme_action", required=True)

    # verify
    v = sub.add_parser("verify", help="运行完整主题验证管线（5 个阶段：主题配置→行情概览→共振分析→事件研究→归因分析）")
    v.add_argument("--judgment-date", default="2025-01-01",
                   help="归因分析使用的因子数据日期 (default: 2025-01-01)")
    v.add_argument("--limit", type=int, default=200,
                   help="因子数据股票数上限 (default: 200)")
    v.set_defaults(handler=_cmd_verify)

    # list
    l = sub.add_parser("list", help="列出所有已注册主题")
    l.add_argument("--top", type=int, default=15, help="显示前 N 个 (default: 15)")
    l.add_argument("--json", action="store_true", help="JSON 格式输出")
    l.set_defaults(handler=_cmd_list)
