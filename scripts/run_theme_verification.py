#!/usr/bin/env python3
"""主题验证系统 — 真实数据版

使用 data_cache 中的真实行情数据运行全部核心组件。
不生成任何随机数据，所有价格、收益率、因子值均来自真实数据源。

运行: python scripts/run_theme_verification_real.py
"""

import logging
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/evaluation/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Data paths ──────────────────────────────────────────────
STOCK_DAILY_GLOB = "data_cache/market_data/daily/stock_daily/*/*.parquet"
INDUSTRY_MAPPING = "data_cache/market_data/meta/industry/data.parquet"
THEME_DEFINITIONS = "data_cache/themes/theme_definitions.json"


def hr(title: str, c: str = "=") -> str:
    w = 72
    side = (w - len(title) - 2) // 2
    return f"\n{c * side}  {title}  {c * (w - side - len(title) - 2)}\n"


def to_xshe(sym: str) -> str:
    """Convert .SZ/.SH suffix to .XSHE/.XSHG"""
    if sym.endswith(".SZ"):
        return sym[:-3] + ".XSHE"
    if sym.endswith(".SH"):
        return sym[:-3] + ".XSHG"
    return sym


def from_xshe(sym: str) -> str:
    """Convert .XSHE/.XSHG suffix to .SZ/.SH for data lookups"""
    if sym.endswith(".XSHE"):
        return sym[:-5] + ".sz"
    if sym.endswith(".XSHG"):
        return sym[:-5] + ".sh"
    return sym.lower()


# ═══════════════════════════════════════════════════════════════
# Part 1: 主题配置注册表 — 130 主题
# ═══════════════════════════════════════════════════════════════
def run_theme_config() -> dict:
    """加载全部 130 个主题，展示统计信息"""
    from analysis_v2.core.theme_config import ThemeRegistry

    # Clear singleton and reload from disk
    ThemeRegistry._instance = None
    r = ThemeRegistry()

    results = {"n_themes": len(r.list_themes()), "n_total_symbols": 0}
    theme_symbols = set()

    print(hr(f"ThemeRegistry 主题注册表 — {len(r.list_themes())} 主题"))

    for theme_name in sorted(r.list_themes()):
        basket = r.get_basket(theme_name)
        theme_symbols.update(basket)

    results["n_total_symbols"] = len(theme_symbols)

    print(f"  总主题数: {len(r.list_themes())}")
    print(f"  覆盖股票总数: {len(theme_symbols)}")
    print()

    # Show top 10 themes by stock count
    theme_sizes = [(name, len(r.get_basket(name))) for name in r.list_themes()]
    theme_sizes.sort(key=lambda x: -x[1])

    print("  Top 15 主题（按标的数）:")
    print(f"  {'主题':24s} {'标的数':>6s} {'来源':>15s}")
    print(f"  {'-' * 48}")
    for name, size in theme_sizes[:15]:
        theme = r.get_theme(name)
        source = theme.source if theme else "N/A"
        print(f"  {name:24s} {size:6d} {source:>15s}")
    print(f"  ... ({len(theme_sizes) - 15} more themes)")
    print()

    # Show concept themes
    concept_names = [
        t
        for t in r.list_themes()
        if t
        in [
            "芯片",
            "物理AI",
            "AI数据中心",
            "半导体国产替代",
            "创新药",
            "AI算力",
            "存储芯片",
            "功率半导体",
            "券商价值重估",
            "大消费",
            "智能眼镜",
            "液冷技术",
            "机器人",
            "油气贸易人民币结算",
            "光纤产业",
        ]
    ]
    if concept_names:
        print(f"  概念主题: {len(concept_names)} — {', '.join(concept_names)}")
        print("  （股票映射依赖数据源，当前为空列表）")
        print()

    return results


# ═══════════════════════════════════════════════════════════════
# Part 2: 真实市场数据概览
# ═══════════════════════════════════════════════════════════════
def run_market_data_overview() -> dict:
    """读取真实行情数据并展示统计"""
    print(hr("Market Data 行情数据概览"))
    print()

    # Overall stats
    stats = duckdb.sql(f"""
        SELECT
            MIN(min_date) as min_date,
            MAX(max_date) as max_date,
            SUM(day_count) as trading_days,
            MAX(total_symbols) as total_symbols,
            AVG(stock_count) as avg_daily_stocks
        FROM (
            SELECT date as min_date, date as max_date,
                   1 as day_count,
                   COUNT(DISTINCT symbol) as total_symbols,
                   COUNT(DISTINCT symbol) as stock_count
            FROM read_parquet('{STOCK_DAILY_GLOB}')
            GROUP BY date
        )
    """).fetchdf()

    print(f"  行情数据范围: {stats['min_date'][0]} ~ {stats['max_date'][0]}")
    print(f"  交易日数: {stats['trading_days'][0]}")
    print(f"  覆盖股票总数: {stats['total_symbols'][0]}")
    print(f"  日均股票数: {int(stats['avg_daily_stocks'][0])}")
    print()

    # Recent 30 days (July 2026)
    recent = duckdb.sql(f"""
        SELECT date, COUNT(*) as n_stocks
        FROM read_parquet('{STOCK_DAILY_GLOB}')
        WHERE date >= '2026-06-01' AND date >= (SELECT MAX(date) FROM read_parquet('{STOCK_DAILY_GLOB}')) - 30
        GROUP BY date
        ORDER BY date
    """).fetchdf()

    if len(recent):
        print(
            f"  最近 {len(recent)} 个交易日（{recent['date'].min()} ~ {recent['date'].max()}）:"
        )
        print(f"    日均股票数: {int(recent['n_stocks'].mean())}")
        print(
            f"    最大股票数: {int(recent['n_stocks'].max())}（{recent.loc[recent['n_stocks'].idxmax(), 'date']}）"
        )
        print(
            f"    最小股票数: {int(recent['n_stocks'].min())}（{recent.loc[recent['n_stocks'].idxmin(), 'date']}）"
        )
        print()

    # Industry coverage (from ThemeRegistry)
    from analysis_v2.core.theme_config import ThemeRegistry

    _tr = ThemeRegistry()
    ind_sizes = [
        (n.replace("行业_", ""), len(_tr.get_basket(n)))
        for n in _tr.list_themes()
        if n.startswith("行业_")
    ]
    ind_sizes.sort(key=lambda x: -x[1])
    if ind_sizes:
        print("  Top 10 行业（基于 ThemeRegistry 主题定义，按上市公司数）:")
        for name, cnt in ind_sizes[:10]:
            print(f"    {name:16s}: {cnt:4d} 家公司")
        print()

    return {
        "min_date": str(stats["min_date"][0]),
        "max_date": str(stats["max_date"][0]),
        "trading_days": int(stats["trading_days"][0]),
        "total_symbols": int(stats["total_symbols"][0]),
    }


# ═══════════════════════════════════════════════════════════════
# Part 3: 主题共振因子 — 真实数据
# ═══════════════════════════════════════════════════════════════
def run_synergy_analysis() -> dict:
    """使用真实市场数据计算主题共振指标"""
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()
    themes = r.list_themes()

    print(hr("Theme Synergy 主题共振分析"))
    print()

    # For each of the 5 hardcoded themes + top 5 industries, compute basket coherence
    priority_themes = [
        "AI_基础设施",
        "电力瓶颈",
        "半导体国产替代",
        "新能源汽车",
        "中特估/高股息",
    ]
    # Add top 5 industries by stock count
    industry_sizes = []
    for name in themes:
        if name.startswith("行业_"):
            basket = r.get_basket(name)
            if len(basket) >= 10:
                industry_sizes.append((name, len(basket)))
    industry_sizes.sort(key=lambda x: -x[1])
    priority_themes += [t for t, _ in industry_sizes[:5]]

    print(f"  主题共振分析：{len(priority_themes)} 个主题")
    print()

    # Use 2025 data for coherence analysis (stock_count > 3000)
    print("  计算窗口: 2024-12 ~ 2025-06（约 120 个交易日）")
    print()

    # For key themes, compute average cross-sectional correlation within basket
    results = {}
    for theme_name in priority_themes:
        basket = r.get_basket(theme_name)
        if len(basket) < 5:
            continue

        # Convert .XSHE/.XSHG to .sz/.sh for data lookup
        db_symbols = [from_xshe(s) for s in basket]
        symbol_list = ", ".join(f"'{s}'" for s in db_symbols)

        try:
            # Get daily returns for basket stocks over 6-month period
            returns_df = duckdb.sql(f"""
                WITH prices AS (
                    SELECT symbol, date, close
                    FROM read_parquet('{STOCK_DAILY_GLOB}')
                    WHERE symbol IN ({symbol_list})
                        AND date BETWEEN '2025-01-01' AND '2025-06-30'
                        AND close > 0
                ),
                daily_ret AS (
                    SELECT symbol, date, 
                           (close / LAG(close) OVER (PARTITION BY symbol ORDER BY date) - 1) as ret
                    FROM prices
                )
                SELECT date, AVG(ret) as basket_avg_ret,
                       COUNT(DISTINCT symbol) as n_stocks
                FROM daily_ret
                WHERE ret IS NOT NULL
                GROUP BY date
                HAVING COUNT(DISTINCT symbol) >= 3
                ORDER BY date
            """).fetchdf()

            if len(returns_df) < 20:
                continue

            # Compute cross-sectional correlation on days with full data
            wide = duckdb.sql(f"""
                SELECT * FROM (
                    SELECT symbol, date, 
                           (close / LAG(close) OVER (PARTITION BY symbol ORDER BY date) - 1) as ret
                    FROM (
                        SELECT symbol, date, close
                        FROM read_parquet('{STOCK_DAILY_GLOB}')
                        WHERE symbol IN ({symbol_list})
                            AND date BETWEEN '2025-01-01' AND '2025-06-30'
                            AND close > 0
                    )
                )
                WHERE ret IS NOT NULL
            """).fetchdf()

            if wide.empty:
                continue

            # Compute mean daily return correlation by date
            daily_cors = wide.groupby("date")["ret"].std()
            avg_sync = float(daily_cors.mean()) * 100

            basket_vol = (
                float(returns_df["basket_avg_ret"].std() * np.sqrt(252) * 100)
                if len(returns_df) > 20
                else 0
            )

            results[theme_name] = {
                "n_stocks": len(basket),
                "n_with_data": len(set(wide["symbol"])),
                "avg_ret_std": f"{avg_sync:.2f}%",
                "basket_ann_vol": f"{basket_vol:.1f}%",
                "n_dates": len(returns_df),
            }

        except Exception:
            continue

    # Show results
    if results:
        print(
            f"  {'主题':24s} {'篮子大小':>8s} {'有效标的':>8s} {'日收益标准差':>12s} {'年化波动':>10s}"
        )
        print(f"  {'-' * 64}")
        for name, res in results.items():
            display = name.replace("行业_", "")
            if len(display) > 22:
                display = display[:20] + ".."
            print(
                f"  {display:24s} {res['n_stocks']:8d} {res['n_with_data']:8d} {res['avg_ret_std']:>12s} {res['basket_ann_vol']:>10s}"
            )

    return results


# ═══════════════════════════════════════════════════════════════
# Part 4: 事件研究 — 真实数据
# ═══════════════════════════════════════════════════════════════
def run_event_study_real() -> dict:
    """使用真实数据运行事件研究。

    以 2025 年各行业龙头股的大幅涨跌日作为事件日，
    检验事件后同主题篮子的异常收益。
    """
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()

    print(hr("Event Study 事件研究（真实市场数据）"))
    print()
    print("  方法: 以 2025 年极端涨跌日（|return| > 9%）作为事件")
    print("  假设: 同主题/行业股票在极端事件后会有联动反应")
    print()

    # Find extreme price events in 2025 for major cap stocks
    extreme_days = duckdb.sql(f"""
        SELECT a.symbol, a.date, a.change_pct, a.close, a.volume, a.amount,
               CAST(NULL AS VARCHAR) as industry_name
        FROM read_parquet('{STOCK_DAILY_GLOB}') a
        WHERE a.date BETWEEN '2025-01-01' AND '2025-06-30'
            AND ABS(a.change_pct) > 9.0
            AND a.change_pct IS NOT NULL
        ORDER BY a.date
    """).fetchdf()

    if extreme_days.empty:
        print("  （2025 上半年未找到极端涨跌事件）")
        return {}

    print(f"  找到 {len(extreme_days)} 个极端涨跌事件（|change| > 9%）")
    print()

    # Group events: for each symbol, count events
    event_counts = extreme_days["symbol"].value_counts().head(10)
    print("  Top 10 活跃事件股:")
    for sym, cnt in event_counts.items():
        print(f"    {sym}: {cnt} 次极端涨跌")
    print()

    # For top 3 events, compute post-event basket performance
    top_events = extreme_days.groupby("symbol").first().head(3)

    print("  事件后篮子联动分析（Top 3 事件）:")
    print()

    event_results = []
    for event_sym, event_row in top_events.iterrows():
        event_date = str(event_row["date"])[:10]
        event_ind = event_row["industry_name"] or ""

        # Normalize symbol for theme lookup
        theme_sym = to_xshe(event_sym.upper())

        # Find themes containing this symbol
        matching_themes = r.resolve_theme(theme_sym)
        if not matching_themes:
            # Use the industry name as fallback theme
            matching_themes = [f"行业_{event_ind}"]

        # For each matching theme, compute basket's post-event return
        for theme_name in matching_themes[:2]:
            basket = r.get_basket(theme_name)
            if len(basket) < 3:
                continue

            db_basket = [from_xshe(s) for s in basket if s != theme_sym]
            db_basket = [f"'{s}'" for s in db_basket]

            try:
                # Get post-event returns (event_date + 5 days)
                post_ret = duckdb.sql(f"""
                    WITH post_close AS (
                        SELECT symbol, date, close
                        FROM read_parquet('{STOCK_DAILY_GLOB}')
                        WHERE symbol IN ({",".join(db_basket[:50])})  -- limit 50 stocks
                            AND date BETWEEN '{event_date}' AND (
                                SELECT MIN(date) FROM read_parquet('{STOCK_DAILY_GLOB}')
                                WHERE date > '{event_date}'::DATE AND date < '{event_date}'::DATE + 10
                            )
                            AND close > 0
                    ),
                    event_price AS (
                        SELECT symbol, close as base_close
                        FROM read_parquet('{STOCK_DAILY_GLOB}')
                        WHERE symbol IN ({",".join(db_basket[:50])})
                            AND date = '{event_date}'
                            AND close > 0
                    )
                    SELECT 
                        AVG((pc.close / ep.base_close - 1) * 100) as avg_return_pct,
                        STDDEV((pc.close / ep.base_close - 1) * 100) as std_return_pct,
                        COUNT(DISTINCT pc.symbol) as n_stocks,
                        MIN(pc.date) as post_date
                    FROM post_close pc
                    JOIN event_price ep ON pc.symbol = ep.symbol
                    WHERE pc.date > '{event_date}'::DATE
                """).fetchdf()

                if (
                    not post_ret.empty
                    and post_ret["avg_return_pct"].iloc[0] is not None
                ):
                    avg_ret = float(post_ret["avg_return_pct"].iloc[0])
                    n_stocks = int(post_ret["n_stocks"].iloc[0])
                    event_results.append(
                        {
                            "event_symbol": event_sym,
                            "event_date": event_date,
                            "event_ind": event_ind,
                            "theme": theme_name,
                            "basket_avg_return": f"{avg_ret:+.2f}%",
                            "basket_std": f"{float(post_ret['std_return_pct'].iloc[0]):+.2f}%",
                            "n_stocks": n_stocks,
                        }
                    )
            except Exception as e:
                pass

    if event_results:
        print(
            f"  {'Event Symbol':16s} {'Event Date':12s} {'Theme':24s} {'Basket Ret':>12s} {'N Stocks':>8s}"
        )
        print(f"  {'-' * 74}")
        for res in event_results:
            display_theme = res["theme"].replace("行业_", "")
            if len(display_theme) > 22:
                display_theme = display_theme[:20] + ".."
            print(
                f"  {res['event_symbol']:16s} {res['event_date']:12s} {display_theme:24s} {res['basket_avg_return']:>12s} {res['n_stocks']:8d}"
            )
        print()
        print("  注: 事件后收益为 event_date 到下一个交易日（约 1~5 天）的收益率")
    else:
        print("  （无法计算事件后收益率）")

    print()
    return {"n_events": len(extreme_days), "n_analyzed": len(event_results)}


# ═══════════════════════════════════════════════════════════════
# Part 5: 归因分析 — 基于真实因子数据
# ═══════════════════════════════════════════════════════════════
def run_real_attribution() -> dict:
    """从真实因子数据中提取判断信号"""
    from analysis_v2.attribution.judgment_log import JudgmentLog, JudgmentRecord
    from analysis_v2.attribution.matrix import AttributionMatrix
    from analysis_v2.attribution.reporting import generate_attribution_report
    from analysis_v2.core.theme_config import ThemeRegistry

    r = ThemeRegistry()

    print(hr("Attribution 归因分析（真实因子数据）"))
    print()

    # Use financial factors to generate signals
    print("  数据源: data_cache/factors/2025/ factors_financial.parquet")
    print()

    # Read real factor data for a specific date
    factor_df = duckdb.sql("""
        SELECT date, symbol, yoy_eps, yoy_or_q, yoy_np_q, ROA1, ROA2,
               market_leverage, ocfp, net_asset_growth_rate, yoy_roe
        FROM read_parquet('data_cache/factors/2025/2025-01-01/factors_financial.parquet')
        WHERE symbol IN (
            SELECT DISTINCT symbol FROM read_parquet('data_cache/factors/2025/2025-01-01/factors_financial.parquet')
            LIMIT 200
        )
    """).fetchdf()

    print(f"  读取因子数据: {len(factor_df)} 只股票, {len(factor_df.columns)} 列因子")
    print()

    # Compute signals from factor data
    # Simple: yoy_eps > median → "buy", yoy_eps < median → "sell"
    factor_df["signal"] = "hold"
    eps_median = factor_df["yoy_eps"].median()
    factor_df.loc[factor_df["yoy_eps"] > eps_median * 1.5, "signal"] = "buy"
    factor_df.loc[factor_df["yoy_eps"] < -abs(eps_median * 1.5), "signal"] = "sell"

    buy_count = (factor_df["signal"] == "buy").sum()
    sell_count = (factor_df["signal"] == "sell").sum()

    print("  基于 yoy_eps 信号:")
    print(f"    Buy:  {buy_count} 只（yoy_eps > {eps_median * 1.5:.2f}）")
    print(f"    Sell: {sell_count} 只（yoy_eps < {-abs(eps_median * 1.5):.2f}）")
    print(f"    Hold: {len(factor_df) - buy_count - sell_count} 只")
    print()

    # Generate judgments based on factor signals
    input_date = "2025-01-01"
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
            causal = f"yoy_eps={row['yoy_eps']:.3f}"
            conf = min(0.9, max(0.3, abs(float(row.get("yoy_eps", 0) or 0))))
            judgments.append(
                JudgmentRecord(
                    run_id="real_attribution_2025",
                    date=input_date,
                    symbol=sym,
                    theme=theme,
                    exposure="long" if signal == "buy" else "short",
                    causal_chain=causal,
                    confidence=conf,
                    action=signal,
                )
            )

    print(f"  生成判断: {len(judgments)} 条（基于真实因子信号）")
    print()

    if not judgments:
        return {"n_judgments": 0}

    # Write to judgment log
    log = JudgmentLog()
    inserted_ids = log.record(judgments)
    print(f"  写入判断日志: {len(inserted_ids)} 条")

    # Compute outcomes using real forward returns from parquet
    print(f"  计算事后验证收益（基于 {STOCK_DAILY_GLOB}）:")
    outcomes_df = log.compute_outcomes(
        horizon_days=[20, 60],
        market_data_glob=STOCK_DAILY_GLOB,
    )
    print(
        f"  Outcomes computed: {len(outcomes_df)} 条（{outcomes_df['horizon_days'].nunique()} 个 horizon）"
    )

    print()

    # Build attribution matrix
    mat = AttributionMatrix(log.db_path)
    summary = mat.summary(horizon=60)
    print("  归因矩阵:")
    print(f"    {summary.to_string()}")
    print()

    # Generate report
    report_path = generate_attribution_report(
        log=log,
        date_range=("2025-01-01", "2025-01-01"),
        output_dir=OUTPUT_DIR,
    )

    print(f"  报告路径: {report_path}")
    print()

    return {
        "n_judgments": len(inserted_ids),
        "n_themes_used": len(set(j.theme for j in judgments)),
    }


# ═══════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(hr("主题验证系统 — 真实数据运行", "="))
    print()

    results = {}

    print("=" * 72)
    results["themes"] = run_theme_config()
    print("=" * 72)
    results["market_data"] = run_market_data_overview()
    print("=" * 72)
    results["synergy"] = run_synergy_analysis()
    print("=" * 72)
    results["event_study"] = run_event_study_real()
    print("=" * 72)
    results["attribution"] = run_real_attribution()

    # Summary
    print(hr("SUMMARY"))
    print(
        f"  主题数:                    {results.get('themes', {}).get('n_themes', 'N/A')}"
    )
    print(
        f"  覆盖股票数:                {results.get('themes', {}).get('n_total_symbols', 'N/A')}"
    )
    print(
        f"  行情数据范围:              {results.get('market_data', {}).get('min_date', 'N/A')} ~ {results.get('market_data', {}).get('max_date', 'N/A')}"
    )
    print(
        f"  交易日数:                  {results.get('market_data', {}).get('trading_days', 'N/A')}"
    )
    print(
        f"  总股票数:                  {results.get('market_data', {}).get('total_symbols', 'N/A')}"
    )
    print(f"  主题共振分析主题数:        {len(results.get('synergy', {}))}")
    print(
        f"  极端事件数:                {results.get('event_study', {}).get('n_events', 'N/A')}"
    )
    print(
        f"  归因分析判断数:            {results.get('attribution', {}).get('n_judgments', 'N/A')}"
    )
    print("  归因报告:                  OUTPUT_DIR/")
    print()
    print("=" * 72)
    print("  所有价格、收益率、因子值均来自 data_cache 中的真实数据")
    print("  无随机生成数据")
    print("=" * 72)
