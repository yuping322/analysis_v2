"""
数据质量评分卡 — 从完整性、准确性、时效性、一致性、可用性五个维度评分。

评分维度:
  1. 完整性 (25%):  数据覆盖率 (股票数 / 预期股票数, 空值率)
  2. 准确性 (35%):  多源交叉比对一致率
  3. 时效性 (20%):  最新数据日期距今天数
  4. 一致性 (10%):  连续交易日无跳跃, 涨跌幅正常范围
  5. 可用性 (10%):  源 API 响应成功率
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "validation")

from analysis_v2.evaluation.data_quality import (
    ALL_CONFIGS,
    available_sources,
    compare_sources,
    fetch_from_sources,
    get_random_symbols,
)


def _color(val: str, color: str) -> str:
    codes = {
        "red": "31",
        "green": "32",
        "yellow": "33",
        "blue": "34",
        "cyan": "36",
        "bold": "1",
        "magenta": "35",
    }
    c = codes.get(color, "0")
    return f"\033[{c}m{val}\033[m"


_KNOWN_STALE: dict[str, str] = {
    "north_holdings": "East Money free API stopped updating individual stock holdings after 2024-08-16",
}


def _score_bar(score: float, width: int = 20) -> str:
    filled = int(round(score * width))
    bar = "█" * filled + "░" * (width - filled)
    color = "green" if score >= 0.9 else ("yellow" if score >= 0.7 else "red")
    return _color(bar, color)


# ---------------------------------------------------------------------------
# Dimension scorers
# ---------------------------------------------------------------------------


def score_completeness() -> dict[str, Any]:
    """Score 1: 完整性 — 检查本地 Parquet 存储的覆盖率."""
    from analysis_v2.core.config import MARKET_DATA_DIR

    base = Path(MARKET_DATA_DIR)

    results: dict[str, Any] = {}

    # Collect tables and their stats
    table_stats: dict[str, dict] = {}

    # Daily partitioned tables
    daily_dir = base / "daily"
    if daily_dir.exists():
        for table_dir in sorted(daily_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            date_dirs = sorted(table_dir.glob("date=*"))
            total_dates = len(date_dirs)
            total_symbols = set()
            total_rows = 0

            # Sample dates for speed: read first 5 + last 5
            sample_dates = (
                date_dirs[:5] + date_dirs[-5:] if len(date_dirs) > 10 else date_dirs
            )
            for dd in sample_dates:
                try:
                    parts = list(dd.glob("*.parquet"))
                    if not parts:
                        continue
                    p = parts[0]
                    cols = ["symbol"] if "stock" in table_name else None
                    df = pd.read_parquet(p, columns=cols)
                    total_rows += len(df)
                    if "symbol" in df.columns:
                        total_symbols.update(df["symbol"].dropna().unique())
                except Exception:
                    pass
            table_stats[table_name] = {
                "type": "daily",
                "dates": total_dates,
                "symbols": len(total_symbols),
                "rows": total_rows,
            }

    # Meta tables (supports both flat files and partitioned directories)
    meta_dir = base / "meta"
    if meta_dir.exists():
        for f in sorted(meta_dir.glob("*.parquet")):
            table_name = f.stem
            try:
                df = pd.read_parquet(f)
                table_stats[table_name] = {
                    "type": "meta",
                    "rows": len(df),
                    "cols": len(df.columns),
                }
            except Exception:
                pass
        for table_dir in sorted(meta_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            if table_name in table_stats:
                continue
            partition_dirs = sorted(table_dir.glob("*=*"))
            total_rows = 0
            for d in partition_dirs[:3]:
                try:
                    parts = list(d.glob("*.parquet"))
                    if parts:
                        df = pd.read_parquet(parts[0])
                        total_rows += len(df)
                except Exception:
                    pass
            table_stats[table_name] = {
                "type": "meta",
                "rows": total_rows,
                "partitions": len(partition_dirs),
            }

    # Quarterly tables (partitioned: quarterly/{table}/report_date=YYYY-MM-DD/data.parquet)
    q_dir = base / "quarterly"
    if q_dir.exists():
        for table_dir in sorted(q_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            date_dirs = sorted(table_dir.glob("report_date=*"))
            total_dates = len(date_dirs)
            total_symbols = set()
            total_rows = 0

            sample_dates = (
                date_dirs[:5] + date_dirs[-5:] if len(date_dirs) > 10 else date_dirs
            )
            for dd in sample_dates:
                try:
                    parts = list(dd.glob("*.parquet"))
                    if not parts:
                        continue
                    p = parts[0]
                    df = pd.read_parquet(p)
                    total_rows += len(df)
                    if "symbol" in df.columns:
                        total_symbols.update(df["symbol"].dropna().unique())
                except Exception:
                    pass
            table_stats[table_name] = {
                "type": "quarterly",
                "dates": total_dates,
                "symbols": len(total_symbols),
                "rows": total_rows,
            }

    # Score calculation
    # Completeness = how many tables have data
    expected_tables = {
        "stock_daily",
        "stock_valuation",
        "index_daily",
        "stock_info",
        "trading_calendar",
        "finance_indicators",
        "financial_income",
        "financial_balance",
        "financial_cashflow",
        "analyst_forecast",
        "north_holdings",
        "money_flow",
        "margin_trading",
        "dragon_tiger",
        "bond_yield",
        "industry_daily",
        "index_valuation",
        "north_money",
    }
    found_tables = set(table_stats.keys())
    coverage = len(found_tables & expected_tables) / len(expected_tables)

    # Daily data freshness: how many dates have stock_daily
    stock_daily_dates = table_stats.get("stock_daily", {}).get("dates", 0)
    date_score = min(stock_daily_dates / 252, 1.0)  # 252 trading days = full score

    score = 0.6 * coverage + 0.4 * date_score

    return {
        "score": round(score, 4),
        "weight": 0.25,
        "coverage": coverage,
        "date_score": date_score,
        "tables": table_stats,
    }


def score_accuracy(
    n_samples: int = 10,
) -> dict[str, Any]:
    """Score 2: 准确性 — 多源交叉比对."""
    import os

    _TOKEN_SOURCES = {
        "tushare": "ANALYSIS_TUSHARE_TOKEN",
        "lixinger": "ANALYSIS_LIXINGER_TOKEN",
    }

    def _has_token(s):
        env_var = _TOKEN_SOURCES.get(s)
        return env_var is None or bool(os.environ.get(env_var))

    # Exclude baostock (login hangs in headless), lixinger/tushare (require tokens)
    sources = [
        s
        for s in available_sources()
        if s in ("eastmoney", "akshare", "tushare") and _has_token(s)
    ]
    if len(sources) < 2:
        return {"score": 0.5, "weight": 0.35, "error": "数据源不足，无法交叉比对"}

    symbols = get_random_symbols(n_samples, seed=42)
    if not symbols:
        return {"score": 0.0, "weight": 0.35, "error": "无法获取股票列表"}

    total_checks = 0
    total_passed = 0
    config = ALL_CONFIGS["stock_daily"]()

    for sym in symbols[:n_samples]:
        results = fetch_from_sources(
            sources,
            config.method,
            sym,
            end_date=datetime.now().strftime("%Y-%m-%d"),
            count=5,
            per_source_timeout=20,
        )
        summary = compare_sources(results, config, symbol=sym)
        total_checks += summary.total_checks - summary.missing_data_count
        total_passed += summary.passed_checks

    score = total_passed / total_checks if total_checks else 0.0
    return {
        "score": round(score, 4),
        "weight": 0.35,
        "total_checks": total_checks,
        "total_passed": total_passed,
        "samples": len(symbols),
        "sources_used": sources,
        "note": "无可用数据源对(需要至少2个源同时返回有效数据)"
        if total_checks == 0
        else "",
    }


def score_freshness() -> dict[str, Any]:
    """Score 3: 时效性 — 最新数据日期."""
    from analysis_v2.core.config import MARKET_DATA_DIR

    base = Path(MARKET_DATA_DIR)
    daily_dir = base / "daily"

    today = datetime.now().date()
    latest_dates: dict[str, date] = {}

    if daily_dir.exists():
        for table_dir in sorted(daily_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            date_dirs = table_dir.glob("date=*")
            dates = []
            for dd in date_dirs:
                try:
                    d_str = dd.name.replace("date=", "")
                    dates.append(datetime.strptime(d_str, "%Y-%m-%d").date())
                except ValueError:
                    pass
            if dates:
                latest_dates[table_dir.name] = max(dates)

    # Quarterly tables (partitioned by report_date=YYYY-MM-DD)
    q_dir = base / "quarterly"
    if q_dir.exists():
        for table_dir in sorted(q_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            dates = []
            for dd in table_dir.glob("report_date=*"):
                try:
                    d_str = dd.name.replace("report_date=", "")
                    dates.append(datetime.strptime(d_str, "%Y-%m-%d").date())
                except ValueError:
                    pass
            if dates:
                latest_dates[table_name] = max(dates)

    if not latest_dates:
        return {"score": 0.0, "weight": 0.20, "error": "无日期数据"}

    # Score based on days since latest date
    scores = {}
    for table, ld in latest_dates.items():
        days_ago = (today - ld).days
        if table in _KNOWN_STALE:
            # Known data source limitation: don't penalize, mark as neutral
            scores[table] = 0.5
        elif days_ago <= 2:
            scores[table] = 1.0
        elif days_ago <= 7:
            scores[table] = 0.8
        elif days_ago <= 30:
            scores[table] = 0.5
        elif days_ago <= 90:
            scores[table] = 0.2
        else:
            scores[table] = 0.0

    # Weight stock_daily more heavily
    weights = defaultdict(lambda: 0.1)
    weights["stock_daily"] = 0.3
    weights["stock_valuation"] = 0.2
    weights["index_daily"] = 0.15

    weighted_score = sum(
        scores.get(t, 0) * weights.get(t, 0.1)
        for t in set(list(scores.keys()) + list(weights.keys()))
    ) / sum(
        weights.get(t, 0.1) for t in set(list(scores.keys()) + list(weights.keys()))
    )

    return {
        "score": round(weighted_score, 4),
        "weight": 0.20,
        "latest_dates": {k: str(v) for k, v in latest_dates.items()},
        "days_ago": {k: (today - v).days for k, v in latest_dates.items()},
    }


def score_consistency(n_symbols: int = 30) -> dict[str, Any]:
    """Score 4: 一致性 — 检查连续交易日是否有异常跳变."""
    from analysis_v2.data import DataSourceContext

    symbols = get_random_symbols(n_symbols, seed=47)
    if not symbols:
        return {"score": 0.0, "weight": 0.10, "error": "无法获取股票"}

    total_checks = 0
    abnormal_count = 0
    no_data_count = 0
    checked_symbols = 0

    try:
        ds = DataSourceContext.get_data_source()
        end_date = datetime.now().strftime("%Y-%m-%d")
        for sym in symbols:
            df = ds.get_stock_daily(str(sym), end_date=end_date, count=30)
            if df is None or df.empty or len(df) < 2:
                no_data_count += 1
                continue
            checked_symbols += 1
            closes = df["close"].values
            for i in range(1, len(closes)):
                total_checks += 1
                prev, curr = closes[i - 1], closes[i]
                if prev > 0 and curr > 0:
                    pct_change = abs(curr - prev) / prev
                    if pct_change > 0.2:  # > 20% is abnormal
                        abnormal_count += 1
    except Exception:
        pass

    score = 1.0 - (abnormal_count / total_checks) if total_checks else 0.5
    return {
        "score": round(max(score, 0.0), 4),
        "weight": 0.10,
        "total_checks": total_checks,
        "abnormal_jumps": abnormal_count,
        "checked_symbols": checked_symbols,
        "no_data_symbols": no_data_count,
    }


def score_availability() -> dict[str, Any]:
    """Score 5: 可用性 — 测试各数据源 API 响应成功率."""

    # Adaptors that need special tokens — skip if token is missing
    _TOKEN_SOURCES = {
        "tushare": "ANALYSIS_TUSHARE_TOKEN",
        "lixinger": "ANALYSIS_LIXINGER_TOKEN",
    }

    # baostock login hangs, exclude from availability test
    _HANGING_SOURCES = {"baostock"}

    # Include all sources in availability test regardless of token,
    # so we can track which ones fail.
    sources = [s for s in available_sources() if s not in _HANGING_SOURCES]
    if not sources:
        return {"score": 0.0, "weight": 0.10, "error": "无可用数据源"}

    success = 0
    timing = []
    config = ALL_CONFIGS["stock_daily"]()
    test_symbol = "000001.SZ"
    end = datetime.now().strftime("%Y-%m-%d")

    from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed

    def _test(src_name: str) -> tuple:
        t0 = time.monotonic()
        try:
            results = fetch_from_sources(
                [src_name], config.method, test_symbol, end_date=end, count=1
            )
            elapsed = time.monotonic() - t0
            fr = results.get(src_name)
            if fr and fr.data is not None and not fr.data.empty:
                return src_name, elapsed, True
            return src_name, elapsed, False
        except Exception:
            elapsed = time.monotonic() - t0
            return src_name, elapsed, False

    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        fut_map = {pool.submit(_test, s): s for s in sources}
        try:
            for fut in as_completed(fut_map, timeout=25):
                src_name, elapsed, ok = fut.result()
                timing.append((src_name, elapsed if ok else None))
                if ok:
                    success += 1
        except TimeoutError:
            # Mark remaining as timeout
            for s in sources:
                if not any(t[0] == s for t in timing):
                    timing.append((s, None))

    total = len(sources)
    score = success / total if total else 0.0
    avg_time = (
        np.mean([t for _, t in timing if t is not None])
        if any(t for _, t in timing if t is not None)
        else 0
    )

    return {
        "score": round(score, 4),
        "weight": 0.10,
        "success": success,
        "total": total,
        "avg_response_time": round(avg_time, 3),
        "source_timing": timing,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_quality_report(
    samples: int = 10,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    no_cache: bool = False,
) -> str:
    """五维数据质量评分卡，返回 Markdown 格式报告"""
    from analysis_v2.data import DataSourceContext

    if no_cache:
        ds = DataSourceContext.get_data_source()
        if hasattr(ds, "invalidate_cache"):
            ds.invalidate_cache()
            print("已清除数据源缓存")

    print("=" * 60)
    print("  数据质量评分卡")
    print(f"  样本数: {samples}")
    print("=" * 60)

    scorers = [
        ("completeness", score_completeness),
        ("accuracy", lambda: score_accuracy(samples)),
        ("freshness", score_freshness),
        ("consistency", lambda: score_consistency(max(samples, 30))),
        ("availability", score_availability),
    ]

    dim_names = {
        "completeness": "完整性",
        "accuracy": "准确性",
        "freshness": "时效性",
        "consistency": "一致性",
        "availability": "可用性",
    }

    dim_weights = {
        "completeness": 0.25,
        "accuracy": 0.35,
        "freshness": 0.20,
        "consistency": 0.10,
        "availability": 0.10,
    }

    overall = 0.0
    all_results: dict[str, Any] = {}

    for key, scorer_fn in scorers:
        print(f"\n  ▸ {dim_names[key]}")
        t0 = time.monotonic()
        result = scorer_fn()
        elapsed = time.monotonic() - t0
        score = result.get("score", 0)
        weight = dim_weights[key]
        contribution = score * weight
        overall += contribution

        bar = _score_bar(score)
        pct = _color(
            f"{score:.1%}",
            "green" if score >= 0.9 else ("yellow" if score >= 0.7 else "red"),
        )
        print(
            f"    {bar}  {pct}  (权重 {weight:.0%}, 贡献 {contribution:.1%}, {elapsed:.1f}s)"
        )

        all_results[key] = result

    # Overall score
    print(f"\n{'=' * 60}")
    bar = _score_bar(overall, width=30)
    pct = _color(
        f"{overall:.1%}",
        "green" if overall >= 0.9 else ("yellow" if overall >= 0.7 else "red"),
    )
    print(f"  综合质量评分: {bar}  {pct}")
    print(f"{'=' * 60}")

    # Write report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"data_quality_score_{timestamp}.md"

    lines: list[str] = []
    lines.append("# 数据质量评分卡报告")
    lines.append(f"\n- 生成时间: {timestamp}")
    lines.append(f"- 样本数: {samples}")
    lines.append(f"\n## 综合评分: {overall:.1%}")

    lines.append("\n| 维度 | 权重 | 得分 | 贡献 |")
    lines.append("|------|------|------|------|")
    for key, _ in scorers:
        r = all_results.get(key, {})
        s = r.get("score", 0)
        w = dim_weights[key]
        lines.append(f"| {dim_names[key]} | {w:.0%} | {s:.1%} | {s * w:.1%} |")

    for key, _ in scorers:
        r = all_results.get(key, {})
        lines.append("\n---\n")
        lines.append(f"## {dim_names[key]} (得分: {r.get('score', 0):.1%})")

        if "error" in r:
            lines.append(f"\n⚠️  {r['error']}")
            continue

        if key == "completeness":
            lines.append("\n### 数据表覆盖")
            lines.append("| 表名 | 类型 | 指标 |")
            lines.append("|------|------|------|")
            for tname, tinfo in r.get("tables", {}).items():
                t = tinfo.get("type", "")
                if t == "daily":
                    lines.append(
                        f"| {tname} | daily | {tinfo.get('dates', 0)} 天, {tinfo.get('symbols', 0)} 只股票, {tinfo.get('rows', 0):,} 行 |"
                    )
                elif t == "meta":
                    detail = f"{tinfo.get('rows', 0):,} 行"
                    if "cols" in tinfo:
                        detail += f", {tinfo['cols']} 列"
                    if "partitions" in tinfo:
                        detail += f", {tinfo['partitions']} 个分区"
                    lines.append(f"| {tname} | meta | {detail} |")
                elif t == "quarterly":
                    lines.append(
                        f"| {tname} | quarterly | {tinfo.get('dates', 0)} 个报告期, {tinfo.get('symbols', 0)} 只股票, {tinfo.get('rows', 0):,} 行 |"
                    )

        elif key == "accuracy":
            lines.append(f"\n- 验证样本: {r.get('samples', 0)} 只股票")
            lines.append(f"- 检查项: {r.get('total_checks', 0)}")
            lines.append(f"- 通过: {r.get('total_passed', 0)}")
            lines.append(f"- 数据源: {', '.join(r.get('sources_used', []))}")
            if r.get("note"):
                lines.append(f"\n⚠️  {r['note']}")

        elif key == "freshness":
            lines.append("\n| 表名 | 最新数据 | 距今天数 | 备注 |")
            lines.append("|------|----------|----------|------|")
            for tname, ld in r.get("latest_dates", {}).items():
                days = r.get("days_ago", {}).get(tname, "?")
                note = _KNOWN_STALE.get(tname, "")
                lines.append(f"| {tname} | {ld} | {days} 天 | {note} |")

        elif key == "consistency":
            lines.append(f"\n- 检查项: {r.get('total_checks', 0)}")
            lines.append(f"- 异常跳变 (>20%): {r.get('abnormal_jumps', 0)}")
            lines.append(
                f"- 有数据股票: {r.get('checked_symbols', 0)}/{r.get('checked_symbols', 0) + r.get('no_data_symbols', 0)} 只"
            )
            if r.get("no_data_symbols", 0) > 0:
                lines.append(
                    f"\n⚠️  {r.get('no_data_symbols', 0)} 只股票无本地日线数据，请检查数据下载覆盖范围"
                )

        elif key == "availability":
            lines.append(f"\n- 数据源: {r.get('success', 0)}/{r.get('total', 0)} 可用")
            lines.append(f"- 平均响应时间: {r.get('avg_response_time', 0):.3f}s")
            lines.append("\n| 数据源 | 状态 | 响应时间 |")
            lines.append("|--------|------|----------|")
            for src_name, elapsed in r.get("source_timing", []):
                status = "✅" if elapsed is not None else "❌"
                t = f"{elapsed:.3f}s" if elapsed else "失败"
                lines.append(f"| {src_name} | {status} | {t} |")

    path = Path(str(report_path))
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已保存: {path}")

    return str(path)
