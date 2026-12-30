"""CLI registration for attribution domain — record/verify/report/ledger.

全部结果缓存到 data_cache/cache/theme/，默认从缓存读取。
使用 --refresh 强制重新计算并覆盖缓存。

缓存键:
  attribution_verify_{market_data_flag}  — verify 结果 (parquet)
  attribution_report_{market_data_flag}  — report 结果 (json)

(合并自原 analysis_v2/attribution/cli.py — 该包不再自带 CLI 入口，
全部 CLI 表面统一在 cli_commands/ 下，见
docs/design/cli_capability_alignment_20260715.md §3.15/§4)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.attribution import (
    AttributionMatrix,
    JudgmentLog,
    JudgmentRecord,
    generate_attribution_report,
)
from analysis_v2.core.run_context import get_run_context, has_run_context
from analysis_v2.core.theme_cache import (
    get_dataframe as _get_cache_df,
)

# ── 缓存基础设施 ──────────────────────────────────────────────────
from analysis_v2.core.theme_cache import (
    get_dict as _get_cache,
)
from analysis_v2.core.theme_cache import (
    invalidate as _invalidate_cache,
)
from analysis_v2.core.theme_cache import (
    set_dataframe as _set_cache_df,
)
from analysis_v2.core.theme_cache import (
    set_dict as _set_cache,
)

logger = logging.getLogger(__name__)

# ── 数据路径常量 ──────────────────────────────────────────────────


def _market_data_tag(market_data: str | None) -> str:
    """从 market_data 路径提取可读缓存标签。"""
    if not market_data:
        return "simulated"
    p = market_data.replace("\\", "/")
    for tag in ["stock_daily", "index_daily", "daily"]:
        if tag in p:
            return tag
    # Fallback: use last meaningful dir
    parts = [x for x in p.split("/") if x and x not in ("*", "?")]
    return parts[-2] if len(parts) >= 2 else parts[-1] if parts else "market"


from analysis_v2.core.config import MARKET_DATA_DIR as _MARKET_DATA_DIR

STOCK_DAILY_GLOB = str(_MARKET_DATA_DIR / "daily" / "stock_daily" / "**" / "*.parquet")
INDEX_DAILY_GLOB = str(_MARKET_DATA_DIR / "daily" / "index_daily" / "**" / "*.parquet")


def register(subparsers: argparse._SubParsersAction) -> None:
    """注册 attribution CLI 子命令。

    用法:
        analysis-v2 attribution record --input judgments.json
        analysis-v2 attribution verify [--refresh] [--market-data] [--horizon ...]
        analysis-v2 attribution report [--refresh] [--start ...] [--end ...]
    """
    p = subparsers.add_parser(
        "attribution", help="成败归因：记录判断 / 事后验证 / 生成报告"
    )
    sub = p.add_subparsers(dest="action", required=True)

    # record
    pr = sub.add_parser("record", help="从 JSON 文件批量导入判断")
    pr.add_argument(
        "--input", required=True, help="JSON 文件路径（list of JudgmentRecord dicts）"
    )
    pr.add_argument(
        "--db", default=None, help="DuckDB 路径（默认 config.JUDGMENT_LOG_PATH）"
    )
    pr.set_defaults(handler=_cmd_record)

    # verify
    pv = sub.add_parser(
        "verify", help="计算事后验证结果（优先读缓存，--refresh 强制重算）"
    )
    pv.add_argument(
        "--horizon", type=int, nargs="+", default=[20, 60, 120], help="验证窗口天数"
    )
    pv.add_argument("--db", default=None, help="DuckDB 路径")
    pv.add_argument(
        "--market-data",
        default=STOCK_DAILY_GLOB,
        help="行情 Parquet glob（默认 stock_daily）",
    )
    pv.add_argument("--refresh", action="store_true", help="强制重新计算并写入缓存")
    pv.set_defaults(handler=_cmd_verify)

    # report
    prp = sub.add_parser(
        "report", help="生成归因 Markdown 报告（优先读缓存，--refresh 强制重算）"
    )
    prp.add_argument("--start", default=None, help="起始日期")
    prp.add_argument("--end", default=None, help="结束日期")
    prp.add_argument(
        "--output", default=None, help="输出目录（默认 TEMP_EVALUATION_DIR）"
    )
    prp.add_argument("--db", default=None, help="DuckDB 路径")
    prp.add_argument(
        "--market-data",
        default=STOCK_DAILY_GLOB,
        help="行情 Parquet glob（默认 stock_daily）",
    )
    prp.add_argument("--refresh", action="store_true", help="强制重新计算并写入缓存")
    prp.set_defaults(handler=_cmd_report)

    # ledger-backfill
    plb = sub.add_parser(
        "ledger-backfill", help="回填信号账本前向收益（无模拟数据，缺行情则跳过）"
    )
    plb.add_argument(
        "--horizons", type=str, default="1,5,20", help="逗号分隔的 horizon 天数"
    )
    plb.add_argument(
        "--db",
        default=None,
        help="信号账本 DuckDB 路径（默认 config.SIGNAL_LEDGER_PATH）",
    )
    plb.set_defaults(handler=_cmd_ledger_backfill)

    # ledger-report
    plr = sub.add_parser(
        "ledger-report", help="信号账本归因周报（按 signal_name 聚合）"
    )
    plr.add_argument("--window", type=int, default=30, help="统计窗口天数")
    plr.add_argument("--db", default=None, help="信号账本 DuckDB 路径")
    plr.add_argument(
        "--out", default=None, help="Markdown 输出路径（默认 TEMP_REPORTS_DIR/ledger/）"
    )
    plr.set_defaults(handler=_cmd_ledger_report)


# ══════════════════════════════════════════════════════════════════
# _cmd_record — 导入判断记录
# ══════════════════════════════════════════════════════════════════
def _cmd_record(args: argparse.Namespace) -> int:
    """从 JSON 导入判断记录 → 失效相关缓存"""
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("File not found: %s", input_path)
        return 1

    with open(input_path) as f:
        data = json.load(f)

    records = [JudgmentRecord(**item) for item in data]
    with JudgmentLog(args.db) as log:
        ids = log.record(records)

    n_imported = len(ids)
    n_skipped = len(records) - n_imported

    # ── 失效相关缓存 ────────────────────────────────────────────
    try:
        _invalidate_cache("attribution_verify")
        _invalidate_cache("attribution_report")
    except Exception:
        pass

    # Summary stats
    themes: dict[str, int] = {}
    exposures: dict[str, int] = {}
    dates: set[str] = set()
    for r in records:
        themes[r.theme] = themes.get(r.theme, 0) + 1
        exposures[r.exposure] = exposures.get(r.exposure, 0) + 1
        dates.add(r.date[:10])

    print()
    print("  ┌─ Judgment Import ─────────────────────────────────────┐")
    print(
        f"  │  Total: {len(records):3d}  |  Imported: {n_imported:3d}  |  Skipped: {n_skipped:3d}  │"
    )
    print(f"  │  Date range: {min(dates)} ~ {max(dates)}                      │")
    print(
        f"  │  Exposure: {', '.join(f'{k}={v}' for k, v in sorted(exposures.items()))}             │"
    )
    print(
        f"  │  Themes ({len(themes)}): {', '.join(sorted(themes, key=themes.get, reverse=True)[:5])}  │"
    )
    if len(themes) > 5:
        print(f"  │    ... and {len(themes) - 5} more                    │")
    print("  │  (cache invalidated: attribution_verify, attribution_report)  │")
    print("  └────────────────────────────────────────────────────────┘")
    print()
    return 0


# ══════════════════════════════════════════════════════════════════
# _cmd_verify — 事后验证（缓存优先）
# ══════════════════════════════════════════════════════════════════
def _cmd_verify(args: argparse.Namespace) -> int:
    """计算事后验证结果 — 默认读缓存，--refresh 重算并写缓存。"""

    cache_stage = f"attribution_verify_{_market_data_tag(args.market_data) if args.market_data else 'default'}"

    if not args.refresh:
        # Try parquet cache first
        cached_df = _get_cache_df(cache_stage)
        if cached_df is not None and not cached_df.empty:
            _display_verify(cached_df, args.horizon)
            print(f"  │  (read from cache: {cache_stage}){' ' * 34}│")
            print("  └────────────────────────────────────────────────────────┘")
            print()
            return 0

    # ── Compute outcomes ─────────────────────────────────────────
    with JudgmentLog(args.db) as log:
        outcomes = log.compute_outcomes(
            horizon_days=args.horizon,
            market_data_glob=args.market_data,
        )

    # ── Write to cache ──────────────────────────────────────────
    if not outcomes.empty:
        _set_cache_df(cache_stage, outcomes)

    # ── Display ─────────────────────────────────────────────────
    _display_verify(outcomes, args.horizon)
    if not outcomes.empty:
        print(f"  │  (cached as {cache_stage}){' ' * 39}│")
    print("  └────────────────────────────────────────────────────────┘")
    print()
    return 0


def _display_verify(outcomes, horizons):
    """Render verify results in a formatted box."""
    if outcomes.empty:
        print()
        print("  ┌─ Outcome Verify ──────────────────────────────────┐")
        print("  │  (no judgments to verify, use attribution record first)  │")
        print("  └────────────────────────────────────────────────────────┘")
        print()
        return

    print()
    print("  ┌─ Outcome Verify ─────────────────────────────────────┐")
    print(
        f"  │  Total outcomes: {len(outcomes):4d}                                    │"
    )
    print(f"  │  Horizons: {', '.join(str(h) for h in horizons):50s} │")
    print(f"  │  {'─' * 54}  │")

    # per-horizon stats
    for h in outcomes["horizon_days"].unique():
        sub = outcomes[outcomes["horizon_days"] == h]
        n = len(sub)
        hit = sub["confirmed"].mean()
        avg_fwd = sub["forward_return"].mean()
        avg_excess = sub["excess_return"].mean()
        avg_bench = sub["benchmark_return"].mean()
        print(
            f"  │  {h:3d}d: n={n:4d}  hit={hit:.1%}  avg_fwd={avg_fwd:+.2%}  "
            f"avg_excess={avg_excess:+.2%}  avg_bench={avg_bench:+.2%}  │"
        )

    print(f"  │  {'─' * 54}  │")
    n_judgments = outcomes["judgment_id"].nunique()
    n_positive = int((outcomes["forward_return"] > 0).sum())
    pct_positive = n_positive / max(len(outcomes), 1) * 100
    n_excess_positive = int((outcomes["excess_return"] > 0).sum())
    print(f"  │  Unique judgments: {n_judgments:4d}                                │")
    print(
        f"  │  Positive fwd returns: {n_positive:4d}/{len(outcomes):<4d} ({pct_positive:.1f}%)         │"
    )
    print(
        f"  │  Positive excess ret:  {n_excess_positive:4d}/{len(outcomes):<4d}                  │"
    )


# ══════════════════════════════════════════════════════════════════
# _cmd_report — 生成归因报告（缓存优先）
# ══════════════════════════════════════════════════════════════════
def _cmd_report(args: argparse.Namespace) -> int:
    """生成归因报告 — 默认读缓存，--refresh 重算并写缓存。"""

    date_range = None
    if args.start and args.end:
        date_range = (args.start, args.end)

    cache_stage = f"attribution_report_{_market_data_tag(args.market_data) if args.market_data else 'default'}"

    output_dir = args.output
    if output_dir is None and has_run_context():
        from analysis_v2.core.config import TEMP_EVALUATION_DIR

        output_dir = str(get_run_context().output_dir(TEMP_EVALUATION_DIR))

    # ── Default: try cache ─────────────────────────────────────
    if not args.refresh:
        cached = _get_cache(cache_stage)
        if cached is not None:
            _display_report_from_cache(cached)
            return 0

    # ── Compute report ─────────────────────────────────────────
    log = JudgmentLog(args.db)
    report_path = generate_attribution_report(
        log=log,
        date_range=date_range,
        output_dir=output_dir,
    )

    # ── Build report summary for cache and display ─────────────
    try:
        outcomes_df = log.query_df(
            "SELECT horizon_days, forward_return, excess_return, "
            "benchmark_return, confirmed FROM outcomes"
        )
    except Exception:
        outcomes_df = pd.DataFrame()

    try:
        # Select ALL columns needed for classify_failure
        matrix_df = log.query_df(
            "SELECT j.action, j.theme, j.confidence, j.confirmation_score, "
            "j.causal_chain, o.confirmed, o.excess_return, o.max_drawdown, "
            "o.forward_return, o.benchmark_return "
            "FROM judgments j INNER JOIN outcomes o ON j.id = o.judgment_id "
            "WHERE o.horizon_days = 60"
        )
    except Exception:
        matrix_df = pd.DataFrame()

    # Build report summary dict for caching
    report_data = _build_report_summary(matrix_df, outcomes_df, report_path)
    _set_cache(cache_stage, report_data)

    # ── Display ────────────────────────────────────────────────
    _display_report(matrix_df, outcomes_df, report_path, cache_stage)
    print()
    return 0


def _build_report_summary(matrix_df, outcomes_df, report_path):
    """Build report summary dict for caching."""
    judgments_n = len(matrix_df) if not matrix_df.empty else 0
    outcomes_n = len(outcomes_df) if not outcomes_df.empty else 0

    summary = {
        "n_judgments": judgments_n,
        "n_outcomes": outcomes_n,
        "report_path": str(report_path),
    }

    if not matrix_df.empty:
        predicted = matrix_df["action"].str.lower() == "buy"
        actual = matrix_df["confirmed"].astype(bool)
        tp = int((predicted & actual).sum())
        fp = int((predicted & ~actual).sum())
        tn = int((~predicted & ~actual).sum())
        fn = int((~predicted & actual).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        # Failure classification
        failures = matrix_df[~actual & predicted].copy()
        failure_types: dict[str, int] = {}
        if len(failures) > 0:
            thresholds = AttributionMatrix.compute_quantile_thresholds(matrix_df)
            for _, row in failures.iterrows():
                j_dict = {
                    "confidence": row.get("confidence", 0.5),
                    "confirmation_score": row.get("confirmation_score", 0.0),
                    "causal_chain": row.get("causal_chain", ""),
                    "action": row.get("action", "hold"),
                }
                o_dict = {
                    "excess_return": row.get("excess_return", 0.0),
                    "max_drawdown": row.get("max_drawdown", 0.0),
                }
                ftype = AttributionMatrix.classify_failure(j_dict, o_dict, thresholds)
                failure_types[ftype] = failure_types.get(ftype, 0) + 1

        summary.update(
            {
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "accuracy": accuracy,
                "f1": f1,
                "failure_types": failure_types,
            }
        )

    return summary


def _display_report(matrix_df, outcomes_df, report_path, cache_stage=""):
    """Render report summary in a formatted box."""
    print()
    print("  ┌─ Attribution Report ─────────────────────────────────┐")

    if hasattr(matrix_df, "empty") and not matrix_df.empty:
        predicted = matrix_df["action"].str.lower() == "buy"
        actual = matrix_df["confirmed"].astype(bool)
        tp = int((predicted & actual).sum())
        fp = int((predicted & ~actual).sum())
        tn = int((~predicted & ~actual).sum())
        fn = int((~predicted & actual).sum())
        n_total = tp + fp + tn + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        accuracy = (tp + tn) / n_total if n_total > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        print(
            f"  │  Precision: {precision:.3f}   Recall: {recall:.3f}   "
            f"Accuracy: {accuracy:.3f}   F1: {f1:.3f}  │"
        )
        print(
            f"  │  TP={tp:3d}  FP={fp:3d}  TN={tn:3d}  FN={fn:3d}    "
            f"(n={n_total})                   │"
        )

        # Failure breakdown
        failures = matrix_df[~actual & predicted].copy()
        if len(failures) > 0:
            thresholds = AttributionMatrix.compute_quantile_thresholds(matrix_df)
            failure_types: dict[str, int] = {}
            for _, row in failures.iterrows():
                j_dict = {
                    "confidence": row.get("confidence", 0.5),
                    "confirmation_score": row.get("confirmation_score", 0.0),
                    "causal_chain": row.get("causal_chain", ""),
                    "action": row.get("action", "hold"),
                }
                o_dict = {
                    "excess_return": row.get("excess_return", 0.0),
                    "max_drawdown": row.get("max_drawdown", 0.0),
                }
                ftype = AttributionMatrix.classify_failure(j_dict, o_dict, thresholds)
                failure_types[ftype] = failure_types.get(ftype, 0) + 1
            print(f"  │  {'─' * 54}  │")
            total_fp = max(sum(failure_types.values()), 1)
            for ftype, count in sorted(failure_types.items(), key=lambda x: -x[1])[:5]:
                print(
                    f"  │  FP-{ftype:12s}: {count:>3d} ({count / total_fp * 100:>5.1f}%)"
                    f"{' ' * (32 - len(ftype))}│"
                )

    # Top themes (from matrix_df which has the JOIN with theme)
    if not matrix_df.empty and "theme" in matrix_df.columns:
        top_themes = matrix_df["theme"].value_counts().head(5)
        print(f"  │  {'─' * 54}  │")
        print(
            f"  │  Top themes: {', '.join(f'{t}({n})' for t, n in top_themes.items()):48s} │"
        )

    print(f"  │  Report saved: {report_path}     │")
    if cache_stage:
        print(f"  │  (cached as {cache_stage}){' ' * (37 - len(cache_stage))}│")
    print("  └────────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════════
# _cmd_ledger_backfill / _cmd_ledger_report — 信号账本
# ══════════════════════════════════════════════════════════════════
def _cmd_ledger_backfill(args: argparse.Namespace) -> int:
    from analysis_v2.attribution import SignalLedger

    horizons = [int(h) for h in str(args.horizons).split(",") if h.strip()]
    with SignalLedger(args.db) as ledger:
        result = ledger.backfill(horizons=horizons)
        pending = ledger.pending_summary(horizons)

    print()
    print("  ┌─ Ledger Backfill ─────────────────────────────────────┐")
    print(
        f"  │  Filled: {result['filled']:4d}   Skipped (no price data): {result['skipped']:4d}         │"
    )
    print(f"  │  {'─' * 54}  │")
    for _, row in pending.iterrows():
        print(
            f"  │  h={int(row['horizon_days']):3d}d  still pending: {int(row['n_pending']):4d}                        │"
        )
    print("  └────────────────────────────────────────────────────────┘")
    print()
    return 0


def _cmd_ledger_report(args: argparse.Namespace) -> int:
    from analysis_v2.attribution import SignalLedger
    from analysis_v2.core.config import TEMP_REPORTS_DIR

    with SignalLedger(args.db) as ledger:
        report_df = ledger.report(window_days=args.window)

    print()
    print("  ┌─ Signal Ledger Report ────────────────────────────────┐")
    print(f"  │  Window: last {args.window} days                                     │")
    if report_df.empty:
        print("  │  (no triggers in window)                                │")
    else:
        for _, r in report_df.iterrows():
            print(
                f"  │  {r['signal_name'][:28]:28s} n={int(r['n_triggers']):4d} "
                f"filled={int(r['n_filled']):4d} "
                f"excess20d={_fmt_pct(r.get('avg_excess_20d'))} "
                f"hit20d={_fmt_pct(r.get('hit_rate_20d'))}  │"
            )
    print("  └────────────────────────────────────────────────────────┘")
    print()

    out_path = args.out
    if out_path is None:
        out_dir = Path(TEMP_REPORTS_DIR) / "ledger"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / f"{pd.Timestamp.now().strftime('%Y-%m-%d')}.md")

    lines = [
        f"# 信号账本归因周报 — 最近 {args.window} 天\n",
        f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
    ]
    if report_df.empty:
        lines.append("\n(窗口内无触发记录)\n")
    else:
        lines.append(
            "\n| signal_name | source | n_triggers | n_filled | avg_excess_5d | "
            "avg_excess_20d | hit_rate_20d | fallback_ratio |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|\n"
        )
        for _, r in report_df.iterrows():
            lines.append(
                f"| {r['signal_name']} | {r['source']} | {int(r['n_triggers'])} | "
                f"{int(r['n_filled'])} | {_fmt_pct(r.get('avg_excess_5d'))} | "
                f"{_fmt_pct(r.get('avg_excess_20d'))} | {_fmt_pct(r.get('hit_rate_20d'))} | "
                f"{_fmt_pct(r.get('fallback_ratio'))} |\n"
            )
    Path(out_path).write_text("".join(lines), encoding="utf-8")
    print(f"  Markdown 报告已写入: {out_path}")
    return 0


def _fmt_pct(v) -> str:
    if v is None or pd.isna(v):
        return "N/A"
    return f"{v:+.2%}"


def _display_report_from_cache(cached):
    """Render report summary from cached data."""
    print()
    print("  ┌─ Attribution Report ─────────────────────────────────┐")
    print(
        f"  │  Precision: {cached.get('precision', 0):.3f}   "
        f"Recall: {cached.get('recall', 0):.3f}   "
        f"Accuracy: {cached.get('accuracy', 0):.3f}   "
        f"F1: {cached.get('f1', 0):.3f}  │"
    )
    print(
        f"  │  TP={cached.get('tp', 0):3d}  FP={cached.get('fp', 0):3d}  "
        f"TN={cached.get('tn', 0):3d}  FN={cached.get('fn', 0):3d}    "
        f"(n={cached.get('n_judgments', 0)})                   │"
    )
    ft = cached.get("failure_types", {})
    if ft:
        print(f"  │  {'─' * 54}  │")
        total_fp = max(sum(ft.values()), 1)
        for ftype, count in sorted(ft.items(), key=lambda x: -x[1])[:5]:
            print(
                f"  │  FP-{ftype:12s}: {count:>3d} ({count / total_fp * 100:>5.1f}%)"
                f"{' ' * (32 - len(ftype))}│"
            )
    print(f"  │  Report saved: {cached.get('report_path', 'N/A')}     │")
    print("  │  (from cache)                             │")
    print("  └────────────────────────────────────────────────────────┘")
    print()
