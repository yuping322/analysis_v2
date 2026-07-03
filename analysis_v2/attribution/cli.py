"""attribution CLI — 记录判断/事后验证/生成报告"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from analysis_v2.attribution.judgment_log import JudgmentLog, JudgmentRecord
from analysis_v2.attribution.matrix import AttributionMatrix
from analysis_v2.attribution.reporting import generate_attribution_report
from analysis_v2.core.run_context import has_run_context, get_run_context

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    """注册 attribution CLI 子命令。

    用法:
        analysis-v2 attribution record --input judgments.json
        analysis-v2 attribution verify --start 2024-01-01 --end 2024-12-31 --horizon 60
        analysis-v2 attribution report --start 2024-01-01 --end 2024-12-31 --output /tmp/report
    """
    p = subparsers.add_parser(
        "attribution", help="成败归因：记录判断 / 事后验证 / 生成报告"
    )
    sub = p.add_subparsers(dest="action", required=True)

    # record
    pr = sub.add_parser("record", help="从 JSON 文件批量导入判断")
    pr.add_argument("--input", required=True, help="JSON 文件路径（list of JudgmentRecord dicts）")
    pr.add_argument("--db", default=None, help="DuckDB 路径（默认 config.JUDGMENT_LOG_PATH）")
    pr.set_defaults(handler=_cmd_record)

    # verify
    pv = sub.add_parser("verify", help="计算事后验证结果")
    pv.add_argument("--horizon", type=int, nargs="+", default=[20, 60, 120], help="验证窗口天数")
    pv.add_argument("--db", default=None, help="DuckDB 路径")
    pv.set_defaults(handler=_cmd_verify)

    # report
    prp = sub.add_parser("report", help="生成归因 Markdown 报告")
    prp.add_argument("--start", default=None, help="起始日期")
    prp.add_argument("--end", default=None, help="结束日期")
    prp.add_argument("--output", default=None, help="输出目录（默认 TEMP_EVALUATION_DIR）")
    prp.add_argument("--db", default=None, help="DuckDB 路径")
    prp.set_defaults(handler=_cmd_report)


def _cmd_record(args: argparse.Namespace) -> int:
    """从 JSON 导入判断记录"""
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

    # Summary stats
    themes = {}
    exposures = {}
    dates = set()
    for r in records:
        themes[r.theme] = themes.get(r.theme, 0) + 1
        exposures[r.exposure] = exposures.get(r.exposure, 0) + 1
        dates.add(r.date[:10])

    print()
    print("  ┌─ Judgment Import ─────────────────────────────────────┐")
    print(f"  │  Total: {len(records):3d}  |  Imported: {n_imported:3d}  |  Skipped: {n_skipped:3d}  │")
    print(f"  │  Date range: {min(dates)} ~ {max(dates)}                      │")
    print(f"  │  Exposure: {', '.join(f'{k}={v}' for k, v in sorted(exposures.items()))}             │")
    print(f"  │  Themes ({len(themes)}): {', '.join(sorted(themes, key=themes.get, reverse=True)[:5])}  │")
    if len(themes) > 5:
        print(f"  │    ... and {len(themes)-5} more                    │")
    print("  └────────────────────────────────────────────────────────┘")
    print()
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """计算事后验证"""
    with JudgmentLog(args.db) as log:
        outcomes = log.compute_outcomes(horizon_days=args.horizon)

    if outcomes.empty:
        print()
        print("  ┌─ Outcome Verify ──────────────────────────────────┐")
        print("  │  (no judgments to verify, use attribution record first)  │")
        print("  └────────────────────────────────────────────────────────┘")
        print()
        return 0

    print()
    print("  ┌─ Outcome Verify ─────────────────────────────────────┐")
    print(f"  │  Total outcomes: {len(outcomes):4d}                                    │")
    print(f"  │  Horizons: {', '.join(str(h) for h in args.horizon):50s} │")

    # per-horizon stats
    for h in outcomes["horizon_days"].unique():
        sub = outcomes[outcomes["horizon_days"] == h]
        n = len(sub)
        hit = sub["confirmed"].mean()
        avg_fwd = sub["forward_return"].mean()
        avg_excess = sub["excess_return"].mean()
        n_pos = sub["confirmed"].sum()
        print(f"  │  {h:3d}d: n={n:4d}  hit={hit:.1%}  avg_fwd={avg_fwd:+.2%}  "
              f"avg_excess={avg_excess:+.2%}  │")

    n_judgments = outcomes["judgment_id"].nunique()
    n_positive = (outcomes["forward_return"] > 0).sum()
    print(f"  │  Unique judgments: {n_judgments:4d}                                │")
    print(f"  │  Positive forward returns: {n_positive:4d}/{len(outcomes):<4d} ({n_positive/len(outcomes):.1%})         │")
    print("  └────────────────────────────────────────────────────────┘")
    print()
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    """生成归因报告"""
    date_range = None
    if args.start and args.end:
        date_range = (args.start, args.end)

    output_dir = args.output
    if output_dir is None and has_run_context():
        from analysis_v2.core.config import TEMP_EVALUATION_DIR
        output_dir = str(get_run_context().output_dir(TEMP_EVALUATION_DIR))

    log = JudgmentLog(args.db)
    report_path = generate_attribution_report(
        log=log,
        date_range=date_range,
        output_dir=output_dir,
    )

    # Print inline summary
    try:
        outcomes_df = log.query_df("SELECT horizon_days, forward_return, excess_return, confirmed FROM outcomes")
        judgments_df = log.query_df("SELECT action, theme FROM judgments")
        matrix = log.query_df(
            "SELECT j.action, j.theme, o.confirmed, o.excess_return "
            "FROM judgments j INNER JOIN outcomes o ON j.id = o.judgment_id "
            "WHERE o.horizon_days = 60"
        )
    except Exception:
        matrix = type("Empty", (), {"empty": True})()

    print()
    print("  ┌─ Attribution Report ─────────────────────────────────┐")

    if hasattr(matrix, 'empty') and not matrix.empty:
        n_total = len(matrix)
        predicted = matrix["action"].str.lower() == "buy"
        actual = matrix["confirmed"].astype(bool)
        tp = (predicted & actual).sum()
        fp = (predicted & ~actual).sum()
        tn = (~predicted & ~actual).sum()
        fn = (~predicted & actual).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        accuracy = (tp + tn) / n_total if n_total > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        print(f"  │  Precision: {precision:.3f}   Recall: {recall:.3f}   "
              f"Accuracy: {accuracy:.3f}   F1: {f1:.3f}  │")

        # Failure breakdown using AttributionMatrix.classify_failure
        failures = matrix[~actual & predicted].copy()
        if len(failures) > 0:
            from analysis_v2.attribution.matrix import AttributionMatrix
            failure_types: dict[str, int] = {}
            for _, row in failures.iterrows():
                j_dict = {"confidence": row.get("confidence", 0.5), "action": row.get("action", "buy")}
                o_dict = {"excess_return": row.get("excess_return", 0.0), "max_drawdown": row.get("max_drawdown", 0.0)}
                ftype = AttributionMatrix.classify_failure(j_dict, o_dict)
                failure_types[ftype] = failure_types.get(ftype, 0) + 1
            top_types = sorted(failure_types.items(), key=lambda x: -x[1])[:3]
            parts = " | ".join(f"{t}={n}" for t, n in top_types)
            print(f"  │  Failures: {len(failures):4d} | {parts:48s} │")

    # Top themes
    if not judgments_df.empty:
        from collections import Counter
        top_themes = judgments_df["theme"].value_counts().head(5)
        print(f"  │  Top themes: {', '.join(f'{t}({n})' for t,n in top_themes.items())}  │")

    print(f"  │  Report saved: {report_path}     │")
    print("  └────────────────────────────────────────────────────────┘")
    print()
    return 0
