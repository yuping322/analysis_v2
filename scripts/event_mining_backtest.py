"""Event-Driven Decision Rules Backtest — P2.

在历史日期范围内跑 R01-R10 规则, 统计各规则 hit_rate。

用法:
  uv run python3 scripts/event_mining_backtest.py \\
      --start 2026-06-01 --end 2026-07-08 \\
      --symbols 600519.SH,000858.SZ,300750.SZ,000001.SZ,002415.SZ \\
      [--out-dir DIR]

输出 (data_cache/temp/event_mining/backtest_<ts>/):
  - result.json   结构化 hit_rate 统计
  - report.md     人类可读报告
  - manifest.json run 元数据
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.signals import ALL_RULE_SIGNAL_NAMES
from analysis_v2.timing_engine.orchestrator import SignalOrchestrator

logger = logging.getLogger(__name__)


def _trading_dates(start: str, end: str) -> list[str]:
    """生成 start~end 之间的交易日 (跳周末)。"""
    sd = datetime.strptime(start, "%Y-%m-%d")
    ed = datetime.strptime(end, "%Y-%m-%d")
    dates: list[str] = []
    cur = sd
    while cur <= ed:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return dates


def run_backtest(
    symbols: list[str],
    dates: list[str],
) -> dict[str, Any]:
    """跑所有 R01-R10 规则, 统计各规则触发次数 + hit_rate。

    Returns:
        {
            "per_rule": {rule_name: {triggers, total_evals, hit_rate, by_date: {...}}},
            "per_date": {date: {total_triggers, by_rule: {...}}},
            "per_symbol": {symbol: {total_triggers, by_rule: {...}}},
            "grand_total": int,
        }
    """
    try:
        from analysis_v2.data import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            logger.error("No data source available — run `analysis-v2 data sync` first")
            return {}
    except Exception as e:
        logger.error("Failed to get data source: %s", e)
        return {}

    orchestrator = SignalOrchestrator(
        signal_names=list(ALL_RULE_SIGNAL_NAMES), data_source=ds
    )

    total_evals = len(symbols) * len(dates)

    per_rule: dict[str, dict[str, Any]] = {
        name: {
            "triggers": 0,
            "total_evals": total_evals,
            "hit_rate": 0.0,
            "by_date": defaultdict(int),
            "by_symbol": defaultdict(int),
            "actions": defaultdict(int),
        }
        for name in ALL_RULE_SIGNAL_NAMES
    }
    per_date: dict[str, dict[str, Any]] = {}
    per_symbol: dict[str, dict[str, Any]] = {}
    grand_total = 0

    for date_str in dates:
        date_triggers: dict[str, int] = defaultdict(int)
        logger.info("Backtesting date %s ...", date_str)

        # 市场级规则用 "__market__" symbol
        market_symbols = [*symbols, "__market__"]
        results = orchestrator.detect_all(market_symbols, end_date=date_str)

        for sym, sig_results in results.items():
            for sr in sig_results:
                rule_id = sr.metadata.get("rule_id", "?")
                action = sr.metadata.get("action", "?")
                rule_name = f"rule_{rule_id.lower()}"

                if rule_name in per_rule:
                    per_rule[rule_name]["triggers"] += 1
                    per_rule[rule_name]["by_date"][date_str] += 1
                    per_rule[rule_name]["by_symbol"][sym] += 1
                    per_rule[rule_name]["actions"][action] += 1

                date_triggers[rule_name] += 1
                per_symbol.setdefault(
                    sym, {"total_triggers": 0, "by_rule": defaultdict(int)}
                )
                per_symbol[sym]["total_triggers"] += 1
                per_symbol[sym]["by_rule"][rule_name] += 1
                grand_total += 1

        per_date[date_str] = {
            "total_triggers": sum(date_triggers.values()),
            "by_rule": dict(date_triggers),
        }

    # 计算 hit_rate
    for name in ALL_RULE_SIGNAL_NAMES:
        r = per_rule[name]
        r["hit_rate"] = round(r["triggers"] / total_evals, 6) if total_evals else 0.0
        r["by_date"] = dict(r["by_date"])
        r["by_symbol"] = dict(r["by_symbol"])
        r["actions"] = dict(r["actions"])

    # 序列化 per_symbol
    per_symbol_ser = {
        sym: {"total_triggers": v["total_triggers"], "by_rule": dict(v["by_rule"])}
        for sym, v in per_symbol.items()
    }

    return {
        "per_rule": per_rule,
        "per_date": per_date,
        "per_symbol": per_symbol_ser,
        "grand_total": grand_total,
        "total_evals": total_evals,
        "n_symbols": len(symbols),
        "n_dates": len(dates),
    }


def write_result_json(out_dir: Path, stats: dict, _duration_s: float) -> None:
    result = {
        "summary": {
            "grand_total_triggers": stats["grand_total"],
            "total_evals": stats["total_evals"],
            "overall_hit_rate": round(stats["grand_total"] / stats["total_evals"], 6)
            if stats["total_evals"]
            else 0.0,
            "n_symbols": stats["n_symbols"],
            "n_dates": stats["n_dates"],
        },
        "per_rule": stats["per_rule"],
        "per_date": stats["per_date"],
        "per_symbol": stats["per_symbol"],
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def write_report_md(
    out_dir: Path, stats: dict, duration_s: float, params: dict
) -> None:
    lines: list[str] = []
    lines.append("# Event-Driven Decision Rules Backtest Report")
    lines.append("")
    lines.append(f"> Generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"> Duration: {duration_s:.2f}s")
    lines.append(
        f"> Date range: {params['start']} ~ {params['end']} ({stats['n_dates']} trading days)"
    )
    lines.append(f"> Symbols: {stats['n_symbols']}")
    lines.append(f"> Total evaluations: {stats['total_evals']} (symbols × dates)")
    lines.append("")

    # Per-rule hit_rate table
    lines.append("## Per-Rule Hit Rate")
    lines.append("")
    lines.append("| Rule | Triggers | Hit Rate | Top Action |")
    lines.append("|---|---:|---:|---|")
    for name in ALL_RULE_SIGNAL_NAMES:
        r = stats["per_rule"][name]
        rule_id = name.split("_")[1].upper()
        top_action = (
            max(r["actions"].items(), key=lambda x: x[1])[0] if r["actions"] else "—"
        )
        lines.append(
            f"| {rule_id} ({name}) | {r['triggers']} | {r['hit_rate']:.4%} | {top_action} |"
        )
    lines.append("")

    # Per-date summary
    lines.append("## Daily Trigger Count")
    lines.append("")
    lines.append("| Date | Total Triggers |")
    lines.append("|---|---:|")
    for date_str, d in sorted(stats["per_date"].items()):
        lines.append(f"| {date_str} | {d['total_triggers']} |")
    lines.append("")

    # Per-symbol summary
    lines.append("## Per-Symbol Trigger Count")
    lines.append("")
    lines.append("| Symbol | Total Triggers | Top Rule |")
    lines.append("|---|---:|---|")
    for sym, s in sorted(
        stats["per_symbol"].items(), key=lambda x: -x[1]["total_triggers"]
    ):
        top_rule = (
            max(s["by_rule"].items(), key=lambda x: x[1])[0] if s["by_rule"] else "—"
        )
        lines.append(f"| {sym} | {s['total_triggers']} | {top_rule} |")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", out_dir / "report.md")


def write_manifest(out_dir: Path, duration_s: float, params: dict) -> None:
    git_sha = "unknown"
    try:
        git_sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=Path(__file__).resolve().parent.parent,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        pass

    manifest = {
        "run_id": out_dir.name,
        "command": "scripts/event_mining_backtest.py",
        "params": params,
        "duration_seconds": round(duration_s, 3),
        "exit_code": 0,
        "git_sha": git_sha,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Event-driven decision rules backtest (P2)"
    )
    parser.add_argument(
        "--start", type=str, default="2026-06-01", help="开始日期 (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end", type=str, default="2026-07-08", help="结束日期 (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="600519.SH,000858.SZ,300750.SZ,000001.SZ,002415.SZ,601318.SH,600036.SH",
        help="逗号分隔的股票代码",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="输出目录, 默认 data_cache/temp/event_mining/backtest_<ts>/",
    )
    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    dates = _trading_dates(args.start, args.end)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(f"data_cache/temp/event_mining/backtest_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[backtest] output -> {out_dir.absolute()}")
    print(f"[backtest] symbols: {len(symbols)} ({symbols})")
    print(f"[backtest] dates: {len(dates)} ({args.start} ~ {args.end})")
    print(f"[backtest] rules: {len(ALL_RULE_SIGNAL_NAMES)} (R01-R10)")

    t0 = time.time()
    stats = run_backtest(symbols, dates)
    duration_s = time.time() - t0

    if not stats:
        print("[backtest] ✗ no data source available, aborting")
        return 1

    print(f"\n[backtest] {stats['grand_total']} triggers in {duration_s:.2f}s")
    print(
        f"[backtest] overall hit_rate: {stats['grand_total']}/{stats['total_evals']} "
        f"= {stats['grand_total'] / stats['total_evals']:.4%}"
        if stats["total_evals"]
        else "N/A"
    )

    print("\n[backtest] Per-rule hit_rate:")
    for name in ALL_RULE_SIGNAL_NAMES:
        r = stats["per_rule"][name]
        rule_id = name.split("_")[1].upper()
        print(f"  {rule_id}  triggers={r['triggers']:4d}  hit_rate={r['hit_rate']:.4%}")

    params = {"start": args.start, "end": args.end, "symbols": symbols}
    write_result_json(out_dir, stats, duration_s)
    write_report_md(out_dir, stats, duration_s, params)
    write_manifest(out_dir, duration_s, params)

    print(f"\n[backtest] ✓ done -> {out_dir.absolute()}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    sys.exit(main())
