#!/usr/bin/env python3
"""主题验证参数网格 — 多日期 × 多限值 组合回测

Usage:
    uv run python3 scripts/theme_param_grid.py

Effect:
    - 用 (judgment_date, limit) 的每个组合运行完整验证管线
    - 收集 Precision/Recall/F1/失败归因 到比较表
    - 保存到 data_cache/temp/theme/param_grid/
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.attribution.judgment_log import JudgmentLog
from analysis_v2.cli_commands.theme import (
    _stage_attribution,
    _stage_event_study,
    _stage_market_data,
    _stage_synergy,
    _stage_theme_config,
)

# ── Parameter Grid ──────────────────────────────────────────────
DATES = [
    "2024-12-29",  # 上年度末
    "2025-01-01",  # 年初
    "2025-03-30",  # Q1 末
    "2025-06-29",  # H1 末
    "2025-09-28",  # Q3 末
]

LIMITS = [100, 200, 500, 1000]

OUTPUT_DIR = Path("data_cache/temp/theme/param_grid")


# ── Combinatorial Run ───────────────────────────────────────────
def run_grid() -> list[dict]:
    results = []

    for date in DATES:
        for limit in LIMITS:
            start = time.time()
            label = f"{date} limit={limit}"

            # 1. Clear DB for a clean run
            log = JudgmentLog()
            log._conn.execute("DELETE FROM judgments")
            log._conn.execute("DELETE FROM outcomes")

            # 2. Run stages (stages 1-4 are informational, 5 is where we get metrics)
            _stage_theme_config()
            _stage_market_data()
            _stage_synergy()
            _stage_event_study()

            # 3. Stage 5: Attribution with our params
            attr = _stage_attribution(judgment_date=date, limit=limit)
            elapsed = time.time() - start

            # 4. Extract results
            n_j = attr.get("n_judgments", 0) or 0
            prec = attr.get("precision", 0) or 0.0
            rec = attr.get("recall", 0) or 0.0
            f1 = attr.get("f1", 0) or 0.0
            acc = attr.get("accuracy", 0) or 0.0

            # 5. Failure classification
            failure = attr.get("failure_classification", {}) or {}
            fail_breakdown = failure.get("breakdown", {}) or {}
            fail_total = failure.get("n_total", 0) or 0

            # 6. Compute outcomes from DB
            try:
                outcomes_df = log.query_df(
                    "SELECT COUNT(*) as cnt, AVG(excess_return) as avg_exc, "
                    "SUM(CASE WHEN confirmed=1 THEN 1 ELSE 0 END) as n_confirmed "
                    "FROM outcomes WHERE horizon_days=60"
                )
                n_outcomes = (
                    int(outcomes_df.iloc[0]["cnt"]) if not outcomes_df.empty else 0
                )
                avg_excess = (
                    float(outcomes_df.iloc[0]["avg_exc"])
                    if not outcomes_df.empty
                    else 0.0
                )
                n_confirmed = (
                    int(outcomes_df.iloc[0]["n_confirmed"])
                    if not outcomes_df.empty
                    else 0
                )
            except Exception:
                n_outcomes = 0
                avg_excess = 0.0
                n_confirmed = 0

            row = {
                "date": date,
                "limit": limit,
                "n_judgments": n_j,
                "n_outcomes": n_outcomes,
                "n_confirmed": n_confirmed,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "accuracy": round(acc, 4),
                "avg_excess_return": round(avg_excess, 4),
                "fail_total": fail_total,
                "fail_breakdown": fail_breakdown,
                "elapsed_s": round(elapsed, 1),
            }
            results.append(row)

            # 7. Print progress
            hit_rate = n_confirmed / n_outcomes * 100 if n_outcomes else 0.0
            print(
                f"  [{label:36s}] J={n_j:4d}  Prec={prec:.3f}  Rec={rec:.3f}  "
                f"F1={f1:.3f}  Hit={hit_rate:.0f}%  {elapsed:.0f}s"
            )

    return results


# ── Save + Print Table ──────────────────────────────────────────
def save_results(results: list[dict]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = []
    report.append("# 主题验证参数网格 — 回测结果\n")
    report.append(f"**运行时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    report.append("\n## 参数组合\n\n")
    report.append(f"- 日期: {', '.join(DATES)}\n")
    report.append(f"- 限值: {', '.join(str(l) for l in LIMITS)}\n")
    report.append("\n## 对比表\n\n")

    # Headers
    report.append(
        "| Date | Limit | J | Prec | Rec | F1 | Acc | Hit% | AvgEx | Fail | Time |\n"
    )
    report.append(
        "|------|-------|---|------|-----|-----|------|------|-------|------|------|\n"
    )

    for r in results:
        n_j = r["n_judgments"]
        n_conf = r["n_confirmed"]
        n_out = r["n_outcomes"]
        hit_pct = n_conf / n_out * 100 if n_out else 0.0
        fail_str = f"{r['fail_total']}F"
        report.append(
            f"| {r['date']} | {r['limit']:5d} | {n_j:3d} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
            f"{r['accuracy']:.3f} | {hit_pct:.0f}% | {r['avg_excess_return']:.1%} | "
            f"{fail_str:>4s} | {r['elapsed_s']:.0f}s |\n"
        )

    report.append("\n## Failure Breakdown\n\n")
    for r in results:
        if r["fail_breakdown"]:
            report.append(
                f"- **{r['date']} limit={r['limit']}** ({r['fail_total']} FP): "
            )
            parts = [f"{k}={v}" for k, v in sorted(r["fail_breakdown"].items())]
            report.append(", ".join(parts) + "\n")

    report.append("\n## 最优参数\n\n")
    best_f1 = max(results, key=lambda r: r["f1"])
    best_prec = max(results, key=lambda r: r["precision"])
    report.append(
        f"- 最佳 F1: **{best_f1['date']} limit={best_f1['limit']}** → F1={best_f1['f1']:.3f}\n"
    )
    report.append(
        f"- 最佳 Precision: **{best_prec['date']} limit={best_prec['limit']}** → Prec={best_prec['precision']:.3f}\n"
    )

    # Find best by date
    by_date = {}
    for r in results:
        by_date.setdefault(r["date"], []).append(r)
    report.append("\n### 各日期最佳\n\n")
    report.append("| Date | Best Limit | F1 | Prec | Rec |\n")
    report.append("|------|-----------|----|------|-----|\n")
    for date, rows in sorted(by_date.items()):
        best = max(rows, key=lambda r: r["f1"])
        report.append(
            f"| {date} | {best['limit']} | {best['f1']:.3f} | {best['precision']:.3f} | {best['recall']:.3f} |\n"
        )

    report_text = "".join(report)

    # Save report
    report_path = (
        OUTPUT_DIR / f"param_grid_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    )
    report_path.write_text(report_text)

    # Save raw JSON
    json_path = OUTPUT_DIR / "results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n📁 Report: {report_path}")
    print(f"📁 JSON:   {json_path}")

    return report_path


# ── Main ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  主题验证参数网格 — 回测                                ║")
    print(
        f"║  {len(DATES)} dates × {len(LIMITS)} limits = {len(DATES) * len(LIMITS)} combos          ║"
    )
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    results = run_grid()
    report_path = save_results(results)

    print()
    print(f"✅ 完成。{len(results)} 个参数组合已保存。")
