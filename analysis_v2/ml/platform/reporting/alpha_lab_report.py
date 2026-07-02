"""reporting — alpha_lab markdown 报告生成。"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _format_score(s: dict[str, Any]) -> str:
    return f"{s.get('total_score', 0.0):.1f}"


def _format_pct(v: float) -> str:
    return f"{v * 100:.2f}%" if abs(v) < 5 else f"{v:.2f}"


def generate_alpha_lab_report(result: Any, output_path: Path | str) -> Path:
    """生成 alpha_lab run 的 markdown 报告。

    Args:
        result: AlphaLabResult 或类似含 to_dict() 的对象
        output_path: 输出文件路径

    Returns:
        输出文件 Path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = result.to_dict() if hasattr(result, "to_dict") else result
    a_plus = data.get("a_plus_factors", []) or []
    top = data.get("top_factors", []) or []
    all_scores = data.get("all_factor_scores", []) or []
    bt_results = data.get("backtest_results", []) or []
    errors = data.get("errors", []) or []
    ga = data.get("ga_summary", {}) or {}
    cfg = data.get("config", {}) or {}

    lines: list[str] = []
    lines.append("# Alpha Lab Report")
    lines.append("")
    lines.append(f"- **Run ID**: `{data.get('run_id', 'N/A')}`")
    lines.append(f"- **Started**: {data.get('started_at', 'N/A')}")
    lines.append(f"- **Finished**: {data.get('finished_at', 'N/A')}")
    lines.append(f"- **Elapsed**: {data.get('elapsed_seconds', 0.0):.1f}s")
    lines.append(f"- **Output Dir**: `{data.get('output_dir', 'N/A')}`")
    lines.append("")
    lines.append("## Config")
    lines.append("")
    lines.append("| Key | Value |")
    lines.append("| --- | --- |")
    for k in [
        "years",
        "train_years",
        "oos_year",
        "population_size",
        "n_generations",
        "max_depth",
        "top_k",
        "corr_threshold",
        "pools",
    ]:
        if k in cfg:
            lines.append(f"| {k} | {cfg[k]} |")
    lines.append("")
    lines.append("## Pipeline Summary")
    lines.append("")
    lines.append("| Step | Result |")
    lines.append("| --- | --- |")
    lines.append(f"| Candidates evaluated | {data.get('n_candidates_evaluated', 0)} |")
    lines.append(f"| After dedup | {data.get('n_after_dedup', 0)} |")
    lines.append(f"| A+ found | {data.get('n_a_plus', 0)} |")
    lines.append(f"| Registered | {data.get('n_registered', 0)} |")
    if ga:
        lines.append(f"| GA periods | {ga.get('period_names', [])} |")
        lines.append(f"| GA generations | {ga.get('n_generations_run', 0)} |")
        lines.append(f"| GA early stopped | {ga.get('early_stopped', False)} |")
    lines.append("")

    if a_plus:
        lines.append("## A+ Factors")
        lines.append("")
        lines.append("| Name | Expression | Score | Grade | IR (per year) | Pools | AO | HL |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for s in a_plus:
            if s is None:
                continue
            expr = s.get("expression", "")[:60]
            irs = []
            for k, v in (s.get("period_stats") or {}).items():
                irs.append(f"{k}={v.get('ic_ir', 0):.2f}")
            pools = []
            for k, v in (s.get("pool_scores") or {}).items():
                if v.get("passed"):
                    pools.append(k)
            ao_obj = s.get("anti_overfit") or {}
            ao = ao_obj.get("score", 0) if isinstance(ao_obj, dict) else 0
            hl = s.get("ic_half_life", 0)
            lines.append(
                f"| `{s.get('name', '?')}` | `{expr}` | {s.get('total_score', 0):.1f} | {s.get('grade', '?')} | {', '.join(irs)} | {', '.join(pools)} | {ao} | {hl:.1f} |"
            )
        lines.append("")

    if top:
        lines.append("## Top Factors (by total_score)")
        lines.append("")
        lines.append("| Rank | Name | Expression | Score | Grade | IC IR | AO |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for i, s in enumerate(top[:20]):
            if s is None:
                continue
            expr = s.get("expression", "")[:50]
            ao_obj = s.get("anti_overfit") or {}
            ao = ao_obj.get("score", 0) if isinstance(ao_obj, dict) else 0
            lines.append(
                f"| {i + 1} | `{s.get('name', '?')}` | `{expr}` | {s.get('total_score', 0):.1f} | {s.get('grade', '?')} | {s.get('ga_ic_ir', 0):.3f} | {ao} |"
            )
        lines.append("")

    if bt_results:
        lines.append("## Backtest Results (A+ only)")
        lines.append("")
        lines.append("| Name | Total | Annual | Sharpe | MaxDD | WinRate | Trades |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for bt in bt_results:
            lines.append(
                f"| `{bt.get('name', '?')}` | {bt.get('total_return', 0):.3f} | {bt.get('annual_return', 0):.3f} | {bt.get('sharpe_ratio', 0):.2f} | {bt.get('max_drawdown', 0):.3f} | {bt.get('win_rate', 0):.2f} | {bt.get('n_trades', 0)} |"
            )
        lines.append("")

    if errors:
        lines.append("## Errors")
        lines.append("")
        for e in errors:
            lines.append(f"- {e}")
        lines.append("")

    lines.append("---")
    lines.append(f"_Generated by alpha_lab at {datetime.now().isoformat()}_")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report saved to %s", output_path)
    return output_path


__all__ = ["generate_alpha_lab_report"]
