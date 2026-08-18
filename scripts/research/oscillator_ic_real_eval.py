"""28 oscillator 类因子的真实 IC 评估 - 取代 Sharpe 回测 (失真).

目的:
  docs/research/factor_backtest_diagnostic_20260730.md 显示 168 次回测 0/168 正 Sharpe.
  Sharpe 受 daily rebalance / 行业中性化 / 交易成本等系统性噪声影响, win_rate 50%
  但 Sharpe 仍负. IC/IR/cov 直接测信号质量, 不依赖回测引擎, 是判这些因子真退役
  还是仅 Sharpe 假阴性的金标准.

输出:
  data_cache/temp/evaluation/oscillator_ic_real_<run_id>/
    - result.json     结构化指标 (机器读)
    - report.md       Markdown 报告 (人读)
    - manifest.json   run 元数据

用法:
  uv run python3 scripts/research/oscillator_ic_real_eval.py
  uv run python3 scripts/research/oscillator_ic_real_eval.py --start 2024-01-01 --end 2026-07-31

判定:
  - rank_ic_mean < -0.02 & abs(IR) > 0.5 -> 真退役 (信号负)
  - abs(rank_ic_mean) < 0.02 -> 弱信号, 也退役
  - 其他 -> 保留 (需进一步研究)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core import FactorCache
from analysis_v2.core.oscillator_set import OSCILLATOR_FACTOR_NAMES
from analysis_v2.evaluation.statistics.facade import FactorEval


def _get_factor_panel(name, start, end):
    """从 FactorCache 取因子面板, 容错 None."""
    try:
        cache = FactorCache()
        panel = cache.get(name, start, end)
    except Exception as exc:
        print(f"[WARN] {name}: load failed - {exc}")
        return None
    if panel is None or panel.empty:
        return None
    return panel


def _get_returns_panel(start, end):
    """取次日收益面板 (用 close 计算, 对齐 IC 评估标准)."""
    try:
        cache = FactorCache()
        ohlcv = cache.load_market_panel(start, end)
        close = ohlcv.get("close")
    except Exception as exc:
        print(f"[WARN] returns panel load failed - {exc}")
        return None
    if close is None or close.empty:
        return None
    return close.pct_change().shift(-1)


def evaluate_one(name, eval_engine, factor_panel, returns_panel):
    """跑单个因子的 IC + IR + 显著性."""
    try:
        ic_series = eval_engine.ic(factor_panel, returns_panel)
    except Exception as exc:
        return {"name": name, "decision": "skip", "reason": f"eval failed: {exc}"}
    if ic_series is None or ic_series.empty:
        return {"name": name, "decision": "skip", "reason": "empty ic_series"}

    summary = eval_engine.ic_summary(ic_series)
    rank_ic_mean = float(summary.get("mean_ic", np.nan))
    ir = float(summary.get("ir", np.nan))
    t_stat = float(summary.get("t_stat", np.nan))
    p_value = float(summary.get("p_value", np.nan))
    # ic_summary() 不返回 coverage / n_obs。coverage 须从 factor_panel 直接算
    # (与 FactorEval.quality() 同算法), n_obs 对应 ic_summary['n_days']。
    n_obs = int(summary.get("n_days", 0))
    if factor_panel is not None and not factor_panel.empty:
        total_cells = factor_panel.size
        non_nan = int(factor_panel.notna().sum().sum())
        coverage = round(non_nan / max(total_cells, 1), 4)
    else:
        coverage = float("nan")

    if rank_ic_mean < -0.02 and abs(ir) > 0.5:
        decision = "deprecated"
    elif abs(rank_ic_mean) < 0.02:
        decision = "deprecated"
    else:
        decision = "keep"

    return {
        "name": name,
        "rank_ic_mean": rank_ic_mean,
        "ir": ir,
        "t_stat": t_stat,
        "p_value": p_value,
        "n_obs": n_obs,
        "coverage": coverage,
        "decision": decision,
    }


def _format_value(v):
    if isinstance(v, float):
        if "rank_ic" in str(v):
            return f"{v:.4f}"
        return f"{v:.3f}"
    return str(v)


def _build_report_md(results, start, end):
    n_dep = sum(1 for r in results if r.get("decision") == "deprecated")
    n_keep = sum(1 for r in results if r.get("decision") == "keep")
    n_skip = sum(1 for r in results if r.get("decision") == "skip")
    md = [
        f"# Oscillator IC 真实评估 ({start} ~ {end})",
        "",
        "## 汇总",
        f"- 总数: {len(results)}",
        f"- **deprecated (建议退役)**: {n_dep}",
        f"- keep (保留): {n_keep}",
        f"- skip (无数据): {n_skip}",
        "",
        "## 评估结果",
        "| factor | rank_ic_mean | IR | t_stat | p_value | coverage | decision |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        row = [
            r.get("name", "?"),
            _format_value(r.get("rank_ic_mean", "")),
            _format_value(r.get("ir", "")),
            _format_value(r.get("t_stat", "")),
            _format_value(r.get("p_value", "")),
            _format_value(r.get("coverage", "")),
            r.get("decision", "skip"),
        ]
        md.append("| " + " | ".join(row) + " |")
    return "\n".join(md)


def _run_eval(args):
    """实跑主循环 (提取出来减少 main 的语句数)."""
    start = args.start
    end = args.end
    eval_engine = FactorEval()
    returns_panel = _get_returns_panel(start, end)
    if returns_panel is None:
        print("[ERROR] returns panel unavailable, abort")
        return None

    results = []
    for name in OSCILLATOR_FACTOR_NAMES:
        print(f"  - {name}")
        panel = _get_factor_panel(name, start, end)
        if panel is None:
            results.append({"name": name, "decision": "skip", "reason": "no panel"})
            continue
        results.append(evaluate_one(name, eval_engine, panel, returns_panel))
    results.sort(
        key=lambda x: (x.get("decision") != "deprecated", x.get("rank_ic_mean", 0))
    )
    return results


def main():
    parser = argparse.ArgumentParser(description="Oscillator IC real eval")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-07-30")
    parser.add_argument("--out-root", default="data_cache/temp/evaluation")
    args = parser.parse_args()

    now = datetime.now(tz=timezone.utc)
    run_id = f"oscillator_ic_real_{now.strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(args.out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Oscillator IC eval: {args.start} ~ {args.end} ===")
    print(f"Output: {out_dir}")

    results = _run_eval(args)
    if results is None:
        return 1

    n_dep = sum(1 for r in results if r.get("decision") == "deprecated")
    n_keep = sum(1 for r in results if r.get("decision") == "keep")
    n_skip = sum(1 for r in results if r.get("decision") == "skip")

    (out_dir / "result.json").write_text(
        json.dumps(
            {"results": results, "n_total": len(results)}, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        _build_report_md(results, args.start, args.end), encoding="utf-8"
    )
    manifest = {
        "run_id": run_id,
        "command": "scripts/research/oscillator_ic_real_eval.py",
        "args": {"start": args.start, "end": args.end},
        "n_total": len(results),
        "n_deprecated": n_dep,
        "n_keep": n_keep,
        "n_skip": n_skip,
        "timestamp": now.isoformat(),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\nDone. {n_dep} deprecated / {n_keep} keep / {n_skip} skip")
    print(f"Report: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
