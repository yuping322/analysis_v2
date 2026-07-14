#!/usr/bin/env python3
"""Gap C-1: 行业轮动回撤分布分析 - 基于 W1v2 八窗口 MDD 的 bootstrap 估计.

用法:
    uv run python3 scripts/research/industry_mdd_distribution.py

输入:
    data_cache/temp/research/industry_wf_<run_id>/result.json (默认最新)

输出:
    data_cache/temp/research/mdd_dist_<run_id>/
        result.json   # MDD 分布 + bootstrap 统计
        report.md     # 人读总结 + 判定
        manifest.json # run 元数据
"""

from __future__ import annotations

import json
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

# ── Config ──
WF_RESULTS_DIR = Path("data_cache/temp/research")
BOOTSTRAP_N = 1000
RNG_SEED = 20260714
CONFIDENCE = 0.95


def find_latest_wf_result() -> Path:
    """Find most recent W1v2 result.json under data_cache/temp/research/."""
    candidates = sorted(
        WF_RESULTS_DIR.glob("industry_wf_*/result.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No W1v2 result.json found under {WF_RESULTS_DIR}")
    return candidates[0]


def load_window_mdds(wf_result_path: Path) -> tuple[list[dict], dict]:
    """Extract per-window metrics from W1v2 result.json."""
    data = json.loads(wf_result_path.read_text(encoding="utf-8"))
    return data["windows"], data.get("summary", {})


def bootstrap_mdd_distribution(
    window_mdds: list[float], n_boot: int, rng: np.random.Generator
) -> dict:
    """Bootstrap 1000 samples of MDD distribution from N windows."""
    arr = np.array(window_mdds, dtype=float)
    n = len(arr)

    samples = rng.choice(arr, size=(n_boot, n), replace=True)
    boot_means = samples.mean(axis=1)
    boot_max_draws = samples.min(axis=1)
    boot_medians = np.median(samples, axis=1)

    alpha = 1 - CONFIDENCE

    return {
        "n_windows": int(n),
        "observed_mdds": [round(float(x), 4) for x in arr],
        "observed_mean": float(arr.mean()),
        "observed_min": float(arr.min()),
        "observed_median": float(np.median(arr)),
        "bootstrap": {
            "n_boot": n_boot,
            "mean_of_means": float(boot_means.mean()),
            "mean_ci_low": float(np.quantile(boot_means, alpha / 2)),
            "mean_ci_high": float(np.quantile(boot_means, 1 - alpha / 2)),
            "worst_draw_mean": float(boot_max_draws.mean()),
            "worst_draw_ci_low": float(np.quantile(boot_max_draws, alpha / 2)),
            "worst_draw_ci_high": float(np.quantile(boot_max_draws, 1 - alpha / 2)),
            "median_of_medians": float(np.median(boot_medians)),
            "median_ci_low": float(np.quantile(boot_medians, alpha / 2)),
            "median_ci_high": float(np.quantile(boot_medians, 1 - alpha / 2)),
            "p_mdd_worse_than_-30": float((arr <= -0.30).mean()),
            "p_mdd_worse_than_-40": float((arr <= -0.40).mean()),
            "p_mdd_worse_than_-50": float((arr <= -0.50).mean()),
        },
    }


def compute_consecutive_loss_metrics(window_mdds: list[float]) -> dict:
    """回撤期连续亏损窗口统计 - 用窗口 MDD < -X% 计数."""
    arr = np.array(window_mdds, dtype=float)
    n = len(arr)
    return {
        "windows_with_mdd_le_-20": int((arr <= -0.20).sum()),
        "windows_with_mdd_le_-30": int((arr <= -0.30).sum()),
        "windows_with_mdd_le_-40": int((arr <= -0.40).sum()),
        "windows_with_mdd_le_-50": int((arr <= -0.50).sum()),
        "worst_window_mdd": float(arr.min()),
        "worst_window_idx": int(arr.argmin()),
    }


def decide(consec: dict, boot: dict) -> tuple[str, str]:
    """判定 GO/CAUTION/NO-GO 基于 MDD 分布.

    CAUTION: 95% CI 上界 <= -45% (心理承受上限)
    NO-GO: 任一窗口 MDD <= -50% (极端风险不可控)
    GO: 否则
    """
    ci_high = boot["bootstrap"]["worst_draw_ci_high"]
    obs_min = boot["observed_min"]
    worst_window = consec["worst_window_mdd"]

    if worst_window <= -0.50:
        return (
            "NO-GO",
            f"worst window MDD={worst_window:.1%} <= -50%, 极端回撤风险不可控",
        )
    if ci_high <= -0.45:
        return (
            "CAUTION",
            f"95% CI worst-draw MDD 上界 {ci_high:.1%} <= -45%, 实盘需心理准备",
        )
    if obs_min <= -0.40:
        return (
            "CAUTION",
            f"observed worst window MDD={obs_min:.1%}, 单窗口回撤较大但未超阈值",
        )
    return (
        "GO",
        f"95% CI worst-draw MDD 上界 {ci_high:.1%}, 单窗口最大回撤 {obs_min:.1%} 处于可承受区间",
    )


def main():
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = WF_RESULTS_DIR / f"mdd_dist_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Gap C-1: 行业轮动 MDD 分布 - bootstrap on W1v2 八窗口")
    print("=" * 60)

    wf_result = find_latest_wf_result()
    print(f"\n[1/4] 读取 W1v2 result: {wf_result}")
    windows, summary = load_window_mdds(wf_result)

    window_mdds = [w["test_mdd"] for w in windows]
    window_test_sharpes = [w["test_sharpe"] for w in windows]
    print(f"  八窗口 test MDD: {[f'{x:.2%}' for x in window_mdds]}")
    print(f"  八窗口 test Sharpe: {[f'{x:.3f}' for x in window_test_sharpes]}")

    print(f"\n[2/4] Bootstrap {BOOTSTRAP_N} 次...")
    rng = np.random.default_rng(RNG_SEED)
    boot = bootstrap_mdd_distribution(window_mdds, BOOTSTRAP_N, rng)
    print(f"  observed mean MDD: {boot['observed_mean']:.2%}")
    print(f"  observed worst MDD: {boot['observed_min']:.2%}")
    print(f"  bootstrap worst-draw mean: {boot['bootstrap']['worst_draw_mean']:.2%}")
    print(
        f"  95% CI worst-draw: [{boot['bootstrap']['worst_draw_ci_low']:.2%}, "
        f"{boot['bootstrap']['worst_draw_ci_high']:.2%}]"
    )

    print("\n[3/4] 计算连续亏损窗口统计...")
    consec = compute_consecutive_loss_metrics(window_mdds)
    for k, v in consec.items():
        print(f"  {k}: {v}")

    decision, decision_reason = decide(consec, boot)
    print(f"\n[4/4] 判定: {decision}")
    print(f"  理由: {decision_reason}")

    result_json = {
        "run_id": run_id,
        "source_wf_result": str(wf_result.resolve()),
        "wf_summary": summary,
        "per_window": [
            {
                "window_id": w["window_id"],
                "test_start": w["test_start"],
                "test_end": w["test_end"],
                "test_sharpe": w["test_sharpe"],
                "test_ar": w["test_ar"],
                "test_mdd": w["test_mdd"],
            }
            for w in windows
        ],
        "distribution": boot,
        "consecutive_loss_metrics": consec,
        "decision": {"status": decision, "reason": decision_reason},
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = []
    lines.append("# Gap C-1: 行业轮动 MDD 分布 - Bootstrap 分析")
    lines.append("")
    lines.append(f"**W1v2 数据源**: `{wf_result}`")
    lines.append(
        f"**Bootstrap**: n={BOOTSTRAP_N}, seed={RNG_SEED}, CI={CONFIDENCE:.0%}"
    )
    lines.append("")

    lines.append("## 八窗口 OOS 实测 MDD")
    lines.append("")
    lines.append("| 窗口 | Test 区间 | Sharpe | AnnRet | MDD |")
    lines.append("|---|---|---:|---:|---:|")
    for w in windows:
        lines.append(
            f"| {w['window_id']} | {w['test_start']} ~ {w['test_end']} | "
            f"{w['test_sharpe']:.3f} | {w['test_ar']:+.2%} | {w['test_mdd']:.2%} |"
        )
    lines.append("")

    lines.append("## Bootstrap MDD 分布")
    lines.append("")
    lines.append(f"- **observed mean MDD**: {boot['observed_mean']:.2%}")
    lines.append(
        f"- **observed worst MDD**: {boot['observed_min']:.2%} (window idx {consec['worst_window_idx']})"
    )
    lines.append(
        f"- **bootstrap mean of MDDs**: {boot['bootstrap']['mean_of_means']:.2%} "
        f"(95% CI [{boot['bootstrap']['mean_ci_low']:.2%}, {boot['bootstrap']['mean_ci_high']:.2%}])"
    )
    lines.append(
        f"- **bootstrap worst single-window MDD (mean)**: {boot['bootstrap']['worst_draw_mean']:.2%} "
        f"(95% CI [{boot['bootstrap']['worst_draw_ci_low']:.2%}, {boot['bootstrap']['worst_draw_ci_high']:.2%}])"
    )
    lines.append("")

    lines.append("## 阈值命中概率 (观察样本)")
    lines.append("")
    lines.append(f"- P(MDD <= -30%) = {boot['bootstrap']['p_mdd_worse_than_-30']:.1%}")
    lines.append(f"- P(MDD <= -40%) = {boot['bootstrap']['p_mdd_worse_than_-40']:.1%}")
    lines.append(f"- P(MDD <= -50%) = {boot['bootstrap']['p_mdd_worse_than_-50']:.1%}")
    lines.append("")

    lines.append("## 连续亏损窗口分布")
    lines.append("")
    lines.append("| 阈值 | 命中窗口数 (of 8) |")
    lines.append("|---|---:|")
    lines.append(f"| MDD <= -20% | {consec['windows_with_mdd_le_-20']} |")
    lines.append(f"| MDD <= -30% | {consec['windows_with_mdd_le_-30']} |")
    lines.append(f"| MDD <= -40% | {consec['windows_with_mdd_le_-40']} |")
    lines.append(f"| MDD <= -50% | {consec['windows_with_mdd_le_-50']} |")
    lines.append("")

    lines.append("## 决策")
    lines.append("")
    lines.append(f"**判定**: {decision}")
    lines.append(f"**理由**: {decision_reason}")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass

    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_mdd_distribution.py",
        "source_wf_result": str(wf_result),
        "bootstrap_n": BOOTSTRAP_N,
        "confidence": CONFIDENCE,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\n  输出: {out_dir}")
    print(f"  总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
