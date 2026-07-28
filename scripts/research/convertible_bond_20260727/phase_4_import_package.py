"""Phase 4 — trial census 汇总 + 迁入包草案。

仅当 Phase 1–3 全过时启动。产出：
  - trial_census_full.md
  - strategy_card.yaml
  - known_gaps.yaml
  - factor_evidence.md
  - backtest_summary.md

路径: data_cache/temp/research/convertible_bond_20260727/import_package/
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RunContext, setup_logging


def _load_phase_result(phase: str, run_root: Path) -> dict[str, Any] | None:
    """从各 phase run_dir 加载 result.json。

    支持 `research_phase_1_baseline_*` 新前缀和 `phase_1_*` 旧前缀。
    """
    result_path = None
    candidates = sorted(run_root.parent.iterdir(), key=lambda p: p.name, reverse=True)
    for prefix in (f"research_{phase}_", f"{phase}_"):
        for child in candidates:
            if child.is_dir() and child.name.startswith(prefix):
                candidate = child / "result.json"
                if candidate.exists():
                    result_path = candidate
                    break
        if result_path is not None:
            break
    if result_path is None:
        return None
    import json

    return json.loads(result_path.read_text(encoding="utf-8"))


def write_strategy_card(import_dir: Path, params: dict[str, Any]) -> Path:
    """写 strategy_card.yaml。

    对齐 short-alpha STRATEGY_IMPORT_GUIDE.md 格式。
    """
    card = {
        "strategy_id": "cb_alpha_v1",
        "asset_class": "convertible_bond",
        "signal_target": "long_only",
        "universe_provider": "cb_basic",
        "rebalance_frequency": params.get("rebalance_frequency", "weekly"),
        "hold_period": params.get("hold_period", "5d"),
        "factors": [
            {"name": "cb_double_low", "weight": params.get("double_low_weight", 0.6)},
            {
                "name": params.get("enhancement_factor", "cb_underlying_momentum"),
                "weight": params.get("enhance_weight", 0.4),
            },
        ],
        "cost_model": "CBOND_COSTS",
        "risk": {
            "max_single_position": 0.05,
            "hhi_max": 0.15,
            "liq_filter": "amount_20d >= 50_000_000",
        },
        "lockbox": "2025-07-01 ~ 2026-06-30",
    }
    p = import_dir / "strategy_card.yaml"
    p.write_text(
        yaml.dump(card, allow_unicode=True, default_flow_style=False), encoding="utf-8"
    )
    return p


def write_known_gaps(import_dir: Path) -> Path:
    """写 known_gaps.yaml（迁入前必填）。"""
    gaps = {
        "gaps": [
            {
                "id": "gap_cb_universe_provider",
                "severity": "blocker",
                "description": "short-alpha LocalTushareProvider.universe() 当前仅实现 csi1000，无可转债 universe provider",
                "required_action": "新增 convert_bond universe provider",
                "files_to_touch": "short-alpha-admission/src/data/universe.py",
            },
            {
                "id": "gap_cb_cost_model",
                "severity": "blocker",
                "description": "cost_model.DEFAULT_COSTS 不含可转债档位",
                "required_action": "迁入 CBOND_COSTS 定义",
                "files_to_touch": "analysis_v2/backtesting/cost_model.py",
            },
            {
                "id": "gap_signal_board_schema",
                "severity": "minor",
                "description": "signal_board 需新增 asset_class 维度",
                "required_action": "schema 扩展",
                "files_to_touch": "short-alpha-admission/src/schema/signal_board.py",
            },
        ]
    }
    p = import_dir / "known_gaps.yaml"
    p.write_text(
        yaml.dump(gaps, allow_unicode=True, default_flow_style=False), encoding="utf-8"
    )
    return p


def write_factor_evidence(import_dir: Path, ph1: dict, ph2: dict, ph3: dict) -> Path:
    """从 phase_1/2/3 的 report.md 提炼因子证据。"""
    lines = [
        "# 可转债因子证据",
        "",
        "## Phase 1 基线",
        "",
        f"- 双低 Sharpe (net): {ph1.get('lr_sharpe_net', 'N/A')}",
        f"- 净超额年化: {ph1.get('annual_excess_net', 'N/A')}",
        f"- IC mean: {ph1.get('ic_mean', 'N/A')}",
        "",
        "## Phase 2 增强因子",
        "",
        f"- 有边际因子: {ph2.get('factors_with_marginal', [])}",
        "",
        "| 因子 | 分层增量 | 残差IC | 残差t-stat |",
        "|---|---|---|---|",
    ]
    for factor, metrics in ph2.get("marginal_table", {}).items():
        lines.append(
            f"| {factor} "
            f"| {metrics.get('layered_ir_delta', 0):.4f} "
            f"| {metrics.get('residual_ic', 0):.4f} "
            f"| {metrics.get('residual_t', 0):.2f} |"
        )

    lines += [
        "",
        "## Phase 3 可成交性",
        "",
        f"- Gate 3: {'PASS' if ph3.get('gate_3_pass') else 'FAIL'}",
        f"- tradable Sharpe: {ph3.get('tradable_sharpe_net', 'N/A')}",
        f"- HHI: {ph3.get('hhi', 'N/A')}",
        "",
    ]
    p = import_dir / "factor_evidence.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def write_backtest_summary(import_dir: Path, ph1: dict, ph2: dict, ph3: dict) -> Path:
    """从 phase_1/2/3 的 result.json 提炼回测摘要。"""
    lines = [
        "# 回测摘要",
        "",
        "## 双低 Baseline",
        "",
        "- 窗口: 2019-01 ~ 2026-06",
        f"- Top-N: {ph1.get('best_params', {}).get('n', 20)}",
        f"- 持有期: {ph1.get('best_params', {}).get('hold', 5)}d",
        f"- 调仓: {ph1.get('best_params', {}).get('rebal', 5)}d",
        f"- 评分: {ph1.get('best_params', {}).get('scoring', 'double_low')}",
        f"- 净 Sharpe: {ph1.get('lr_sharpe_net', 'N/A')}",
        f"- 净超额年化: {ph1.get('annual_excess_net', 'N/A')}",
        "",
        "## 增强因子",
        "",
        f"- 有边际因子: {ph2.get('factors_with_marginal', []) or '无'}",
        "",
        "## 可成交性",
        "",
        f"- Gate 3: {'PASS' if ph3.get('gate_3_pass') else 'FAIL'}",
        f"- tradable Sharpe: {ph3.get('tradable_sharpe_net', 'N/A')}",
        f"- tradable_decay: {ph3.get('tradable_decay', 'N/A')}",
        "",
    ]
    p = import_dir / "backtest_summary.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def write_trial_census_full(run_root: Path) -> Path | None:
    """合并 phase_1/2/3 的 trial_census.csv，写 trial_census_full.md。"""
    census_dir = run_root.parent / "trial_census"
    lines = [
        "# Trial Census 汇总",
        "",
        "## Phase 1 — 双低 baseline",
        "",
    ]
    p1_csv = census_dir / "phase_1_census.csv"
    if p1_csv.exists():
        lines.append(f"* `{p1_csv}`")
    lines.append("")
    lines += [
        "## Phase 2 — 增强因子",
        "",
    ]
    p2_csv = census_dir / "phase_2_census.csv"
    if p2_csv.exists():
        lines.append(f"* `{p2_csv}`")
    lines.append("")
    lines += [
        "## Phase 3 — 可成交性",
        "",
    ]
    p3_csv = census_dir / "phase_3_census.csv"
    if p3_csv.exists():
        lines.append(f"* `{p3_csv}`")
    lines.append("")
    p = run_root.parent / "trial_census_full.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def main() -> int:
    run = RunContext.create("research", "phase_4_import_package")
    logger = setup_logging("phase_4_cb", run.log_path)
    logger.info("Phase 4: 迁入包草案（仅 Phase 1–3 全过时启动）")
    logger.info("run dir: %s", run.out_dir)

    run_root = run.out_dir

    # ── 加载 Phase 1–3 结果 ────────────────────────────────────
    ph1 = _load_phase_result("phase_1", run_root) or {}
    ph2 = _load_phase_result("phase_2", run_root) or {}
    ph3 = _load_phase_result("phase_3", run_root) or {}

    if not (
        ph1.get("kill_1_pass") and ph2.get("kill_2_pass") and ph3.get("gate_3_pass")
    ):
        payload = {
            "phase": "4",
            "pass": False,
            "reason": f"Phase 1={ph1.get('kill_1_pass')} Phase 2={ph2.get('kill_2_pass')} Phase 3={ph3.get('gate_3_pass')}",
        }
        run.write_result_json(payload)
        run.write_report_md(
            "# Phase 4 — 迁入包草案\n\n**SKIP**: Phase 1–3 未全过，不进入迁入包。\n"
        )
        run.write_manifest(notes="Phase4 skipped — not all gates passed")
        run.finish(0)
        return 0

    # ── 创建 import_package 目录 ──────────────────────────────
    import_dir = run_root.parent / "import_package"
    import_dir.mkdir(parents=True, exist_ok=True)

    # ── 产出 4 个核心文件 ──────────────────────────────────────
    best_params = ph1.get("best_params", {})
    write_strategy_card(
        import_dir,
        {
            "rebalance_frequency": f"{best_params.get('param_rebal', 5)}d",
            "hold_period": f"{best_params.get('param_hold', 5)}d",
            "double_low_weight": 0.6,
            "enhancement_factor": ph2.get("factors_with_marginal", [""])[0]
            if ph2.get("factors_with_marginal")
            else "cb_double_low",
            "enhance_weight": 0.4,
        },
    )
    write_known_gaps(import_dir)
    write_factor_evidence(import_dir, ph1, ph2, ph3)
    write_backtest_summary(import_dir, ph1, ph2, ph3)
    write_trial_census_full(run_root)

    payload = {
        "phase": "4",
        "pass": True,
        "import_package_path": str(import_dir),
        "files": [f.name for f in import_dir.iterdir()],
        "strategy_id": "cb_alpha_v1",
        "known_gaps_blockers": 2,
    }
    run.write_result_json(payload)

    md_lines = [
        "# Phase 4 — 迁入包草案",
        "",
        "## 状态: **COMPLETE ✅**",
        "",
        "Phase 1–3 全过，迁入包已生成。",
        "",
        "## 产出文件",
        "",
    ]
    for f in sorted(import_dir.iterdir()):
        md_lines.append(f"- `{f}`")

    md_lines += [
        "",
        "## 已知缺口",
        "",
        "- `gap_cb_universe_provider`: blocker — short-alpha 需新增 cb universe provider",
        "- `gap_cb_cost_model`: blocker — cost_model 需新增 CBOND_COSTS",
        "- `gap_signal_board_schema`: minor — signal_board 需新增 asset_class",
        "",
        "* 迁入包本身不直接迁入 short-alpha-admission，需准入侧工程师评审。",
    ]
    run.write_report_md("\n".join(md_lines))
    run.write_manifest(notes="Phase4 complete — import_package delivered")
    run.finish(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
