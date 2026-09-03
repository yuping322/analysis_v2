"""API reference CLI — browse all `analysis_v2.api.do()` tasks.

Usage:
    analysis-v2 api              # list tasks with descriptions
    analysis-v2 api <task>       # show task signature + params + example
    analysis-v2 api --list       # table of all tasks
"""

from __future__ import annotations

import argparse  # noqa: TC003 — CLI framework convention in this repo
import ast
import inspect
from typing import Any

from analysis_v2 import api as _api_module
from analysis_v2.core.console import out

TASK_DESCRIPTIONS: dict[str, str] = {
    "factor_availability": "Check per-factor availability (lightweight column scan)",
    "assess_market": "Run market assessment (same as analysis-v2 assess-run)",
    "eval_ic": "Quick factor IC evaluation",
    "eval_ic_decay": "IC decay analysis for forward lags",
    "evaluate_factors": "Batch factor metrics: IC, group returns, correlation (no pass/fail verdict — see certify_factor_full)",
    "load_factors": "Load cached factor panels",
    "load_market_data": "Load OHLCV market data as panels",
    "compute_factors": "Compute factors using factor_batch pipeline",
    "list_dimensions": "List all registered dimension names",
    "list_presets": "List all available presets and their dimensions",
    "custom_factor": "Compute a custom factor from an expression formula",
    "neutralize": "Neutralize a factor against a meta grouping column",
    "walkforward": "Walkforward evaluation: train IC -> test IC",
    "data_quality": "Check data quality and completeness for factors",
    "group_returns": "Group-return analysis (convenience wrapper)",
    "screen_factors": "Fast batch IC screening — first-stage funnel for factor search",
    "walk_forward_ic": "IC-level walk-forward validation (factor-selection-grade)",
    "fdr_select": "FDR multiple-testing correction over a factor pool",
    "certify_factor": "OOS walk-forward certification only (one of ~8 gates — see certify_factor_full for the complete verdict)",
    "backtest_weights": "Backtest a weights matrix via the shared execution core",
    "eval_expression": "Evaluate a factor expression against a panel",
    "factor_manifest": "Per-factor coverage manifest over a date range",
    "certify_factor_full": "Full certification via UnifiedEvaluator — the authoritative pass/fail verdict (all enabled gates)",
}

TASK_EXAMPLES: dict[str, str] = {
    "factor_availability": 'do("factor_availability", start="2026-06-01")',
    "assess_market": 'do("assess_market", preset="4d", start="2026-06-01")',
    "eval_ic": 'do("eval_ic", factors=["pb_ratio"], start="2026-06-01")',
    "eval_ic_decay": 'do("eval_ic_decay", factor_panel=panel, close_panel=close)',
    "evaluate_factors": 'do("evaluate_factors", factor_panels={...}, close_panel=close)',
    "load_factors": 'do("load_factors", dims=["Alpha", "Defense"], start="2026-01-01")',
    "load_market_data": 'do("load_market_data", start="2026-01-01", end="2026-07-01")',
    "compute_factors": 'do("compute_factors", categories=["technical"])',
    "list_dimensions": "do('list_dimensions')",
    "list_presets": "do('list_presets')",
    "custom_factor": 'do("custom_factor", formula="(high - low) / close", name="hl_ratio", start="2026-01-01", end="2026-07-01")',
    "neutralize": 'do("neutralize", factor="pb_ratio", by="industry")',
    "walkforward": 'do("walkforward", factor="pb_ratio", train_start="2023-01-01", train_end="2024-12-31", test_start="2025-01-01", test_end="2025-12-31")',
    "data_quality": 'do("data_quality", start="2026-06-01", end="2026-07-01", factors=["pb_ratio"])',
    "group_returns": 'do("group_returns", factor="pb_ratio", start="2026-01-01", end="2026-07-01")',
    "screen_factors": 'do("screen_factors", factors={"f1": panel1, "f2": panel2}, returns=returns, top_k=20)',
    "walk_forward_ic": 'do("walk_forward_ic", factor=panel, returns=returns, n_splits=3)',
    "fdr_select": 'do("fdr_select", results=screen_df, alpha=0.1)',
    "certify_factor": 'do("certify_factor", factor=panel, close=close_panel, horizon=1)',
    "backtest_weights": 'do("backtest_weights", weights=weights_df, returns=returns_df)',
    "eval_expression": 'do("eval_expression", expression="rank(close / ts_mean(close, 20))", panel=panel)',
    "factor_manifest": 'do("factor_manifest", start="2026-01-01", end="2026-07-01")',
    "certify_factor_full": 'do("certify_factor_full", factor=panel, close=close_panel, name="my_factor")',
}

_TASK_FNS_CACHE: dict[str, dict[str, Any]] = {}


def _get_task_fns() -> dict[str, Any]:
    if _TASK_FNS_CACHE:
        return _TASK_FNS_CACHE

    task_map: dict[str, Any] = {}
    do_fn = getattr(_api_module, "do", None)
    if do_fn is not None:
        try:
            src = inspect.getsource(do_fn)
        except Exception:
            src = ""
        if "task_map" in src:
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Dict):
                    for k, v in zip(node.keys, node.values, strict=True):
                        if isinstance(k, ast.Constant) and isinstance(v, ast.Name):
                            task_map[k.value] = getattr(_api_module, v.id, None)
                    break
    if not task_map:
        task_map = {
            "factor_availability": getattr(_api_module, "factor_availability", None),
            "assess_market": getattr(_api_module, "run_assessment", None),
            "eval_ic": getattr(_api_module, "quick_eval", None),
            "eval_ic_decay": getattr(_api_module, "eval_ic_decay", None),
            "evaluate_factors": getattr(_api_module, "evaluate_factors", None),
            "load_factors": getattr(_api_module, "load_factors", None),
            "load_market_data": getattr(_api_module, "load_market_data", None),
            "compute_factors": getattr(_api_module, "compute_factors", None),
            "list_dimensions": getattr(_api_module, "list_dimensions", None),
            "list_presets": getattr(_api_module, "list_presets", None),
            "custom_factor": getattr(_api_module, "custom_factor", None),
            "neutralize": getattr(_api_module, "neutralize", None),
            "walkforward": getattr(_api_module, "walkforward", None),
            "data_quality": getattr(_api_module, "data_quality", None),
            "group_returns": getattr(_api_module, "group_returns", None),
            "screen_factors": getattr(_api_module, "screen_factors", None),
            "walk_forward_ic": getattr(_api_module, "run_walk_forward_ic", None),
            "fdr_select": getattr(_api_module, "fdr_select", None),
            "certify_factor": getattr(_api_module, "certify_factor", None),
            "backtest_weights": getattr(_api_module, "backtest_weights", None),
            "eval_expression": getattr(_api_module, "eval_expression", None),
            "factor_manifest": getattr(_api_module, "factor_manifest", None),
        }
    _TASK_FNS_CACHE.update({k: v for k, v in task_map.items() if v is not None})
    return _TASK_FNS_CACHE


def _describe_signature(fn: Any) -> str:
    try:
        sig = inspect.signature(fn)
        params: list[str] = []
        for name, param in sig.parameters.items():
            p = name
            if param.default is not inspect.Parameter.empty:
                default_repr = repr(param.default)
                if len(default_repr) > 30:
                    default_repr = default_repr[:27] + "..."
                p += f"={default_repr}"
            params.append(p)
        return f"({', '.join(params)})"
    except Exception:
        return "(...)"


def _cmd_api(args: argparse.Namespace) -> int:
    task = getattr(args, "task", None)
    as_list = getattr(args, "list", False)

    task_fns = _get_task_fns()

    if as_list:
        out(f"{'Task':<22} {'Signature':<55} {'Description'}")
        out(f"{'':-<22} {'':-<55} {'':-<40}")
        for name in sorted(task_fns):
            fn = task_fns[name]
            sig = _describe_signature(fn)
            desc = TASK_DESCRIPTIONS.get(name, "")
            out(f"{name:<22} {sig:<55} {desc}")
        return 0

    if task:
        if task not in task_fns:
            out(f"Unknown task: {task!r}")
            out(f"Available: {', '.join(sorted(task_fns))}")
            return 1
        fn = task_fns[task]
        sig = _describe_signature(fn)
        doc = (fn.__doc__ or "").strip()
        desc = TASK_DESCRIPTIONS.get(task, "")
        example = TASK_EXAMPLES.get(task, "")
        out(f"\n{task}")
        out(f"{'':-<60}")
        out(f"  {desc}")
        out(f"\n  Signature: do{sig}")
        if doc:
            summary = doc.split("\n")[0]
            out(f"\n  {summary}")
        if example:
            out(f"\n  Example:\n    {example}")
        return 0

    out("\nAvailable tasks:\n")
    for name in sorted(task_fns):
        desc = TASK_DESCRIPTIONS.get(name, "")
        out(f"  {name:<22} {desc}")
    out("\n  analysis-v2 api <task>    — show detail")
    out("  analysis-v2 api --list     — table with signatures")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("api", help="Browse analysis_v2.api functions")
    parser.add_argument("task", nargs="?", help="Task name to show detail")
    parser.add_argument("--list", action="store_true", help="List all tasks as table")
    parser.set_defaults(handler=_cmd_api)


__all__ = ["register"]
