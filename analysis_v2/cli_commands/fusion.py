"""Fusion CLI — 多因子融合（组合加权）。

子命令：
  combine  — 用指定 method 融合多个因子，输出 alpha 信号
  compare  — 对比两种 method 的融合结果
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.console import err, out
from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)

# 适配层：从现有 ComponentBase.__call__(ctx) 包装为 _combine(factors_df, returns_df, method, **kwargs)
# 真实签名：ICWeightedCombiner(factor_cols=["A","B"]).__call__(ctx: Context) -> pd.DataFrame
# 适配层构造最小 Context 来调用组件

_COMBINER_IMPORTS: dict[str, tuple[str, str]] = {
    "ic_weighted": (
        "analysis_v2.ml.platform.components.fusion.weighted_combiners",
        "ICWeightedCombiner",
    ),
    "ir_weighted": (
        "analysis_v2.ml.platform.components.fusion.weighted_combiners",
        "IRWeightedCombiner",
    ),
    "risk_parity": (
        "analysis_v2.ml.platform.components.fusion.portfolio_combiners",
        "RiskParityCombiner",
    ),
    "inverse_vol": (
        "analysis_v2.ml.platform.components.fusion.portfolio_combiners",
        "InverseVolCombiner",
    ),
    "min_variance": (
        "analysis_v2.ml.platform.components.fusion.portfolio_combiners",
        "LedoitWolfMinVarianceOptimizer",
    ),
}


def _get_combiner_cls(method: str) -> type | None:
    entry = _COMBINER_IMPORTS.get(method)
    if entry is None:
        return None
    mod_path, cls_name = entry
    import importlib

    mod = importlib.import_module(mod_path)
    return getattr(mod, cls_name, None)


def _make_context(
    factor_panel: pd.DataFrame, returns_panel: pd.DataFrame | None = None
) -> Context:
    ctx = Context()
    ctx = ctx.with_panel("factor_panel", factor_panel)
    if returns_panel is not None:
        ctx = ctx.with_panel("returns_panel", returns_panel)
    return ctx


def combine(
    factors: list[str],
    method: str,
    start: str,
    end: str,
    window: int = 60,
) -> pd.DataFrame:
    cache = FactorCache()
    factor_dict, returns = cache.with_returns(factors, start, end)
    available = [k for k in factors if k in factor_dict]
    if not available:
        err(f"No factors available: {factors}")
        return pd.DataFrame()

    panel = _to_multipanel(factor_dict)

    combiner_cls = _get_combiner_cls(method)
    if combiner_cls is None:
        err(f"Unknown method: {method}, available: {list(_COMBINER_IMPORTS)}")
        return pd.DataFrame()

    kwargs: dict[str, Any] = {
        "factor_cols": [c for c in panel.columns],
        "output_name": "alpha",
    }
    if method in ("inverse_vol",):
        kwargs["vol_window"] = window
    elif method == "risk_parity":
        kwargs["cov_window"] = window
    elif method == "min_variance":
        kwargs["est_window"] = window

    combiner = combiner_cls(**kwargs)

    ctx = _make_context(panel, returns)
    result = combiner(ctx)

    logger.info(
        "Fusion %s combined %d factors -> %s (dates=%d)",
        method,
        len(available),
        result.columns.tolist(),
        len(result),
    )
    return result


def _to_multipanel(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    aligned = []
    for name, panel in panels.items():
        if panel.empty:
            continue
        stacked = panel.stack().to_frame(name)
        aligned.append(stacked)
    if not aligned:
        return pd.DataFrame()
    result = pd.concat(aligned, axis=1)
    result.index.names = ["date", "symbol"]
    return result


def _cmd_combine(args: argparse.Namespace) -> int:
    factors = [f.strip() for f in args.factors.split(",") if f.strip()]
    if not factors:
        err("--factors is required")
        return 1

    out(f"Fusion: method={args.method}, factors={factors}, window={args.window}")
    out(f"  range: {args.start} → {args.end}")

    result = combine(factors, args.method, args.start, args.end, window=args.window)
    if result.empty:
        err("Fusion produced no output")
        return 1

    output: dict[str, Any] = {
        "method": args.method,
        "factors": factors,
        "dates": len(result),
        "columns": list(result.columns),
        "alpha_mean": float(result["alpha"].mean()),
        "alpha_std": float(result["alpha"].std()),
        "alpha_min": float(result["alpha"].min()),
        "alpha_max": float(result["alpha"].max()),
    }

    if args.json:
        print(json.dumps(output, ensure_ascii=False, default=str))
    else:
        out(f"  output: {output['dates']} dates, column={output['columns']}")
        out(f"  alpha: mean={output['alpha_mean']:.6f} std={output['alpha_std']:.6f}")
        out(f"         min={output['alpha_min']:.6f} max={output['alpha_max']:.6f}")

    if args.output:
        result.to_parquet(args.output)
        out(f"  saved to {args.output}")

    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    factors = [f.strip() for f in args.factors.split(",") if f.strip()]
    if not factors:
        err("--factors is required")
        return 1

    p1_kwargs = _parse_method_arg(args.p1)
    p2_kwargs = _parse_method_arg(args.p2)

    out(f"Fusion compare: {args.p1} vs {args.p2}")
    out(f"  factors={factors}, range={args.start}→{args.end}")

    r1 = combine(factors, p1_kwargs["method"], args.start, args.end, window=args.window)
    r2 = combine(factors, p2_kwargs["method"], args.start, args.end, window=args.window)

    if r1.empty or r2.empty:
        err("One or both fusion methods produced no output")
        return 1

    corr = r1["alpha"].corr(r2["alpha"])
    out(f"  correlation between methods: {corr:.4f}")
    out(f"  method1 alpha: mean={r1['alpha'].mean():.6f} std={r1['alpha'].std():.6f}")
    out(f"  method2 alpha: mean={r2['alpha'].mean():.6f} std={r2['alpha'].std():.6f}")

    comparison = {
        "method1": args.p1,
        "method2": args.p2,
        "correlation": corr,
        "alpha1_mean": float(r1["alpha"].mean()),
        "alpha2_mean": float(r2["alpha"].mean()),
        "alpha1_std": float(r1["alpha"].std()),
        "alpha2_std": float(r2["alpha"].std()),
    }

    if args.json:
        print(json.dumps(comparison, ensure_ascii=False, default=str))

    return 0


def _parse_method_arg(arg: str) -> dict[str, Any]:
    parts = [p.strip() for p in arg.split(",")]
    result: dict[str, Any] = {"method": "ic_weighted"}
    for part in parts:
        if "=" in part:
            k, v = part.split("=", 1)
            k, v = k.strip(), v.strip()
            result[k] = v
        else:
            result["method"] = part
    return result


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "fusion", help="多因子融合：IC加权/IR加权/风险平价等组合方法"
    )
    p.add_argument("--json", action="store_true", help="输出 JSON")
    sub = p.add_subparsers(dest="action", required=True)

    # combine
    pc = sub.add_parser("combine", help="融合多因子为单一 alpha 信号")
    pc.add_argument("--factors", required=True, help="因子名，逗号分隔")
    pc.add_argument(
        "--method",
        default="ic_weighted",
        choices=sorted(_COMBINER_IMPORTS),
        help="融合方法（默认 ic_weighted）",
    )
    pc.add_argument("--start", default="2025-01-01", help="起始日期 YYYY-MM-DD")
    pc.add_argument("--end", default="2026-07-09", help="结束日期 YYYY-MM-DD")
    pc.add_argument("--window", type=int, default=60, help="滚动窗口（日），默认 60")
    pc.add_argument("--output", default=None, help="输出 parquet 路径")
    pc.set_defaults(handler=_cmd_combine)

    # compare
    pv = sub.add_parser("compare", help="对比两种融合方法的结果")
    pv.add_argument("--factors", required=True, help="因子名，逗号分隔")
    pv.add_argument(
        "--p1",
        default="method=ic_weighted",
        help="方法1 配置，例如 method=ic_weighted (默认)",
    )
    pv.add_argument(
        "--p2",
        default="method=risk_parity",
        help="方法2 配置，例如 method=risk_parity (默认)",
    )
    pv.add_argument("--start", default="2025-01-01", help="起始日期 YYYY-MM-DD")
    pv.add_argument("--end", default="2026-07-09", help="结束日期 YYYY-MM-DD")
    pv.add_argument("--window", type=int, default=60, help="滚动窗口（日），默认 60")
    pv.set_defaults(handler=_cmd_compare)


__all__ = ["register"]
