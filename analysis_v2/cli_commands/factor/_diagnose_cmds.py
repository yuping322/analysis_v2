"""Factor diagnosis CLI command.

Replaces 15+ ad-hoc debug scripts with a single command that:
- Reads cached factor values (FactorCache)
- Computes NaN ratio, value distribution
- Profiles compute time
- Traces dependency chain
- Locates schema/parquet source

Usage:
    analysis-v2 factor diagnose <name> [--date YYYY-MM-DD] [--start DATE] [--end DATE] [--json]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]


def _resolve_date_range(args: argparse.Namespace) -> tuple[str, str]:
    if args.date:
        return args.date, args.date
    if args.start and args.end:
        return args.start, args.end
    end = pd.Timestamp.now().strftime("%Y-%m-%d")
    start = (pd.Timestamp.now() - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    return start, end


def _basic_stats(panel: pd.DataFrame) -> dict[str, Any]:
    if panel.empty:
        return {
            "n_dates": 0,
            "n_symbols": 0,
            "coverage": 0,
            "coverage_pct": 0.0,
            "nan_ratio": 1.0,
            "unique_values": 0,
            "date_span": None,
        }
    n_dates, n_symbols = panel.shape
    total = panel.size
    non_nan = int(panel.notna().sum().sum())
    nan_ratio = float(panel.isna().mean().mean())
    values = panel.values.ravel()
    unique_values = (
        int(pd.Series(values[~np.isnan(values)]).nunique()) if n_dates else 0
    )
    return {
        "n_dates": int(n_dates),
        "n_symbols": int(n_symbols),
        "coverage": non_nan,
        "coverage_pct": round(non_nan / total * 100, 1),
        "nan_ratio": round(nan_ratio, 4),
        "unique_values": unique_values,
        "date_span": f"{panel.index.min().strftime('%Y-%m-%d')} to {panel.index.max().strftime('%Y-%m-%d')}",
    }


def _value_distribution(panel: pd.DataFrame) -> dict[str, float]:
    if panel.empty:
        return {f"{int(q * 100)}%": float("nan") for q in _QUANTILES}
    values = panel.values.ravel()
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return {f"{int(q * 100)}%": float("nan") for q in _QUANTILES}
    s = pd.Series(values)
    return {
        f"{int(q * 100)}%": float(s.quantile(q, interpolation="lower"))
        for q in _QUANTILES
    }


def _compute_performance(name: str, sample_date: str | None) -> dict[str, Any]:
    from analysis_v2.factors import FactorRegistry

    try:
        factor = FactorRegistry.get(name)
    except ValueError as e:
        return {"error": str(e)}

    end_date = sample_date
    if end_date is None:
        from analysis_v2.core.factor_cache import FactorCache

        cache = FactorCache()
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        panel = cache.get(
            name,
            (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
            today,
        )
        end_date = str(panel.index.max().date()) if not panel.empty else today

    try:
        from analysis_v2.core.factor_cache import FactorCache

        cache = FactorCache()
        panel = cache.get(name, end_date, end_date)
        symbols = (
            list(panel.loc[end_date].dropna().index[:1])
            if not panel.empty and end_date in panel.index
            else []
        )
        if not symbols:
            return {"note": "no symbols available", "sample_date": end_date}
        t0 = time.perf_counter()
        FactorRegistry.compute_batch(name, symbols, end_date=end_date, serial=True)
        elapsed = time.perf_counter() - t0
        return {
            "avg_compute_time": round(elapsed, 4),
            "slowest_date": end_date,
            "slowest_time": round(elapsed, 4),
            "total_compute_time": round(elapsed, 4),
            "sample_date": end_date,
            "n_sample_symbols": len(symbols),
        }
    except Exception as e:
        return {"error": f"compute failed: {e}", "sample_date": end_date}


def _dependency_chain(name: str, seen: set[str] | None = None) -> dict[str, Any]:
    from analysis_v2.factors import FactorRegistry

    if seen is None:
        seen = set()
    if name in seen:
        return {"name": name, "cycle": True}
    seen = seen | {name}
    try:
        factor = FactorRegistry.get(name)
    except ValueError:
        return {"name": name, "missing": True}
    deps: list[str] = []
    if hasattr(factor, "dependencies") and factor.dependencies:
        deps = list(factor.dependencies)
    if getattr(factor, "depends_on", None):
        deps = list(set(deps) | set(factor.depends_on))
    expr = getattr(factor, "expression", None)
    if expr and not deps:
        try:
            from analysis_v2.factors import resolve_dependencies

            deps = resolve_dependencies(expr)
        except Exception:
            pass
    return {
        "name": name,
        "category": factor.category,
        "expression": expr,
        "dependencies": [_dependency_chain(d, seen.copy()) for d in deps],
    }


def _render_dep_chain(node: dict[str, Any], indent: int = 0) -> list[str]:
    prefix = "  " * indent + "- "
    if node.get("missing"):
        return [f"{prefix}{node['name']} (not registered)"]
    if node.get("cycle"):
        return [f"{prefix}{node['name']} (cycle)"]
    expr = node.get("expression")
    deps: list[dict[str, Any]] = node.get("dependencies", [])
    out = [f"{prefix}{node['name']}"]
    if expr:
        out.append(f"{'  ' * (indent + 1)}- expr: `{expr}`")
    for d in deps:
        out.extend(_render_dep_chain(d, indent + 1))
    return out


def _schema_location(name: str) -> dict[str, Any]:
    base = Path("data_cache/factors")
    if not base.exists():
        return {"column": name, "search_path": str(base)}
    import pyarrow.parquet as pq

    for yr_dir in sorted(base.iterdir(), reverse=True):
        if not yr_dir.is_dir():
            continue
        for date_dir in sorted(yr_dir.iterdir(), reverse=True):
            if not date_dir.is_dir():
                continue
            for fp in sorted(date_dir.glob("factors_*.parquet")):
                try:
                    if name in {f.name for f in pq.read_schema(fp)}:
                        return {
                            "source": str(fp),
                            "column": name,
                            "last_updated": date_dir.name,
                        }
                except Exception:
                    continue
    return {"column": name, "search_path": str(base)}


def _build_report(name: str, start: str, end: str) -> dict[str, Any]:
    from analysis_v2.core.factor_cache import FactorCache

    cache = FactorCache()
    panel = cache.get(name, start, end, ffill_days=0)
    sample_date = end if start == end else None
    return {
        "factor": name,
        "date_range": {"start": start, "end": end},
        "basic_stats": _basic_stats(panel),
        "value_distribution": _value_distribution(panel),
        "compute_performance": _compute_performance(name, sample_date),
        "dependency_chain": _dependency_chain(name),
        "schema_location": _schema_location(name),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    def q(v: Any) -> str:
        return f"{v:.4g}" if isinstance(v, float) and not math.isnan(v) else str(v)

    name = report["factor"]
    basic = report["basic_stats"]
    dist = report["value_distribution"]
    perf = report["compute_performance"]
    dep = report["dependency_chain"]
    schema = report["schema_location"]
    dr = report["date_range"]
    lines: list[str] = []
    lines.append(f"# Factor Diagnose: {name}")
    lines.append("")
    lines.append("## Basic Stats")
    if basic["n_dates"] == 0:
        lines.append(f"- No data available in {dr['start']} -> {dr['end']}")
    else:
        lines.append(
            f"- Coverage: {basic['coverage']} cells / {basic['n_dates']} dates x {basic['n_symbols']} symbols ({basic['coverage_pct']}%)"
        )
        lines.append(f"- NaN ratio: {basic['nan_ratio'] * 100:.1f}%")
        lines.append(f"- Unique values: {basic['unique_values']}")
        lines.append(f"- Date span: {basic['date_span']}")
    lines.append("")
    lines.append("## Value Distribution (quantiles)")
    non_nan_dist = {
        k: v for k, v in dist.items() if not (isinstance(v, float) and math.isnan(v))
    }
    if non_nan_dist:
        lines.append("| Quantile | Value |")
        lines.append("|---|---|")
        for k, v in dist.items():
            lines.append(f"| {k} | {q(v)} |")
    else:
        lines.append("- No non-NaN values to summarize")
    lines.append("")
    lines.append("## Compute Performance")
    if "error" in perf:
        lines.append(f"- Error: {perf['error']}")
    elif perf.get("avg_compute_time") is None:
        lines.append(f"- {perf.get('note', 'Not measured')}")
    else:
        ns = perf.get("n_sample_symbols", "?")
        lines.append(
            f"- Average compute time: {perf['avg_compute_time']}s (sampled {ns} symbols)"
        )
        lines.append(
            f"- Slowest date: {perf['slowest_date']} ({perf['slowest_time']}s)"
        )
        lines.append(f"- Total compute time: {perf['total_compute_time']}s")
    lines.append("")
    lines.append("## Dependency Chain")
    dep_lines = _render_dep_chain(dep)
    lines.extend(dep_lines or ["- None"])
    lines.append("")
    lines.append("## Schema Location")
    if schema.get("source"):
        lines.append(f"- Source: `{schema['source']}`")
        lines.append(f"- Column: `{schema['column']}`")
        lines.append(f"- Last updated: {schema['last_updated']}")
    else:
        lines.append(
            f"- Column `{schema['column']}` not found in {schema.get('search_path', 'data_cache/factors')}"
        )
    return "\n".join(lines) + "\n"


def _cmd_diagnose(args: argparse.Namespace) -> int:
    name = args.name
    start, end = _resolve_date_range(args)
    registered = True
    try:
        from analysis_v2.factors import FactorRegistry

        FactorRegistry.get(name)
    except ValueError:
        registered = False
    if not registered:
        from analysis_v2.core.factor_cache import FactorCache

        cache = FactorCache()
        if cache.get(name, start, end, ffill_days=0).empty:
            msg = f"Unknown factor: {name}"
            if args.json:
                print(
                    json.dumps(
                        {"factor": name, "error": msg}, indent=2, ensure_ascii=False
                    )
                )
            else:
                print(f"Error: {msg}")
            return 1
    try:
        report = _build_report(name, start, end)
    except Exception as e:
        logger.exception("factor diagnose failed")
        if args.json:
            print(
                json.dumps(
                    {"factor": name, "error": str(e)}, indent=2, ensure_ascii=False
                )
            )
        else:
            print(f"Error: {e}")
        return 1
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    else:
        print(_render_markdown(report))
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "diagnose",
        help="Diagnose single factor: NaN ratio, value distribution, compute time, dependency chain, schema location",
    )
    p.add_argument("name", type=str, help="Factor name or alias (e.g. pb_ratio)")
    p.add_argument(
        "--date", type=str, help="Single date YYYY-MM-DD (default: last 7 trading days)"
    )
    p.add_argument("--start", type=str, help="Start date YYYY-MM-DD (use with --end)")
    p.add_argument("--end", type=str, help="End date YYYY-MM-DD")
    p.add_argument("--json", action="store_true", help="Output JSON")
    p.set_defaults(handler=_cmd_diagnose)
