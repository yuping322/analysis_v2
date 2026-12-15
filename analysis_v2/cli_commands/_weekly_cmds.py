"""Eval weekly — 跨多日截面因子维度深度分析。

Usage:
    analysis-v2 eval weekly --dates 2026-06-01,2026-06-08,2026-06-15
    analysis-v2 eval weekly --latest 5
    analysis-v2 eval weekly --latest 5 --factors pb_ratio,pe_ratio --json

输出:
    data_cache/temp/evaluation/eval_weekly_<run_id>/
        result.json
        report.md
        manifest.json

与 `report weekly` 的区别:
    report weekly  → 市场健康 digest (因子可用性 + 大盘指标 7 天滚动)
    eval weekly    → 因子维度深度分析 (截面分布 / 跨天稳定性 / 异常检测 /
                    因子间相关性 / 截面 rank IC 时序)
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess as _sp
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from analysis_v2.core import FactorCache

# Default factor set (curated, well-known stable factors in cache)
DEFAULT_FACTORS = [
    "pb_ratio",
    "pe_ratio",
    "ps_ratio",
    "market_cap",
    "turnover_rate",
]

_ANOMALY_THRESHOLD = 3.0


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register `weekly` subcommand under the `eval` parser."""
    p = subparsers.add_parser(
        "weekly",
        help="因子维度深度周报：截面分布 / 跨天稳定性 / 异常 / 相关性",
        description=(
            "跨多日截面的因子深度分析。"
            "用 FactorCache 加载面板 + FactorEval.ic 计算 rank IC 时序。"
        ),
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--dates",
        type=str,
        help="逗号分隔的日期列表 YYYY-MM-DD,YYYY-MM-DD,...",
    )
    src.add_argument(
        "--latest",
        type=int,
        metavar="N",
        help="取最近 N 个交易日（按 cache 中实际可用日期倒序）",
    )
    p.add_argument(
        "--factors",
        type=str,
        default=None,
        help=f"逗号分隔因子名（默认 {len(DEFAULT_FACTORS)} 个: {','.join(DEFAULT_FACTORS)}）",
    )
    p.add_argument(
        "--anomaly-threshold",
        type=float,
        default=_ANOMALY_THRESHOLD,
        help=f"异常 z-score 阈值（默认 {_ANOMALY_THRESHOLD}）",
    )
    p.add_argument("--json", action="store_true", help="JSON 输出到 stdout")
    p.add_argument(
        "--output", type=str, default="", help="输出目录（默认 TEMP_EVALUATION_DIR）"
    )
    p.set_defaults(handler=_cmd_weekly)


# ── Handler ─────────────────────────────────────────────────────────────


def _cmd_weekly(args: argparse.Namespace) -> int:
    from analysis_v2.core import FactorCache
    from analysis_v2.core.config import TEMP_EVALUATION_DIR
    from analysis_v2.core.run_context import (
        get_run_context,
        has_run_context,
        init_run_context,
    )

    cache = FactorCache()
    factors = _parse_factors(args.factors)

    dates = _resolve_dates(args, cache)
    if len(dates) < 2:
        print(json.dumps({"error": "Need >= 2 dates for cross-day analysis"}))
        return 1

    logger.info("eval weekly: dates=%s factors=%d", dates, len(factors))

    cache_panel = cache.list_available(dates[0], dates[-1])
    if not cache_panel:
        print(
            json.dumps({"error": f"No factor cache available {dates[0]}→{dates[-1]}"})
        )
        return 1

    factor_dfs, returns_panel, missing = _load_data(cache, factors, dates)

    distribution = _compute_distribution(factor_dfs, dates)
    stability = _compute_stability(factor_dfs, returns_panel, dates, factors)
    anomalies = _detect_anomalies(factor_dfs, dates, args.anomaly_threshold)
    correlation = _compute_correlation(factor_dfs, dates, factors)

    result: dict[str, Any] = {
        "dates": dates,
        "factors": list(factor_dfs.keys()),
        "missing_factors": missing,
        "distribution": distribution,
        "stability": stability,
        "anomalies": anomalies,
        "correlation": correlation,
        "anomaly_threshold": args.anomaly_threshold,
    }

    if not has_run_context():
        init_run_context(domain="eval", command="weekly")
    ctx = get_run_context()
    output_dir = (
        Path(args.output) if args.output else ctx.output_dir(TEMP_EVALUATION_DIR)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)

    _write_result(output_dir, result)
    _write_report(output_dir, result, now, args)
    _write_manifest(output_dir, args, result, ctx.run_id, now)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"Report saved to {output_dir}/report.md")
    return 0


# ── Date / factor resolution ───────────────────────────────────────────


def _parse_factors(spec: str | None) -> list[str]:
    if not spec or not spec.strip():
        return list(DEFAULT_FACTORS)
    return [f.strip() for f in spec.split(",") if f.strip()]


def _resolve_dates(args: argparse.Namespace, cache: FactorCache) -> list[str]:
    if args.dates:
        return sorted({d.strip() for d in args.dates.split(",") if d.strip()})

    n = int(args.latest)
    if n <= 0:
        return []

    # Discover actual trading dates from market_data daily parquet dirs
    base = cache._cache_dir / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        logger.error("Market data directory not found: %s", base)
        return []

    all_dates_set: set[pd.Timestamp] = set()
    for fp in sorted(f for f in base.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")):
        try:
            _dcol = pd.read_parquet(fp, columns=["date"])["date"].dropna().unique()
            for _v in _dcol:
                all_dates_set.add(pd.to_datetime(_v))
        except Exception:
            continue
    for pdir in sorted(base.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        all_dates_set.add(dt)
    all_dates = sorted(all_dates_set)
    return [d.strftime("%Y-%m-%d") for d in all_dates[-n:]]


def _load_data(
    cache: FactorCache,
    factors: list[str],
    dates: list[str],
) -> tuple[dict[str, dict[str, pd.DataFrame]], pd.DataFrame, list[str]]:
    cache_start, cache_end = dates[0], dates[-1]
    panels: dict[str, dict[str, pd.DataFrame]] = {}
    missing: list[str] = []
    for f in factors:
        single = cache.get(f, cache_start, cache_end)
        if single is None or single.empty:
            missing.append(f)
            continue
        per_date = {}
        for d in dates:
            try:
                row = single.loc[[pd.Timestamp(d)]]
            except KeyError:
                continue
            if not row.empty:
                per_date[d] = row.iloc[0]
        if per_date:
            panels[f] = per_date
        else:
            missing.append(f)

    # Returns: only need date range — use cache.daily_returns
    returns_panel = cache.daily_returns(cache_start, cache_end)
    return panels, returns_panel, missing


# ── 1. Distribution (per date×factor box stats) ────────────────────────


def _compute_distribution(
    factor_dfs: dict[str, dict[str, pd.DataFrame]],
    dates: list[str],
) -> list[dict[str, Any]]:
    rows = []
    for fname, per_date in factor_dfs.items():
        for d in dates:
            series = per_date.get(d)
            if series is None or series.empty:
                continue
            s = series.dropna()
            if s.empty:
                continue
            rows.append(
                {
                    "factor": fname,
                    "date": d,
                    "count": len(s),
                    "null_pct": round(float((1 - len(s) / len(series)) * 100), 2),
                    "mean": float(s.mean()),
                    "std": float(s.std()),
                    "min": float(s.min()),
                    "q25": float(s.quantile(0.25)),
                    "q50": float(s.quantile(0.50)),
                    "q75": float(s.quantile(0.75)),
                    "max": float(s.max()),
                    "skew": float(s.skew()) if len(s) > 2 else 0.0,
                    "kurtosis": float(s.kurtosis()) if len(s) > 3 else 0.0,
                }
            )
    return rows


# ── 2. Stability (cross-day Spearman + rank IC timeseries) ────────────


def _compute_stability(
    factor_dfs: dict[str, dict[str, pd.DataFrame]],
    returns_panel: pd.DataFrame,
    dates: list[str],
    factors: list[str],
) -> dict[str, Any]:
    from scipy import stats as sp_stats

    from analysis_v2.evaluation.statistics.facade import FactorEval

    cross_day: list[dict[str, Any]] = []
    for fname in factors:
        per_date = factor_dfs.get(fname)
        if not per_date:
            continue
        avail_dates = [d for d in dates if d in per_date]
        for d1, d2 in zip(avail_dates[:-1], avail_dates[1:], strict=False):
            s1 = per_date[d1].dropna()
            s2 = per_date[d2].dropna()
            common = s1.index.intersection(s2.index)
            if len(common) < 30:
                continue
            x = s1.loc[common].values
            y = s2.loc[common].values
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            rho, pval = sp_stats.spearmanr(x, y)
            cross_day.append(
                {
                    "factor": fname,
                    "pair": f"{d1}→{d2}",
                    "n_overlap": len(common),
                    "spearman_rho": float(rho),
                    "p_value": float(pval),
                }
            )

    # Cross-day stability summary per factor
    stability_agg: dict[str, dict[str, float]] = {}
    if cross_day:
        cdf = pd.DataFrame(cross_day)
        for fname, g in cdf.groupby("factor"):
            stability_agg[fname] = {
                "mean_rho": round(float(g["spearman_rho"].mean()), 4),
                "min_rho": round(float(g["spearman_rho"].min()), 4),
                "max_rho": round(float(g["spearman_rho"].max()), 4),
                "n_pairs": len(g),
                "min_p_value": round(float(g["p_value"].min()), 6),
            }

    # Daily rank IC timeseries vs forward 1d returns (if available)
    ic_series: dict[str, dict[str, Any]] = {}
    if not returns_panel.empty:
        evaluator = FactorEval()
        for fname in factors:
            per_date = factor_dfs.get(fname)
            if not per_date:
                continue
            avail_dates = sorted(per_date.keys())
            avail_returns_dates = [
                d for d in avail_dates if pd.Timestamp(d) in returns_panel.index
            ]
            if len(avail_returns_dates) < 2:
                continue
            # Build a date×symbol mini-panel limited to these dates
            series_list = []
            for d in avail_returns_dates:
                series_list.append(per_date[d])
            mini = pd.DataFrame(
                series_list, index=[pd.Timestamp(d) for d in avail_returns_dates]
            )
            mini = mini.reindex(columns=returns_panel.columns, level=0)
            # Align
            ret_aligned = returns_panel.loc[mini.index]
            ic = evaluator.ic(mini, ret_aligned, method="rank", min_stocks=30)
            ic_summary = evaluator.ic_summary(ic)
            series_clean = [
                {"date": str(ts.date()), "ic": float(v)}
                for ts, v in ic.dropna().items()
            ]
            ic_series[fname] = {
                "summary": ic_summary,
                "series": series_clean,
            }

    return {
        "cross_day": cross_day,
        "stability_summary": stability_agg,
        "ic_series": ic_series,
    }


# ── 3. Anomaly detection (z-score > threshold) ─────────────────────────


def _detect_anomalies(
    factor_dfs: dict[str, dict[str, pd.DataFrame]],
    dates: list[str],
    threshold: float,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for fname, per_date in factor_dfs.items():
        # Pool mean/std across dates
        pooled = pd.concat([s.dropna() for s in per_date.values() if s is not None])
        if pooled.empty:
            continue
        mu, sigma = float(pooled.mean()), float(pooled.std())
        if sigma == 0:
            continue
        flagged: list[dict[str, Any]] = []
        for d in dates:
            series = per_date.get(d)
            if series is None or series.empty:
                continue
            z = (series - mu) / sigma
            mask = z.abs() > threshold
            for sym, zval in zip(series.index[mask], z[mask], strict=False):
                flagged.append(
                    {
                        "date": d,
                        "symbol": str(sym),
                        "z_score": round(float(zval), 4),
                        "raw_value": round(float(series.loc[sym]), 6),
                    }
                )
        flagged.sort(key=lambda r: -abs(r["z_score"]))
        out[fname] = flagged
    return out


# ── 4. Factor correlations (pooled across dates) ───────────────────────


def _compute_correlation(
    factor_dfs: dict[str, dict[str, pd.DataFrame]],
    dates: list[str],
    factors: list[str],
) -> dict[str, Any]:
    if len(factors) < 2:
        return {"matrix": {}}

    pooled: dict[str, pd.Series] = {}
    for fname in factors:
        per_date = factor_dfs.get(fname)
        if not per_date:
            continue
        # Stack to a single series indexed by (date, symbol)
        stacked = []
        for d in dates:
            s = per_date.get(d)
            if s is None or s.empty:
                continue
            ds = s.copy()
            ds.index = pd.MultiIndex.from_product(
                [[d], ds.index], names=["date", "symbol"]
            )
            stacked.append(ds)
        if stacked:
            pooled[fname] = pd.concat(stacked)

    if len(pooled) < 2:
        return {"matrix": {}}

    df = pd.DataFrame(pooled)
    corr = df.corr(method="spearman").round(4)
    # Convert to {factor_a: {factor_b: rho}}
    matrix: dict[str, dict[str, float]] = {}
    for a in corr.index:
        matrix[str(a)] = {str(b): float(corr.loc[a, b]) for b in corr.columns}

    high_pairs: list[dict[str, Any]] = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            rho = float(corr.loc[a, b])
            if abs(rho) >= 0.7:
                high_pairs.append({"a": str(a), "b": str(b), "rho": rho})
    high_pairs.sort(key=lambda r: -abs(r["rho"]))

    return {"matrix": matrix, "high_pairs": high_pairs}


# ── Output writers ─────────────────────────────────────────────────────


def _write_result(output_dir: Path, result: dict[str, Any]) -> None:
    with (output_dir / "result.json").open("w") as f:
        json.dump(result, f, indent=2, default=str)


def _write_report(
    output_dir: Path,
    result: dict[str, Any],
    now: datetime,
    args: argparse.Namespace,
) -> None:
    lines: list[str] = [
        "# Eval Weekly — 因子维度深度周报",
        "",
        f"- **生成时间**: {now.isoformat()}",
        f"- **日期**: {', '.join(result['dates'])}",
        f"- **因子**: {', '.join(result['factors'])} ({len(result['factors'])} 个)",
    ]
    if result.get("missing_factors"):
        lines.append(f"- **缺失因子**: {', '.join(result['missing_factors'])}")
    lines += [
        f"- **z-score 阈值**: {result['anomaly_threshold']}",
        "",
        "## 1. 截面值分布",
        "",
        "| Factor | Date | Count | Null% | Mean | Std | Min | q25 | q50 | q75 | Max | Skew | Kurt |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["distribution"]:
        lines.append(
            f"| {row['factor']} | {row['date']} | {row['count']} | {row['null_pct']:.2f} | "
            f"{row['mean']:.4g} | {row['std']:.4g} | {row['min']:.4g} | "
            f"{row['q25']:.4g} | {row['q50']:.4g} | {row['q75']:.4g} | "
            f"{row['max']:.4g} | {row['skew']:.2f} | {row['kurtosis']:.2f} |"
        )
    lines.append("")

    lines += [
        "## 2. 跨天稳定性 (Spearman + 截面 IC)",
        "",
        "### 2.1 Cross-day Spearman 摘要",
        "",
        "| Factor | Mean ρ | Min ρ | Max ρ | N Pairs | Min p-value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for fname, stats in result["stability"]["stability_summary"].items():
        lines.append(
            f"| {fname} | {stats['mean_rho']:.4f} | {stats['min_rho']:.4f} | "
            f"{stats['max_rho']:.4f} | {stats['n_pairs']} | {stats['min_p_value']:.2e} |"
        )
    lines.append("")

    ic_series = result["stability"].get("ic_series", {})
    if ic_series:
        lines += [
            "### 2.2 截面 Rank IC 时序摘要 (vs 1d forward returns)",
            "",
            "| Factor | Mean IC | Std IC | IR | t-stat | p-value | Pos% | N |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for fname, info in ic_series.items():
            s = info["summary"]
            lines.append(
                f"| {fname} | {s['mean_ic']:.4f} | {s['std_ic']:.4f} | "
                f"{s['ir']:.2f} | {s['t_stat']:.2f} | {s['p_value']:.4f} | "
                f"{s['pos_pct']:.2%} | {s['n_days']} |"
            )
        lines.append("")

    lines += [
        f"## 3. 异常检测 (z-score > {result['anomaly_threshold']})",
        "",
        "| Factor | N Anomalies | Top 5 (date@symbol, z, raw) |",
        "|---|---:|---|",
    ]
    for fname, items in result["anomalies"].items():
        if not items:
            lines.append(f"| {fname} | 0 | — |")
            continue
        top5 = items[:5]
        s = "; ".join(
            f"{x['date']}@{x['symbol']} (z={x['z_score']}, v={x['raw_value']})"
            for x in top5
        )
        lines.append(f"| {fname} | {len(items)} | {s} |")
    lines.append("")

    lines += [
        "## 4. 因子间相关性 (Spearman, 跨天池化)",
        "",
    ]
    matrix = result["correlation"].get("matrix", {})
    if matrix:
        keys = list(matrix.keys())
        header = "| | " + " | ".join(keys) + " |"
        sep = "|---|" + "|".join(["---:"] * len(keys)) + "|"
        lines += [header, sep]
        for k in keys:
            row = [f"{matrix[k][k2]:.4f}" for k2 in keys]
            lines.append(f"| **{k}** | " + " | ".join(row) + " |")
        lines.append("")

        high = result["correlation"].get("high_pairs", [])
        if high:
            lines += [
                "### 高相关性对 (|ρ| ≥ 0.7)",
                "",
                "| Factor A | Factor B | ρ |",
                "|---|---|---:|",
            ]
            for pair in high:
                lines.append(f"| {pair['a']} | {pair['b']} | {pair['rho']:.4f} |")
            lines.append("")

    lines += [
        "---",
        f"_Generated by `analysis-v2 eval weekly` at {now.isoformat()}_",
    ]

    with (output_dir / "report.md").open("w") as f:
        f.write("\n".join(lines) + "\n")


def _write_manifest(
    output_dir: Path,
    args: argparse.Namespace,
    result: dict[str, Any],
    run_id: str,
    now: datetime,
) -> None:
    git_sha = "unknown"
    try:
        git_sha = _sp.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=_sp.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass

    manifest = {
        "command": "eval weekly",
        "args": {
            "dates": args.dates,
            "latest": args.latest,
            "factors": args.factors,
            "anomaly_threshold": args.anomaly_threshold,
            "output": args.output,
        },
        "resolved_dates": result["dates"],
        "resolved_factors": result["factors"],
        "exit_code": 0,
        "run_id": run_id,
        "time": now.isoformat(),
        "git_sha": git_sha,
    }
    with (output_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2, default=str)
