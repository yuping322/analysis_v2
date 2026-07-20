"""Report CLI commands: market health report, weekly digest, run comparison."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable

from analysis_v2 import api
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.console import err, out
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.core.run_context import get_run_context


def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _cmd_market(args: Any) -> dict[str, Any]:
    start = args.start or "2025-01-01"
    end = args.end or _now_str()

    result: dict[str, Any] = {
        "report_type": "market_health",
        "period": f"{start} to {end}",
        "sections": {},
    }

    market = api.load_market_data(start=start, end=end)
    close = market.get("close")
    volume = market.get("volume")

    result["sections"]["market_overview"] = _section_market_overview(close)
    result["sections"]["valuation"] = _section_valuation(start, end)
    result["sections"]["breadth"] = _section_breadth(close)
    result["sections"]["sentiment"] = _section_sentiment(volume)
    result["sections"]["factor_performance"] = _section_factors(start, end)

    return {"exit_code": 0, "report": result}


def _section_market_overview(close: pd.DataFrame | None) -> dict[str, Any]:
    if close is None or close.empty:
        return {"error": "No close data available"}

    indices = [
        c
        for c in close.columns
        if any(x in c for x in ("000001", "399001", "399006", "000688"))
    ]
    perf = {}
    for idx in indices[:4]:
        s = close[idx].dropna()
        if len(s) > 1:
            ret = float((s.iloc[-1] / s.iloc[0] - 1) * 100)
            perf[idx] = round(ret, 2)

    return {
        "index_performance": perf,
        "n_trading_days": len(close),
        "n_stocks_tracked": int(close.shape[1]),
    }


def _section_valuation(start: str, end: str) -> dict[str, Any]:
    try:
        cache = FactorCache()
        pb = cache.get("pb_ratio", start=start, end=end)
        pe = cache.get("pe_ratio", start=start, end=end)
    except Exception as e:
        return {"error": str(e)}

    val: dict[str, Any] = {}
    if pb is not None and not pb.empty:
        val["pb_median"] = round(float(pb.median().median()), 2)
        val["pb_p25"] = round(float(pb.quantile(0.25).median()), 2)
        val["pb_p75"] = round(float(pb.quantile(0.75).median()), 2)
    if pe is not None and not pe.empty:
        val["pe_median"] = round(float(pe.median().median()), 2)
    return val


def _section_breadth(close: pd.DataFrame | None) -> dict[str, Any]:
    if close is None or close.empty:
        return {"error": "No close data available"}
    try:
        daily = close.pct_change().iloc[1:]
        advances = (daily > 0).sum(axis=1)
        declines = (daily < 0).sum(axis=1)
        total = advances + declines
        total = total.replace(0, 1)
        ad_ratio = (advances / total).dropna()

        return {
            "avg_advance_pct": round(float(advances.mean()), 0),
            "avg_decline_pct": round(float(declines.mean()), 0),
            "avg_ad_ratio": round(float(ad_ratio.mean()), 3),
            "latest_ad_ratio": round(float(ad_ratio.iloc[-1]), 3),
        }
    except Exception as e:
        return {"error": str(e)}


def _section_sentiment(volume: pd.DataFrame | None) -> dict[str, Any]:
    if volume is None or volume.empty:
        return {"error": "No volume data available"}
    try:
        daily_total = volume.sum(axis=1)
        return {
            "avg_daily_volume": round(float(daily_total.mean()), 0),
            "latest_daily_volume": round(float(daily_total.iloc[-1]), 0),
        }
    except Exception as e:
        return {"error": str(e)}


def _section_factors(start: str, end: str) -> dict[str, Any]:
    try:
        factors = _list_available_factors(start, end)
        return {
            "n_available": factors.get("n_available", 0),
            "total_factors": factors.get("total_factors", 0),
        }
    except Exception as e:
        return {"error": str(e)}


def _list_available_factors(start: str, end: str) -> dict[str, Any]:
    try:
        facts = api.factor_availability(start=start, end=end)
        n_avail = sum(
            1
            for v in facts.values()
            if isinstance(v, dict) and v.get("available", False)
        )
        return {"n_available": n_avail, "total_factors": len(facts)}
    except Exception:
        return {"error": "Could not load factor availability"}


def _cmd_weekly(args: Any) -> dict[str, Any]:
    end = args.end or _now_str()
    start = args.start or (pd.Timestamp(end) - pd.Timedelta(days=7)).strftime(
        "%Y-%m-%d"
    )

    result: dict[str, Any] = {
        "report_type": "weekly_digest",
        "period": f"{start} to {end}",
        "sections": {},
    }
    result["sections"]["factor_availability"] = _list_available_factors(start, end)
    return {"exit_code": 0, "report": result}


def _cmd_compare(args: Any) -> dict[str, Any]:
    runs = [r.strip() for r in (args.runs or "").split(",") if r.strip()]
    if len(runs) < 2:
        return {"exit_code": 1, "error": "Need at least 2 run IDs for comparison"}

    temp_dir = Path(CACHE_DIR) / "temp"
    results: dict[str, Any] = {}
    for run in runs:
        manifest_path: Path | None = None
        for d in temp_dir.rglob(f"{run}/manifest.json"):
            manifest_path = d
            break
        if manifest_path is not None:
            try:
                results[run] = json.loads(manifest_path.read_text())
            except Exception:
                results[run] = {"error": "Cannot read manifest"}
        else:
            results[run] = {"error": f"Run {run} not found"}

    return {"exit_code": 0, "comparison": results}


def _pretty_print(result: dict[str, Any]) -> None:
    report = result.get("report", result)
    period = report.get("period", "")
    out(f"# Market Health Report ({period})\n")

    for section_name, section_data in report.get("sections", {}).items():
        title = section_name.replace("_", " ").title()
        out(f"## {title}\n")
        if isinstance(section_data, dict):
            if "error" in section_data:
                out(f"WARNING: {section_data['error']}\n")
            else:
                for k, v in section_data.items():
                    label = k.replace("_", " ").replace("n ", "# ").title()
                    out(f"- **{label}**: {v}")
                out()
        elif isinstance(section_data, list):
            for item in section_data:
                out(f"- {item}")
            out()
        else:
            out(f"{section_data}\n")


def _render_human(cmd: str, result: dict[str, Any]) -> None:  # noqa: ARG001
    if result.get("exit_code", 0) != 0:
        err(result.get("error", "Unknown error"))
        return
    ctx = get_run_context()
    ctx.save_result(result)
    _pretty_print(result)
    out(f"\nReport saved to {ctx.result_path}")


def _wrap_handler(
    fn: Callable[..., dict[str, Any]], cmd: str
) -> Callable[..., int]:
    def wrapper(args: Any) -> int:
        result = fn(args)
        exit_code = result.get("exit_code", 0)
        if getattr(args, "json", False):
            payload = {k: v for k, v in result.items() if k != "exit_code"}
            out(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        else:
            _render_human(cmd, result)
        return exit_code
    return wrapper


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "report",
        help="Generate reports: market health, weekly digest, run comparison",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    m_parser = sub.add_parser("market", help="Comprehensive market health report")
    m_parser.add_argument("--start", default="2025-01-01", help="Start date")
    m_parser.add_argument("--end", default=None, help="End date (default: today)")
    m_parser.add_argument("--json", action="store_true", help="JSON output")
    m_parser.set_defaults(handler=_wrap_handler(_cmd_market, "market"))

    w_parser = sub.add_parser("weekly", help="Weekly factor performance digest")
    w_parser.add_argument(
        "--start", default=None, help="Start date (default: 7 days ago)"
    )
    w_parser.add_argument("--end", default=None, help="End date (default: today)")
    w_parser.set_defaults(handler=_wrap_handler(_cmd_weekly, "weekly"))

    c_parser = sub.add_parser("compare", help="Compare results from multiple runs")
    c_parser.add_argument("--runs", required=True, help="Comma-separated run IDs")
    c_parser.set_defaults(handler=_wrap_handler(_cmd_compare, "compare"))
