"""Strategy domain — daily stock picks and paper trading tracker.

Migrated from scripts/strategy_a/src/{daily_picks,tracker}.py.

Subcommands:
  picks        生成今日选股推荐（基于 strategy_registry + FactorCache + build_composite）
  paper-trade  纸质交易跟踪（持仓、换手率、累计表现）

Handlers return `dict[str, Any]` (with `exit_code` key). The `register()`
function wraps each handler so the CLI main entry point still receives
an int exit code while the framework handles JSON / human output rendering
from the dict payload.
"""

import argparse
import json
import logging
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.ml.platform.components.strategy.strategy_registry import (
    ALL_STRATEGIES,
)
from analysis_v2.ml.platform.primitives.cross_sectional import build_composite

from ._console import err, out

logger = logging.getLogger(__name__)

_STRATEGY_ALIASES: dict[str, str] = {
    "P1": "P1_ConcentratedV1",
    "P2": "P2_ConcentratedV2",
    "P3": "P3_ConcentratedV3",
    "P4": "P4_BestV5",
    "P5": "P5_CleanV1",
    "P6": "P6_SecondSalaryV1",
    "P6v2": "P6v2_V5RiskControl",
    "P7": "P7_SizePremium",
    "P10": "P10_QualityValue",
    "P11": "P11_DividendLowVol",
    "F1": "F1_CorrOnly",
    "F2": "F2_CorrVol60",
    "F3": "F3_ValPbCorr",
    "F4": "F4_LlrLow",
    "F5": "F5_V34a",
    "S1": "S1_CorrCore",
    "S2": "S2_ValStable",
    "S3": "S3_XaRisk",
    "S4": "S4_Composite",
    "S5": "S5_Quick",
    "S6": "S6_Full",
    "S7": "S7_Combo_S8_S3",
    "S8": "S8_GrowthDefense",
    "S12": "S12_StrategyA",
    "S16": "S16_QualityGrowth",
    "C1": "C1_VolumeFilter",
    "C2": "C2_EnhancedRegime",
    "C3": "C3_VFFactor",
    "C4": "C4_RegimeFactor",
    "C5": "C5_RegimeAlphaForge",
    "C6": "C6_CompositeAlpha",
    "C7": "C7_Adaptive",
    "JQ1": "JQ1_MoneyFlow",
    "JQ2": "JQ2_QualityValue",
    "JQ3": "JQ3_MultiAlpha",
}

TRADE_DOMAIN = "strategy_paper_trade"
PAPER_TRADE_DIR: Path = TEMP_DIR / TRADE_DOMAIN
_DATE_FMT = "%Y-%m-%d"
_TODAY_STR = datetime.now(timezone.utc).strftime(_DATE_FMT)


def _today_str() -> str:
    return _TODAY_STR


def _widen_start(target: str, days: int = 30) -> str:
    try:
        return (
            datetime.strptime(target, _DATE_FMT).replace(tzinfo=timezone.utc)
            - timedelta(days=days)
        ).strftime(_DATE_FMT)
    except ValueError:
        return target


def _resolve_strategy(strategy_name: str) -> tuple[dict[str, float], list[str]] | None:
    resolved = _STRATEGY_ALIASES.get(strategy_name, strategy_name)
    meta = ALL_STRATEGIES.get(resolved)
    if meta is None:
        err(f"Unknown strategy: {strategy_name}. Available: {sorted(ALL_STRATEGIES)}")
        return None
    return dict(meta.weights), list(meta.factors_needed)


def _load_factor_panels(
    factor_names: list[str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    cache = FactorCache()
    panels: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        try:
            panel = cache.get(name, start=start, end=end)
        except Exception as exc:
            logger.warning("FactorCache.get(%s) failed: %s", name, exc)
            continue
        if panel is not None and not panel.empty:
            panels[name] = panel
    return panels


def _load_close_panel(start: str, end: str) -> pd.DataFrame | None:
    cache = FactorCache()
    try:
        ohlcv = cache.load_market_panel(start=start, end=end)
    except Exception as exc:
        logger.warning("FactorCache.load_market_panel failed: %s", exc)
        return None
    if not ohlcv or "close" not in ohlcv:
        return None
    close = ohlcv["close"]
    return close if close is not None and not close.empty else None


def _select_target_date(composite: pd.DataFrame, target: str) -> str | None:
    if composite is None or composite.empty:
        return None
    if target in composite.index:
        return target
    dates = composite.index[composite.index <= target]
    if len(dates) == 0:
        return None
    latest = dates[-1]
    return str(latest.date()) if hasattr(latest, "date") else str(latest)


def _topk_from_row(row: pd.Series, top_k: int) -> pd.DataFrame:
    ranked = row.dropna().sort_values(ascending=False)
    k = min(top_k, len(ranked))
    df = ranked.head(k).reset_index()
    df.columns = ["symbol", "score"]
    return df


def _load_factors_and_close(
    factor_names: list[str],
    target: str,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    panels = _load_factor_panels(factor_names, start=target, end=target)
    if not panels:
        panels = _load_factor_panels(
            factor_names, start=_widen_start(target), end=target
        )
    close = _load_close_panel(start=target, end=target)
    if close is None:
        close = _load_close_panel(start=_widen_start(target), end=target)
    return panels, close


def _build_picks_composite(
    panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    close: pd.DataFrame | None,
    target: str,
) -> pd.DataFrame | None:
    if panels:
        return build_composite(panels, weights, close)
    if close is not None:
        return close.copy()
    err(f"No factor or market data available for {target}.")
    return None


def _resolve_date(composite: pd.DataFrame, target: str) -> str | None:
    resolved = _select_target_date(composite, target)
    if resolved is None:
        err(f"No data on or before {target}.")
    return resolved


def _compute_turnover(
    cur: set[str], prev: set[str] | None
) -> tuple[set[str], set[str], float | None]:
    if prev is None:
        return cur, set(), None
    new_entries = cur - prev
    removed = prev - cur
    denom = len(cur) or 1
    turnover = (len(new_entries) + len(removed)) / (2 * denom)
    return new_entries, removed, turnover


def _load_previous_picks(strategy_dir: Path) -> set[str] | None:
    prev_file = strategy_dir / "latest.csv"
    if not prev_file.exists():
        return None
    try:
        df = pd.read_csv(prev_file)
    except Exception as exc:
        logger.warning("Failed to read %s: %s", prev_file, exc)
        return None
    if "symbol" in df.columns:
        return set(df["symbol"].dropna().astype(str).tolist())
    return None


def _save_current_picks(
    strategy_dir: Path,
    picks_df: pd.DataFrame,
    date: str,
) -> tuple[Path, Path]:
    strategy_dir.mkdir(parents=True, exist_ok=True)
    dated = strategy_dir / f"{date}.csv"
    latest = strategy_dir / "latest.csv"
    picks_df.to_csv(dated, index=False)
    picks_df.to_csv(latest, index=False)
    return dated, latest


def _strategy_trade_dir(strategy: str) -> Path:
    safe_name = strategy.replace("/", "_").replace(" ", "_")
    return PAPER_TRADE_DIR / safe_name


def _cmd_daily_picks(args: argparse.Namespace) -> dict[str, Any]:
    """Generate today's top-K picks for the given strategy.

    Returns:
        dict with keys: strategy, date, top_k, n_picks, picks (list[dict]),
        exit_code, output_file (optional).
    """
    strategy: str = args.strategy
    top_k: int = args.top_k
    output_path = Path(args.output) if args.output else None
    target = args.date or _today_str()

    resolved = _resolve_strategy(strategy)
    if resolved is None:
        return {"exit_code": 1, "error": f"Unknown strategy: {strategy}"}
    weights, factor_names = resolved

    panels, close = _load_factors_and_close(factor_names, target)
    composite = _build_picks_composite(panels, weights, close, target)
    if composite is None or composite.empty:
        return {"exit_code": 1, "error": f"No data available for {target}"}

    date = _resolve_date(composite, target)
    if date is None:
        return {"exit_code": 1, "error": f"No valid date on or before {target}"}

    row = composite.loc[date]
    picks_df = _topk_from_row(row, top_k)
    records = picks_df.to_dict(orient="records")

    result: dict[str, Any] = {
        "exit_code": 0,
        "strategy": strategy,
        "date": date,
        "top_k": top_k,
        "n_picks": len(records),
        "picks": records,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        picks_df.to_csv(output_path, index=False)
        result["output_file"] = str(output_path.resolve())

    return result


def _init_paper_trade(strategy: str) -> dict[str, Any]:
    """Initialize (or wipe) paper-trade state for strategy."""
    strategy_dir = _strategy_trade_dir(strategy)
    strategy_dir.mkdir(parents=True, exist_ok=True)

    removed: list[str] = []
    csv_files = list(strategy_dir.glob("*.csv"))
    for f in csv_files:
        try:
            f.unlink()
            removed.append(f.name)
        except OSError as exc:  # noqa: PERF203
            logger.warning("Failed to unlink %s: %s", f, exc)

    empty = pd.DataFrame(columns=["symbol", "score", "date"])
    empty.to_csv(strategy_dir / "latest.csv", index=False)

    return {
        "exit_code": 0,
        "strategy": strategy,
        "dir": str(strategy_dir),
        "cleared": removed,
    }


def _summarize_one_strategy(sdir: Path) -> dict[str, Any]:
    latest = sdir / "latest.csv"
    if not latest.exists():
        return {
            "strategy": sdir.name,
            "n_positions": 0,
            "latest_date": None,
            "latest_file": None,
            "turnover": None,
            "new_entries": 0,
            "removed": 0,
        }
    try:
        cur_df = pd.read_csv(latest)
    except Exception as exc:
        logger.warning("Failed to read %s: %s", latest, exc)
        return {
            "strategy": sdir.name,
            "n_positions": 0,
            "latest_date": None,
            "latest_file": str(latest),
            "turnover": None,
            "new_entries": 0,
            "removed": 0,
        }

    n_positions = len(cur_df) if "symbol" in cur_df.columns else 0
    cur_set = (
        set(cur_df["symbol"].dropna().astype(str).tolist())
        if "symbol" in cur_df.columns
        else set()
    )
    latest_date = (
        str(cur_df["date"].iloc[0])
        if "date" in cur_df.columns and not cur_df.empty
        else None
    )
    dated_files = sorted(
        (f for f in sdir.glob("*.csv") if f.name != "latest.csv"),
        key=lambda p: p.name,
    )
    prev_set: set[str] | None = None
    if len(dated_files) >= 2:
        try:
            prev_df = pd.read_csv(dated_files[-2])
            if "symbol" in prev_df.columns:
                prev_set = set(prev_df["symbol"].dropna().astype(str).tolist())
        except Exception as exc:
            logger.warning("Failed to read prior %s: %s", dated_files[-2], exc)

    _, _, turnover = _compute_turnover(cur_set, prev_set)
    new_entries, removed, _ = _compute_turnover(cur_set, prev_set)

    return {
        "strategy": sdir.name,
        "n_positions": n_positions,
        "latest_date": latest_date,
        "latest_file": str(latest),
        "turnover": turnover,
        "new_entries": len(new_entries),
        "removed": len(removed),
    }


def _report_paper_trade(strategy: str | None) -> dict[str, Any]:
    """Scan paper-trade directory for all strategies (or just one)."""
    if not PAPER_TRADE_DIR.exists():
        return {
            "exit_code": 1,
            "error": (
                f"No paper-trade data found at {PAPER_TRADE_DIR}. "
                "Run `analysis-v2 strategy paper-trade --init --strategy <name>` first."
            ),
        }

    if strategy:
        dirs = [_strategy_trade_dir(strategy)]
        if not dirs[0].exists():
            return {
                "exit_code": 1,
                "error": f"No paper-trade data for '{strategy}' at {dirs[0]}",
            }
    else:
        dirs = sorted(d for d in PAPER_TRADE_DIR.iterdir() if d.is_dir())
        if not dirs:
            return {
                "exit_code": 1,
                "error": f"No strategy subdirectories under {PAPER_TRADE_DIR}.",
            }

    summaries = [_summarize_one_strategy(d) for d in dirs]
    return {"exit_code": 0, "strategies": summaries}


def _paper_trade_snapshot(strategy: str, date: str, top_k: int) -> dict[str, Any]:
    """Run picks for `date` and persist snapshot, computing turnover vs prior."""
    resolved = _resolve_strategy(strategy)
    if resolved is None:
        return {"exit_code": 1, "error": f"Unknown strategy: {strategy}"}
    weights, factor_names = resolved

    panels, close = _load_factors_and_close(factor_names, date)
    composite = _build_picks_composite(panels, weights, close, date)
    if composite is None or composite.empty:
        return {"exit_code": 1, "error": f"No data available for {date}"}

    resolved_date = _resolve_date(composite, date)
    if resolved_date is None:
        return {"exit_code": 1, "error": f"No valid date on or before {date}"}

    row = composite.loc[resolved_date]
    picks_df = _topk_from_row(row, top_k)
    picks_df["date"] = resolved_date

    sdir = _strategy_trade_dir(strategy)
    prev_symbols = _load_previous_picks(sdir)
    cur_symbols = set(picks_df["symbol"].tolist())
    new_entries, removed, turnover = _compute_turnover(cur_symbols, prev_symbols)
    dated_path, latest_path = _save_current_picks(sdir, picks_df, resolved_date)

    return {
        "exit_code": 0,
        "strategy": strategy,
        "date": resolved_date,
        "top_k": top_k,
        "n_picks": len(picks_df),
        "turnover": turnover,
        "new_entries": sorted(new_entries),
        "removed": sorted(removed),
        "picks": picks_df.to_dict(orient="records"),
        "dated_file": str(dated_path),
        "latest_file": str(latest_path),
        "first_run": prev_symbols is None,
    }


def _cmd_paper_trade(args: argparse.Namespace) -> dict[str, Any]:
    """Dispatch paper-trade sub-actions: --init / --report / snapshot."""
    strategy: str | None = args.strategy

    if args.init:
        if not strategy:
            return {"exit_code": 1, "error": "--init requires --strategy"}
        return _init_paper_trade(strategy)
    if args.report:
        return _report_paper_trade(strategy)
    if not strategy:
        return {
            "exit_code": 1,
            "error": "paper-trade requires --init (with --strategy), --report, or --strategy.",
        }
    target = args.date or _today_str()
    return _paper_trade_snapshot(strategy, target, args.top_k)


def _render_picks_human(result: dict[str, Any]) -> None:
    """Pretty-print daily-picks result to console."""
    out()
    out(
        f"=== {result['strategy']} Top-{result['top_k']} picks for {result['date']} ==="
    )
    out()
    picks = result.get("picks", [])
    if not picks:
        out("  (no picks — insufficient data)")
    else:
        df = pd.DataFrame(picks)
        out(df.to_string(index=False))
    out()
    if "output_file" in result:
        out(f"Saved to {result['output_file']}")
        out()


def _render_init_human(result: dict[str, Any]) -> None:
    out(f"Initialized paper trade record for '{result['strategy']}' at {result['dir']}")
    cleared = result.get("cleared", [])
    if cleared:
        out(f"  Cleared {len(cleared)} prior snapshot(s): {', '.join(cleared)}")


def _render_report_human(result: dict[str, Any]) -> None:
    summaries = result.get("strategies", [])
    out("\n=== Paper Trade Report ===")
    for s in summaries:
        out(f"Strategy: {s['strategy']}")
        out(f"  Positions: {s['n_positions']}")
        out(f"  Latest date: {s['latest_date']}")
        out(f"  Latest file: {s['latest_file']}")
        if s["turnover"] is not None:
            out(f"  Turnover vs prior: {s['turnover']:.2%}")
            out(f"  New entries: {s['new_entries']}  Removed: {s['removed']}")
        else:
            out("  (no prior snapshot for turnover comparison)")


def _render_snapshot_human(result: dict[str, Any]) -> None:
    out(f"\n=== {result['strategy']} Tracker — {result['date']} ===")
    out(f"  Top-{result['top_k']} picks: {result['n_picks']} stocks")
    if result.get("first_run"):
        out("  (No previous picks — first run)")
    else:
        turnover = result["turnover"]
        out(
            f"  Turnover vs last period: {turnover:.1%}" if turnover is not None else ""
        )
        out(f"  New entries: {len(result['new_entries'])}")
        out(f"  Removed: {len(result['removed'])}")
    out(f"\nPicks (top {result['n_picks']}):")
    picks = result.get("picks", [])
    if picks:
        out(pd.DataFrame(picks).to_string(index=False))
    out(f"\nSaved to {result['latest_file']}")


def _render_human(cmd: str, result: dict[str, Any]) -> None:
    """Route dict result to the per-command human-readable renderer."""
    if result.get("exit_code", 0) != 0:
        err(result.get("error", "Unknown error"))
        return
    if cmd == "picks":
        _render_picks_human(result)
    elif cmd == "paper-trade" and "strategies" in result:
        _render_report_human(result)
    elif cmd == "paper-trade" and "dir" in result and "cleared" in result:
        _render_init_human(result)
    elif cmd == "paper-trade":
        _render_snapshot_human(result)
    else:
        out(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def _wrap_handler(
    fn: Callable[[argparse.Namespace], dict[str, Any]], cmd: str
) -> Callable[[argparse.Namespace], int]:
    """Convert a dict-returning handler into an int-returning one for CLI main().

    - With --json: emit the full dict as JSON to stdout.
    - Otherwise: route to the per-command human-readable renderer.
    - Always: return `exit_code` from the dict.
    """

    def wrapper(args: argparse.Namespace) -> int:
        result = fn(args)
        exit_code = result.get("exit_code", 0)
        if getattr(args, "json", False):
            payload = {k: v for k, v in result.items() if k != "exit_code"}
            out(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        else:
            _render_human(cmd, result)
        return exit_code

    return wrapper


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "strategy",
        help="策略管理：每日选股 / 纸质交易跟踪",
    )
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    pp = sub.add_parser("picks", help="生成今日选股推荐（支持 P1/S4/S8 等简称）")
    pp.add_argument(
        "--strategy",
        "-s",
        required=True,
        help="策略名称，支持简称: P1, P2, ..., S4, S8, C1, ..., JQ1 等",
    )
    pp.add_argument("--top-k", type=int, default=10, help="选股数量 (默认 10)")
    pp.add_argument("--date", default=None, help="日期 YYYY-MM-DD，默认今天")
    pp.add_argument("--output", "-o", default=None, help="输出 CSV 路径")
    pp.set_defaults(handler=_wrap_handler(_cmd_daily_picks, "picks"))

    pt = sub.add_parser("paper-trade", help="纸质交易跟踪（首次使用加 --init --strategy <名>）")
    pt.add_argument(
        "--init", action="store_true", help="初始化新的纸质交易记录 (需配合 --strategy)"
    )
    pt.add_argument(
        "--report",
        action="store_true",
        help="生成交易报告 (跨所有策略或指定 --strategy)",
    )
    pt.add_argument("--strategy", "-s", default=None, help="策略名称")
    pt.add_argument(
        "--top-k", type=int, default=10, help="选股数量 (默认 10，仅在快照模式下生效)"
    )
    pt.add_argument(
        "--date", default=None, help="日期 YYYY-MM-DD (仅在快照模式下生效，默认今天)"
    )
    pt.add_argument(
        "--output-dir",
        default=None,
        help="输出目录 (默认 data_cache/temp/strategy_paper_trade/)",
    )
    pt.set_defaults(handler=_wrap_handler(_cmd_paper_trade, "paper-trade"))

    # ── compare-all: Run comprehensive strategy comparison ───────────
    ca = sub.add_parser(
        "compare-all",
        help="运行全面策略比较 (scripts/compare_all_strategies.py)",
    )
    ca.add_argument(
        "--real-data", action="store_true",
        help="加载真实市场数据 (默认合成数据, 约 30s)",
    )
    ca.add_argument("--group", default="all",
                    choices=["all", "baseline", "new_factor", "single",
                             "combined", "production", "legacy",
                             "migrated_jq", "fusion"],
                    help="策略组过滤 (默认 all)")
    ca.add_argument("--start", default="2024-01-01", help="回测起始日")
    ca.add_argument("--end", default="2024-12-31", help="回测结束日")
    ca.add_argument("--top-k", type=int, default=30, help="每期持仓数量 (默认 30)")
    ca.add_argument("--cost-bp", type=float, default=0.8, help="交易成本 bps (默认 0.8)")
    ca.add_argument("--include-ic", action="store_true", help="包含因子 IC 分析")
    ca.add_argument("--rebalances", nargs="+", default=["10d"],
                    help="调仓频率 (默认 10d)")
    ca.set_defaults(handler=_wrap_handler(_cmd_compare_all, "compare-all"))


def _repo_root() -> Path:
    """analysis_v2/cli_commands/<here> → repo root."""
    return Path(__file__).resolve().parents[2]


def _cmd_compare_all(args: argparse.Namespace) -> dict[str, Any]:
    """Delegate to scripts/compare_all_strategies.py; report run dir."""
    repo = _repo_root()
    script = repo / "scripts" / "compare_all_strategies.py"
    if not script.exists():
        return {"exit_code": 1, "error": f"Missing script: {script}"}

    cmd = [
        sys.executable, str(script),
        "--group", args.group,
        "--start", args.start, "--end", args.end,
        "--top-k", str(args.top_k), "--cost-bp", str(args.cost_bp),
        "--rebalances", *args.rebalances,
    ]
    if args.real_data:
        cmd.append("--real-data")
    if args.include_ic:
        cmd.append("--include-ic")

    proc = subprocess.run(  # noqa: S603 — sys.executable + local script
        cmd, cwd=repo, capture_output=True, text=True, check=False,
    )

    # Locate latest canonical pointer (compare_all_strategies.py writes it)
    latest = repo / "data_cache" / "temp" / "strategy" / "compare_all_latest"
    manifest_path = latest / "manifest.json" if latest.exists() else None
    summary = {
        "exit_code": proc.returncode,
        "strategy_count": 0,
        "elapsed_sec": 0.0,
        "report_path": None,
        "manifest_path": None,
        "log_tail": proc.stdout[-500:] if proc.stdout else "",
        "log_stderr_tail": proc.stderr[-300:] if proc.stderr else "",
    }
    if manifest_path and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
            summary["strategy_count"] = manifest.get("total_strategies", 0)
            summary["elapsed_sec"] = manifest.get("total_time_seconds", 0.0)
        except (OSError, ValueError):
            pass
        summary["manifest_path"] = str(manifest_path)
        index_md = latest / "index.md"
        if index_md.exists():
            summary["report_path"] = str(latest / "index.md")
    return summary


__all__ = ["register"]
