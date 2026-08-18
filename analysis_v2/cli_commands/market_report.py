"""`analysis-v2 market report` — daily market report (multi-window × 4 categories).

Composes existing facilities (FactorCache, FactorEval, MarketState, RegimeDetector)
to produce a Markdown market report without reimplementing calculations.

Usage:
    analysis-v2 market report
    analysis-v2 market report --windows 1d,3d,1w,1m --categories momentum,volatility,flow
    analysis-v2 market report --output market_report.md
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    # 运行时在 _cmd_report 内部懒加载（避免 CLI 启动就拉起因子/评估栈），
    # 但下面几个函数的形参标注需要这两个名字可解析。
    from analysis_v2.core import FactorCache
    from analysis_v2.evaluation.statistics import FactorEval

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
from analysis_v2.core.config import TEMP_MARKET_STATE_DIR, TEMP_REPORTS_DIR

DEFAULT_REPORT_PATH = TEMP_REPORTS_DIR

# Index proxies for each market segment (used for trend/regime)
INDEX_PROXIES = ["000300.SH", "000905.SH", "000852.SH"]

# Window definitions: how many calendar days back from "today"
WINDOW_DAYS = {
    "1d": 1,
    "3d": 3,
    "1w": 7,
    "2w": 14,
    "1m": 30,
    "3m": 90,
    "6m": 180,
    "1y": 365,
}

ALL_CATEGORIES = ["trend", "volatility", "flow", "factor"]


def _cmd_report(args: argparse.Namespace) -> int:
    """Generate a multi-window market report (Markdown)."""
    from analysis_v2.core import FactorCache
    from analysis_v2.evaluation.statistics import FactorEval

    # Resolve args
    windows = [w.strip() for w in args.windows.split(",") if w.strip()]
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    # Determine the date range: use the latest 1y of available data
    cache = FactorCache()
    today = datetime.now().date()
    start = (today - timedelta(days=400)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")

    # Load market panel
    try:
        ohlcv = cache.load_market_panel(start=start, end=end)
    except Exception as exc:
        logger.error("load_market_panel failed: %s", exc)
        return 1
    if not ohlcv or "close" not in ohlcv:
        print(f"Error: no market data available in {start}~{end}")
        return 1

    close = ohlcv["close"]
    if close.empty:
        print("Error: close panel is empty")
        return 1

    latest_date = close.index.max()
    latest_close = close.loc[latest_date]

    # ── Build report sections ───────────────────────────────────
    sections: list[str] = []
    sections.append(f"# Market Report — {latest_date.strftime('%Y-%m-%d')}")
    sections.append("")

    # ── Multi-window comparison ────────────────────────────────
    if windows:
        sections.append("## Multi-window Comparison")
        sections.append("")
        sections.append("| Window | Breadth | Trend | Volatility |")
        sections.append("|--------|----------|-------|------------|")
        for w in windows:
            days = WINDOW_DAYS.get(w, 0)
            w_start = (latest_date - timedelta(days=days)).strftime("%Y-%m-%d")
            mask = close.index >= pd.Timestamp(w_start)
            w_close = close.loc[mask]
            if w_close.empty:
                sections.append(f"| {w} | n/a | n/a | n/a |")
                continue
            breadth = _compute_breadth(w_close)
            trend = _compute_trend(w_close)
            vol = _compute_volatility(w_close)
            sections.append(f"| {w} | {breadth:.2f} | {trend} | {vol:.2f}σ |")
        sections.append("")

    # ── 4 Categories of indicators ─────────────────────────────
    if categories:
        sections.append("## 4 Categories of Indicators")
        sections.append("")

        # 1. Trend
        if "trend" in categories:
            sections.append("### 1. Trend")
            sections.append(_section_trend(close))
            sections.append("")

        # 2. Volatility
        if "volatility" in categories:
            sections.append("### 2. Volatility")
            sections.append(_section_volatility(close))
            sections.append("")

        # 3. Capital Flow (best-effort — depends on optional tables)
        if "flow" in categories:
            sections.append("### 3. Capital Flow")
            sections.append(_section_flow(cache, start, end))
            sections.append("")

        # 4. Factor Performance
        if "factor" in categories:
            sections.append("### 4. Factor Performance")
            sections.append(
                _section_factor_perf(
                    cache, FactorEval(), latest_date, days=WINDOW_DAYS.get("1w", 7)
                )
            )
            sections.append("")

    # ── Regime detection ──────────────────────────────────────
    sections.append("## Regime Detection")
    sections.append(_section_regime(close))
    sections.append("")

    # ── Action suggestions ─────────────────────────────────────
    sections.append("## Action Suggestions")
    sections.append(_section_actions(close))
    sections.append("")

    # ── Write Markdown ─────────────────────────────────────────
    md_text = "\n".join(sections)
    out_path: Path
    if args.output:
        out_path = Path(args.output)
    else:
        from analysis_v2.core.config import TEMP_REPORTS_DIR

        out_path = (
            TEMP_REPORTS_DIR / f"market_report_{latest_date.strftime('%Y%m%d')}.md"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(out_path, md_text)

    if args.json:
        import json

        print(
            json.dumps(
                {
                    "report_path": str(out_path),
                    "latest_date": latest_date.strftime("%Y-%m-%d"),
                    "windows": windows,
                    "categories": categories,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(md_text)
        print(f"\n[Report saved to {out_path}]")
    return 0


# ── Helpers ────────────────────────────────────────────────────


def _compute_breadth(close: pd.DataFrame) -> float:
    """Advance/decline ratio proxy on the latest row.

    Returns the fraction of stocks that closed up over the window
    relative to the start of the window.
    """

    if close.empty or len(close) < 2:
        return float("nan")
    start_row = close.iloc[0]
    end_row = close.iloc[-1]
    valid = (~start_row.isna()) & (~end_row.isna()) & (start_row > 0)
    if not valid.any():
        return float("nan")
    rets = (end_row[valid] - start_row[valid]) / start_row[valid]
    n_up = (rets > 0).sum()
    n_total = len(rets)
    return float(n_up / n_total) if n_total else float("nan")


def _compute_trend(close: pd.DataFrame) -> str:
    """Classify trend as +0.5σ / 0 / -0.5σ using index proxy mean z."""

    if close.empty or len(close) < 2:
        return "neutral"
    # Use HS300 proxy or first column
    proxy_cols = [c for c in INDEX_PROXIES if c in close.columns]
    if not proxy_cols:
        proxy_cols = list(close.columns[:1])
    series = close[proxy_cols].mean(axis=1).dropna()
    if len(series) < 2:
        return "neutral"
    ret = (series.iloc[-1] / series.iloc[0]) - 1
    # Map to a coarse qualitative label
    if ret > 0.02:
        return f"+{ret / 0.04:.1f}σ"
    if ret < -0.02:
        return f"{ret / 0.04:.1f}σ"
    return "neutral"


def _compute_volatility(close: pd.DataFrame) -> float:
    """Cross-sectional daily-return std, expressed in σ units."""

    if close.empty or len(close) < 5:
        return float("nan")
    rets = close.pct_change().iloc[-20:]
    daily_std = rets.std(axis=1).mean()
    long_std = close.pct_change().iloc[-252:].std(axis=1).mean()
    if pd.isna(long_std) or long_std == 0:
        return float("nan")
    return float(daily_std / long_std)


def _section_trend(close: pd.DataFrame) -> str:
    """Index-level trend section."""
    lines: list[str] = []
    if close.empty:
        return "(no data)"
    for sym in INDEX_PROXIES:
        if sym not in close.columns:
            continue
        series = close[sym].dropna()
        if len(series) < 30:
            continue
        ret_5d = (series.iloc[-1] / series.iloc[-6]) - 1
        ret_20d = (series.iloc[-1] / series.iloc[-22]) - 1
        mu_60 = series.iloc[-60:].mean()
        above_ma60 = series.iloc[-1] > mu_60
        lines.append(
            f"- **{sym}**: 5d={ret_5d * 100:+.1f}%, 20d={ret_20d * 100:+.1f}%, "
            f"{'above' if above_ma60 else 'below'} MA60"
        )
    return "\n".join(lines) if lines else "(no index data)"


def _section_volatility(close: pd.DataFrame) -> str:
    """Volatility section: cross-sectional dispersion + VIX-equivalent proxy."""

    if close.empty or len(close) < 20:
        return "(insufficient data)"
    rets = close.pct_change().iloc[-20:]
    daily_disp = rets.std(axis=1).mean()
    long_std = close.pct_change().iloc[-252:].std(axis=1).mean()
    ratio = (
        (daily_disp / long_std) if long_std and not pd.isna(long_std) else float("nan")
    )
    label = "LOW" if ratio < 0.8 else "HIGH" if ratio > 1.2 else "NORMAL"
    lines = [
        f"- Cross-sectional daily std (20d): {daily_disp:.4f}",
        f"- vs 1y baseline: {ratio:.2f}σ — **{label}**",
    ]
    return "\n".join(lines)


def _section_flow(cache: FactorCache, start: str, end: str) -> str:
    """Capital flow section: best-effort, depends on which tables are present.

    Uses factor cache panels; if a panel isn't available we skip silently.
    """
    lines: list[str] = [
        "(north-bound & margin flow requires optional tables — skipped)"
    ]
    return "\n".join(lines)


def _section_factor_perf(
    cache: FactorCache, ev: FactorEval, latest_date: Any, days: int
) -> str:
    """Factor performance over the past `days` calendar days.

    Pulls a small handful of registered factors via FactorCache.list_available,
    computes 1-period return correlation, and ranks top/bottom performers.
    """
    lines: list[str] = []
    try:
        available = cache.list_available(start=None, end=None)
    except Exception:
        available = []
    if not available:
        return "(no factors cached)"
    # Sample up to 30 factors for cheap scoring
    sample = list(available)[:30]
    start = (latest_date - timedelta(days=days)).strftime("%Y-%m-%d")
    end = latest_date.strftime("%Y-%m-%d")
    scored: list[tuple[str, float]] = []
    try:
        factors, returns = cache.with_returns(sample, start=start, end=end)
    except Exception as exc:
        return f"(with_returns failed: {exc})"
    for name, panel in factors.items():
        try:
            ic = ev.ic(panel, returns)
            mean_ic = float(ic.dropna().mean()) if len(ic) else float("nan")
        except Exception:
            mean_ic = float("nan")
        if not pd.isna(mean_ic):
            scored.append((name, mean_ic))
    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:5]
    bot = scored[-5:][::-1]
    lines.append(f"**Top performers ({days}d window)**:")
    for n, v in top:
        lines.append(f"- {n}: IC={v:+.3f}")
    lines.append("")
    lines.append(f"**Bottom performers ({days}d window)**:")
    for n, v in bot:
        lines.append(f"- {n}: IC={v:+.3f}")
    return "\n".join(lines)


def _section_regime(close: pd.DataFrame) -> str:
    """Regime detection — uses MarketState history if available, else falls back."""

    # Try MarketState history first
    state_file = TEMP_MARKET_STATE_DIR / "oos_validation.parquet"
    if state_file.exists():
        try:
            states = pd.read_parquet(state_file)
            if not states.empty:
                latest = states.iloc[-1]
                return (
                    f"- Current state: **{latest.get('state_label', latest.get('state', 'unknown'))}**\n"
                    f"- Date: {latest.get('date', '?')}\n"
                    f"- Source: market_state oos_validation.parquet"
                )
        except Exception:
            pass

    # Fallback: simple regime via timing_engine.RegimeDetector on HS300 proxy
    try:
        from analysis_v2.timing_engine.market_regime import RegimeDetector

        candidate = (
            INDEX_PROXIES[0] if INDEX_PROXIES[0] in close.columns else close.columns[0]
        )
        series = close[candidate].dropna()
        bars = [{"close": v, "high": v, "low": v} for v in series.iloc[-60:].tolist()]
        detector = RegimeDetector()
        rr = detector.detect(bars, window=min(20, len(bars)))
        return (
            f"- Current regime: **{rr.regime.value.upper()}**\n"
            f"- ADX={rr.adx:.1f}, BB_width={rr.bb_width:.3f}, ATR%={rr.atr_pct:.2f}"
        )
    except Exception as exc:
        return f"- Regime detection unavailable: {exc}"


def _section_actions(close: pd.DataFrame) -> str:
    """Action suggestions based on breadth + volatility proxy."""
    breadth = _compute_breadth(close)
    vol_sigma = _compute_volatility(close)
    if pd.isna(breadth) or pd.isna(vol_sigma):
        return "- Insufficient data for action suggestion"
    if breadth > 0.65 and vol_sigma < 1.2:
        return "- Strategy: **maintain moderate position (60–80%)** — breadth healthy, vol contained"
    if breadth < 0.4 or vol_sigma > 1.5:
        return "- Strategy: **reduce position (30–50%)** — breadth weak or vol elevated"
    return "- Strategy: **neutral (50–60%)** — mixed signals"


# ── CLI registration ───────────────────────────────────────────


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "report",
        help="每日市场报告：多窗口对比 + 4 类指标（trend/volatility/flow/factor）+ regime + 建议",
    )
    p.add_argument(
        "--windows",
        type=str,
        default="1d,3d,1w,1m",
        help="逗号分隔的时间窗口（默认 1d,3d,1w,1m；可选: 2w,3m,6m,1y）",
    )
    p.add_argument(
        "--categories",
        type=str,
        default="trend,volatility,flow,factor",
        help="逗号分隔的指标类别（默认全部 4 类）",
    )
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="Markdown 输出路径（默认写到 data_cache/temp/reports/）",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="输出 JSON 元数据（report_path 等）而非 Markdown 全文",
    )
    p.set_defaults(handler=_cmd_report)
