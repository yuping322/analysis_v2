"""Chart generation utilities for backtest results.

Generates PNG chart suites from BacktestResult objects,
to be called after a backtest run.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 懒加载 visualization 模块，避免 backtesting → visualization 反向依赖
_VIZ_MOD = None


def _viz():
    global _VIZ_MOD
    if _VIZ_MOD is None:
        _VIZ_MOD = importlib.import_module("analysis_v2.visualization.charts")
    return _VIZ_MOD


if TYPE_CHECKING:
    from analysis_v2.core.types import BacktestResult

logger = logging.getLogger(__name__)

_CHART_DIR = "charts"


def _build_equity_series(result: BacktestResult) -> pd.Series:
    """Build a DatetimeIndexed equity Series from BacktestResult."""
    if not result.equity_curve or not result.equity_dates:
        return pd.Series(dtype=float)
    return pd.Series(
        result.equity_curve,
        index=pd.to_datetime(result.equity_dates),
    )


def _build_daily_rets(result: BacktestResult) -> pd.Series:
    """Build daily returns Series (DatetimeIndexed) from equity curve."""
    eq = _build_equity_series(result)
    if len(eq) < 2:
        return pd.Series(dtype=float)
    return eq.pct_change().dropna()


def _build_benchmark_series(result: BacktestResult) -> pd.Series | None:
    bm = result.benchmark_returns
    if not bm:
        return None
    eq_dates = result.equity_dates
    if len(bm) == len(eq_dates):
        return pd.Series(bm, index=pd.to_datetime(eq_dates))
    if len(bm) <= len(eq_dates):
        return pd.Series(bm, index=pd.to_datetime(eq_dates[: len(bm)]))
    return None


def _save_chart(fig: plt.Figure, path: Path) -> None:
    """Safely save a chart figure, closing it afterwards."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.debug("chart saved: %s", path)
    except Exception as e:
        logger.warning("Failed to save chart %s: %s", path.name, e)
    finally:
        plt.close(fig)


def _try_chart(name: str, chart_dir: Path, fn) -> Path | None:
    """Try to generate a chart, returning the path or None on failure."""
    try:
        fig = fn()
    except Exception as e:
        logger.warning("chart '%s' failed: %s", name, e)
        return None
    if fig is None:
        return None
    p = chart_dir / name
    _save_chart(fig, p)
    return p


def _chart_cond(name: str, chart_dir: Path, paths: list[Path], fn) -> None:
    """Conditionally generate a chart and append to paths if successful."""
    p = _try_chart(name, chart_dir, fn)
    if p is not None:
        paths.append(p)


def generate_single_charts(
    result: BacktestResult,
    factor_name: str,
    out_dir: str | Path,
) -> list[Path]:
    """Generate charts for a single-factor backtest.

    Produces 5 PNGs in ``{out_dir}/charts/``:

    - ``equity_curve.png`` — equity curve with drawdown subplot + benchmark
    - ``cumulative_returns.png`` — normalized cumulative return %
    - ``holdings.png`` — daily holdings count (if data available)
    - ``monthly_distribution.png`` — histogram of monthly returns
    - ``monthly_returns.png`` — monthly return bar chart
    """
    out = Path(out_dir)
    chart_dir = out / _CHART_DIR
    chart_dir.mkdir(parents=True, exist_ok=True)

    equity = _build_equity_series(result)
    daily_rets = _build_daily_rets(result)
    benchmark = _build_benchmark_series(result)
    paths: list[Path] = []

    n_dates = len(equity)
    eq_vals = equity.values if hasattr(equity, "values") else np.array(equity)
    dates_dti = (
        pd.to_datetime(result.equity_dates) if n_dates > 0 else pd.DatetimeIndex([])
    )

    _chart_cond(
        "equity_curve.png",
        chart_dir,
        paths,
        lambda: (
            _viz().plot_equity_curve(equity, benchmark=benchmark)
            if n_dates >= 1
            else None
        ),
    )

    if n_dates >= 2:
        _chart_cond(
            "cumulative_returns.png",
            chart_dir,
            paths,
            lambda _v=eq_vals, _dt=dates_dti: _viz().plot_cumulative_returns_comparison(
                {factor_name: _v}, {factor_name: _dt}
            ),
        )

    if result.daily_holdings_count and len(result.daily_holdings_count) == n_dates:
        _hc = result.daily_holdings_count
        _chart_cond(
            "holdings.png",
            chart_dir,
            paths,
            lambda _h=_hc, _dt=dates_dti: _viz().plot_holdings_count(
                {factor_name: _h}, {factor_name: _dt}
            ),
        )

    if len(daily_rets) >= 2:
        _chart_cond(
            "monthly_distribution.png",
            chart_dir,
            paths,
            lambda _dr=daily_rets: _viz().plot_monthly_distribution({factor_name: _dr}),
        )

        _chart_cond(
            "monthly_returns.png",
            chart_dir,
            paths,
            lambda _dr=daily_rets: _viz().plot_monthly_returns_bar(
                _dr, label=factor_name
            ),
        )

    logger.info("charts generated: %d | dir=%s", len(paths), chart_dir)
    return paths


def generate_comparison_charts(
    results: dict[str, BacktestResult],
    out_dir: str | Path,
) -> list[Path]:
    """Generate comparison charts for multiple backtest results.

    Produces 5+N×2 PNGs in ``{out_dir}/charts/``, where *N* is the number of
    results.  If only 1 result is passed it falls back to single charts.

    Comparison charts:
    - ``equity_curves.png`` — all equity curves overlaid (normalised)
    - ``cumulative_returns.png`` — cumulative return in percent
    - ``holdings.png`` — daily holdings count per factor
    - ``monthly_distribution.png`` — monthly return histograms
    - ``metrics_comparison.png`` — bar grid of key metrics
    - ``drawdown_{name}.png`` — one per factor
    - ``monthly_{name}.png`` — one per factor
    """
    if len(results) == 1:
        name, result = next(iter(results.items()))
        return generate_single_charts(result, name, out_dir)

    out = Path(out_dir)
    chart_dir = out / _CHART_DIR
    chart_dir.mkdir(parents=True, exist_ok=True)

    equity_dict: dict[str, Any] = {}
    dates_dict: dict[str, Any] = {}
    holdings_dict: dict[str, Any] = {}
    daily_rets_dict: dict[str, pd.Series] = {}
    metrics: dict[str, dict[str, float]] = {}

    for name, r in results.items():
        eq = _build_equity_series(r)
        if len(eq) >= 2:
            equity_dict[name] = eq.values
            dates_dict[name] = pd.to_datetime(r.equity_dates)
            daily_rets_dict[name] = _build_daily_rets(r)

        if r.daily_holdings_count and len(r.daily_holdings_count) == len(eq):
            holdings_dict[name] = r.daily_holdings_count

        metrics[name] = {
            "annual_return": r.annual_return,
            "sharpe": r.sharpe_ratio,
            "max_drawdown": r.max_drawdown,
            "win_rate": r.win_rate,
            "volatility": r.volatility,
            "calmar": r.calmar_ratio,
        }

    paths: list[Path] = []

    # 1–5. Comparison charts (require >=2 entries)
    _chart_cond(
        "equity_curves.png",
        chart_dir,
        paths,
        lambda: (
            _viz().plot_equity_curves_multi(equity_dict, dates_dict)
            if len(equity_dict) >= 2
            else None
        ),
    )

    _chart_cond(
        "cumulative_returns.png",
        chart_dir,
        paths,
        lambda: (
            _viz().plot_cumulative_returns_comparison(equity_dict, dates_dict)
            if len(equity_dict) >= 2
            else None
        ),
    )

    _chart_cond(
        "holdings.png",
        chart_dir,
        paths,
        lambda: (
            _viz().plot_holdings_count(holdings_dict, dates_dict)
            if len(holdings_dict) >= 2
            else None
        ),
    )

    _chart_cond(
        "monthly_distribution.png",
        chart_dir,
        paths,
        lambda: (
            _viz().plot_monthly_distribution(daily_rets_dict)
            if len(daily_rets_dict) >= 2
            else None
        ),
    )

    _chart_cond(
        "metrics_comparison.png",
        chart_dir,
        paths,
        lambda: (
            _viz().plot_metrics_comparison_bar(metrics) if len(metrics) >= 2 else None
        ),
    )

    # 6–7. Per-factor drawdown + monthly returns
    for name, r in results.items():
        eq = _build_equity_series(r)
        safe = name.replace(" ", "_").replace("/", "_")
        _dt = pd.to_datetime(r.equity_dates)
        dr = _build_daily_rets(r)

        if len(eq) >= 2:
            _chart_cond(
                f"drawdown_{safe}.png",
                chart_dir,
                paths,
                lambda _eq=eq, _dt=_dt, _n=name: _viz().plot_drawdown_curve(
                    _eq.values if hasattr(_eq, "values") else list(_eq),
                    _dt,
                    label=_n,
                ),
            )

        if len(dr) >= 2:
            _chart_cond(
                f"monthly_{safe}.png",
                chart_dir,
                paths,
                lambda _dr=dr, _n=name: _viz().plot_monthly_returns_bar(_dr, label=_n),
            )

    logger.info("comparison charts generated: %d | dir=%s", len(paths), chart_dir)
    return paths
