"""StrategyComparisonComponent — multi-strategy × multi-period × multi-rebalance comparison.

Merges functionality from::

    scripts/strategy_a/src/run_comparison.py
    scripts/strategy_b/run_compare.py

Provides both a programmatic API and a ComponentBase subclass for pipeline use.

Usage::

    from analysis_v2.strategies.comparison import (
        StrategyComparisonComponent,
        compare_all,
        compute_ic,
        print_summary,
    )

    # Programmatic:
    results = compare_all(
        close=close_panel,
        factor_panels=factor_dict,
        strategies=strategy_registry.ALL_STRATEGIES,
        periods=BT_PERIODS,
        rebalances=["5d", "10d", "20d"],
        min_coverage=0.3,
    )
    print_summary(results)

    # As a Component:
    component = StrategyComparisonComponent(top_k=30, rebalance="10d")
    result_df = component(ctx)  # reads from Context
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)

# Re-export BT_PERIODS from registry so `from analysis_v2.strategies.comparison import BT_PERIODS` works.
# Lazy import via _get_BT_PERIODS() below still works for circular-safe callers.
from analysis_v2.strategies.registry import BT_PERIODS  # noqa: F401
from analysis_v2.core.types import BacktestResult
from analysis_v2.strategies.registry import BT_PERIODS
from analysis_v2.ml.platform.primitives.cross_sectional import build_composite, safe_rank
from analysis_v2.ml.platform.protocols.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)
from analysis_v2.strategies.registry import BT_PERIODS  # re-export for ml.platform.components.strategy.comparison

from analysis_v2.strategies.registry import BT_PERIODS  # noqa: F401

logger = logging.getLogger(__name__)


# ── Lazy accessors for registry symbols (avoid circular imports) ────────


def _get_ALL_STRATEGIES():
    from analysis_v2.strategies.registry import ALL_STRATEGIES
    return ALL_STRATEGIES


def _get_BT_PERIODS():
    from analysis_v2.strategies.registry import BT_PERIODS
    return BT_PERIODS


# Re-export BT_PERIODS for backward-compatible imports
# (ml/platform/components/strategy/comparison.py imports it from here)
from analysis_v2.strategies.registry import BT_PERIODS  # noqa: F401


# Re-export for ``from analysis_v2.strategies.comparison import BT_PERIODS``
# (defined in registry; lazy import avoids the circular dependency).
def __getattr__(name: str):
    if name == "BT_PERIODS":
        return _get_BT_PERIODS()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Re-export for backward-compatible import paths (ml/platform/components/strategy/comparison.py)
from analysis_v2.strategies.registry import BT_PERIODS  # noqa: F401, E402


def __getattr__(name):
    if name == "BT_PERIODS":
        return _get_BT_PERIODS()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Re-export BT_PERIODS so downstream `from analysis_v2.strategies.comparison import BT_PERIODS` works.
# Defined in registry.py; re-exported here to keep the historical import path valid.
from analysis_v2.strategies.registry import BT_PERIODS  # noqa: F401,E402


# Re-export BT_PERIODS for backward-compatible import paths.
# Some modules import BT_PERIODS from this module (e.g. ml/platform/components/
# strategy/comparison.py). Defined in registry.py to avoid circular imports;
# re-exported here as a module-level attribute fetched lazily on first access.
def __getattr__(name):
    if name == "BT_PERIODS":
        return _get_BT_PERIODS()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


BT_PERIODS = _get_BT_PERIODS()  # type: ignore[assignment]


# Re-export BT_PERIODS at module level for backward-compatible imports.
# Defined in strategies/registry.py to avoid circular imports.
BT_PERIODS = _get_BT_PERIODS()


def _get_StrategyMeta():
    from analysis_v2.strategies.config import StrategyMeta
    return StrategyMeta


# Re-export BT_PERIODS so backward-compatible imports
# ``from analysis_v2.strategies.comparison import BT_PERIODS`` keep working.
# Definition lives in registry.py to avoid circular imports.
def _reexport_BT_PERIODS() -> list[tuple[str, str, str]]:
    from analysis_v2.strategies.registry import BT_PERIODS
    return BT_PERIODS


BT_PERIODS = _reexport_BT_PERIODS()


# ── IC Computation ──────────────────────────────────────────────────────


def compute_ic(
    factor: pd.DataFrame,
    rets: pd.DataFrame,
    method: str = "spearman",
) -> dict[str, float]:
    """Compute IC metrics for a factor panel.

    Args:
        factor: Wide panel (date × symbol) of factor scores.
        rets: Wide panel (date × symbol) of forward returns.
        method: Correlation method (spearman or pearson).

    Returns:
        Dict with ic_mean, ic_std, ic_ir, ic_positive_pct, n_days.
    """
    common_cols = sorted(set(factor.columns) & set(rets.columns))
    if not common_cols:
        return {
            "ic_mean": 0.0, "ic_std": 0.0, "ic_ir": 0.0,
            "ic_positive_pct": 0.0, "n_days": 0,
        }

    f_aligned = factor[common_cols]
    r_aligned = rets[common_cols]

    daily_ic = f_aligned.corrwith(r_aligned, axis=1, method=method).dropna()
    if len(daily_ic) == 0:
        return {
            "ic_mean": 0.0, "ic_std": 0.0, "ic_ir": 0.0,
            "ic_positive_pct": 0.0, "n_days": 0,
        }

    ic_mean = float(daily_ic.mean())
    ic_std = float(daily_ic.std()) if len(daily_ic) > 1 else 1.0
    ic_ir = float(ic_mean / ic_std * np.sqrt(252)) if ic_std > 1e-12 else 0.0
    ic_pos = float((daily_ic > 0).mean())

    return {
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ic_ir": ic_ir,
        "ic_positive_pct": ic_pos,
        "n_days": len(daily_ic),
    }


# ── Forward Returns Helper ──────────────────────────────────────────────


def compute_returns_panel(
    close: pd.DataFrame,
    shift: int = -1,
    fillna: float | None = None,
) -> pd.DataFrame:
    """Compute forward returns from close prices.

    NaN returns (suspensions, last day) are kept as NaN by default so IC
    computation drops them pairwise instead of treating them as 0.
    """
    rets = close.pct_change(fill_method=None).shift(shift)
    if fillna is not None:
        rets = rets.fillna(fillna)
    return rets


# ── Strategy Utilities ─────────────────────────────────────────────────


def resolve_strategy_weights(
    strategies: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Resolve strategy definitions to weight dicts.

    Accepts either StrategyMeta objects or raw weight dicts.
    """
    if strategies is None:
        strategies = _get_ALL_STRATEGIES()

    StrategyMeta = _get_StrategyMeta()
    resolved: dict[str, dict[str, float]] = {}
    for sname, sdef in strategies.items():
        if isinstance(sdef, StrategyMeta):
            resolved[sname] = dict(sdef.weights)
        elif isinstance(sdef, dict):
            resolved[sname] = dict(sdef)
        else:
            logger.warning("Unknown strategy type for '%s': %s", sname, type(sdef))
    return resolved


def _btresult_to_dict(
    r: BacktestResult,
    bt: Any,
) -> dict[str, Any]:
    """Convert canonical BacktestResult + FactorStrategyBacktest to dict."""
    return {
        "total_return": r.total_return,
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "calmar_ratio": r.calmar_ratio or 0.0,
        "win_rate": r.win_rate,
        "avg_turnover": bt.diagnostics.get("avg_turnover", 0.0) if hasattr(bt, "diagnostics") else 0.0,
        "avg_names": bt.diagnostics.get("avg_names", 0.0) if hasattr(bt, "diagnostics") else 0.0,
        "total_trades": r.trades or 0,
        "n_days": len(getattr(r, "daily_returns", [])),
        "total_cost": 0.0,
    }


# ── Full Comparison ─────────────────────────────────────────────────────


def compare_all(  # noqa: PLR0913
    close: pd.DataFrame,
    factor_panels: dict[str, pd.DataFrame],
    strategies: dict[str, Any] | None = None,
    periods: list[tuple[str, str, str]] | None = None,
    rebalances: list[str] | None = None,
    top_k: int = 30,
    cost_bp: float = 0.8,
    include_ic: bool = False,
    min_coverage: float = 0.3,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run multi-strategy × multi-period × multi-rebalance comparison.

    Args:
        close: Wide panel (date × symbol) of close prices.
        factor_panels: Factor name -> wide panel dict.
        strategies: Strategy name -> StrategyMeta or weight dict.
            Defaults to ALL_STRATEGIES from strategy_registry.
        periods: List of (label, start, end) tuples.
            Defaults to BT_PERIODS from strategy_registry.
        rebalances: List of rebalance frequencies (e.g., "5d", "10d", "20d").
            Defaults to ["10d"].
        top_k: Top N stocks per rebalance.
        cost_bp: Transaction cost in basis points.
        include_ic: If True, compute IC metrics for each factor.
        min_coverage: Minimum fraction of strategy factors that must be
            available in factor_panels. Strategies below this threshold
            are skipped with a warning. Default 0.3 (30%).

    Returns:
        Nested dict: results[strategy_name][period_label][rebalance] -> metric_dict.
        Each metric_dict has total_return, annual_return, sharpe_ratio,
        max_drawdown, calmar_ratio, win_rate, avg_turnover, etc.
        Special keys:
            "_skipped": {sname -> {coverage, available, needed}} for skipped strategies.
            "_ic_meta": {factor -> ic_metrics} when include_ic=True.
    """
    if periods is None:
        periods = _get_BT_PERIODS()
    if rebalances is None:
        rebalances = ["10d"]

    weight_map = resolve_strategy_weights(strategies)
    results: dict[str, dict[str, dict[str, Any]]] = {}
    skipped: list[tuple[str, float, int, int]] = []

    for sname, weights in weight_map.items():
        # Coverage check — skip strategies where most factors are unavailable
        needed = len(weights)
        available_in_pool = sum(1 for f in weights if f in factor_panels)
        cov = available_in_pool / needed if needed > 0 else 0.0

        if cov < min_coverage:
            skipped.append((sname, cov, available_in_pool, needed))
            logger.info(
                "Skipping '%s': coverage %.0f%% (%d/%d factors available) < %.0f%%",
                sname, cov * 100, available_in_pool, needed, min_coverage * 100,
            )
            continue

        logger.info("Comparing strategy: %s (coverage %.0f%%)", sname, cov * 100)
        try:
            composite = build_composite(factor_panels, weights, close)
        except Exception as e:
            logger.warning("Failed to build composite for '%s': %s", sname, e)
            continue
        if composite is None or composite.empty:
            logger.warning("Empty composite for '%s'", sname)
            continue

        results[sname] = {}
        for plabel, ps, pe in periods:
            c_slice = close.loc[ps:pe] if ps and pe else close
            f_slice = composite.loc[ps:pe] if ps and pe else composite
            if f_slice.empty:
                continue
            results[sname][plabel] = {}

            for rebalance in rebalances:
                commission = cost_bp / 10000
                slippage = cost_bp / 10000
                config = FactorStrategyConfig(
                    top_k=top_k,
                    direction="long",
                    rebalance=rebalance,
                    commission=commission,
                    slippage=slippage,
                )
                bt = run_factor_strategy_backtest(
                    close_panel=c_slice,
                    factor_panel=f_slice,
                    config=config,
                )
                r = bt.result
                results[sname][plabel][rebalance] = _btresult_to_dict(r, bt)

    # Record skipped strategies for reporting
    if skipped:
        logger.info("Skipped %d strategies due to low factor coverage:", len(skipped))
        for sname, cov, avail, needed in sorted(skipped, key=lambda x: x[1]):
            logger.info(
                "  %s: %.0f%% coverage (%d/%d)", sname, cov * 100, avail, needed,
            )
        results["_skipped"] = {
            sname: {"coverage": cov, "available": avail, "needed": needed}
            for sname, cov, avail, needed in skipped
        }

    # Optional: compute IC for each factor
    if include_ic and factor_panels:
        rets = compute_returns_panel(close)
        if "_ic_meta" not in results:
            results["_ic_meta"] = {}
        for sname, weights in weight_map.items():
            for fname in weights:
                if fname in factor_panels and fname not in results["_ic_meta"]:
                    ic_metrics = compute_ic(factor_panels[fname], rets)
                    results["_ic_meta"][fname] = ic_metrics

    return results


# ── Flatten to DataFrame ────────────────────────────────────────────────


def results_to_dataframe(
    results: dict[str, dict[str, dict[str, Any]]],
) -> pd.DataFrame:
    """Flatten nested comparison results to a DataFrame.

    Each row is one strategy × period × rebalance combination.

    Columns: strategy, period, rebalance, total_return, annual_return,
    sharpe_ratio, max_drawdown, calmar_ratio, win_rate, avg_turnover.
    Skipped strategies (results["_skipped"]) are excluded from rows.
    """
    rows: list[dict[str, Any]] = []
    for sname, periods_dict in results.items():
        if sname in ("_ic_meta", "_skipped"):
            continue
        for plabel, rebalance_dict in periods_dict.items():
            for rebalance, metrics in rebalance_dict.items():
                row = {
                    "strategy": sname,
                    "period": plabel,
                    "rebalance": rebalance,
                }
                row.update(metrics)
                rows.append(row)
    return pd.DataFrame(rows)


# ── Display ─────────────────────────────────────────────────────────────


def print_summary(
    results: dict[str, dict[str, dict[str, Any]]],
    strategies: dict[str, Any] | None = None,
    metric: str = "total_return",
    rebalance: str | None = None,
) -> None:
    """Print a formatted summary table of multi-strategy × multi-period returns.

    Args:
        results: Output of compare_all(). May contain "_skipped" and "_ic_meta".
        strategies: Strategy definitions (for display names). Defaults to ALL_STRATEGIES.
        metric: Metric to display ("total_return", "annual_return", "sharpe_ratio").
        rebalance: If set, show only this rebalance frequency.
    """
    if strategies is None:
        strategies = _get_ALL_STRATEGIES()

    # Reserved keys that are metadata, not strategy results
    _meta_keys = ("_ic_meta", "_skipped")
    skipped_info = results.get("_skipped", {})
    StrategyMeta = _get_StrategyMeta()

    # Collect all period labels
    period_labels: list[str] = []
    for sname in sorted(results):
        if sname in _meta_keys:
            continue
        period_labels = list(results[sname].keys())
        break

    # Collect all rebalance frequencies
    rebalance_freqs: set[str] = set()
    for sname in sorted(results):
        if sname in _meta_keys:
            continue
        for plabel in period_labels:
            rebalance_freqs.update(results[sname].get(plabel, {}).keys())

    if rebalance:
        rebalance_freqs = {rebalance}

    n_run = len([s for s in results if s not in _meta_keys])
    print(f"\n{'=' * 80}")
    print(f"  Strategies run: {n_run} | Skipped: {len(skipped_info)}")
    print(f"{'=' * 80}")

    for rfreq in sorted(rebalance_freqs):
        print(f"\n  Top-K Backtest Comparison ({metric}) — Rebalance: {rfreq}")
        print(f"  {'-' * (26 + 14 * len(period_labels) + 10)}")

        header = f"  {'Strategy':26s}"
        header += "".join(f"{p:>14s}" for p in period_labels)
        header += f"{'Mean':>10s}"
        print(header)
        print(f"  {'-' * (26 + 14 * len(period_labels) + 10)}")

        for sname in sorted(results):
            if sname == "_ic_meta":
                continue
            display = sname
            smeta = strategies.get(sname)
            if smeta is not None and isinstance(smeta, StrategyMeta):
                display = smeta.display

            values: list[float] = []
            for plabel in period_labels:
                metrics = results[sname].get(plabel, {}).get(rfreq, {})
                val = metrics.get(metric, 0.0)
                values.append(val)

            mean_val = float(np.mean(values)) if values else 0.0
            if metric in ("total_return", "annual_return"):
                val_str = "".join(f"{v:>+13.1%}" for v in values) + f"{mean_val:>+9.1%}"
            else:
                val_str = "".join(f"{v:>+13.2f}" for v in values) + f"{mean_val:>+9.2f}"
            print(f"  {display:24s}  {val_str}")

        print()

    # Print IC summary if available
    if "_ic_meta" in results and results["_ic_meta"]:
        print(f"\n{'─' * 60}")
        print("  IC Summary")
        print(f"{'─' * 60}")
        header_ic = f"  {'Factor':26s} {'IC Mean':>10s} {'IC IR':>10s} {'Pos%':>8s} {'Days':>6s}"
        print(header_ic)
        print(f"  {'─' * 60}")
        for fname, ic_data in sorted(results["_ic_meta"].items()):
            print(
                f"  {fname:26s} {ic_data.get('ic_mean', 0):>10.4f} "
                f"{ic_data.get('ic_ir', 0):>10.2f} "
                f"{ic_data.get('ic_positive_pct', 0):>7.1%} "
                f"{ic_data.get('n_days', 0):>6d}"
            )
        print()

    # Print skipped info
    if skipped_info:
        print(f"\n{'─' * 60}")
        print(f"  Skipped ({len(skipped_info)} strategies — below coverage threshold)")
        print(f"{'─' * 60}")
        for sname, info in sorted(skipped_info.items()):
            print(
                f"  {sname:35s} cov={info['coverage']:.0%} "
                f"({info['available']}/{info['needed']})"
            )
        print()


# ── Component ───────────────────────────────────────────────────────────


class StrategyComparisonComponent(ComponentBase):
    """Multi-strategy comparison as a platform Component.

    Reads ``close_panel`` and ``factor_panels`` from Context,
    plus optional ``strategy_definitions`` metadata.

    Produces a flattened DataFrame of comparison results.
    """

    meta = ComponentMeta(
        name="strategy_comparison",
        category="strategy",
        lifecycle=Lifecycle.CORE,
        depends_on=(),
        description="Multi-strategy × multi-period × multi-rebalance comparison",
    )

    def __init__(
        self,
        top_k: int = 30,
        cost_bp: float = 0.8,
        rebalances: list[str] | None = None,
        include_ic: bool = False,
        min_coverage: float = 0.3,
    ):
        self.top_k = top_k
        self.cost_bp = cost_bp
        self.rebalances = rebalances or ["10d"]
        self.include_ic = include_ic
        self.min_coverage = min_coverage

    def __call__(self, ctx: Any) -> pd.DataFrame:
        """Run comparison from Context.

        Requires these panels in ctx:
            - close_panel: Wide close prices.
            - factor_panels: Dict of factor name -> wide panel (stored as metadata).

        Optional metadata:
            - strategies: Strategy name -> StrategyMeta or weight dict.
        """
        try:
            close = ctx.panel("close_panel")
        except KeyError:
            logger.exception("StrategyComparisonComponent requires 'close_panel' in ctx")
            return pd.DataFrame()

        factor_panels_meta = ctx.metadata.get("factor_panels", {})
        if not factor_panels_meta:
            logger.warning("No factor_panels found in ctx.metadata")
            return pd.DataFrame()

        strategies = ctx.metadata.get(
            "strategies",
            resolve_strategy_weights(None),
        )

        results = compare_all(
            close=close,
            factor_panels=factor_panels_meta,
            strategies=strategies,
            rebalances=self.rebalances,
            top_k=self.top_k,
            cost_bp=self.cost_bp,
            include_ic=self.include_ic,
            min_coverage=self.min_coverage,
        )
        return results_to_dataframe(results)


__all__ = [
    "StrategyComparisonComponent",
    "compare_all",
    "compute_ic",
    "compute_returns_panel",
    "print_summary",
    "resolve_strategy_weights",
    "results_to_dataframe",
]
