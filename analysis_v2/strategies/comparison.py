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
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.cost_model import DEFAULT_COSTS, TradingCosts
from analysis_v2.backtesting.strategy_runner import run_strategy_backtest
from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)
from analysis_v2.core.types import BacktestResult
from analysis_v2.evaluation.statistics import FactorEval
from analysis_v2.strategies.registry import (
    BT_PERIODS,
)

logger = logging.getLogger(__name__)


# ── Lazy accessors for registry symbols (avoid circular imports) ────────


def _get_ALL_STRATEGIES():
    from analysis_v2.strategies.registry import ALL_STRATEGIES

    return ALL_STRATEGIES


def _get_BT_PERIODS():
    return BT_PERIODS


def __getattr__(name: str):
    if name == "BT_PERIODS":
        return _get_BT_PERIODS()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_StrategyMeta():
    from analysis_v2.strategies.config import StrategyMeta

    return StrategyMeta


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
            "ic_mean": 0.0,
            "ic_std": 0.0,
            "ic_ir": 0.0,
            "ic_positive_pct": 0.0,
            "n_days": 0,
        }

    f_aligned = factor[common_cols]
    r_aligned = rets[common_cols]

    eval_method = "rank" if method == "spearman" else method
    daily_ic = FactorEval.ic(
        f_aligned,
        r_aligned,
        method=eval_method,
        min_stocks=min(10, max(2, len(common_cols) - 1)),
    ).dropna()
    if len(daily_ic) == 0:
        return {
            "ic_mean": 0.0,
            "ic_std": 0.0,
            "ic_ir": 0.0,
            "ic_positive_pct": 0.0,
            "n_days": 0,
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

    .. deprecated::
        ``compare_all`` no longer interprets weight dicts itself — it
        compiles each ``StrategyMeta`` via ``strategies.compiler``. This
        helper is kept for external callers that want a flat
        factor-weight view (``directional_weights`` preferred over
        legacy ``weights``).
    """
    if strategies is None:
        strategies = _get_ALL_STRATEGIES()

    StrategyMeta = _get_StrategyMeta()
    resolved: dict[str, dict[str, float]] = {}
    for sname, sdef in strategies.items():
        if isinstance(sdef, StrategyMeta):
            resolved[sname] = dict(sdef.directional_weights or sdef.weights)
        elif isinstance(sdef, dict):
            resolved[sname] = dict(sdef)
        else:
            logger.warning("Unknown strategy type for '%s': %s", sname, type(sdef))
    return resolved


def _coerce_meta(sname: str, sdef: Any) -> Any | None:
    """Normalize a strategy definition (StrategyMeta or weight dict) to StrategyMeta."""
    StrategyMeta = _get_StrategyMeta()
    if isinstance(sdef, StrategyMeta):
        return sdef
    if isinstance(sdef, dict):
        return StrategyMeta(name=sname, weights=dict(sdef))
    logger.warning("Unknown strategy type for '%s': %s", sname, type(sdef))
    return None


def _rebalance_to_days(rebalance: str) -> int:
    """Parse a rebalance frequency string ("5d" / daily / weekly / monthly) to days."""
    s = str(rebalance).strip().lower()
    named = {"daily": 1, "weekly": 5, "monthly": 21}
    if s in named:
        return named[s]
    s = s.removesuffix("d")
    try:
        return max(1, int(s))
    except ValueError:
        raise ValueError(
            f"unrecognized rebalance {rebalance!r}; use 'Nd', daily, weekly or monthly"
        ) from None


def _slice_ctx_value(value: Any, ps: str, pe: str) -> Any:
    """Slice a context extra to the comparison period where that makes sense.

    Series/DataFrames are sliced on their (date) index; dicts are sliced
    value-wise; providers and scalars pass through unchanged.
    """
    if not (ps and pe):
        return value
    if isinstance(value, (pd.Series, pd.DataFrame)):
        try:
            return value.loc[ps:pe]
        except (KeyError, TypeError):
            return value
    if isinstance(value, dict):
        return {k: _slice_ctx_value(v, ps, pe) for k, v in value.items()}
    return value


def _meta_for_run(meta: Any, available: set[str], top_k: int) -> Any:
    """Copy ``meta`` restricted to available factors, daily cadence, sweep top_k.

    ``rebalance_days=1`` so ``generate()`` emits daily weights; the sweep
    applies its own rebalance mask per frequency afterwards.

    ``strategy_class`` is stripped: compare_all is defined as the
    horizontal comparison of the declarative weight surface (the
    historical "weight proxy" semantics for algo+weights entries such as
    the baseline group). Real algorithm execution belongs to
    ``run_registered_strategy``.
    """
    kwargs: dict[str, Any] = {
        "top_k": top_k,
        "rebalance_days": 1,
        "strategy_class": "",
    }
    if meta.directional_weights:
        kwargs["directional_weights"] = {
            f: w for f, w in meta.directional_weights.items() if f in available
        }
    else:
        kwargs["weights"] = {f: w for f, w in meta.weights.items() if f in available}
    return replace(meta, **kwargs)


def _btresult_to_dict(
    r: BacktestResult,
    bt: Any,
) -> dict[str, Any]:
    """Convert canonical BacktestResult + StrategyBacktest to dict."""
    return {
        "total_return": r.total_return,
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "calmar_ratio": r.calmar_ratio or 0.0,
        "win_rate": r.win_rate,
        "avg_turnover": bt.diagnostics.get("avg_turnover", 0.0)
        if hasattr(bt, "diagnostics")
        else 0.0,
        "avg_names": bt.diagnostics.get("avg_names", 0.0)
        if hasattr(bt, "diagnostics")
        else 0.0,
        "total_trades": r.trades or 0,
        "n_days": len(getattr(r, "daily_returns", [])),
        "total_cost": 0.0,
    }


def _empty_metrics(reason: str = "no_data") -> dict[str, Any]:
    """Return a stable metric schema when a requested period has no bars.

    Comparison callers expect every requested period/rebalance key to exist so
    that a multi-period report can be joined without special-case shape logic.
    Zeroes here mean "not run"; ``status`` carries the reason explicitly.
    """
    return {
        "total_return": 0.0,
        "annual_return": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown": 0.0,
        "calmar_ratio": 0.0,
        "win_rate": 0.0,
        "avg_turnover": 0.0,
        "avg_names": 0.0,
        "total_trades": 0,
        "n_days": 0,
        "total_cost": 0.0,
        "status": reason,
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
    context_extras: dict[str, Any] | None = None,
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
        context_extras: Extra ``StrategyContext`` kwargs (e.g.
            ``regime_labels``, ``breadth_panels``, ``market_panels``) for
            strategies whose overlays need them. Series/DataFrame values
            are sliced per period.

    Returns:
        Nested dict: results[strategy_name][period_label][rebalance] -> metric_dict.
        Each metric_dict has total_return, annual_return, sharpe_ratio,
        max_drawdown, calmar_ratio, win_rate, avg_turnover, etc.
        Special keys:
            "_skipped": {sname -> {coverage, available, needed}} for skipped strategies.
            "_ic_meta": {factor -> ic_metrics} when include_ic=True.

    Note:
        Every strategy is interpreted through ``strategies.compiler.build_strategy``
        (the single seam, tech spec §3.1) and executed through
        ``backtesting.strategy_runner.run_strategy_backtest`` (ADR-0004/0005).
        This module must not build composites or run backtests on its own.
    """
    from analysis_v2.strategies._runtime.selection import apply_rebalance_mask
    from analysis_v2.strategies.compiler import apply_overlays, build_strategy
    from analysis_v2.strategies.context import RuntimeProviders, StrategyContext

    if periods is None:
        periods = _get_BT_PERIODS()
    if rebalances is None:
        rebalances = ["10d"]

    costs = TradingCosts(
        commission=cost_bp / 10000,
        slippage=cost_bp / 10000,
        stamp_tax=DEFAULT_COSTS.stamp_tax,
        risk_free_rate=DEFAULT_COSTS.risk_free_rate,
    )
    rebalance_days = {rb: _rebalance_to_days(rb) for rb in rebalances}

    # Empty dict means "compare nothing" — only None falls back to the registry
    if strategies is None:
        strategies = _get_ALL_STRATEGIES()
    metas: dict[str, Any] = {}
    for sname, sdef in strategies.items():
        meta = _coerce_meta(sname, sdef)
        if meta is not None:
            metas[sname] = meta

    results: dict[str, dict[str, dict[str, Any]]] = {}
    skipped: list[tuple[str, float, int, int]] = []

    for sname, meta in metas.items():
        # Coverage check — skip strategies where most factors are unavailable.
        # Metadata-only / algorithm entries (no factor weights) resolve to
        # coverage 0.0 and are skipped, matching historical behavior.
        declared = list(meta.directional_weights or meta.weights)
        available = {f for f in declared if f in factor_panels}
        needed = len(declared)
        cov = len(available) / needed if needed > 0 else 0.0

        if cov < min_coverage:
            skipped.append((sname, cov, len(available), needed))
            logger.info(
                "Skipping '%s': coverage %.0f%% (%d/%d factors available) < %.0f%%",
                sname,
                cov * 100,
                len(available),
                needed,
                min_coverage * 100,
            )
            continue

        logger.info("Comparing strategy: %s (coverage %.0f%%)", sname, cov * 100)
        run_meta = _meta_for_run(meta, available, top_k)

        results[sname] = {}
        for plabel, ps, pe in periods:
            c_slice = close.loc[ps:pe] if ps and pe else close
            results[sname][plabel] = {}
            if c_slice.empty:
                for rebalance in rebalances:
                    results[sname][plabel][rebalance] = _empty_metrics()
                continue
            f_slices = {
                f: (factor_panels[f].loc[ps:pe] if ps and pe else factor_panels[f])
                for f in available
            }
            extras = {
                k: _slice_ctx_value(v, ps, pe)
                for k, v in (context_extras or {}).items()
            }
            ctx = StrategyContext(factor_panels=f_slices, close_panel=c_slice, **extras)
            try:
                strategy = build_strategy(run_meta, RuntimeProviders(context=ctx))
                daily_weights = strategy.generate(
                    f_slices,
                    c_slice,
                    context=ctx,
                    returns_panel=ctx.derived_returns(),
                )
            except Exception as e:
                logger.warning(
                    "Failed to compile/generate '%s' (%s): %s", sname, plabel, e
                )
                continue

            for rebalance in rebalances:
                weights_df = apply_rebalance_mask(
                    daily_weights, rebalance_days[rebalance]
                )
                # Post-mask so declarative gates act daily on held positions
                weights_df = apply_overlays(weights_df, run_meta, ctx)
                bt = run_strategy_backtest(weights_df, c_slice, costs=costs)
                results[sname][plabel][rebalance] = _btresult_to_dict(bt.result, bt)

    # Record skipped strategies for reporting
    if skipped:
        logger.info("Skipped %d strategies due to low factor coverage:", len(skipped))
        for sname, cov, avail, needed in sorted(skipped, key=lambda x: x[1]):
            logger.info(
                "  %s: %.0f%% coverage (%d/%d)",
                sname,
                cov * 100,
                avail,
                needed,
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
        for meta in metas.values():
            for fname in meta.directional_weights or meta.weights:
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
    if results.get("_ic_meta"):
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
            logger.exception(
                "StrategyComparisonComponent requires 'close_panel' in ctx"
            )
            return pd.DataFrame()

        factor_panels_meta = ctx.metadata.get("factor_panels", {})
        if not factor_panels_meta:
            logger.warning("No factor_panels found in ctx.metadata")
            return pd.DataFrame()

        # None -> compare_all defaults to ALL_STRATEGIES with full StrategyMeta
        # (including directional_weights), not a flattened weight-dict view.
        strategies = ctx.metadata.get("strategies")

        results = compare_all(
            close=close,
            factor_panels=factor_panels_meta,
            strategies=strategies,
            rebalances=self.rebalances,
            top_k=self.top_k,
            cost_bp=self.cost_bp,
            include_ic=self.include_ic,
            min_coverage=self.min_coverage,
            context_extras=ctx.metadata.get("strategy_context_extras"),
        )
        return results_to_dataframe(results)


__all__ = [
    "BT_PERIODS",
    "StrategyComparisonComponent",
    "compare_all",
    "compute_ic",
    "compute_returns_panel",
    "print_summary",
    "resolve_strategy_weights",
    "results_to_dataframe",
]
