"""Zero-side-effect bridge between ``analysis_v2`` and ``factor-evaluation``.

Implements the M5 migration layer described in ``factor-evaluation/docs/migration.md``:
- Optional import: ``analysis_v2`` continues to import and run normally when
  ``factor-evaluation`` is not installed.
- Strict explicit parameters: constructs forward returns via
  ``quant_core.evaluation.forward_returns`` and passes all parameters explicitly
  to ``factor_evaluation``.
- Shadow differential reconciliation against legacy ``FactorEval`` with
  structured reason taxonomy and zero mutation of legacy ledgers/certificates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping

_INSTALL_HINT = (
    "factor-evaluation>=1.0.0 is required for this bridge. "
    "Install via `pip install factor-evaluation` or `pip install 'analysis_v2[factor-eval]'`."
)


def is_factor_evaluation_available() -> bool:
    """Return True if ``factor_evaluation`` can be imported in this environment."""
    try:
        import factor_evaluation  # noqa: F401
    except ImportError:
        return False
    return True


def _require_factor_evaluation() -> Any:
    try:
        import factor_evaluation
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return factor_evaluation


def _normalize_frame(df: pd.DataFrame, *, as_bool: bool = False) -> pd.DataFrame:
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    idx = idx.normalize()
    out.index = idx
    out.columns = pd.Index([str(c) for c in out.columns], dtype="object")
    out = out.loc[~out.index.duplicated(keep="last")].sort_index()
    out = out.loc[:, ~out.columns.duplicated(keep="last")]
    if as_bool:
        out = out.fillna(False).astype(bool)
    else:
        out = out.astype("float64")
    return out


def align_wide_panels(
    factor: pd.DataFrame,
    *,
    forward_returns: pd.DataFrame | None = None,
    asset_returns: pd.DataFrame | None = None,
    eligible: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
) -> dict[str, Any]:
    """Normalize and align wide ``(date x symbol)`` panels for ``factor-evaluation``.

    All returned DataFrames share an identical sorted tz-naive daily ``DatetimeIndex``
    and identical string-typed symbol columns, without mutating caller inputs.
    """
    frames: dict[str, pd.DataFrame] = {"factor": _normalize_frame(factor)}
    if forward_returns is not None:
        frames["forward_returns"] = _normalize_frame(forward_returns)
    if asset_returns is not None:
        frames["asset_returns"] = _normalize_frame(asset_returns)
    if eligible is not None:
        frames["eligible"] = _normalize_frame(eligible, as_bool=True)

    common_dates = frames["factor"].index
    common_cols = frames["factor"].columns
    for key, frame in frames.items():
        if key == "factor":
            continue
        common_dates = common_dates.intersection(frame.index)
        common_cols = common_cols.intersection(frame.columns)

    common_dates = common_dates.sort_values()
    aligned: dict[str, Any] = {
        key: frame.loc[common_dates, common_cols].copy() for key, frame in frames.items()
    }
    if "eligible" not in aligned:
        aligned["eligible"] = pd.DataFrame(
            True, index=common_dates, columns=common_cols, dtype=bool
        )

    if benchmark_returns is not None:
        bench = benchmark_returns.copy()
        b_idx = pd.DatetimeIndex(bench.index)
        if b_idx.tz is not None:
            b_idx = b_idx.tz_convert("UTC").tz_localize(None)
        bench.index = b_idx.normalize()
        bench = bench.loc[~bench.index.duplicated(keep="last")].sort_index()
        aligned["benchmark_returns"] = bench.reindex(common_dates).astype("float64")
    else:
        aligned["benchmark_returns"] = None

    return aligned


def evaluate_factor_panel(
    factor: pd.DataFrame,
    *,
    close_panel: pd.DataFrame | None = None,
    forward_returns: pd.DataFrame | None = None,
    eligible: pd.DataFrame | None = None,
    entry_shift: int = 0,
    horizon: int = 1,
    method: str = "rank",
    min_observations: int = 30,
    min_dates: int = 10,
    groups: int = 5,
    nw_lags: int | None = None,
) -> Any:
    """Evaluate a single factor panel using ``factor_evaluation.evaluate``.

    When ``forward_returns`` is omitted, forward returns are constructed from
    ``close_panel`` using ``quant_core.evaluation.forward_returns``.
    """
    fe = _require_factor_evaluation()
    if forward_returns is None:
        if close_panel is None:
            msg = "Either `forward_returns` or `close_panel` must be provided."
            raise ValueError(msg)
        from quant_core.evaluation import forward_returns as build_forward_returns

        forward_returns = build_forward_returns(
            close_panel, horizon, entry_shift=entry_shift
        )

    aligned = align_wide_panels(
        factor, forward_returns=forward_returns, eligible=eligible
    )
    lags = max(0, horizon - 1) if nw_lags is None else nw_lags
    return fe.evaluate(
        aligned["factor"],
        forward_returns=aligned["forward_returns"],
        eligible=aligned["eligible"],
        entry_shift=entry_shift,
        horizon=horizon,
        method=method,
        min_observations=min_observations,
        min_dates=min_dates,
        groups=groups,
        nw_lags=lags,
    )


def evaluate_factor_batch(
    factor_panels: Mapping[str, pd.DataFrame],
    *,
    close_panel: pd.DataFrame | None = None,
    forward_returns: pd.DataFrame | None = None,
    eligible: pd.DataFrame | None = None,
    entry_shift: int = 0,
    horizon: int = 1,
    method: str = "rank",
    min_observations: int = 30,
    min_dates: int = 10,
    groups: int = 5,
    nw_lags: int | None = None,
) -> pd.DataFrame:
    """Evaluate a dictionary of factor panels and return a tidy summary DataFrame."""
    _require_factor_evaluation()
    if not factor_panels:
        return pd.DataFrame()

    if forward_returns is None:
        if close_panel is None:
            msg = "Either `forward_returns` or `close_panel` must be provided."
            raise ValueError(msg)
        from quant_core.evaluation import forward_returns as build_forward_returns

        forward_returns = build_forward_returns(
            close_panel, horizon, entry_shift=entry_shift
        )

    rows: list[dict[str, Any]] = []
    for name, panel in factor_panels.items():
        res = evaluate_factor_panel(
            panel,
            forward_returns=forward_returns,
            eligible=eligible,
            entry_shift=entry_shift,
            horizon=horizon,
            method=method,
            min_observations=min_observations,
            min_dates=min_dates,
            groups=groups,
            nw_lags=nw_lags,
        )
        s = res.summary
        rows.append(
            {
                "factor": name,
                "ic_mean": s.ic_mean,
                "ic_std": s.ic_std,
                "ic_ir": s.ic_ir,
                "nw_t": s.nw_t,
                "nw_p": s.nw_p,
                "ic_positive_ratio": s.ic_positive_ratio,
                "spread_mean": s.spread_mean,
                "n_dates": s.n_dates,
                "n_ic": s.n_ic,
                "n_spread": s.n_spread,
                "ic_reason": s.ic_reason,
                "ir_reason": s.ir_reason,
                "nw_reason": s.nw_reason,
                "spread_reason": s.spread_reason,
                "method_version": res.parameters.method_version,
            }
        )
    return pd.DataFrame(rows).set_index("factor")


def run_canonical_portfolios(
    factor: pd.DataFrame,
    *,
    asset_returns: pd.DataFrame | None = None,
    close_panel: pd.DataFrame | None = None,
    eligible: pd.DataFrame | None = None,
    decision_dates: pd.DatetimeIndex | list[Any] | None = None,
    entry_shift: int = 1,
    groups: int = 5,
    min_members: int = 5,
    direction: str = "high",
    benchmark_returns: pd.Series | None = None,
    buy_cost_bps: float = 0.0,
    sell_cost_bps: float = 0.0,
    periods_per_year: int = 252,
    risk_free_annual: float = 0.0,
    min_periods: int = 20,
) -> tuple[Any, pd.DataFrame]:
    """Run ``factor_evaluation.factor_portfolios`` and ``summarize_portfolios``."""
    fe = _require_factor_evaluation()
    if asset_returns is None:
        if close_panel is None:
            msg = "Either `asset_returns` or `close_panel` must be provided."
            raise ValueError(msg)
        asset_returns = close_panel.pct_change(fill_method=None)

    aligned = align_wide_panels(
        factor,
        asset_returns=asset_returns,
        eligible=eligible,
        benchmark_returns=benchmark_returns,
    )
    f_aligned = aligned["factor"]
    if decision_dates is None:
        valid_counts = (f_aligned.notna() & aligned["eligible"]).sum(axis=1)
        candidates = f_aligned.index[valid_counts >= groups * min_members]
        if len(candidates) == 0:
            candidates = f_aligned.index[:1]
        d_dates = pd.DatetimeIndex(candidates)
    else:
        d_dates = pd.DatetimeIndex(decision_dates)
        if d_dates.tz is not None:
            d_dates = d_dates.tz_convert("UTC").tz_localize(None)
        d_dates = d_dates.normalize()

    portfolio_result = fe.factor_portfolios(
        f_aligned,
        asset_returns=aligned["asset_returns"],
        eligible=aligned["eligible"],
        decision_dates=d_dates,
        entry_shift=entry_shift,
        groups=groups,
        min_members=min_members,
        direction=direction,
        benchmark_returns=aligned["benchmark_returns"],
        buy_cost_bps=buy_cost_bps,
        sell_cost_bps=sell_cost_bps,
    )
    summary_df = fe.summarize_portfolios(
        portfolio_result,
        periods_per_year=periods_per_year,
        risk_free_annual=risk_free_annual,
        min_periods=min_periods,
    )
    return portfolio_result, summary_df


def shadow_compare_with_legacy(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    entry_shift: int = 0,
    horizon: int = 1,
    method: str = "rank",
    min_observations: int = 10,
    min_dates: int = 5,
    groups: int = 5,
    nw_lags: int = 0,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> pd.DataFrame:
    """Side-by-side daily differential check: legacy ``FactorEval`` vs ``factor_evaluation``.

    Returns a DataFrame indexed by date with columns:
    ``n_pairs_old, n_pairs_new, ic_old, ic_new, spread_old, spread_new, reason``.
    Every divergence is attributed to a documented migration reason code
    (``MATCH``, ``TIE_RULE``, ``MISSING_LABEL``, ``GROUP_BOUNDARY``,
    ``MIN_OBS_RULE``, or ``UNKNOWN``).
    """
    from analysis_v2.evaluation.statistics.facade import FactorEval

    aligned = align_wide_panels(
        factor, forward_returns=forward_returns, eligible=eligible
    )
    f_df: pd.DataFrame = aligned["factor"]
    y_df: pd.DataFrame = aligned["forward_returns"]
    e_df: pd.DataFrame = aligned["eligible"]

    # Mask legacy inputs by eligible so differences reflect methodology, not missing pool.
    f_legacy = f_df.where(e_df)
    y_legacy = y_df.where(e_df)

    ic_old = FactorEval.ic(
        f_legacy, y_legacy, method=method, min_stocks=min_observations, signal_delay=0
    ).reindex(f_df.index)

    new_res = evaluate_factor_panel(
        f_df,
        forward_returns=y_df,
        eligible=e_df,
        entry_shift=entry_shift,
        horizon=horizon,
        method=method,
        min_observations=min_observations,
        min_dates=min_dates,
        groups=groups,
        nw_lags=nw_lags,
    )

    def _close_or_both_nan(a: float, b: float) -> bool:
        if np.isnan(a) and np.isnan(b):
            return True
        if np.isnan(a) or np.isnan(b):
            return False
        return bool(np.isclose(a, b, rtol=rtol, atol=atol))

    rows: list[dict[str, Any]] = []
    for dt in f_df.index:
        f_row = f_legacy.loc[dt]
        y_row = y_legacy.loc[dt]
        valid_pairs = f_row.notna() & y_row.notna()
        n_pairs_old = int(valid_pairs.sum())
        n_pairs_new = int(new_res.daily.loc[dt, "n_pairs"])

        # Legacy group spread mirrors FactorEval.group_returns (rank method='first' + pd.qcut).
        f_nonnull = f_row.dropna()
        spread_old = np.nan
        if len(f_nonnull) >= groups * 2:
            ranks = f_nonnull.rank(method="first")
            bins = pd.qcut(ranks, groups, labels=range(groups))
            top_ret = float(y_row[f_nonnull.index][bins == groups - 1].mean())
            bot_ret = float(y_row[f_nonnull.index][bins == 0].mean())
            if not (np.isnan(top_ret) or np.isnan(bot_ret)):
                spread_old = top_ret - bot_ret

        ic_o = float(ic_old.loc[dt]) if pd.notna(ic_old.loc[dt]) else np.nan
        ic_n = float(new_res.daily.loc[dt, "ic"])
        sp_n = float(new_res.daily.loc[dt, "spread"])

        ic_match = _close_or_both_nan(ic_o, ic_n)
        sp_match = _close_or_both_nan(spread_old, sp_n)

        if ic_match and sp_match:
            reason = "MATCH"
        else:
            day_groups = new_res.by_group.loc[dt]
            has_missing_label = bool((day_groups["reason"] == "MISSING_LABEL").any())
            has_ties = bool(f_nonnull.duplicated().any())
            if has_missing_label:
                reason = "MISSING_LABEL"
            elif has_ties and ic_match:
                reason = "TIE_RULE"
            elif (len(f_nonnull) < groups * 2) != (len(f_nonnull) < min_observations):
                reason = "MIN_OBS_RULE"
            elif ic_match and not sp_match:
                reason = "GROUP_BOUNDARY"
            else:
                reason = "UNKNOWN"

        rows.append(
            {
                "date": dt,
                "n_pairs_old": n_pairs_old,
                "n_pairs_new": n_pairs_new,
                "ic_old": ic_o,
                "ic_new": ic_n,
                "spread_old": spread_old,
                "spread_new": sp_n,
                "reason": reason,
            }
        )

    return pd.DataFrame(rows).set_index("date")


__all__ = [
    "align_wide_panels",
    "evaluate_factor_batch",
    "evaluate_factor_panel",
    "is_factor_evaluation_available",
    "run_canonical_portfolios",
    "shadow_compare_with_legacy",
]
