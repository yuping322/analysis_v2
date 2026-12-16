"""Thin bridge routing pure factors from ``analysis_v2.factor_batch`` to ``factor-compute``.

Single-source-of-truth design:
- Any factor registered as a pure ``FactorSpec`` in ``factor_compute.CATALOG``
  (i.e. ``spec.category != "provider"``) is routed to
  ``factor_compute.get_factors(..., output="wide")``.
- Any remaining ``provider`` stub, unmigrated legacy factor, or factor whose
  required input panels are absent falls back cleanly to the caller's
  ``legacy_compute`` callback (no circularity, no dual formula maintenance).
- Optionally applies strictly causal cross-sectional rank EMA smoothing
  (``rank_ema_span``) via ``factor_compute.execution.apply_causal_rank_ema``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

# Canonical mapping from long-format OHLCV column candidates to factor_compute panel keys.
_OHLCV_PANEL_COLUMNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("daily.open", ("open",)),
    ("daily.high", ("high",)),
    ("daily.low", ("low",)),
    ("daily.close", ("close",)),
    ("daily.volume", ("volume", "vol")),
    ("daily.amount", ("amount",)),
    ("daily.pre_close", ("pre_close",)),
    ("daily.turnover_rate", ("turnover_rate",)),
)


@dataclass(frozen=True)
class BridgeStats:
    """Routing telemetry returned alongside bridged factor panels."""

    routed_names: tuple[str, ...]
    fallback_names: tuple[str, ...]

    @property
    def routed_count(self) -> int:
        return len(self.routed_names)

    @property
    def fallback_count(self) -> int:
        return len(self.fallback_names)


def is_factor_compute_available() -> bool:
    """Return True if the standalone ``factor_compute`` package is importable."""
    try:
        import factor_compute  # noqa: F401

        return True
    except ImportError:
        return False


def build_panels_from_ohlcv(ohlcv_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pivot a standard ``analysis_v2`` long-format OHLCV DataFrame into ``daily.*`` wide panels.

    Supports ``date`` or ``trade_date`` for the time index, ``symbol`` or
    ``ts_code`` for columns, and maps ``open``, ``high``, ``low``, ``close``,
    ``volume``/``vol``, ``amount``, plus optional ``pre_close`` and
    ``turnover_rate`` into canonical ``daily.<field>`` wide DataFrames.
    """
    if ohlcv_df is None or ohlcv_df.empty:
        return {}

    date_col = (
        "date"
        if "date" in ohlcv_df.columns
        else ("trade_date" if "trade_date" in ohlcv_df.columns else None)
    )
    if date_col is None:
        raise KeyError("OHLCV DataFrame must contain a 'date' or 'trade_date' column")

    symbol_col = (
        "symbol"
        if "symbol" in ohlcv_df.columns
        else ("ts_code" if "ts_code" in ohlcv_df.columns else None)
    )
    if symbol_col is None:
        raise KeyError("OHLCV DataFrame must contain a 'symbol' or 'ts_code' column")

    selected_cols: list[tuple[str, str]] = []
    for panel_key, candidates in _OHLCV_PANEL_COLUMNS:
        for col in candidates:
            if col in ohlcv_df.columns:
                selected_cols.append((panel_key, col))
                break

    if not selected_cols:
        return {}

    needed = [date_col, symbol_col, *[col for _, col in selected_cols]]
    frame = ohlcv_df[needed].copy()
    frame[date_col] = pd.to_datetime(frame[date_col])
    if frame.duplicated(subset=[date_col, symbol_col]).any():
        frame = frame.drop_duplicates(subset=[date_col, symbol_col], keep="last")

    panels: dict[str, pd.DataFrame] = {}
    for panel_key, col in selected_cols:
        wide = frame.pivot(index=date_col, columns=symbol_col, values=col)
        wide = wide.sort_index().sort_index(axis=1).astype(float)
        panels[panel_key] = wide
    return panels


def partition_factors_for_bridge(
    factor_names: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Split ``factor_names`` into ``(pure_routed, legacy_fallback)``.

    Only specs whose canonical entry in ``factor_compute.CATALOG`` is pure
    (``spec.category != "provider"``) are routed to ``factor-compute``.
    """
    if not is_factor_compute_available():
        return [], list(factor_names)

    from factor_compute import CATALOG

    routed: list[str] = []
    fallback: list[str] = []
    for name in factor_names:
        try:
            spec = CATALOG.get(name)
        except KeyError:
            fallback.append(name)
            continue
        if spec.category != "provider":
            routed.append(name)
        else:
            fallback.append(name)
    return routed, fallback


def compute_via_factor_compute(
    factor_names: Sequence[str],
    panels: Mapping[str, pd.DataFrame],
    *,
    rank_ema_span: int | None = None,
    output: str = "wide",
) -> dict[str, pd.DataFrame] | pd.DataFrame:
    """Compute pure factors via ``factor_compute.get_factors(..., output="wide")``.

    When ``output == "wide"`` (default), returns ``dict[str, pd.DataFrame]``
    keyed by requested factor name (or the wide MultiIndex DataFrame if
    ``output == "wide_frame"``).
    """
    from factor_compute import get_factors
    from factor_compute.execution import apply_causal_rank_ema

    names = list(factor_names)
    if not names:
        return {}

    wide = get_factors(names, panels=dict(panels), output="wide")

    # Normalize return shape: get_factors(..., output="wide") returns a dict[str, DataFrame]
    # or a MultiIndex DataFrame depending on version; handle both gracefully.
    if isinstance(wide, dict):
        result: dict[str, pd.DataFrame] = {k: v for k, v in wide.items()}
    elif isinstance(wide, pd.DataFrame) and isinstance(wide.columns, pd.MultiIndex):
        result = {
            name: wide[name]
            for name in names
            if name in wide.columns.get_level_values(0)
        }
    else:
        result = {names[0]: wide}

    if rank_ema_span is not None and rank_ema_span > 1:
        result = {
            k: apply_causal_rank_ema(df, span=int(rank_ema_span))
            for k, df in result.items()
        }

    if output == "wide_frame" and result:
        return pd.concat(result, axis=1)
    return result


def compute_factors_with_fallback(
    factor_names: Sequence[str],
    panels: Mapping[str, pd.DataFrame],
    *,
    legacy_compute: Callable[[Sequence[str]], Mapping[str, pd.DataFrame]] | None = None,
    rank_ema_span: int | None = None,
    use_factor_compute: bool = True,
) -> tuple[dict[str, pd.DataFrame], BridgeStats]:
    """Route pure factors to ``factor-compute`` and fall back to legacy for the rest.

    When ``use_factor_compute=False``, all factors are routed to ``legacy_compute``.
    If a routed factor raises ``KeyError`` due to a missing input panel, only that
    factor falls back to ``legacy_compute`` rather than failing the entire batch.
    """
    names = list(factor_names)
    if not use_factor_compute:
        results: dict[str, pd.DataFrame] = {}
        if names and legacy_compute is not None:
            results.update(legacy_compute(names))
        return results, BridgeStats(routed_names=(), fallback_names=tuple(names))

    routed, fallback = partition_factors_for_bridge(names)
    results = {}
    actual_routed: list[str] = []
    actual_fallback: list[str] = list(fallback)

    if routed:
        try:
            fc_res = compute_via_factor_compute(
                routed,
                panels=panels,
                rank_ema_span=rank_ema_span,
                output="wide",
            )
            assert isinstance(fc_res, dict)
            results.update(fc_res)
            actual_routed.extend(routed)
        except KeyError:
            # Missing input panel for one or more factors: evaluate per factor so
            # only the missing-input factors fall back to legacy_compute.
            for name in routed:
                try:
                    single_res = compute_via_factor_compute(
                        [name],
                        panels=panels,
                        rank_ema_span=rank_ema_span,
                        output="wide",
                    )
                    assert isinstance(single_res, dict)
                    results.update(single_res)
                    actual_routed.append(name)
                except KeyError:
                    actual_fallback.append(name)

    if actual_fallback and legacy_compute is not None:
        leg_res = legacy_compute(actual_fallback)
        results.update(leg_res)

    stats = BridgeStats(
        routed_names=tuple(actual_routed),
        fallback_names=tuple(actual_fallback),
    )
    return results, stats


def compute_long_frame_with_fallback(
    factor_names: Sequence[str],
    ohlcv_df: pd.DataFrame,
    *,
    extra_panels: Mapping[str, pd.DataFrame] | None = None,
    legacy_compute: Callable[[Sequence[str]], Mapping[str, pd.DataFrame]] | None = None,
    rank_ema_span: int | None = None,
    use_factor_compute: bool = True,
) -> tuple[dict[str, pd.DataFrame], BridgeStats]:
    """End-to-end helper for ``factor_batch`` pipelines operating on long-format OHLCV data.

    Pivots ``ohlcv_df`` into ``daily.*`` wide panels, merges optional ``extra_panels``,
    and routes pure factors to ``factor-compute`` while gracefully falling back to
    ``legacy_compute`` for disabled routing, unknown/provider factors, or missing inputs.
    """
    names = list(factor_names)
    if not use_factor_compute:
        results: dict[str, pd.DataFrame] = {}
        if names and legacy_compute is not None:
            results.update(legacy_compute(names))
        return results, BridgeStats(routed_names=(), fallback_names=tuple(names))

    panels = build_panels_from_ohlcv(ohlcv_df)
    if extra_panels:
        panels.update(extra_panels)

    return compute_factors_with_fallback(
        names,
        panels=panels,
        legacy_compute=legacy_compute,
        rank_ema_span=rank_ema_span,
        use_factor_compute=True,
    )


__all__ = [
    "BridgeStats",
    "build_panels_from_ohlcv",
    "compute_factors_with_fallback",
    "compute_long_frame_with_fallback",
    "compute_via_factor_compute",
    "is_factor_compute_available",
    "partition_factors_for_bridge",
]
