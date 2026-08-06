"""
ParameterCalibrator — 信号参数网格搜索校准器

对每个信号，遍历 param_grid 中定义的参数组合，
为每个组合创建信号实例 → detect → validate，
挑选 hit_rate 最高的参数组合。
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import pandas as pd

from ..signals.base import SignalBase, SignalRegistry
from .signal_validator import SignalEvent, SignalValidator

logger = logging.getLogger(__name__)


def _iter_param_grid(cls: type) -> list[dict[str, Any]]:
    """Yield all parameter combinations from a signal class's param_grid."""
    grid = getattr(cls, "param_grid", {})
    if not grid:
        return [{}]
    keys = list(grid.keys())
    values = list(grid.values())
    combos = []
    for combo in itertools.product(*values):
        combos.append(dict(zip(keys, combo)))
    return combos


def _build_signal_instance(cls: type, params: dict[str, Any]) -> SignalBase:
    """Create a signal instance with given params (skip data_source)."""
    try:
        return cls(data_source=None, **params)
    except TypeError:
        return cls(**params)


class ParameterCalibrator:
    """Parameter grid search for signal classes.

    Usage:
        calibrator = ParameterCalibrator()
        results = calibrator.calibrate_signal(
            "ma_cross", symbol="000001", bars=bar_list
        )
    """

    def __init__(self):
        self._bar_cache: dict[str, list[dict]] = {}

    def calibrate_signal(
        self,
        signal_name: str,
        symbol: str = "000001",
        end_date: str | None = None,
        bars: list[dict] | None = None,
        lookaheads: list[int] = (1, 3, 5),
        min_events: int = 5,
    ) -> dict[str, Any]:
        """Calibrate a single signal's parameters.

        Args:
            signal_name: Name of signal to calibrate.
            symbol: Stock code.
            end_date: End date for data.
            bars: Optional pre-loaded bars. If None, bars are inferred.
            lookaheads: Forward bars to evaluate.
            min_events: Minimum events for statistical validity.

        Returns:
            Dict with best_params, best_hit_rate, all_results.
        """
        try:
            cls = SignalRegistry.get(signal_name)
        except KeyError:
            return {"signal_name": signal_name, "error": "not registered"}

        param_combos = _iter_param_grid(cls)
        if len(param_combos) <= 1:
            return {"signal_name": signal_name, "error": "no param_grid", "params": {}}

        results = []
        for params in param_combos:
            try:
                instance = _build_signal_instance(cls, params)
                df = instance.detect(symbol, end_date)
            except Exception as e:
                logger.debug("  %s %s failed: %s", signal_name, params, e)
                continue

            if df.empty:
                results.append({"params": params, "hit_rate": 0.0, "n_events": 0})
                continue

            if bars is None:
                events, _bars = self._events_from_df(df, symbol, end_date)
            else:
                events = self._df_to_events(df)
                _bars = bars

            if not events or not _bars:
                results.append({"params": params, "hit_rate": 0.0, "n_events": 0})
                continue

            hit_rate = self._eval_hit_rate(events, _bars, lookaheads)
            results.append(
                {
                    "params": params,
                    "hit_rate": hit_rate,
                    "n_events": len(events),
                }
            )

        if not results:
            return {"signal_name": signal_name, "error": "all combos failed"}

        best = max(results, key=lambda r: r["hit_rate"])
        return {
            "signal_name": signal_name,
            "best_params": best["params"],
            "best_hit_rate": best["hit_rate"],
            "n_events": best["n_events"],
            "all_results": results,
        }

    def calibrate_multi(
        self,
        signal_names: list[str],
        symbol: str = "000001",
        end_date: str | None = None,
        lookaheads: list[int] = (1, 3, 5),
        min_events: int = 5,
    ) -> dict[str, dict]:
        """Calibrate multiple signals."""
        results = {}
        for name in signal_names:
            try:
                r = self.calibrate_signal(
                    name,
                    symbol=symbol,
                    end_date=end_date,
                    lookaheads=lookaheads,
                    min_events=min_events,
                )
                results[name] = r
                hr = r.get("best_hit_rate", 0)
                bp = r.get("best_params", {})
                logger.info("  %s: best HR=%.1f%% params=%s", name, hr * 100, bp)
            except Exception as e:
                logger.warning("  %s calibration failed: %s", name, e)
        return results

    def _events_from_df(
        self, df: pd.DataFrame, symbol: str, end_date: str | None
    ) -> tuple:
        """Convert signal DataFrame to SignalEvents and extract bars."""
        from ..data.abstract_data_source import DataSourceContext

        try:
            ds = DataSourceContext.get_data_source()
        except RuntimeError:
            from ..data_v2 import build_production_view

            ds = build_production_view()
            DataSourceContext.set_data_source(ds)

        ddf = ds.get_stock_daily(symbol, end_date=end_date, count=120)
        if isinstance(ddf, dict) or ddf.empty:
            return [], None

        bars = [
            {"time": idx.to_pydatetime(), "close": float(row["close"])}
            for idx, row in ddf.iterrows()
        ]
        events = self._df_to_events(df, bars)
        return events, bars

    def _df_to_events(
        self, df: pd.DataFrame, bars: list[dict] | None = None
    ) -> list[SignalEvent]:
        events = []
        has_date = "date" in df.columns or "date" in df.index.names
        for _, row in df.iterrows():
            if "date" in df.columns:
                t = pd.Timestamp(row["date"]).to_pydatetime()
            elif "date" in df.index.names:
                t = pd.Timestamp(row.name).to_pydatetime()
            else:
                continue
            if bars and t < bars[0]["time"]:
                continue
            c = next(
                (b["close"] for b in bars if b["time"] <= t),
                bars[-1]["close"] if bars else 0,
            )
            events.append(
                SignalEvent(
                    signal_name=str(row.get("type", "unknown")),
                    direction=str(row.get("direction", "hold")),
                    strength=float(row.get("strength", 0.5)),
                    bar_time=t,
                    bar_close=c,
                )
            )
        return events

    @staticmethod
    def _eval_hit_rate(
        events: list[SignalEvent], bars: list[dict], lookaheads: list[int]
    ) -> float:
        v = SignalValidator()
        for e in events:
            if e.is_directional:
                v.add_signal(e)
        r = v.validate(
            bars, lookaheads=lookaheads, min_directional=1, dedup_per_bar=True
        )
        return r.overall_hit_rate_1


def print_calibration_report(results: dict[str, dict]) -> None:
    """Pretty-print parameter calibration results."""
    print(f"\n{'=' * 80}")
    print("  Parameter Calibration Report")
    print(f"{'=' * 80}")
    print(f"  {'Signal':<24s} {'Best HR':>8s} {'N':>5s} {'Best Params':>30s}")
    print(f"  {'-' * 22:<24s} {'-' * 6:>8s} {'-' * 3:>5s} {'-' * 28:>30s}")
    for name in sorted(results.keys()):
        r = results[name]
        if "error" in r:
            print(f"  {name:<24s} {'--':>8s} {'--':>5s} {r['error']:>30s}")
        else:
            hr = r.get("best_hit_rate", 0)
            n = r.get("n_events", 0)
            bp = r.get("best_params", {})
            flag = "✅" if hr >= 0.55 else ("❌" if hr < 0.45 else "⚡")
            print(f"  {flag} {name:<22s} {hr:>7.1%} {n:>4d} {bp!s:>30s}")
    print(f"{'=' * 80}")
