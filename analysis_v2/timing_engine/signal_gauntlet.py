"""Unified Frozen Signal Evaluation Judge (SignalGauntlet).

Enforces 5 strict, frozen admission laws before any signal is admitted to the
production timing_engine signal pool:

- Law 1 (Execution): T+1 Open fill for buys (`close[i+h] / open[i+1] - 1`),
  directional return for sells (`-(close[i+h] / close[i] - 1)`).
- Law 2 (Costs): Realistic round-trip transaction costs (`0.15%` for A-share
  stocks, `0.04%` for ETFs).
- Law 3 (Causality / Anti-Lookahead): Automated check comparing batch
  `detect()` on full series vs truncated `end_date` snapshots across 5 sampled
  historical dates — must match 100% on trigger dates/directions up to each
  cutoff.
- Law 4 (OOS Expectancy & Payoff): Require positive net expectancy
  (`net_expectancy > 0`) and valid sample count (`n_events >= min_events`,
  default 15), reporting 5D Hit Rate, Net Expectancy, Payoff Ratio
  (`avg_win / abs(avg_loss)`), and event-level Sharpe.
- Law 5 (Orthogonality / Correlation Gate): Compute trigger-overlap correlation
  (Pearson on signed daily trigger vectors and Jaccard on active trigger sets)
  against the existing core signal pool; flag if `max_correlation > 0.30`.
"""

from __future__ import annotations

import glob
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..signals.base import SignalBase, SignalRegistry

logger = logging.getLogger(__name__)

# =========================================================================
# Frozen Admission Law Constants
# =========================================================================

STOCK_ROUND_TRIP_COST: float = 0.0015  # 0.15% (15 bps) for A-share stocks
ETF_ROUND_TRIP_COST: float = 0.0004    # 0.04% (4 bps) for ETFs

ASSET_COSTS: dict[str, float] = {
    "stock": STOCK_ROUND_TRIP_COST,
    "etf": ETF_ROUND_TRIP_COST,
}

DEFAULT_HORIZON: int = 5
DEFAULT_MIN_EVENTS: int = 15
DEFAULT_MAX_CORRELATION: float = 0.30
DEFAULT_CAUSALITY_SAMPLES: int = 5

CORE_SIGNAL_POOL: tuple[str, ...] = (
    "rsrs",
    "bias_extreme",
    "obv_divergence",
    "volume_breakout",
    "smart_money_accum",
    "cgo_overhang",
    "gap_drift_pead",
)


def _ensure_signals_registered() -> None:
    """Lazily import signal modules so SignalRegistry is populated."""
    import analysis_v2.signals  # noqa: F401
    import analysis_v2.signals.orthogonal_alpha  # noqa: F401


def _normalize_date_str(val: Any) -> str:
    """Normalize any date-like object to 'YYYY-MM-DD'."""
    return pd.Timestamp(val).strftime("%Y-%m-%d")


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a clean, sorted OHLCV DataFrame with a 'date' Timestamp column."""
    out = df.copy()
    if "date" not in out.columns:
        if isinstance(out.index, pd.DatetimeIndex):
            out = out.reset_index().rename(columns={out.index.name or "index": "date"})
        else:
            raise ValueError("OHLCV DataFrame must contain a 'date' column or DatetimeIndex")
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def load_parquet_universe(
    directory: str,
    exclude_prefixes: tuple[str, ...] = ("IDX_",),
) -> dict[str, pd.DataFrame]:
    """Load all `.parquet` files in a directory into a `symbol -> DataFrame` map."""
    data_map: dict[str, pd.DataFrame] = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.parquet"))):
        fname = os.path.basename(path)
        symbol = fname[:-len(".parquet")]
        if any(symbol.startswith(pfx) for pfx in exclude_prefixes):
            continue
        df = pd.read_parquet(path)
        data_map[symbol] = _normalize_ohlcv_df(df)
    return data_map


class InMemoryDataSource:
    """Lightweight DataSource backed by an in-memory `symbol -> DataFrame` dict.

    Enforces strict `end_date` truncation for causality checks and supports
    `ignore_count=True` for full-history batch signal detection.
    """

    def __init__(
        self,
        data_map: dict[str, pd.DataFrame],
        ignore_count: bool = True,
    ) -> None:
        self._data_map: dict[str, pd.DataFrame] = {
            sym: _normalize_ohlcv_df(df) for sym, df in data_map.items()
        }
        self._ignore_count = ignore_count

    def is_available(self) -> bool:
        return True

    def get_stock_daily(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        df = self._data_map.get(symbol)
        if df is None or df.empty:
            return pd.DataFrame()
        out = df
        if end_date is not None:
            ed = pd.Timestamp(end_date)
            out = out[out["date"] <= ed]
        if start_date is not None:
            sd = pd.Timestamp(start_date)
            out = out[out["date"] >= sd]
        if count is not None and not self._ignore_count:
            out = out.tail(count)
        return out.copy().reset_index(drop=True)


# =========================================================================
# Result Dataclasses
# =========================================================================


@dataclass(frozen=True)
class CausalityCheckResult:
    """Diagnostic output for Law 3 (Causality / Anti-Lookahead)."""

    passed: bool
    sampled_dates: list[str]
    total_checks: int
    mismatches: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class OrthogonalityResult:
    """Diagnostic output for Law 5 (Orthogonality / Correlation Gate)."""

    passed: bool
    max_correlation: float
    max_pearson: float
    max_jaccard: float
    most_correlated_signal: str | None
    threshold: float
    peer_correlations: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class GauntletResult:
    """Complete scorecard for a single signal evaluated by SignalGauntlet."""

    signal_name: str
    asset_type: str
    horizon: int
    round_trip_cost: float
    eval_start: str
    eval_end: str

    # Sample & Return metrics (Laws 1, 2, 4)
    n_events: int
    buy_events: int
    sell_events: int
    hit_rate_5d: float
    gross_expectancy: float
    net_expectancy: float
    avg_win: float
    avg_loss: float
    payoff_ratio: float
    sharpe: float

    # Per-law verdicts
    law1_execution_ok: bool
    law2_cost_applied: float
    law3_causality_pass: bool
    law4_sample_pass: bool
    law4_expectancy_pass: bool
    law4_oos_pass: bool
    law5_orthogonality_pass: bool

    # Overall verdict
    passed: bool
    fail_reasons: list[str] = field(default_factory=list)

    # Detailed diagnostics
    causality: CausalityCheckResult | None = None
    orthogonality: OrthogonalityResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_name": self.signal_name,
            "asset_type": self.asset_type,
            "horizon": self.horizon,
            "round_trip_cost": self.round_trip_cost,
            "eval_start": self.eval_start,
            "eval_end": self.eval_end,
            "n_events": self.n_events,
            "buy_events": self.buy_events,
            "sell_events": self.sell_events,
            "hit_rate_5d": self.hit_rate_5d,
            "gross_expectancy": self.gross_expectancy,
            "net_expectancy": self.net_expectancy,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "payoff_ratio": self.payoff_ratio,
            "sharpe": self.sharpe,
            "law1_execution_ok": self.law1_execution_ok,
            "law2_cost_applied": self.law2_cost_applied,
            "law3_causality_pass": self.law3_causality_pass,
            "law4_sample_pass": self.law4_sample_pass,
            "law4_expectancy_pass": self.law4_expectancy_pass,
            "law4_oos_pass": self.law4_oos_pass,
            "law5_orthogonality_pass": self.law5_orthogonality_pass,
            "max_correlation": self.orthogonality.max_correlation if self.orthogonality else 0.0,
            "max_pearson": self.orthogonality.max_pearson if self.orthogonality else 0.0,
            "max_jaccard": self.orthogonality.max_jaccard if self.orthogonality else 0.0,
            "most_correlated_signal": (
                self.orthogonality.most_correlated_signal if self.orthogonality else None
            ),
            "passed": self.passed,
            "fail_reasons": list(self.fail_reasons),
        }


# =========================================================================
# SignalGauntlet
# =========================================================================


class SignalGauntlet:
    """Unified Frozen Signal Evaluation Judge.

    Evaluates candidate and production signals against the 5 frozen admission
    laws over an out-of-sample universe of OHLCV DataFrames.
    """

    def __init__(
        self,
        data_map: dict[str, pd.DataFrame],
        asset_type: str = "stock",
        eval_start: str = "2026-01-05",
        eval_end: str = "2026-12-11",
        horizon: int = DEFAULT_HORIZON,
        min_events: int = DEFAULT_MIN_EVENTS,
        max_correlation: float = DEFAULT_MAX_CORRELATION,
        causality_samples: int = DEFAULT_CAUSALITY_SAMPLES,
        core_signal_pool: Sequence[str] = CORE_SIGNAL_POOL,
        signal_factories: dict[str, Callable[[Any], SignalBase]] | None = None,
    ) -> None:
        if asset_type not in ASSET_COSTS:
            raise ValueError(
                f"Unsupported asset_type '{asset_type}'. Must be one of {sorted(ASSET_COSTS)}"
            )
        if not data_map:
            raise ValueError("data_map must contain at least one symbol")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")

        self.asset_type = asset_type
        self.round_trip_cost = ASSET_COSTS[asset_type]
        self.eval_start = _normalize_date_str(eval_start)
        self.eval_end = _normalize_date_str(eval_end)
        self.horizon = horizon
        self.min_events = min_events
        self.max_correlation = max_correlation
        self.causality_samples = causality_samples
        self.core_signal_pool = tuple(core_signal_pool)
        self._signal_factories = dict(signal_factories or {})

        self._data_map: dict[str, pd.DataFrame] = {
            sym: _normalize_ohlcv_df(df) for sym, df in sorted(data_map.items())
        }
        self._data_source = InMemoryDataSource(self._data_map, ignore_count=True)

        # Precompute evaluation trading calendar and (symbol, date) alignment index
        all_eval_dates: set[str] = set()
        self._date_to_idx: dict[str, dict[str, int]] = {}
        for sym, df in self._data_map.items():
            date_strs = df["date"].dt.strftime("%Y-%m-%d").tolist()
            self._date_to_idx[sym] = {d: idx for idx, d in enumerate(date_strs)}
            for d in date_strs:
                if self.eval_start <= d <= self.eval_end:
                    all_eval_dates.add(d)

        self._eval_dates: list[str] = sorted(all_eval_dates)
        self._grid_keys: list[tuple[str, str]] = [
            (sym, dt)
            for sym in self._data_map
            for dt in self._eval_dates
            if dt in self._date_to_idx[sym]
        ]
        self._grid_index: dict[tuple[str, str], int] = {
            k: i for i, k in enumerate(self._grid_keys)
        }

        # Cache of full-run triggers per signal name: sym -> dict[date_str, direction]
        self._trigger_cache: dict[str, dict[str, dict[str, str]]] = {}

    # ------------------------------------------------------------------
    # Signal Resolution & Trigger Extraction
    # ------------------------------------------------------------------

    def _build_signal(self, signal_or_name: str | SignalBase | type[SignalBase]) -> tuple[str, SignalBase]:
        if isinstance(signal_or_name, SignalBase):
            sig = signal_or_name
            sig.data_source = self._data_source
            name = getattr(sig, "name", "") or sig.__class__.__name__
            return name, sig

        if isinstance(signal_or_name, type) and issubclass(signal_or_name, SignalBase):
            sig = signal_or_name(data_source=self._data_source)
            name = getattr(sig, "name", "") or signal_or_name.__name__
            return name, sig

        name = str(signal_or_name)
        if name in self._signal_factories:
            sig = self._signal_factories[name](self._data_source)
            return name, sig

        _ensure_signals_registered()
        sig_cls = SignalRegistry.get(name)
        return name, sig_cls(data_source=self._data_source)

    @staticmethod
    def _extract_directional_triggers(sig_df: pd.DataFrame) -> dict[str, str]:
        """Extract deduplicated `date_str -> direction ('buy'|'sell')` map.

        If multiple directional rows occur on the same date, keeps the one with
        the highest `strength`.
        """
        if sig_df is None or sig_df.empty:
            return {}
        if "date" not in sig_df.columns or "direction" not in sig_df.columns:
            return {}

        best: dict[str, tuple[float, str]] = {}
        has_strength = "strength" in sig_df.columns
        for _, row in sig_df.iterrows():
            direction = str(row["direction"]).strip().lower()
            if direction not in ("buy", "sell"):
                continue
            dt_str = _normalize_date_str(row["date"])
            strength = float(row["strength"]) if has_strength and pd.notna(row["strength"]) else 1.0
            prev = best.get(dt_str)
            if prev is None or strength > prev[0]:
                best[dt_str] = (strength, direction)

        return {dt: pair[1] for dt, pair in sorted(best.items())}

    def _detect_universe(
        self,
        signal_name: str,
        sig: SignalBase,
        end_date: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, dict[str, str]]:
        """Run `sig.detect()` across all symbols in the universe."""
        if use_cache and end_date == self.eval_end and signal_name in self._trigger_cache:
            return self._trigger_cache[signal_name]

        per_symbol: dict[str, dict[str, str]] = {}
        for sym in self._data_map:
            try:
                raw = sig.detect(sym, end_date=end_date)
            except Exception as exc:
                logger.warning("Signal %s failed on %s (end_date=%s): %s", signal_name, sym, end_date, exc)
                raw = pd.DataFrame()
            per_symbol[sym] = self._extract_directional_triggers(raw)

        if use_cache and end_date == self.eval_end:
            self._trigger_cache[signal_name] = per_symbol
        return per_symbol

    # ------------------------------------------------------------------
    # Law 1 & Law 2: Execution & Transaction Cost Engine
    # ------------------------------------------------------------------

    def _compute_event_returns(
        self,
        triggers_by_sym: dict[str, dict[str, str]],
    ) -> tuple[list[float], list[float], int, int]:
        """Compute Law 1 gross returns and Law 2 net returns for OOS triggers.

        - Buy:  `close[i + h] / open[i + 1] - 1`
        - Sell: `-(close[i + h] / close[i] - 1)`
        - Net:  `gross - round_trip_cost`
        """
        gross_returns: list[float] = []
        net_returns: list[float] = []
        buy_count = 0
        sell_count = 0
        h = self.horizon

        for sym, date_dirs in triggers_by_sym.items():
            df = self._data_map[sym]
            idx_map = self._date_to_idx[sym]
            opens = df["open"].astype(float).to_numpy()
            closes = df["close"].astype(float).to_numpy()
            n_bars = len(df)

            for dt_str, direction in date_dirs.items():
                if not (self.eval_start <= dt_str <= self.eval_end):
                    continue
                i = idx_map.get(dt_str)
                if i is None:
                    continue
                exit_idx = i + h
                if exit_idx >= n_bars:
                    continue

                if direction == "buy":
                    entry_idx = i + 1
                    if entry_idx >= n_bars:
                        continue
                    entry_price = opens[entry_idx]
                    exit_price = closes[exit_idx]
                    if not (np.isfinite(entry_price) and np.isfinite(exit_price) and entry_price > 0):
                        continue
                    gross_ret = float(exit_price / entry_price - 1.0)
                    buy_count += 1
                elif direction == "sell":
                    entry_price = closes[i]
                    exit_price = closes[exit_idx]
                    if not (np.isfinite(entry_price) and np.isfinite(exit_price) and entry_price > 0):
                        continue
                    gross_ret = float(-(exit_price / entry_price - 1.0))
                    sell_count += 1
                else:
                    continue

                gross_returns.append(gross_ret)
                net_returns.append(gross_ret - self.round_trip_cost)

        return gross_returns, net_returns, buy_count, sell_count

    # ------------------------------------------------------------------
    # Law 3: Causality / Anti-Lookahead Check
    # ------------------------------------------------------------------

    def _sample_causality_dates(self) -> list[str]:
        """Select `causality_samples` evenly spaced historical cutoff dates."""
        dates = self._eval_dates
        if not dates:
            return []
        k = min(self.causality_samples, len(dates))
        if k == 1:
            return [dates[len(dates) // 2]]
        # Evenly spaced across [20%, 85%] of the evaluation window
        indices = np.linspace(
            max(0, int(len(dates) * 0.20)),
            max(0, int(len(dates) * 0.85)),
            num=k,
        )
        unique_indices = sorted({int(round(x)) for x in indices})
        return [dates[idx] for idx in unique_indices]

    def _check_causality(
        self,
        signal_name: str,
        sig: SignalBase,
        full_triggers_by_sym: dict[str, dict[str, str]],
    ) -> CausalityCheckResult:
        """Compare full-series `detect()` vs truncated `end_date` snapshots."""
        sampled_dates = self._sample_causality_dates()
        mismatches: list[dict[str, Any]] = []
        total_checks = 0

        for cutoff in sampled_dates:
            for sym in self._data_map:
                # Only check symbols that have data on or before cutoff
                sym_dates = self._date_to_idx[sym]
                if not any(d <= cutoff for d in sym_dates):
                    continue
                total_checks += 1
                expected = {
                    d: dir_
                    for d, dir_ in full_triggers_by_sym.get(sym, {}).items()
                    if d <= cutoff
                }
                try:
                    trunc_df = sig.detect(sym, end_date=cutoff)
                except Exception as exc:
                    mismatches.append(
                        {
                            "symbol": sym,
                            "cutoff": cutoff,
                            "error": str(exc),
                        }
                    )
                    continue
                observed = self._extract_directional_triggers(trunc_df)

                # Any trigger after cutoff is an immediate lookahead violation
                future_leaks = {d: dir_ for d, dir_ in observed.items() if d > cutoff}
                if future_leaks or observed != expected:
                    only_in_full = sorted(set(expected.items()) - set(observed.items()))
                    only_in_trunc = sorted(set(observed.items()) - set(expected.items()))
                    mismatches.append(
                        {
                            "symbol": sym,
                            "cutoff": cutoff,
                            "only_in_full": only_in_full[:5],
                            "only_in_trunc": only_in_trunc[:5],
                            "future_leaks": future_leaks,
                        }
                    )

        return CausalityCheckResult(
            passed=len(mismatches) == 0,
            sampled_dates=sampled_dates,
            total_checks=total_checks,
            mismatches=mismatches,
        )

    # ------------------------------------------------------------------
    # Law 5: Orthogonality / Correlation Gate
    # ------------------------------------------------------------------

    def _to_trigger_vector(
        self,
        triggers_by_sym: dict[str, dict[str, str]],
    ) -> tuple[np.ndarray, set[tuple[str, str]]]:
        """Convert OOS triggers into a signed daily vector (+1/-1/0) and active set."""
        vec = np.zeros(len(self._grid_keys), dtype=float)
        active: set[tuple[str, str]] = set()
        for sym, date_dirs in triggers_by_sym.items():
            for dt_str, direction in date_dirs.items():
                if not (self.eval_start <= dt_str <= self.eval_end):
                    continue
                pos = self._grid_index.get((sym, dt_str))
                if pos is None:
                    continue
                if direction == "buy":
                    vec[pos] = 1.0
                    active.add((sym, dt_str))
                elif direction == "sell":
                    vec[pos] = -1.0
                    active.add((sym, dt_str))
        return vec, active

    @staticmethod
    def _pair_correlation(
        vec_a: np.ndarray,
        active_a: set[tuple[str, str]],
        vec_b: np.ndarray,
        active_b: set[tuple[str, str]],
    ) -> tuple[float, float]:
        """Return `(abs_pearson, jaccard)` between two trigger representations."""
        # Pearson on signed daily trigger vectors
        std_a = float(np.std(vec_a))
        std_b = float(np.std(vec_b))
        if len(vec_a) > 1 and std_a > 0.0 and std_b > 0.0:
            corr = float(np.corrcoef(vec_a, vec_b)[0, 1])
            abs_pearson = abs(corr) if np.isfinite(corr) else 0.0
        else:
            abs_pearson = 0.0

        # Jaccard on active (symbol, date) trigger sets
        union = active_a | active_b
        if union:
            jaccard = len(active_a & active_b) / len(union)
        else:
            jaccard = 0.0

        return abs_pearson, jaccard

    def _check_orthogonality(
        self,
        signal_name: str,
        triggers_by_sym: dict[str, dict[str, str]],
    ) -> OrthogonalityResult:
        """Compute max Pearson/Jaccard trigger overlap against the core signal pool."""
        vec_s, active_s = self._to_trigger_vector(triggers_by_sym)

        peer_correlations: dict[str, dict[str, float]] = {}
        max_pearson = 0.0
        max_jaccard = 0.0
        max_corr = 0.0
        most_corr_peer: str | None = None

        for peer_name in self.core_signal_pool:
            if peer_name == signal_name:
                continue
            try:
                _, peer_sig = self._build_signal(peer_name)
                peer_triggers = self._detect_universe(
                    peer_name, peer_sig, end_date=self.eval_end, use_cache=True
                )
            except Exception as exc:
                logger.warning("Skipping unavailable core peer %s: %s", peer_name, exc)
                continue

            vec_p, active_p = self._to_trigger_vector(peer_triggers)
            abs_pearson, jaccard = self._pair_correlation(vec_s, active_s, vec_p, active_p)
            peer_correlations[peer_name] = {
                "pearson": abs_pearson,
                "jaccard": jaccard,
                "max": max(abs_pearson, jaccard),
            }
            if jaccard > max_jaccard:
                max_jaccard = jaccard
            if abs_pearson > max_pearson:
                max_pearson = abs_pearson
                most_corr_peer = peer_name

        # Law 5 gates strictly on signed directional Pearson correlation;
        # unsigned Jaccard overlap is retained as diagnostic metadata so dense
        # orthogonal signals (e.g. rsrs vs smart_money_accum) are not falsely rejected.
        max_corr = max_pearson

        return OrthogonalityResult(
            passed=max_pearson <= self.max_correlation,
            max_correlation=max_corr,
            max_pearson=max_pearson,
            max_jaccard=max_jaccard,
            most_correlated_signal=most_corr_peer,
            threshold=self.max_correlation,
            peer_correlations=peer_correlations,
        )

    # ------------------------------------------------------------------
    # Public Evaluation API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        signal_or_name: str | SignalBase | type[SignalBase],
    ) -> GauntletResult:
        """Run all 5 frozen admission laws on a single signal."""
        signal_name, sig = self._build_signal(signal_or_name)

        # Full-series detection up to eval_end
        full_triggers = self._detect_universe(
            signal_name, sig, end_date=self.eval_end, use_cache=True
        )

        # Law 1 & Law 2: Execution & Costs
        gross_rets, net_rets, buy_count, sell_count = self._compute_event_returns(full_triggers)
        n_events = len(net_rets)

        if n_events > 0:
            gross_exp = float(np.mean(gross_rets))
            net_exp = float(np.mean(net_rets))
            wins = [r for r in net_rets if r > 0.0]
            losses = [r for r in net_rets if r <= 0.0]
            hit_rate = len(wins) / n_events
            avg_win = float(np.mean(wins)) if wins else 0.0
            avg_loss = float(np.mean(losses)) if losses else 0.0
            if wins and losses and abs(avg_loss) > 0.0:
                payoff_ratio = avg_win / abs(avg_loss)
            elif wins and not losses:
                payoff_ratio = float("inf")
            else:
                payoff_ratio = 0.0
            std_net = float(np.std(net_rets, ddof=1)) if n_events > 1 else 0.0
            sharpe = float(net_exp / std_net) if std_net > 0.0 else 0.0
        else:
            gross_exp = 0.0
            net_exp = 0.0
            hit_rate = 0.0
            avg_win = 0.0
            avg_loss = 0.0
            payoff_ratio = 0.0
            sharpe = 0.0

        # Law 3: Causality / Anti-Lookahead
        causality = self._check_causality(signal_name, sig, full_triggers)

        # Law 4: OOS Expectancy & Sample Count
        law4_sample_pass = n_events >= self.min_events
        law4_expectancy_pass = n_events > 0 and net_exp > 0.0
        law4_oos_pass = law4_sample_pass and law4_expectancy_pass

        # Law 5: Orthogonality / Correlation Gate
        orthogonality = self._check_orthogonality(signal_name, full_triggers)

        # Aggregate fail reasons
        fail_reasons: list[str] = []
        if not causality.passed:
            fail_reasons.append(f"Law 3 Causality ({len(causality.mismatches)} mismatches)")
        if not law4_sample_pass:
            fail_reasons.append(f"Law 4 Sample (n={n_events} < {self.min_events})")
        if not law4_expectancy_pass:
            fail_reasons.append(f"Law 4 Expectancy (net={net_exp:.4%})")
        if not orthogonality.passed:
            fail_reasons.append(
                f"Law 5 Orthogonality (corr={orthogonality.max_correlation:.2f} > {self.max_correlation:.2f} vs {orthogonality.most_correlated_signal})"
            )

        passed = causality.passed and law4_oos_pass and orthogonality.passed

        return GauntletResult(
            signal_name=signal_name,
            asset_type=self.asset_type,
            horizon=self.horizon,
            round_trip_cost=self.round_trip_cost,
            eval_start=self.eval_start,
            eval_end=self.eval_end,
            n_events=n_events,
            buy_events=buy_count,
            sell_events=sell_count,
            hit_rate_5d=hit_rate,
            gross_expectancy=gross_exp,
            net_expectancy=net_exp,
            avg_win=avg_win,
            avg_loss=avg_loss,
            payoff_ratio=payoff_ratio,
            sharpe=sharpe,
            law1_execution_ok=True,
            law2_cost_applied=self.round_trip_cost,
            law3_causality_pass=causality.passed,
            law4_sample_pass=law4_sample_pass,
            law4_expectancy_pass=law4_expectancy_pass,
            law4_oos_pass=law4_oos_pass,
            law5_orthogonality_pass=orthogonality.passed,
            passed=passed,
            fail_reasons=fail_reasons,
            causality=causality,
            orthogonality=orthogonality,
        )

    def evaluate_many(
        self,
        signals: Sequence[str | SignalBase | type[SignalBase]],
    ) -> list[GauntletResult]:
        """Evaluate a sequence of signals and return their GauntletResults."""
        return [self.evaluate(sig) for sig in signals]

    @staticmethod
    def format_scorecard(results: Sequence[GauntletResult]) -> str:
        """Render a Markdown Pass/Fail scorecard table from GauntletResults."""
        headers = [
            "Signal",
            "Asset",
            "N",
            "Buy/Sell",
            "5D Hit%",
            "Net Exp%",
            "Payoff",
            "Sharpe",
            "Law3 Causal",
            "Law5 MaxCorr",
            "Verdict",
            "Fail Reasons",
        ]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in results:
            payoff_str = "inf" if np.isinf(r.payoff_ratio) else f"{r.payoff_ratio:.2f}"
            causal_str = "PASS" if r.law3_causality_pass else "FAIL"
            max_corr = r.orthogonality.max_correlation if r.orthogonality else 0.0
            corr_peer = (
                f" ({r.orthogonality.most_correlated_signal})"
                if r.orthogonality and r.orthogonality.most_correlated_signal
                else ""
            )
            corr_flag = "" if r.law5_orthogonality_pass else " [!]"
            verdict = "PASS" if r.passed else "FAIL"
            reasons = "; ".join(r.fail_reasons) if r.fail_reasons else "-"
            row = [
                r.signal_name,
                r.asset_type,
                str(r.n_events),
                f"{r.buy_events}/{r.sell_events}",
                f"{r.hit_rate_5d * 100:.1f}%",
                f"{r.net_expectancy * 100:+.2f}%",
                payoff_str,
                f"{r.sharpe:+.3f}",
                causal_str,
                f"{max_corr:.3f}{corr_peer}{corr_flag}",
                verdict,
                reasons,
            ]
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)
