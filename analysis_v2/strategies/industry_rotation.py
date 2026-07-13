"""Industry Rotation V1 strategy.

Implements the Strategy protocol from ``analysis_v2.strategies.protocol``.

Logic:
  1. Industry layer: composite_3f = z(momentum_60d) - z(crowding_davol20) + 0.5*z(prosperity_yoy)
     → negative IC → industry reversal → pick bottom-N industries
  2. Stock layer: within each selected industry, rank by 50% EPS + 50% DMI
  3. Risk layer (optional): drawdown stop, volatility target, sector concentration cap
  4. Regime gate (optional): skip rebalancing during systemic liquidity panics
     - Breadth gate: 5-day advance ratio < 25% → pause
     - Vol spike gate: daily return CS std > 2.5x 60d rolling mean → pause

Parameters frozen per W1 walk-forward validation (2026-07-13):
  N=4, K=5, R=10, w_eps=0.5

W4 risk overlay integration (2026-07-13):
  - Optional, off by default. Pass use_risk_overlay=True + stock_to_l1 dict to generate().
  - W4 results show L1 drawdown stop hurts reversal strategy; L2/L3 don't bind.

R1 regime gate integration (2026-07-13):
  - Optional, off by default. Pass use_market_gate=True to generate().
  - Replaces drawdown stop; better fit for reversal strategies (avoids low-sell/miss-rebound).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class IndustryRotationV1:
    """行业轮动 V1：composite_3f 选行业 + N_eps_dmi 选个股。

    Implements ``Strategy`` protocol.
    """

    # ══ Frozen parameters (W1 walk-forward validated 2026-07-13) ══
    N_INDUSTRIES: int = 4
    K_STOCKS_PER_INDUSTRY: int = 5
    REBAL_DAYS: int = 10
    W_EPS: float = 0.5
    TOTAL_POSITIONS: int = N_INDUSTRIES * K_STOCKS_PER_INDUSTRY  # 20

    # Risk controls (W4 validated 2026-07-13 — optional, off by default)
    MAX_DRAWDOWN_EXIT: float = 0.25
    DRAWDOWN_REDUCE_50: float = 0.15
    VOLATILITY_TARGET: float = 0.20
    MAX_SECTOR_EXPOSURE: float = 0.40

    # Regime gate defaults (R1 — 2026-07-13)
    GATE_BREADTH_THRESHOLD: float = 0.25   # 5d avg advance ratio < 25% → pause
    GATE_VOL_SPIKE_MULTIPLE: float = 2.5   # CS std > 2.5x 60d rolling mean → pause
    GATE_BREADTH_WINDOW: int = 5            # trading days for breadth calc
    GATE_VOL_SPIKE_WINDOW: int = 60         # trading days for vol baseline
    GATE_MIN_HISTORY: int = 60              # min close_panel rows to enable gate

    # Factor names expected in factor_panels
    FACTOR_DMI = "dmi"
    FACTOR_YOY_EPS = "yoy_eps"
    FACTOR_MOMENTUM_60D = "momentum_60d"
    FACTOR_CROWDING = "crowding_davol20"
    FACTOR_PROSPERITY = "prosperity_yoy"

    _name: str = "industry_rotation_v1"

    @property
    def name(self) -> str:
        return self._name

    def __init__(self):
        pass

    # ── Regime gate ───────────────────────────────────────────────────

    @staticmethod
    def _check_market_gate(
        close_panel: pd.DataFrame,
        date_idx: int,
        *,
        breadth_threshold: float = 0.25,
        vol_spike_multiple: float = 2.5,
        breadth_window: int = 5,
        vol_window: int = 60,
    ) -> tuple[bool, dict[str, float]]:
        """Check whether the market is safe to trade.

        Uses two indicators computed from the close price panel:
          1. Breadth: 5-day rolling average of daily advance ratio
             (< breadth_threshold → panic, gate closed)
          2. Vol spike: daily return cross-sectional std
             (> vol_spike_multiple × 60d rolling mean → panic, gate closed)

        Both must be normal for the gate to be open (is_safe=True).

        Returns (is_safe, {"breadth": float, "vol_ratio": float}).
        """
        min_len = max(breadth_window, vol_window)
        if date_idx < min_len:
            return True, {"breadth": 1.0, "vol_ratio": 0.0}

        # Slice up to date_idx for rolling windows
        slice_data = close_panel.iloc[: date_idx + 1]
        if len(slice_data) < min_len:
            return True, {"breadth": 1.0, "vol_ratio": 0.0}

        daily_ret = slice_data.pct_change(fill_method=None).iloc[1:]
        if len(daily_ret) < 2:
            return True, {"breadth": 1.0, "vol_ratio": 0.0}

        # ── Breadth indicator ──
        advance_ratio = (daily_ret > 0).sum(axis=1) / daily_ret.shape[1]
        breadth_val = advance_ratio.tail(breadth_window).mean()

        # ── Vol spike indicator ──
        cs_std = daily_ret.std(axis=1)
        if len(cs_std) >= vol_window + 1:
            cs_std_roll = cs_std.rolling(vol_window, min_periods=vol_window).mean()
            current_std = cs_std.iloc[-1]
            baseline_std = cs_std_roll.iloc[-1]
            if baseline_std > 1e-10:
                vol_ratio = current_std / baseline_std
            else:
                vol_ratio = 1.0
        else:
            vol_ratio = 1.0

        _safe = (breadth_val >= breadth_threshold) and (
            vol_ratio <= vol_spike_multiple
        )
        return bool(_safe), {"breadth": float(breadth_val), "vol_ratio": float(vol_ratio)}

    # ── Strategy.generate ─────────────────────────────────────────────

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Generate weight matrix (date x symbol).

        Args:
            factor_panels: Must contain dmi, yoy_eps, momentum_60d,
                           crowding_davol20, prosperity_yoy.
            close_panel: Close price panel (date x symbol).
            **kwargs: Optional overrides:
                - n_industries, top_k_per_industry, rebal_days, w_eps
                - use_risk_overlay: bool (default False)
                - risk_layers: tuple[bool,bool,bool] — (L1_dd, L2_vol, L3_cap)
                - stock_to_l1: dict[str,str] — required if use_risk_overlay=True
                - use_market_gate: bool (default False)
                - gate_breadth_threshold, gate_vol_spike_multiple: float overrides

        Returns:
            DataFrame(date x symbol), each row weight sum ≈ 1.0.
        """
        n_ind = int(kwargs.get("n_industries", self.N_INDUSTRIES))
        top_k = int(kwargs.get("top_k_per_industry", self.K_STOCKS_PER_INDUSTRY))
        rebal = int(kwargs.get("rebal_days", self.REBAL_DAYS))
        w_eps = float(kwargs.get("w_eps", self.W_EPS))
        use_risk = bool(kwargs.get("use_risk_overlay", False))
        risk_layers = kwargs.get("risk_layers", (False, False, False))
        stock_to_l1: dict[str, str] = kwargs.get("stock_to_l1", {})
        use_gate = bool(kwargs.get("use_market_gate", False))
        gate_breadth = float(kwargs.get(
            "gate_breadth_threshold", self.GATE_BREADTH_THRESHOLD))
        gate_vol = float(kwargs.get(
            "gate_vol_spike_multiple", self.GATE_VOL_SPIKE_MULTIPLE))

        dmi = factor_panels.get(self.FACTOR_DMI)
        eps = factor_panels.get(self.FACTOR_YOY_EPS)
        mom60 = factor_panels.get(self.FACTOR_MOMENTUM_60D)
        crowd = factor_panels.get(self.FACTOR_CROWDING)
        pros = factor_panels.get(self.FACTOR_PROSPERITY)

        if dmi is None or eps is None or mom60 is None:
            return pd.DataFrame()

        common_dates = close_panel.index.intersection(
            dmi.index).intersection(eps.index)
        if len(common_dates) < 60:
            return pd.DataFrame()

        current_position = 1.0
        gate_stats: list[dict] = []

        weights_list = []
        for i, dt in enumerate(common_dates):
            if i % rebal != 0:
                continue

            # 0. Regime gate — skip rebal if market is in panic
            if use_gate:
                date_pos = close_panel.index.get_loc(dt)
                is_safe, gate_info = self._check_market_gate(
                    close_panel, int(date_pos),
                    breadth_threshold=gate_breadth,
                    vol_spike_multiple=gate_vol,
                    breadth_window=self.GATE_BREADTH_WINDOW,
                    vol_window=self.GATE_VOL_SPIKE_WINDOW,
                )
                gate_stats.append({"date": dt, "is_safe": is_safe, **gate_info})
                if not is_safe:
                    row = pd.Series(0.0, index=close_panel.columns, name=dt)
                    weights_list.append(row)
                    continue

            # 1. Compute composite_3f and pick bottom-N industries
            if crowd is not None and pros is not None and dt in mom60.index:
                row_mom = mom60.loc[dt].dropna()
                if not row_mom.empty:
                    composite = _zscore(row_mom)
                    if crowd is not None and dt in crowd.index:
                        row_crowd = crowd.loc[dt].dropna()
                        composite = composite.sub(
                            _zscore(row_crowd), fill_value=0)
                    if pros is not None and dt in pros.index:
                        row_pros = pros.loc[dt].dropna()
                        composite = composite.add(
                            0.5 * _zscore(row_pros), fill_value=0)

                    bottom_n = composite.nsmallest(n_ind).index.tolist()
                else:
                    bottom_n = []
            else:
                bottom_n = []

            if not bottom_n:
                continue

            # 2. Within each selected industry, rank by w_eps*EPS + (1-w_eps)*DMI
            dmi_row = dmi.loc[dt].dropna()
            eps_row = eps.loc[dt].dropna()
            common_symbols = dmi_row.index.intersection(eps_row.index)
            if len(common_symbols) < top_k:
                continue

            dmi_rank = dmi_row.loc[common_symbols].rank(pct=True)
            eps_rank = eps_row.loc[common_symbols].rank(pct=True)
            score = w_eps * eps_rank + (1 - w_eps) * dmi_rank
            top_symbols = score.nlargest(top_k * n_ind).index.tolist()
            weight = 1.0 / len(top_symbols)
            raw_weights = pd.Series(weight, index=top_symbols)

            # 3. Apply risk overlay (optional)
            if use_risk and any(risk_layers) and stock_to_l1:
                from analysis_v2.backtesting.risk_drawdown import (
                    RiskParams, risk_overlay,
                )
                rp = RiskParams(
                    max_drawdown_exit=self.MAX_DRAWDOWN_EXIT,
                    drawdown_reduce_50=self.DRAWDOWN_REDUCE_50,
                    volatility_target=self.VOLATILITY_TARGET,
                    max_sector_exposure=self.MAX_SECTOR_EXPOSURE,
                )
                adj_weights, current_position = risk_overlay(
                    weights=raw_weights,
                    nav_series=pd.Series([1.0]),
                    daily_returns=pd.Series(dtype=float),
                    symbol_to_sector=stock_to_l1,
                    params=rp,
                    current_position=current_position,
                    layers=risk_layers,
                )
                if current_position < 0.001:
                    continue
                row = adj_weights.clip(lower=0.0)
            else:
                row = raw_weights

            row.name = dt
            weights_list.append(row)

        if not weights_list:
            return pd.DataFrame()

        weights = pd.DataFrame(weights_list)
        weights = weights.reindex(columns=close_panel.columns, fill_value=0.0)
        if use_gate:
            weights.attrs["gate_stats"] = gate_stats
        return weights.astype(float)


# ── Helper ─────────────────────────────────────────────────────────────

def _zscore(series: pd.Series) -> pd.Series:
    """Cross-sectional z-score."""
    mu = series.mean()
    sigma = series.std(ddof=0)
    if sigma < 1e-10:
        return pd.Series(0.0, index=series.index)
    return (series - mu) / sigma


__all__ = ["IndustryRotationV1"]
