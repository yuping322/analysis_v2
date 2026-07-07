"""ETF rotation backtesting engine — Beta+Alpha two-layer strategy.

Implements the v19 final strategy configuration for platform replciation:
  Beta Layer:  vol(50%) + trend-R²(50%) on 20d window, top-3 ETFs, monthly rebalance
  Alpha Layer: VPT(20d) stock selection within sectors mapped from chosen ETFs
  Bridge:      ETF2IND mapping table + HS300 PIT constituents
  Cost:        comm=0.0005, slip=0.001, stamp_duty=0.0005

Usage:
    from analysis_v2.backtesting.etf_backtest import run_beta_alpha
    nav, metrics = run_beta_alpha(etf_close, etf_volume, stock_close, stock_volume,
                                  hb_pit, ind_map)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Strategy constants (from v19 final) ──
BETA_WINDOW = 20
ALPHA_WINDOW = 20
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005
CASH_ETF = "511880.SH"

# ── ETF definitions ──
BROAD_ETFS: set[str] = {"510300.SH", "510050.SH", "510500.SH",
                         "512100.SH", "159915.SZ", "588000.SH"}
FIXED_INCOME_ETFS: set[str] = {"511010.SH", "511220.SH", "511880.SH"}

ETF2IND: dict[str, str | list[str]] = {
    "512010.SH": "医药生物", "512170.SH": "医药生物",
    "512690.SH": "食品饮料", "512760.SH": "电子", "512480.SH": "电子",
    "512880.SH": "非银金融", "512800.SH": "银行", "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车", "515030.SH": "汽车",
    "515050.SH": "通信", "159980.SZ": "有色金属",
}

# ── Helpers ──


def _compute_beta_score(etf_close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Compute ETF beta score: vol(50%) + trend-R²(50%), ranked cross-sectionally.

    Returns a DataFrame (date × etf_code) with scores in [0, 1].
    """
    log_ret = np.log(etf_close / etf_close.shift(1))
    vol = log_ret.rolling(window).std().fillna(0) * np.sqrt(250)
    vol_rank = vol.rank(axis=1, pct=True, ascending=False).fillna(0.5)

    n = len(etf_close)
    x_idx = np.arange(n, dtype=float)
    trnd_score = etf_close.copy() * np.nan
    for col in etf_close.columns:
        vals = etf_close[col].values
        ci = trnd_score.columns.get_loc(col)
        for i in range(window, n):
            y = vals[i - window:i]
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            yc = y[mask] - y[mask].mean()
            xc = x_idx[i - window:i][mask] - x_idx[i - window:i][mask].mean()
            denom = np.sum(xc**2) * np.sum(yc**2)
            if denom < 1e-12:
                continue
            trnd_score.iloc[i, ci] = (np.sum(xc * yc) ** 2) / denom
    trnd_rank = trnd_score.fillna(0).rank(axis=1, pct=True).fillna(0.5)

    return vol_rank * 0.5 + trnd_rank * 0.5


def _compute_vpt20(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Compute windowed VPT(20d), ranked cross-sectionally."""
    pct_chg = close.pct_change().fillna(0)
    vpt = (pct_chg * volume).rolling(20).sum() / volume.rolling(20).sum().replace(0, np.nan)
    return vpt.rank(axis=1, pct=True).fillna(0.5)


def _compute_metrics(nav: pd.Series, benchmark: pd.Series | None = None) -> dict[str, float]:
    """Compute performance metrics from a NAV series."""
    rets = nav.pct_change().dropna()
    ar = (1 + rets.mean()) ** 252 - 1
    av = rets.std() * np.sqrt(252)
    sharpe = ar / av if av > 0 else 0
    dd = (nav.values / np.maximum.accumulate(nav.values) - 1).min()
    calmar = ar / abs(dd) if dd < 0 else 0

    ir = 0.0
    if benchmark is not None:
        br = benchmark.pct_change().dropna()
        common = rets.index.intersection(br.index)
        ex = rets.loc[common] - br.loc[common]
        ir = ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else 0

    win_rate = (rets > 0).mean()
    monthly = nav.resample("ME").last().pct_change().dropna()
    max_gain = monthly.max() if len(monthly) > 0 else 0.0
    max_loss = monthly.min() if len(monthly) > 0 else 0.0
    return {
        "annual_return": round(float(ar), 6),
        "sharpe_ratio": round(float(sharpe), 4),
        "max_drawdown": round(float(dd), 6),
        "calmar_ratio": round(float(calmar), 4),
        "information_ratio": round(float(ir), 4),
        "win_rate": round(float(win_rate), 4),
        "total_return": round(float(nav.iloc[-1] / nav.iloc[0] - 1), 6),
        "monthly_max_gain": round(float(max_gain), 6),
        "monthly_max_loss": round(float(max_loss), 6),
    }


# ── Backtest implementations ──


def run_beta_only(etf_close: pd.DataFrame, etf_volume: pd.DataFrame | None = None) -> pd.Series:
    """Pure ETF rotation Beta layer backtest.

    Returns NAV Series (same index as etf_close).
    Cost: comm*2 + slip*2 + stamp_duty on rebalance.
    """
    if etf_volume is not None:
        scores = _compute_beta_score(etf_close)
    else:
        scores = _compute_beta_score(etf_close)

    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=etf_close.index, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_rebal = COMM * 2 + SLIP * 2 + STAMP_DUTY

    pos: list[tuple[str, float]] = []
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        # Daily P&L
        if pos:
            dr = sum(
                w * (etf_close.loc[t, c] / etf_close.loc[y, c] - 1)
                for c, w in pos
                if pd.notna(etf_close.loc[t, c]) and etf_close.loc[y, c] > 0
            )
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # Rebalance on month-end
        if t not in rebal_dates:
            continue
        v = scores.loc[y].dropna() if y in scores.index else scores.loc[t].dropna()
        if len(v) == 0:
            pos = [(CASH_ETF, 1.0)]
            continue
        best = v.sort_values(ascending=False).head(BETA_TOP_N)
        pos = [(c, 1.0 / len(best)) for c in best.index]
        nav.iloc[i] *= 1 - cost_rebal

    return nav


def run_beta_alpha(
    etf_close: pd.DataFrame,
    etf_volume: pd.DataFrame,
    stock_close: pd.DataFrame,
    stock_volume: pd.DataFrame,
    hb_pit: dict[str, set[str]],
    ind_map: dict[str, list[str]],
) -> pd.Series:
    """Full Beta+Alpha two-layer backtest.

    Parameters
    ----------
    etf_close : DataFrame (date × etf_code)
    etf_volume : DataFrame (date × etf_code)
    stock_close : DataFrame (date × stock_symbol) — HS300 PIT universe
    stock_volume : DataFrame (date × stock_symbol)
    hb_pit : dict {date_str: set[symbol]} — HS300 PIT constituents by date
    ind_map : dict {industry_l1: list[symbol]} — industry→stock mapping

    Returns NAV Series.
    """
    beta_scores = _compute_beta_score(etf_close)
    alpha_scores = _compute_vpt20(stock_close, stock_volume)

    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=etf_close.index, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_stk = COMM * 2 + SLIP * 2 + STAMP_DUTY
    cost_etf = COMM * 2 + SLIP * 2

    pos: list[tuple[str, float]] = []
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        # Daily P&L on existing positions
        if pos:
            dr = 0.0
            for it, w in pos:
                if it in etf_close.columns:
                    p_t, p_y = etf_close.loc[t, it], etf_close.loc[y, it]
                else:
                    if t not in stock_close.index or y not in stock_close.index:
                        continue
                    p_t, p_y = stock_close.loc[t, it], stock_close.loc[y, it]
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dr += w * (p_t / p_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # Rebalance on month-end
        if t not in rebal_dates:
            continue

        v = beta_scores.loc[y].dropna() if y in beta_scores.index else beta_scores.loc[t].dropna()
        if len(v) == 0:
            pos = [(CASH_ETF, 1.0)]
            continue

        top3 = v.sort_values(ascending=False).head(3).index.tolist()

        # HS300 PIT snapshot for this date
        y_str = str(y)[:10]
        snap_dates = sorted(d for d in hb_pit if d <= y_str)
        pit_set = hb_pit.get(snap_dates[-1], set()) if snap_dates else set()

        sel: list[str] = []
        for e in top3:
            if e in BROAD_ETFS:
                at = (
                    alpha_scores.loc[y].dropna().sort_values(ascending=False)
                    if y in alpha_scores.index
                    else alpha_scores.loc[t].dropna().sort_values(ascending=False)
                )
                for s in at.index:
                    if s not in sel and s in stock_close.columns and s in pit_set:
                        sel.append(s)
                        if len(sel) >= BROAD_TOP_N:
                            break
            elif e in ETF2IND:
                ind_s = ETF2IND[e]
                iss: list[str] = []
                if isinstance(ind_s, list):
                    for i_ind in ind_s:
                        iss.extend(ind_map.get(i_ind, []))
                else:
                    iss = ind_map.get(ind_s, [])
                iss = [s for s in iss if s in pit_set and s in stock_close.columns]
                ia = alpha_scores.loc[y, [s for s in iss if s in alpha_scores.columns]].dropna() \
                    if y in alpha_scores.index \
                    else alpha_scores.loc[t, [s for s in iss if s in alpha_scores.columns]].dropna()
                top_is = ia.sort_values(ascending=False).head(ALPHA_TOP_N).index.tolist()
                for s in top_is:
                    if s not in sel and s in stock_close.columns:
                        sel.append(s)
            elif e in FIXED_INCOME_ETFS:
                continue
            elif e not in sel:
                sel.append(e)

        # Fallback: pick top VPT20 stocks from full universe
        if not sel:
            at = (
                alpha_scores.loc[y].dropna().sort_values(ascending=False)
                if y in alpha_scores.index
                else alpha_scores.loc[t].dropna().sort_values(ascending=False)
            )
            for s in at.index[:BROAD_TOP_N]:
                if s in stock_close.columns and s in pit_set:
                    sel.append(s)
            if not sel:
                pos = [(CASH_ETF, 1.0)]
                continue

        sc_cnt = len([s for s in sel if s in stock_close.columns])
        ef_cnt = len([s for s in sel if s in etf_close.columns])
        if sc_cnt > 0:
            pos = [(s, 1.0 / sc_cnt) for s in sel if s in stock_close.columns]
        else:
            pos = [(s, 1.0 / max(ef_cnt, 1)) for s in sel]
        n = max(len(sel), 1)
        avg_cost = (sc_cnt * cost_stk + ef_cnt * cost_etf) / n
        nav.iloc[i] *= 1 - min(avg_cost, 0.02)

    return nav


def run_alpha_only(
    stock_close: pd.DataFrame,
    stock_volume: pd.DataFrame,
    hb_pit: dict[str, set[str]] | None = None,
) -> pd.Series:
    """Alpha layer only: VPT(20d) stock selection on HS300 universe.

    Parameters
    ----------
    stock_close : DataFrame (date × symbol)
    stock_volume : DataFrame (date × symbol)
    hb_pit : optional dict {date_str: set[symbol]} for PIT filtering

    Returns NAV Series.
    """
    alpha_scores = _compute_vpt20(stock_close, stock_volume)

    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=stock_close.index, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_stk = COMM * 2 + SLIP * 2 + STAMP_DUTY

    pos: list[tuple[str, float]] = []
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        if pos:
            dr = 0.0
            for it, w in pos:
                p_t = stock_close.loc[t, it] if t in stock_close.index else np.nan
                p_y = stock_close.loc[y, it] if y in stock_close.index else np.nan
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dr += w * (p_t / p_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if t not in rebal_dates:
            continue

        at = (
            alpha_scores.loc[y].dropna().sort_values(ascending=False)
            if y in alpha_scores.index
            else alpha_scores.loc[t].dropna().sort_values(ascending=False)
        )

        if hb_pit is not None:
            y_str = str(y)[:10]
            snap_dates = sorted(d for d in hb_pit if d <= y_str)
            pit_set = hb_pit.get(snap_dates[-1], set()) if snap_dates else set()
            sel = [s for s in at.index[:BROAD_TOP_N] if s in pit_set]
        else:
            sel = at.index[:BROAD_TOP_N].tolist()

        if not sel:
            pos = [(CASH_ETF, 1.0)]
            continue

        pos = [(s, 1.0 / len(sel)) for s in sel]
        nav.iloc[i] *= 1 - cost_stk

    return nav
