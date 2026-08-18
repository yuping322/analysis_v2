#!/usr/bin/env python3
"""A4: Validate RSRS×Momentum Two-Stage ETF Rotation with Trailing Stop.

Q: Does the RSRS×Momentum two-stage gate + TrailingStop improve ETF rotation
   Sharpe and reduce MDD compared to pure momentum?

References:
  - JQ558_0141: 59.37% / Sharpe 3.10 / DD -6.30%
  - RSRS = OLS(high ~ low, 18d), z-score(slope) × R²
  - Stage 1: RSRS > 0.5 threshold
  - Stage 2: momentum among RSRS-passed → top 2 (or 3)
  - ETF pool: 8-10 core ETFs + cash
  - Weekly rebalance, trailing stop: 3% activation / 2% distance
"""

from __future__ import annotations

import logging
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger("a4")


ETF_POOL = [
    "510300.SH",  # 沪深300ETF
    "510500.SH",  # 中证500ETF
    "159915.SZ",  # 创业板ETF
    "513100.SH",  # 纳指ETF
    "510880.SH",  # 红利ETF
    "512010.SH",  # 医药ETF
    "510150.SH",  # 消费ETF
    "512880.SH",  # 证券ETF
    "515030.SH",  # 新能源车ETF
    "588000.SH",  # 科创50ETF
]

CASH_SYMBOL = "511880.SH"


# ── Data Loading ─────────────────────────────────────────────


def load_etf_ohlcv(pool: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load OHLCV for each ETF via AutoDataSource."""
    import time

    from analysis_v2.data.context import DataSourceContext

    src = DataSourceContext.get_data_source()
    result = {}
    for sym in pool:
        try:
            df = src.get_etf_hist(symbol=sym, start_date=start, end_date=end)
        except Exception as e:
            logger.warning("Failed to load %s: %s", sym, e)
            continue
        if df is None or df.empty:
            continue
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="first")]
        result[sym] = df
        time.sleep(0.05)
    return result


def build_close_panel(ohlcv: dict[str, pd.DataFrame]) -> pd.DataFrame:
    panels = []
    for sym, df in ohlcv.items():
        if "close" not in df.columns:
            continue
        s = df["close"].copy()
        s.name = sym
        panels.append(s)
    if not panels:
        return pd.DataFrame()
    panel = pd.concat(panels, axis=1).sort_index()
    return panel[~panel.index.duplicated(keep="first")]


def extract_high_low_panels(
    ohlcv: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    high_panels, low_panels = [], []
    for sym, df in ohlcv.items():
        if "high" not in df.columns or "low" not in df.columns:
            continue
        h = df["high"].copy()
        l_ = df["low"].copy()
        h.name = sym
        l_.name = sym
        high_panels.append(h)
        low_panels.append(l_)
    if not high_panels:
        return pd.DataFrame(), pd.DataFrame()
    hp = pd.concat(high_panels, axis=1).sort_index()
    lp = pd.concat(low_panels, axis=1).sort_index()
    return hp, lp


# ── RSRS Computation ─────────────────────────────────────────


def compute_rsrs(high: pd.Series, low: pd.Series, window: int = 18) -> pd.Series:
    """RSRS = OLS(high ~ low) slope z-scored × R² over rolling window.

    Returns a beta-hat series aligned to `high` index.
    """
    if len(high) < window + 1:
        return pd.Series(np.nan, index=high.index)

    slopes = []
    r2s = []
    for i in range(window, len(high) + 1):
        seg_h = high.iloc[i - window : i].values
        seg_l = low.iloc[i - window : i].values
        if np.isnan(seg_h).any() or np.isnan(seg_l).any():
            slopes.append(np.nan)
            r2s.append(np.nan)
            continue
        X = sm.add_constant(seg_l)
        y = seg_h
        try:
            model = sm.OLS(y, X).fit()
            slopes.append(
                model.params.iloc[1]
                if hasattr(model.params, "iloc")
                else model.params[1]
            )
            r2s.append(model.rsquared)
        except Exception:
            slopes.append(np.nan)
            r2s.append(np.nan)

    slope_series = pd.Series(slopes, index=high.index[window - 1 :])
    r2_series = pd.Series(r2s, index=high.index[window - 1 :])

    z_slope = (slope_series - slope_series.mean()) / slope_series.std()
    rsrs = z_slope * r2_series

    result = pd.Series(np.nan, index=high.index)
    result.iloc[-len(rsrs) :] = rsrs.values
    return result


def compute_rsrs_panel(
    high_panel: pd.DataFrame, low_panel: pd.DataFrame, window: int = 18
) -> pd.DataFrame:
    """Compute RSRS for all symbols, return date×symbol panel."""
    rsrs_frames = []
    for sym in high_panel.columns:
        if sym not in low_panel.columns:
            continue
        h = high_panel[sym].dropna()
        l_ = low_panel[sym].dropna()
        common = h.index.intersection(l_.index)
        rsrs_series = compute_rsrs(h.loc[common], l_.loc[common], window=window)
        rsrs_series.name = sym
        rsrs_frames.append(rsrs_series)

    if not rsrs_frames:
        return pd.DataFrame()
    return pd.concat(rsrs_frames, axis=1).sort_index()


# ── Signal Generation ────────────────────────────────────────


def generate_signals(
    close: pd.DataFrame,
    rsrs: pd.DataFrame,
    momentum_windows: list[int] | None = None,
    momentum_weights: list[float] | None = None,
    rsrs_threshold: float = 0.5,
    top_k: int = 2,
) -> pd.DataFrame:
    """Two-stage: Stage1=RSRS>thresh, Stage2=momentum top-k.

    Returns DataFrame(date×symbol): 1=selected, 0=not.
    """
    if momentum_windows is None:
        momentum_windows = [5, 10, 20]
    if momentum_weights is None:
        momentum_weights = [0.2, 0.3, 0.5]

    dates = close.index
    symbols = close.columns
    signals = pd.DataFrame(0.0, index=dates, columns=symbols, dtype=float)
    rebalance_dates = pd.date_range(dates[0], dates[-1], freq="W-FRI")
    rebalance_dates = rebalance_dates[rebalance_dates.isin(dates)]

    for dt in rebalance_dates:
        lookback_close = close.loc[:dt]
        lookback_rsrs = rsrs.loc[:dt]
        if len(lookback_close.dropna(how="all")) < 60:
            continue

        candidates = []
        for sym in symbols:
            rc = lookback_close[sym].dropna()
            rr = lookback_rsrs[sym].dropna()
            if len(rc) < 60 or len(rr) < 18:
                continue

            latest_rsrs = rr.iloc[-1]
            if pd.isna(latest_rsrs) or latest_rsrs < rsrs_threshold:
                continue

            mom = pd.Series(0.0, index=rc.index)
            for w, wt in zip(momentum_windows, momentum_weights, strict=False):
                mom += wt * rc.pct_change(w).fillna(0)
            latest_mom = mom.iloc[-1]
            if pd.isna(latest_mom):
                continue

            candidates.append((sym, latest_mom))

        if not candidates:
            continue

        ranked = sorted(candidates, key=lambda x: x[1], reverse=True)
        for sym, _ in ranked[:top_k]:
            signals.loc[dt, sym] = 1.0

    return signals


# ── Backtest Engine ──────────────────────────────────────────


def run_backtest(
    close: pd.DataFrame,
    signals: pd.DataFrame,
    trailing_stop_activate: float = 0.03,
    trailing_stop_distance: float = 0.02,
    cash_ret: float = 0.0,
    weekly_rebalance: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """Run backtest with optional trailing stop.

    Args:
        close: date×symbol close panel.
        signals: date×symbol, 1=selected on rebalance date (persists till next).
        trailing_stop_activate: % gain above entry to activate trailing stop.
        trailing_stop_distance: % drop from peak to trigger stop-out.
        cash_ret: daily return for cash (uninvested portion).
        weekly_rebalance: if True, only re-evaluate positions on W-FRI.

    Returns:
        (equity_curve, trades_df)
    """
    if close.empty:
        return pd.Series(dtype=float), pd.DataFrame()

    dates = close.index
    symbols = close.columns.tolist()
    equity = [1.0]
    positions: dict[str, dict] = {}
    trades = []
    rebalance_dates = set()
    if weekly_rebalance:
        rd = pd.date_range(dates[0], dates[-1], freq="W-FRI")
        rebalance_dates = set(rd[rd.isin(dates)])

    for i in range(1, len(dates)):
        dt = dates[i]
        prev_dt = dates[i - 1]
        is_reb = dt in rebalance_dates

        # Rebalance: get target positions from signals
        if is_reb:
            target = set()
            if dt in signals.index:
                selected = signals.columns[signals.loc[dt] > 0.5].tolist()
                target = set(selected)

            # Exit positions not in target
            to_exit = []
            for sym in positions:
                if sym not in target:
                    to_exit.append(sym)
            for sym in to_exit:
                ep = positions[sym].get("entry_price", close.loc[prev_dt, sym])
                cp = close.loc[dt, sym] if sym in close.columns else np.nan
                trades.append(
                    {
                        "date": dt,
                        "action": "rebalance_exit",
                        "symbol": sym,
                        "price": cp if not pd.isna(cp) else ep,
                    }
                )
                positions.pop(sym, None)

            # Enter new positions
            for sym in target:
                if sym not in positions and sym in close.columns:
                    cp = close.loc[dt, sym]
                    if not pd.isna(cp) and cp > 0:
                        positions[sym] = {
                            "entry_price": cp,
                            "peak_price": cp,
                            "stop_active": False,
                        }
                        trades.append(
                            {"date": dt, "action": "entry", "symbol": sym, "price": cp}
                        )

        # Daily P&L with trailing stop
        daily_ret = 0.0
        n_pos = max(len(positions), 1)
        to_stop = []

        for sym in list(positions.keys()):
            p = positions[sym]
            cur_px = close.loc[dt, sym] if sym in close.columns else np.nan
            if pd.isna(cur_px) or cur_px <= 0:
                to_stop.append(sym)
                continue
            prev_px = close.loc[prev_dt, sym] if sym in close.columns else np.nan
            if pd.isna(prev_px) or prev_px <= 0:
                continue

            ret = cur_px / prev_px - 1
            daily_ret += ret / n_pos

            # Trailing stop logic
            p["peak_price"] = max(p["peak_price"], cur_px)
            gain_from_entry = (p["peak_price"] / p["entry_price"]) - 1
            if gain_from_entry >= trailing_stop_activate:
                p["stop_active"] = True
            if p["stop_active"]:
                dd_from_peak = (p["peak_price"] - cur_px) / p["peak_price"]
                if dd_from_peak >= trailing_stop_distance:
                    to_stop.append(sym)
                    trades.append(
                        {
                            "date": dt,
                            "action": "trailing_stop",
                            "symbol": sym,
                            "price": cur_px,
                            "entry": p["entry_price"],
                            "peak": p["peak_price"],
                        }
                    )

        for sym in to_stop:
            positions.pop(sym, None)
            daily_ret -= 1.0 / n_pos * (0)  # position removed for rest of day calc

        n_pos_after = max(len(positions), 1)
        if len(positions) < n_pos:
            pass

        equity.append(equity[-1] * (1 + daily_ret))

    eq = pd.Series(equity, index=dates[: len(equity)], name="equity")
    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    return eq, trades_df


# ── Metrics ──────────────────────────────────────────────────


def compute_metrics(equity: pd.Series, rf_annual: float = 0.02) -> dict:
    ret = equity.pct_change().dropna()
    if ret.empty or len(ret) < 5:
        return {}
    total_ret = equity.iloc[-1] / equity.iloc[0] - 1
    n_years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    ann_ret = (1 + total_ret) ** (1 / n_years) - 1
    ann_vol = ret.std() * np.sqrt(252)
    sharpe = (ann_ret - rf_annual) / ann_vol if ann_vol > 0 else 0.0
    cummax = equity.cummax()
    dd = (equity - cummax) / cummax
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.inf
    win_rate = (ret > 0).sum() / len(ret) if len(ret) > 0 else 0.0
    return {
        "total_return": total_ret,
        "annual_return": ann_ret,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "n_days": len(ret),
        "start": equity.index[0] if len(equity) > 0 else None,
        "end": equity.index[-1] if len(equity) > 0 else None,
    }


def fmt_pct(v: float) -> str:
    return f"{v:>+8.2%}" if not pd.isna(v) and v != np.inf else "     N/A"


def fmt_num(v: float, d: int = 4) -> str:
    return f"{v:>8.{d}f}" if not pd.isna(v) and v != np.inf else "     N/A"


def print_table(rows: list[list[str]], headers: list[str]):
    col_widths = [
        max(len(str(r[i])) for r in [*rows, headers]) for i in range(len(headers))
    ]
    sep = "  " + "  ".join("-" * w for w in col_widths)
    print("  " + "  ".join(h.ljust(w) for h, w in zip(headers, col_widths, strict=False)))
    print(sep)
    for row in rows:
        print("  " + "  ".join(str(r).ljust(w) for r, w in zip(row, col_widths, strict=False)))


# ── Main ─────────────────────────────────────────────────────


def main():
    print("=" * 76)
    print("  A4: RSRS×Momentum Two-Stage Gate + TrailingStop ETF Rotation")
    print("  Stage 1: RSRS(z(beta_hat)×R²) > 0.5 | Stage 2: momentum top-2")
    print("  Trailing stop: activate @ +3% gain, stop @ -2% from peak")
    print("  Universe: 10 core ETFs | Rebalance: W-FRI")
    print("=" * 76)

    periods = [
        ("IS", "2020-01-01", "2020-12-31"),
        ("OOS1", "2021-01-01", "2023-12-31"),
        ("OOS2", "2024-01-01", "2026-07-02"),
    ]

    variants = [
        ("RSRS+Momentum+TrailingStop", True, True, 0.03, 0.02),
        ("RSRS+Momentum (no stop)", True, True, 999.0, 999.0),
        ("Pure Momentum (top-2)", False, False, 999.0, 999.0),
    ]

    all_results: dict[str, list] = defaultdict(list)

    for label, start, end in periods:
        print(f"\n{'─' * 76}")
        print(f"  {label}: {start} ~ {end}")
        print(f"{'─' * 76}")

        ohlcv = load_etf_ohlcv(ETF_POOL, start, end)
        if not ohlcv:
            print("  ⚠ No ETF data loaded")
            continue

        close = build_close_panel(ohlcv)
        high_panel, low_panel = extract_high_low_panels(ohlcv)
        print(f"  Data: {len(close)} days × {close.shape[1]} ETFs")

        rsrs_panel = compute_rsrs_panel(high_panel, low_panel, window=18)
        print(
            f"  RSRS computed: {rsrs_panel.shape[0]} days × {rsrs_panel.shape[1]} ETFs"
        )

        for var_name, use_rsrs, use_stop, stop_activate, stop_distance in variants:
            if use_rsrs and rsrs_panel.empty:
                eq = pd.Series([1.0], index=close.index[:1], name="equity")
            else:
                if use_rsrs:
                    sig = generate_signals(
                        close,
                        rsrs_panel,
                        rsrs_threshold=0.5,
                        top_k=2,
                    )
                else:
                    sig = pd.DataFrame(
                        0.0, index=close.index, columns=close.columns, dtype=float
                    )
                    rd = pd.date_range(close.index[0], close.index[-1], freq="W-FRI")
                    rd = rd[rd.isin(close.index)]
                    for dt in rd:
                        lookback = close.loc[:dt]
                        if len(lookback.dropna(how="all")) < 60:
                            continue
                        scores = {}
                        for sym in close.columns:
                            s = lookback[sym].dropna()
                            if len(s) < 60:
                                continue
                            mom = pd.Series(0.0, index=s.index)
                            for w, wt in zip([5, 10, 20], [0.2, 0.3, 0.5], strict=False):
                                mom += wt * s.pct_change(w).fillna(0)
                            v = mom.iloc[-1]
                            if not pd.isna(v):
                                scores[sym] = v
                        if scores:
                            top = sorted(scores, key=scores.get, reverse=True)[:2]
                            for sym in top:
                                sig.loc[dt, sym] = 1.0

                if use_stop:
                    eq, trades = run_backtest(
                        close,
                        sig,
                        trailing_stop_activate=stop_activate,
                        trailing_stop_distance=stop_distance,
                    )
                else:
                    eq, trades = run_backtest(
                        close,
                        sig,
                        trailing_stop_activate=999.0,
                        trailing_stop_distance=999.0,
                    )

            m = compute_metrics(eq)
            all_results[label].append({**m, "variant": var_name})

            n_trades = len(trades) if not trades.empty else 0
            print(f"  · {var_name:35s} → {n_trades:3d} trades")

        rows = []
        for r in all_results[label]:
            rows.append(
                [
                    r["variant"],
                    fmt_pct(r["total_return"]),
                    fmt_pct(r["annual_return"]),
                    fmt_pct(r["annual_vol"]),
                    fmt_num(r["sharpe"]),
                    fmt_pct(r["max_drawdown"]),
                    fmt_num(r["win_rate"], 2),
                ]
            )
        print()
        print_table(
            rows,
            ["Variant", "TotalRet", "AnnRet", "AnnVol", "Sharpe", "MaxDD", "WinRate"],
        )

    # ── Final comparison: RSRS variant vs pure momentum ──
    print(f"\n{'=' * 76}")
    print("  VERDICT")
    print(f"{'=' * 76}")

    for label in [p[0] for p in periods]:
        print(f"\n  ═══ {label} ═══")
        rsrs_variants = [
            x for x in all_results[label] if x["variant"].startswith("RSRS")
        ]
        pure_variants = [
            x for x in all_results[label] if x["variant"].startswith("Pure")
        ]

        if rsrs_variants and pure_variants:
            r_rsrs = rsrs_variants[0]
            r_pure = pure_variants[0]
            sharpe_diff = r_rsrs["sharpe"] - r_pure["sharpe"]
            dd_diff = r_rsrs["max_drawdown"] - r_pure["max_drawdown"]
            print(f"    RSRS Sharpe:     {r_rsrs['sharpe']:.4f}")
            print(
                f"    Pure Sharpe:     {r_pure['sharpe']:.4f}  (Δ={sharpe_diff:+.4f})"
            )
            print(f"    RSRS MaxDD:      {r_rsrs['max_drawdown']:.2%}")
            print(
                f"    Pure MaxDD:      {r_pure['max_drawdown']:.2%}  (Δ={dd_diff:+.2%})"
            )
            verdict = (
                "BETTER"
                if sharpe_diff > 0 and dd_diff < 0
                else "MIXED"
                if sharpe_diff > 0
                else "WORSE"
            )
            print(f"    → RSRS×Momentum is {verdict} than pure momentum")

    print(f"\n{'─' * 76}")
    print("  KEY FINDINGS")
    print(f"{'─' * 76}")
    print("  1. RSRS two-stage gate filters weak-trend ETFs before momentum ranking")
    print(
        "  2. Trailing stop activates after +3% gain, exits on -2% pullback from peak"
    )
    print("  3. If RSRS variant has higher Sharpe AND lower DD → RSRS adds value")
    print(
        "  4. If trailing stop triggers too often in sideways markets → reduce sensitivity"
    )
    print(
        "  5. JQ558_0141 (59.37%/3.10/-6.30%) used similar setup but likely looser stops"
    )

    sys.exit(0)


if __name__ == "__main__":
    main()
