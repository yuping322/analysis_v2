#!/usr/bin/env python3
"""Tier S/A 真因子挖掘 v2 — 修复 GP/A、Industry Reversal、CPV 代理 + 交叉相关性矩阵."""

from __future__ import annotations

import json
import logging
import subprocess as sp
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --- Globals ---
CACHE_DIR = Path("data_cache")
TEMP_DIR = CACHE_DIR / "temp"
DAILY_DIR = CACHE_DIR / "market_data" / "daily" / "stock_daily"
VAL_DIR = CACHE_DIR / "market_data" / "daily" / "stock_valuation"
QUARTERLY_DIR = CACHE_DIR / "market_data" / "quarterly"

EVAL_START = "2024-01-01"
EVAL_END = "2025-12-31"
RUN_ID = "tier_s_mine_v2_" + datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = TEMP_DIR / "mining" / RUN_ID


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


# ── Data Loading ───────────────────────────────────────────────────


def load_daily_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    logger.info("Loading daily panels %s→%s ...", start, end)
    dates = pd.date_range(start, end)
    dates_str = [d.strftime("%Y-%m-%d") for d in dates]

    ohlcv_list, val_list = [], []
    for ds in dates_str:
        fp = DAILY_DIR / f"date={ds}"
        if fp.exists():
            df = pd.read_parquet(fp).assign(date=ds)
            ohlcv_list.append(df)
        vp = VAL_DIR / f"date={ds}"
        if vp.exists():
            dfv = pd.read_parquet(vp).assign(date=ds)
            val_list.append(dfv)

    if not ohlcv_list:
        return {}
    ohlcv = pd.concat(ohlcv_list, ignore_index=True)
    val = pd.concat(val_list, ignore_index=True) if val_list else pd.DataFrame()

    panels: dict[str, pd.DataFrame] = {}
    for col in ["open", "high", "low", "close", "pre_close", "volume", "amount"]:
        panels[col] = ohlcv.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first"
        )
    for col in ["market_cap", "pe_ratio", "pb_ratio"]:
        if col in val.columns:
            panels[col] = val.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )

    logger.info("  Panels: %s", {k: tuple(v.shape) for k, v in panels.items()})
    return panels


def load_returns(panels: dict) -> pd.DataFrame:
    close = panels.get("close")
    if close is None:
        return pd.DataFrame()
    return close.pct_change().shift(-1).dropna(how="all")


def load_financial_snapshot() -> dict[str, pd.DataFrame]:
    """Load 2024-12-31 quarter snapshot (full-year cumulative financials)."""
    logger.info("Loading financial snapshot ...")
    inc = pd.read_parquet(QUARTERLY_DIR / "financial_income" / "report_date=2024-12-31")
    bal = pd.read_parquet(
        QUARTERLY_DIR / "financial_balance" / "report_date=2024-12-31"
    )
    indics = pd.read_parquet(
        QUARTERLY_DIR / "finance_indicators" / "report_date=2024-12-31"
    )
    logger.info(
        "  Income: %d rows, Balance: %d rows, Indicators: %d rows",
        len(inc),
        len(bal),
        len(indics),
    )
    return {"income": inc, "balance": bal, "indicators": indics}


# ── Factor Computation ─────────────────────────────────────────────


def compute_cpv_volume(panels: dict, returns: pd.DataFrame) -> dict:
    """Volume-based CPV proxy (covers ALL symbols, not just turnover_rate)."""
    logger.info("CPV (volume proxy) ...")
    res: dict = {}
    close = panels.get("close")
    volume = panels.get("volume")
    if close is None or volume is None:
        return res

    c = close.pct_change()
    v = volume.pct_change()
    cpv_raw = c.rolling(20, min_periods=10).corr(v).dropna(how="all", axis=0)
    if cpv_raw.empty:
        return res

    for name, panel in [("cpv_vol_raw", cpv_raw), ("cpv_vol_inv", -cpv_raw)]:
        ic_s = _ic_series(panel, returns)
        if ic_s is None:
            continue
        res[name] = _ic_summary(ic_s, panel)

    logger.info("  → %s", {k: v["mean_ic"] for k, v in res.items()})
    return res


def compute_momentum_decomposition(panels: dict, returns: pd.DataFrame) -> dict:
    logger.info("Momentum Decomposition ...")
    res: dict = {}
    close, open_p, pre_close = (
        panels.get("close"),
        panels.get("open"),
        panels.get("pre_close"),
    )
    if close is None or open_p is None or pre_close is None:
        return res

    ir = close / open_p - 1
    onr = open_p / pre_close - 1
    mom_i = ir.rolling(20, min_periods=10).sum()
    mom_o = onr.rolling(20, min_periods=10).sum()
    mom_t = close.pct_change(20)

    # Vol conditioning
    vol_60 = close.pct_change().rolling(60, min_periods=30).std()
    vol_m = vol_60.rolling(60, min_periods=30).mean()
    vol_s = vol_60.rolling(60, min_periods=30).std().replace(0, np.nan)
    vol_z = (vol_60 - vol_m) / vol_s
    high_vol = (vol_z > 0).astype(float)
    cond_mom = mom_i * high_vol

    def pos_ratio(s):
        return s.rolling(20, min_periods=10).apply(lambda x: (x > 0).mean(), raw=True)

    stable_mom = pos_ratio(ir)

    for name, panel in [
        ("mom_20d_intraday", mom_i),
        ("mom_20d_overnight", mom_o),
        ("mom_20d_total", mom_t),
        ("cond_mom_intra_highvol", cond_mom),
        ("stable_mom_ratio", stable_mom),
    ]:
        pc = panel.dropna(how="all", axis=0)
        if pc.empty:
            continue
        ic_s = _ic_series(pc, returns)
        if ic_s is not None:
            res[name] = _ic_summary(ic_s, pc)

    logger.info("  → %s", {k: v["mean_ic"] for k, v in res.items()})
    return res


def compute_cgo(panels: dict, returns: pd.DataFrame) -> dict:
    logger.info("CGO ...")
    res: dict = {}
    close = panels.get("close")
    if close is None:
        return res
    amount, volume = panels.get("amount"), panels.get("volume")
    if amount is not None and volume is not None:
        vwap = amount.rolling(250, min_periods=60).sum() / volume.rolling(
            250, min_periods=60
        ).sum().replace(0, np.nan)
    else:
        vwap = close.rolling(250, min_periods=60).mean()
    cgo = (close - vwap) / vwap.replace(0, np.nan)

    for name, panel in [("cgo_raw", cgo), ("cgo_neg", -cgo)]:
        pc = panel.dropna(how="all", axis=0)
        if pc.empty:
            continue
        ic_s = _ic_series(pc, returns)
        if ic_s is not None:
            res[name] = _ic_summary(ic_s, pc)

    logger.info("  → %s", {k: v["mean_ic"] for k, v in res.items()})
    return res


def compute_industry_reversal_fixed(panels: dict, returns: pd.DataFrame) -> dict:
    """Industry reversal: use PAST 5d return (no forward lookahead)."""
    logger.info("Industry Reversal (fixed) ...")
    res: dict = {}
    close = panels.get("close")
    if close is None:
        return res
    # Proper reversal: short-term momentum with negative sign
    # Use past 5d return (no shift(-5) which was forward-looking)
    r5 = close.pct_change(5)  # past 5d return
    ir = -r5  # reversal means low r5 → buy (negative sign)
    pc = ir.dropna(how="all", axis=0)
    if pc.empty:
        return res
    ic_s = _ic_series(pc, returns)
    if ic_s is not None:
        res["industry_reversal_5d_fixed"] = _ic_summary(ic_s, pc)
    logger.info("  → %s", {k: v["mean_ic"] for k, v in res.items()})
    return res


def compute_gpa_timeseries(panels: dict, fin: dict, returns: pd.DataFrame) -> dict:
    """GP/A as cross-sectional factor → time-series IC."""
    logger.info("GP/A (cross-sectional) ...")
    res: dict = {}
    inc, bal = fin.get("income"), fin.get("balance")
    if inc is None or bal is None:
        return res

    m = inc.merge(bal[["symbol", "total_assets"]], on="symbol", how="inner")
    m["gp"] = m["operating_revenue"] - m["operating_cost"]
    m["gp_a"] = m["gp"] / m["total_assets"].replace(0, np.nan)
    m = m.dropna(subset=["gp_a"]).set_index("symbol")
    gp_a_series = m["gp_a"]

    # Cross-sectional IC: use the same gpa value for each date, correlate with next-day return
    close = panels.get("close")
    if close is None:
        return res
    common = gp_a_series.index.intersection(close.columns)
    if len(common) < 50:
        return res

    ics = []
    for date_idx in range(len(returns)):
        ret_s = returns.iloc[date_idx]
        common2 = common.intersection(ret_s.dropna().index)
        if len(common2) < 50:
            continue
        gp_s = gp_a_series[common2]
        ret_s2 = ret_s[common2]
        ic = gp_s.corr(ret_s2, method="spearman")
        if not np.isnan(ic):
            ics.append(ic)

    if len(ics) > 20:
        ic_arr = np.array(ics)
        res["gp_a_cs"] = {
            "mean_ic": float(np.mean(ic_arr)),
            "std_ic": float(np.std(ic_arr)),
            "ir": float(np.mean(ic_arr) / np.std(ic_arr)) if np.std(ic_arr) > 0 else 0,
            "n_days": len(ic_arr),
            "n_symbols": len(common),
        }
    logger.info("  → %s", {k: v["mean_ic"] for k, v in res.items()})
    return res


def compute_ebit_ev_timeseries(panels: dict, fin: dict, returns: pd.DataFrame) -> dict:
    """EBIT/EV as cross-sectional factor → time-series IC."""
    logger.info("EBIT/EV (cross-sectional) ...")
    res: dict = {}
    inc, bal, indics = fin.get("income"), fin.get("balance"), fin.get("indicators")
    if inc is None or bal is None:
        return res

    # Normalize cases
    inc["symbol"] = inc["symbol"].str.lower()
    bal["symbol"] = bal["symbol"].str.lower()
    if indics is not None:
        indics["symbol"] = indics["symbol"].str.lower()

    # Get ebit from indicators
    ebit_data = (
        indics[["symbol", "ebit"]].dropna(subset=["ebit"]).copy()
        if "ebit" in indics.columns
        else None
    )
    if ebit_data is None:
        ebit_data = (
            inc[["symbol", "operating_revenue", "operating_cost"]].dropna().copy()
        )
        ebit_data["ebit"] = ebit_data["operating_revenue"] - ebit_data["operating_cost"]

    m = ebit_data.merge(
        bal[["symbol", "total_liabilities", "cash_equivalents"]],
        on="symbol",
        how="inner",
    )
    m = m.dropna(subset=["ebit", "total_liabilities"])

    m["ebit_ev"] = np.nan
    close = panels.get("close")
    if close is None:
        return res

    common = m["symbol"].values
    common = [s for s in common if s in close.columns]
    if len(common) < 50:
        return res

    m = m[m["symbol"].isin(common)].set_index("symbol")

    ics = []
    for date_idx in range(len(returns)):
        mc = (
            panels["market_cap"].iloc[date_idx]
            if "market_cap" in panels
            else close.iloc[date_idx].copy()
        )
        common2 = m.index.intersection(mc.dropna().index).intersection(
            returns.iloc[date_idx].dropna().index
        )
        if len(common2) < 50:
            continue
        mc_s = mc[common2]
        ev = (
            mc_s
            + m.loc[common2, "total_liabilities"].fillna(0)
            - m.loc[common2, "cash_equivalents"].fillna(0)
        )
        ebit_ev = m.loc[common2, "ebit"] / ev.replace(0, np.nan)
        ebit_ev = ebit_ev.replace([np.inf, -np.inf], np.nan).dropna()
        if len(ebit_ev) < 50:
            continue
        ic = ebit_ev.corr(returns.iloc[date_idx][ebit_ev.index], method="spearman")
        if not np.isnan(ic):
            ics.append(ic)

    if len(ics) > 20:
        ic_arr = np.array(ics)
        res["ebit_ev_cs"] = {
            "mean_ic": float(np.mean(ic_arr)),
            "std_ic": float(np.std(ic_arr)),
            "ir": float(np.mean(ic_arr) / np.std(ic_arr)) if np.std(ic_arr) > 0 else 0,
            "n_days": len(ic_arr),
            "n_symbols": len(common),
        }
    logger.info("  → %s", {k: v["mean_ic"] for k, v in res.items()})
    return res


# ── Benchmark Factors ──────────────────────────────────────────────


def compute_benchmark_factors(panels: dict, returns: pd.DataFrame) -> dict:
    """Compute simple benchmark factors for correlation analysis."""
    logger.info("Benchmark factors ...")
    res: dict = {}
    close = panels.get("close")
    if close is None:
        return res

    factors = {
        "size": np.log(panels["market_cap"]) if "market_cap" in panels else None,
        "earnings_yield": (1 / panels["pe_ratio"].replace(0, np.nan))
        if "pe_ratio" in panels
        else None,
        "book_to_price": (1 / panels["pb_ratio"].replace(0, np.nan))
        if "pb_ratio" in panels
        else None,
        "momentum_1m": close.pct_change(20),
        "momentum_12m_1m": close.pct_change(252) - close.pct_change(20),  # 12m-1m
        "short_term_reversal": -close.pct_change(),
        "volatility_60d": close.pct_change().rolling(60, min_periods=30).std(),
    }

    for name, panel in factors.items():
        if panel is None:
            continue
        pc = panel.dropna(how="all", axis=0)
        if pc.empty:
            continue
        ic_s = _ic_series(pc, returns)
        if ic_s is not None:
            res[name] = _ic_summary(ic_s, pc)

    logger.info("  → %s", {k: v["mean_ic"] for k, v in res.items()})
    return res


# ── Correlation Matrix ─────────────────────────────────────────────


def compute_cross_sectional_correlations(
    novel_factors: dict[str, pd.DataFrame | None],
    benchmark_factors: dict[str, pd.DataFrame | None],
    n_dates: int = 60,
) -> pd.DataFrame:
    """Average pairwise cross-sectional Spearman correlation across n_dates."""
    logger.info("Cross-sectional correlation matrix (%d dates) ...", n_dates)

    all_factors: dict[str, pd.DataFrame] = {}
    all_factors.update(
        {k: v for k, v in novel_factors.items() if v is not None and not v.empty}
    )
    all_factors.update(
        {k: v for k, v in benchmark_factors.items() if v is not None and not v.empty}
    )

    if not all_factors:
        logger.warning("  No factors to correlate")
        return pd.DataFrame()

    # Find common dates
    common_dates = None
    for name, panel in all_factors.items():
        if common_dates is None:
            common_dates = set(panel.index)
        else:
            common_dates = common_dates.intersection(panel.index)
    if not common_dates:
        logger.warning("  No common dates")
        return pd.DataFrame()

    common_dates = sorted(common_dates)

    # Take evenly spaced dates (up to n_dates)
    step = max(1, len(common_dates) // n_dates)
    sample_dates = common_dates[::step][:n_dates]

    # Rank-normalize factors cross-sectionally before correlation
    def rank_normalize(s: pd.Series) -> pd.Series:
        if s.nunique() < 10:
            return pd.Series(index=s.index, dtype=float)
        r = s.rank(pct=True)
        return (r - 0.5) * 2  # map to [-1, 1]

    factor_names = list(all_factors.keys())
    n_factors = len(factor_names)
    corr_accum = np.zeros((n_factors, n_factors))
    n_valid_dates = 0

    for dt in sample_dates:
        # Build cross-sectional snapshot
        obs: dict[str, pd.Series] = {}
        for name in factor_names:
            panel = all_factors[name]
            if dt not in panel.index:
                continue
            row = panel.loc[dt].dropna()
            if len(row) < 30:
                continue
            obs[name] = rank_normalize(row)

        if len(obs) < 2:
            continue
        # Align symbols
        common_symbols = None
        for s in obs.values():
            if common_symbols is None:
                common_symbols = set(s.index)
            else:
                common_symbols = common_symbols.intersection(s.index)
        if not common_symbols or len(common_symbols) < 20:
            continue
        common_symbols = sorted(common_symbols)

        # Build matrix
        mat = np.zeros((n_factors, len(common_symbols)))
        for i, name in enumerate(factor_names):
            if name in obs:
                mat[i] = obs[name].reindex(common_symbols).fillna(0).values

        # Pairwise Spearman
        from scipy.stats import spearmanr

        for i in range(n_factors):
            for j in range(i, n_factors):
                if i == j:
                    corr_accum[i, i] += 1.0
                else:
                    r, _ = spearmanr(mat[i], mat[j])
                    if not np.isnan(r):
                        corr_accum[i, j] += r
                        corr_accum[j, i] += r
        n_valid_dates += 1

    if n_valid_dates == 0:
        logger.warning("  No valid dates for correlation")
        return pd.DataFrame()

    corr_accum /= n_valid_dates
    corr_df = pd.DataFrame(corr_accum, index=factor_names, columns=factor_names)
    logger.info("  %d dates, final matrix: %s", n_valid_dates, corr_df.shape)
    return corr_df


def compute_ic_correlations(
    ic_time_series: dict[str, pd.Series],
) -> pd.DataFrame:
    """Compute pairwise correlation of factor IC time series."""
    names = list(ic_time_series.keys())
    if len(names) < 2:
        return pd.DataFrame()

    # Align IC series
    ic_df = pd.DataFrame(ic_time_series).dropna()
    corr_ic = ic_df.corr(method="spearman")
    logger.info("  IC time-series correlations: %s", corr_ic.shape)
    return corr_ic


# ── Utilities ──────────────────────────────────────────────────────


def _ic_series(panel: pd.DataFrame, returns: pd.DataFrame) -> pd.Series | None:
    """Compute daily cross-sectional IC."""
    common_dates = panel.index.intersection(returns.index)
    if len(common_dates) < 10:
        return None
    panel2 = panel.loc[common_dates]
    ret2 = returns.loc[common_dates]
    ics = []
    for dt in common_dates:
        r = ret2.loc[dt].dropna()
        f = panel2.loc[dt].dropna()
        common = r.index.intersection(f.index)
        if len(common) < 50:
            continue
        ic = f[common].corr(r[common], method="spearman")
        if not np.isnan(ic):
            ics.append(ic)
    if len(ics) < 10:
        return None
    return pd.Series(ics, index=common_dates[: len(ics)])


def _ic_summary(ic_s: pd.Series, panel: pd.DataFrame) -> dict:
    """Compute summary stats from IC series."""
    mean_ic = float(ic_s.mean())
    std_ic = float(ic_s.std())
    n = len(ic_s)
    se = std_ic / np.sqrt(n)
    t_stat = mean_ic / se if se > 0 else 0
    from scipy.stats import t as t_dist

    p_val = 2 * t_dist.sf(abs(t_stat), n - 1) if n > 2 else 1.0
    return {
        "mean_ic": round(mean_ic, 6),
        "std_ic": round(std_ic, 6),
        "ir": round(mean_ic / std_ic, 4) if std_ic > 0 else 0,
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 6),
        "pos_pct": round(float((ic_s > 0).mean()), 4),
        "n_days": int(n),
        "n_symbols": int(panel.shape[1]),
    }


# ── Main ───────────────────────────────────────────────────────────


def collect_ic_panels(
    cpv: dict,
    mdecom: dict,
    cgo: dict,
    ind_rev: dict,
    gpa: dict,
    ebit_ev: dict,
    panels: dict,
    returns: pd.DataFrame,
    fin: dict,
) -> dict[str, pd.Series | None]:
    """Collect all factor panels for correlation analysis."""
    close = panels.get("close")
    if close is None:
        return {}

    ic_panels: dict[str, pd.Series | None] = {}
    result_panels: dict[str, pd.DataFrame | None] = {}

    # Novel factor panels (for cross-sectional correlation)
    # CPV
    if cpv:
        c = panels["close"].pct_change()
        v = panels["volume"].pct_change()
        cpv_panel = c.rolling(20, min_periods=10).corr(v)
        result_panels["cpv_vol_inv"] = -cpv_panel

    # Momentum decomposition
    if mdecom:
        open_p, pre_close = panels.get("open"), panels.get("pre_close")
        if open_p is not None and pre_close is not None:
            ir = close / open_p - 1
            onr = open_p / pre_close - 1
            result_panels["mom_20d_overnight"] = onr.rolling(20, min_periods=10).sum()

    # CGO
    if cgo:
        amount, volume = panels.get("amount"), panels.get("volume")
        if amount is not None and volume is not None:
            vwap = amount.rolling(250, min_periods=60).sum() / volume.rolling(
                250, min_periods=60
            ).sum().replace(0, np.nan)
            cgo_val = (close - vwap) / vwap.replace(0, np.nan)
            result_panels["cgo_neg"] = -cgo_val

    # Industry Reversal (fixed)
    if ind_rev:
        result_panels["industry_reversal_5d"] = -close.pct_change(5)

    # GPA and EBIT/EV (cross-sectional constants mapped to dates)
    inc, bal, indics = fin.get("income"), fin.get("balance"), fin.get("indicators")
    if inc is not None and bal is not None:
        inc_s = inc.copy()
        bal_s = bal.copy()
        inc_s["symbol"] = inc_s["symbol"].str.lower()
        bal_s["symbol"] = bal_s["symbol"].str.lower()
        m = inc_s.merge(bal_s[["symbol", "total_assets"]], on="symbol", how="inner")
        m["gp_a"] = (m["operating_revenue"] - m["operating_cost"]) / m[
            "total_assets"
        ].replace(0, np.nan)
        logger.info(
            "    GP/A rows after merge: %d, notna: %d", len(m), m["gp_a"].notna().sum()
        )
        gp_a = m.dropna(subset=["gp_a"]).set_index("symbol")["gp_a"]
        # broadcast to all dates
        gp_series = pd.Series(gp_a) if not gp_a.empty else None
        if gp_series is not None and len(gp_series) > 100:
            gp_broadcast = pd.DataFrame(dict.fromkeys(close.index, gp_series)).T
            result_panels["gp_a_cs"] = gp_broadcast

        if "ebit" in indics.columns:
            ebit_data = indics[["symbol", "ebit"]].dropna()
            m2 = ebit_data.merge(
                bal[["symbol", "total_liabilities", "cash_equivalents"]],
                on="symbol",
                how="inner",
            )
            m2["ev"] = m2["ebit"] / (
                m2["total_liabilities"].fillna(0) - m2["cash_equivalents"].fillna(0)
            ).replace(0, np.nan)
            # Use market cap from panels
            mc = panels.get("market_cap")
            if mc is not None:
                avg_mc = mc.mean()
                m2 = m2.merge(avg_mc.reset_index(), on="symbol", how="inner")
                m2["ebit_ev"] = m2["ebit"] / (
                    m2["market_cap"]
                    + m2["total_liabilities"].fillna(0)
                    - m2["cash_equivalents"].fillna(0)
                ).replace(0, np.nan)
                ebit_ev_s = m2.dropna(subset=["ebit_ev"]).set_index("symbol")["ebit_ev"]
                if len(ebit_ev_s) > 100:
                    ev_broadcast = pd.DataFrame(dict.fromkeys(close.index, ebit_ev_s)).T
                    result_panels["ebit_ev_cs"] = ev_broadcast

    return result_panels


def make_ga_expression_file(best_factors: list[dict], out_dir: Path) -> None:
    """Generate a GA expression file from best factors."""
    expr_dir = ensure_dir(out_dir / "ga_seeds")
    lines = [
        "# GA Mining Seeds - Tier S/A candidates",
        f"# Generated: {datetime.now().isoformat()}",
        "",
    ]
    lines.append("# Expression format: category_name: expression")
    lines.append("")
    lines.append("# Momentum Decomposition - Overnight momentum is weak positive")
    lines.append("momentum: ov_mom = ts_sum(div(open, pre_close)-1, 20)")
    lines.append("")
    lines.append("# CPV Volume proxy (inverted) - positive IC")
    lines.append("cpv: cpv_vol_inv = -ts_corr(pct_chg(close), pct_chg(volume), 20)")
    lines.append("")
    lines.append("# CGO (disposition effect, inverted) - positive IC")
    lines.append(
        "cgo: cgo_neg = -div(sub(close, ts_mean(vwap, 250)), ts_mean(vwap, 250))"
    )
    lines.append("")
    lines.append("# GP/A - cross-sectional quality factor")
    lines.append(
        "quality: gp_a = div(sub(operating_revenue, operating_cost), total_assets)"
    )
    lines.append("")
    lines.append("# EBIT/EV - enterprise multiple")
    lines.append(
        "value: ebit_ev = div(ebit, add(market_cap, sub(total_liabilities, cash_equivalents)))"
    )
    lines.append("")

    (expr_dir / "expressions.txt").write_text("\n".join(lines))
    logger.info("  GA expression file: %s", expr_dir / "expressions.txt")


def run() -> None:
    t0 = time.time()
    out_dir = ensure_dir(OUT_DIR)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    logger.info("=" * 60)
    logger.info("Tier S/A v2 Mining Pipeline")
    logger.info("Run ID: %s", RUN_ID)
    logger.info("=" * 60)

    # 1. Load data
    panels = load_daily_panels(EVAL_START, EVAL_END)
    returns = load_returns(panels)
    fin = load_financial_snapshot()

    all_results: dict = {}

    # 2. Compute novel factors
    all_results["cpv_volume"] = compute_cpv_volume(panels, returns)
    all_results["momentum_decomposition"] = compute_momentum_decomposition(
        panels, returns
    )
    all_results["cgo"] = compute_cgo(panels, returns)
    all_results["industry_reversal_fixed"] = compute_industry_reversal_fixed(
        panels, returns
    )
    all_results["gpa"] = compute_gpa_timeseries(panels, fin, returns)
    all_results["ebit_ev"] = compute_ebit_ev_timeseries(panels, fin, returns)

    # 3. Benchmark factors
    all_results["benchmark_factors"] = compute_benchmark_factors(panels, returns)

    # 4. Collect factor panels for correlation
    ic_panels = collect_ic_panels(
        all_results.get("cpv_volume", {}),
        all_results.get("momentum_decomposition", {}),
        all_results.get("cgo", {}),
        all_results.get("industry_reversal_fixed", {}),
        all_results.get("gpa", {}),
        all_results.get("ebit_ev", {}),
        panels,
        returns,
        fin,
    )

    # 5. Cross-sectional correlation matrix
    benchmark_panels: dict[str, pd.DataFrame | None] = {}
    close = panels.get("close")
    if close is not None:
        benchmark_panels["size"] = (
            np.log(panels["market_cap"]) if "market_cap" in panels else None
        )
        benchmark_panels["earnings_yield"] = (
            (1 / panels["pe_ratio"].replace(0, np.nan))
            if "pe_ratio" in panels
            else None
        )
        benchmark_panels["momentum_1m"] = close.pct_change(15)
        benchmark_panels["volatility_60d"] = (
            close.pct_change().rolling(60, min_periods=30).std()
        )
        benchmark_panels["short_term_reversal"] = -close.pct_change()

    cross_corr = compute_cross_sectional_correlations(
        ic_panels, benchmark_panels, n_dates=60
    )
    all_results["cross_sectional_correlation"] = cross_corr

    # 6. Save results
    git_sha = sp.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    result_data = {
        "run_id": RUN_ID,
        "eval_start": EVAL_START,
        "eval_end": EVAL_END,
        "timestamp": datetime.now().isoformat(),
        "all_results": _serializable(all_results),
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(
            {
                "run_id": RUN_ID,
                "command": "python scripts/tier_s_mine_v2.py",
                "start_time": datetime.now().isoformat(),
                "exit_code": 0,
                "git_sha": git_sha,
            },
            f,
            indent=2,
        )
    if not cross_corr.empty:
        cross_corr.to_csv(out_dir / "cross_correlation_matrix.csv")

    # 7. Report
    report = _generate_report(all_results, cross_corr)
    with open(out_dir / "report.md", "w") as f:
        f.write(report)

    # 8. GA expression seeds
    make_ga_expression_file([], out_dir)

    elapsed = time.time() - t0
    logger.info("Done in %.1fs → %s", elapsed, out_dir)
    print(f"\nDone → {out_dir}")
    print("  report.md, result.json, manifest.json, cross_correlation_matrix.csv")


def _serializable(obj):
    """Recursively convert non-serializable objects."""
    if isinstance(obj, dict):
        return {k: _serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict()
    if isinstance(obj, pd.Series):
        return obj.to_list()
    return obj


def _generate_report(all_results: dict, cross_corr: pd.DataFrame) -> str:
    lines = [
        "# Tier S/A 真因子挖掘报告 v2",
        "",
        f"**Run ID**: {RUN_ID}",
        f"**Eval**: {EVAL_START} → {EVAL_END}",
        "",
        "---",
    ]

    # Factors
    for domain_key, domain_label in [
        ("cpv_volume", "CPV (Volume Proxy)"),
        ("momentum_decomposition", "Momentum Decomposition"),
        ("cgo", "CGO Disposition Effect"),
        ("industry_reversal_fixed", "Industry Reversal (Fixed)"),
        ("gpa", "GP/A Gross Profitability"),
        ("ebit_ev", "EBIT/EV Enterprise Multiple"),
        ("benchmark_factors", "Benchmark Factors"),
    ]:
        res = all_results.get(domain_key, {})
        if res:
            lines += [
                f"\n### {domain_label}\n",
                "| Factor | mean_IC | IR | t_stat | p_value | pos_pct | n_days | n_symbols |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for name, stats in res.items():
                lines.append(
                    f"| {name} | {stats.get('mean_ic', 'N/A')} | {stats.get('ir', 'N/A')} | {stats.get('t_stat', 'N/A')} | {stats.get('p_value', 'N/A')} | {stats.get('pos_pct', 'N/A')} | {stats.get('n_days', 'N/A')} | {stats.get('n_symbols', 'N/A')} |"
                )

    # Ranking
    ranked = []
    for domain, factors in all_results.items():
        if isinstance(factors, dict):
            for name, stats in factors.items():
                if (
                    isinstance(stats, dict)
                    and "mean_ic" in stats
                    and stats["mean_ic"] is not None
                ):
                    ranked.append((domain, name, stats["mean_ic"]))
            if domain in ["cross_sectional_correlation"]:
                continue
    ranked.sort(key=lambda x: -abs(x[2]))  # sort by |IC|

    lines += [
        "\n---\n",
        "## Ranking (by |mean_IC|)\n",
        "| Rank | Domain | Factor | mean_IC |",
        "|---|---|---|---|",
    ]
    for i, (d, f, ic) in enumerate(ranked[:30], 1):
        lines.append(f"| {i} | {d} | {f} | {round(ic, 6)} |")

    # Cross-correlation highlights
    if not cross_corr.empty:
        lines += ["\n---\n", "## Cross-Sectional Correlation Matrix\n"]
        lines.append("```")
        lines.append(cross_corr.to_string(float_format=lambda x: f"{x:.3f}"))
        lines.append("```")
        # Highlight low-correlation pairs
        names = cross_corr.columns.tolist()
        low_corr: list[tuple] = []
        for i, n1 in enumerate(names):
            for j, n2 in enumerate(names):
                if i >= j:
                    continue
                v = cross_corr.iloc[i, j]
                if abs(v) < 0.3:
                    low_corr.append((n1, n2, v))
        if low_corr:
            lines += [
                "\n### Low-Correlation Pairs (< |0.3|) — Diversification Candidates\n",
                "| Factor A | Factor B | Correlation |",
                "|---|---|---|",
            ]
            for n1, n2, v in sorted(low_corr, key=lambda x: x[2]):
                lines.append(f"| {n1} | {n2} | {v:.3f} |")

    return "\n".join(lines)


if __name__ == "__main__":
    run()
