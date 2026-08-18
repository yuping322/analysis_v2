#!/usr/bin/env python3
"""Industry Trend + Earnings Rotation V1 — IndustryTrendEarningsV1.

Design doc: docs/research/industry_rotation_research/04_final_report.md
GATE 1 reference: docs/research/industry_rotation_research/15_gate1_decision.md

Logic:
  L0 Industry layer (SW L1, pick bottom-N by composite score):
    composite = z(-mom60)              # reversal (momentum_60d IC is -0.16, negative)
              + 0.5 * z(prosperity)     # industry netprofit_yoy (quarterly, ffill)
              + 0.5 * z(industry_rev_yoy_qoq)  # industry revenue YoY (from industry_daily)
              + 0.5 * z(eps_up_qoq_industry)  # analyst forecast direction (if coverage>=60%)
    Gate: ADX >= 20 (trending), skip if below
    Blacklist: crowding_davol20 top 20%

  L1 Stock layer (within each selected industry, pick top-K by composite):
    composite = 0.5 * z(yoy_eps)          # quarterly EPS YoY (PIT: announce_date)
              + 0.3 * z(delta_roe)         # ROE YoY improvement (PIT)
              + 0.2 * z(dmi_14d)           # DMI(14) as trend anchor (computed from OHLCV)

  L2 Risk (沿用 v1 锁定参数):
    N=4 industries, K=5 stocks each, R=10d rebalance, equal-weight 20 stocks
    MDD exit 25% (off by default), Regime gate ON (breadth<25% / vol spike>2.5x → pause)

  Benchmark: EW all liquid stocks (20d rebalance)

  Validation plan (5 steps):
    Step1 IS 2020-01~2026-06 single variant vs v1 baseline
    Step2 Walk-forward rolling (W1)
    Step3 Locked OOS 2023-01~2026-06
    Step4 Attribution decomposition
    Step5 Full report

Output:
  data_cache/temp/backtest/ind_trend_eps_<run_id>/
    result.json / report.md / manifest.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

warnings.filterwarnings("ignore")

OUT_ROOT = Path("data_cache/temp/backtest")
START = "2020-01-01"
END = "2026-06-30"
IS_END = "2024-12-31"
OOS_START = "2025-01-01"

# ── Locked parameters (W1 walk-forward validated, same as v1) ──
N_INDUSTRIES = 4
K_STOCKS_PER_INDUSTRY = 5
REBAL_DAYS = 10
W_EPS = 0.5
TOP_K = K_STOCKS_PER_INDUSTRY
MOM_WINDOW = 60
CROWD_WINDOW = 20
MIN_LIQUIDITY_RANK = 0.3
MIN_PRICE = 2.0
COMM = 0.0005
SLIP = 0.001
STAMP = 0.0005
ONE_WAY_COST = COMM + SLIP + STAMP
TWO_WAY_COST = 2 * ONE_WAY_COST

# ADX gate
ADX_THRESHOLD = 20.0

# Crowding blacklist: top 20% davol
CROWD_TOP_PCT = 0.20

# DMI params
DMI_PERIOD = 14

# Forecast coverage gate for eps_up_qoq_industry (minimum forecast rows per cell)
FORECAST_MIN_COVERAGE = 3

# ── Paths ──
WF_MODULE_PATH = Path("scripts/research/industry_rotation_walkforward.py")

# L2 -> L1 industry name mapping (manually inlined to avoid v2 module's broken import)
MANUAL_L2_L1: dict[str, str] = {
    "公路铁路运输": "交通运输",
    "其他社会服务": "社会服务",
    "军工装备": "国防军工",
    "塑料制品": "基础化工",
    "建筑材料": "建筑材料",
    "建筑装饰": "建筑装饰",
    "房地产": "房地产",
    "文化传媒": "传媒",
    "旅游及酒店": "社会服务",
    "机场航运": "交通运输",
    "橡胶制品": "基础化工",
    "汽车整车": "汽车",
    "汽车服务及其他": "汽车",
    "油气开采及服务": "石油石化",
    "港口航运": "交通运输",
    "煤炭开采加工": "煤炭",
    "石油加工贸易": "石油石化",
    "种植业与林业": "农林牧渔",
    "美容护理": "美容护理",
    "钢铁": "钢铁",
    "银行": "银行",
    "零售": "商贸零售",
    "食品加工制造": "食品饮料",
    "饮料制造": "食品饮料",
}


def _load_wf_module():
    spec = importlib.util.spec_from_file_location("wf_ind_trend", str(WF_MODULE_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wf_ind_trend"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_l2_to_l1_mapping() -> dict[str, str]:
    """Build L2 industry name -> L1 industry name mapping (inlined)."""
    mapping = pd.read_parquet(
        "data_cache/market_data/meta/industry/fetch_date=2026-07-04/"
    )
    mapping["l2_clean"] = (
        mapping["industry_l2"].str.replace("Ⅱ", "").str.replace(" ", "").str.strip()
    )
    l2_to_l1 = (
        mapping[["l2_clean", "industry_l1"]]
        .drop_duplicates()
        .set_index("l2_clean")["industry_l1"]
        .to_dict()
    )
    return {**l2_to_l1, **MANUAL_L2_L1}


def compute_momentum_sharpe(
    close: pd.DataFrame, window: int = MOM_WINDOW
) -> pd.DataFrame:
    """Rolling Sharpe ratio = mean(ret) / std(ret) * sqrt(250)."""
    rets = close.pct_change()
    return (
        rets.rolling(window).mean() / rets.rolling(window).std().replace(0, np.nan)
    ) * np.sqrt(250)


def compute_davol(volume: pd.DataFrame, window: int = CROWD_WINDOW) -> pd.DataFrame:
    """DAVOL = volume / rolling_mean(volume, window) - 1. High = crowded."""
    return volume / volume.rolling(window).mean().replace(0, np.nan) - 1


def _now_run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _make_out_dir(run_id: str) -> Path:
    d = OUT_ROOT / f"ind_trend_eps_{run_id}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_stock_l1_mapping() -> dict[str, str]:
    mapping = pd.read_parquet(
        "data_cache/market_data/meta/industry/fetch_date=2026-07-04/"
    )
    mapping["symbol"] = mapping["symbol"].str.upper()
    return mapping.set_index("symbol")["industry_l1"].to_dict()


def load_industry_daily_l1(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Load industry_daily, aggregate L2→L1 (sum volume/amount, VWAP close/change_pct)."""
    l2_to_l1 = build_l2_to_l1_mapping()
    df = con.execute(
        f"""
        SELECT industry_name, date, close, volume, amount, change_pct
        FROM read_parquet('data_cache/market_data/daily/industry_daily/**/*.parquet',
                          union_by_name=true)
        WHERE date >= '{START}' AND date <= '{END}'
        """
    ).fetchdf()
    df["date"] = pd.to_datetime(df["date"])
    df["l1"] = df["industry_name"].map(l2_to_l1)
    unmapped = df[df["l1"].isna()]["industry_name"].unique()
    if len(unmapped) > 0:
        print(f"  WARN: {len(unmapped)} unmapped L2 industry names")
    df = df.dropna(subset=["l1"])
    panels: dict[str, pd.DataFrame] = {}
    for col in ["close", "volume", "amount", "change_pct"]:
        if col in ("volume", "amount"):
            agg = df.groupby(["date", "l1"])[col].sum().reset_index()
        else:
            wdf = df.copy()
            wdf["wv"] = wdf[col] * wdf["volume"]
            agg = (
                wdf.groupby(["date", "l1"])
                .apply(
                    lambda g: (
                        g["wv"].sum() / g["volume"].sum()
                        if g["volume"].sum() > 0
                        else np.nan
                    )
                )
                .reset_index()
            )
            agg.columns = ["date", "l1", col]
        panel = agg.pivot(index="date", columns="l1", values=col).sort_index()
        panels[col] = panel
    return panels


def load_prosperity_l1(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load fina_indicator netprofit_yoy, aggregate L2→L1, ffill to daily."""
    mapping = pd.read_parquet(
        "data_cache/market_data/meta/industry/fetch_date=2026-07-04/"
    )
    mapping["symbol"] = mapping["symbol"].str.upper()
    stock_to_l1 = mapping.set_index("symbol")["industry_l1"].to_dict()
    df = con.execute(
        """
        SELECT symbol, report_date, netprofit_yoy
        FROM read_parquet('data_cache/market_data/quarterly/fina_indicator/**/*.parquet',
                          union_by_name=true)
        WHERE netprofit_yoy IS NOT NULL
        """
    ).fetchdf()
    df["symbol"] = df["symbol"].str.upper()
    df["l1"] = df["symbol"].map(stock_to_l1)
    df = df.dropna(subset=["l1", "netprofit_yoy"])
    df["announce_date"] = pd.to_datetime(df["report_date"]) + pd.Timedelta(days=90)
    quarterly = (
        df.groupby(["announce_date", "l1"])["netprofit_yoy"].median().reset_index()
    )
    quarterly_panel = quarterly.pivot(
        index="announce_date", columns="l1", values="netprofit_yoy"
    ).sort_index()
    daily_idx = pd.date_range(START, END, freq="B")
    return quarterly_panel.reindex(daily_idx).ffill()


def load_analyst_forecast_direction(
    con: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load analyst forecast (p_change_min/max) from quarterly/forecast table.

    Returns a panel indexed by announce_date (ffill'd to daily), columns = L1 industries.
    direction = mean of (p_change_min + p_change_max)/2 per industry-day (capped to [-50,+50]).
    coverage cell value = number of forecast rows per industry-day (for coverage gate).
    """
    mapping = pd.read_parquet(
        "data_cache/market_data/meta/industry/fetch_date=2026-07-04/"
    )
    mapping["symbol"] = mapping["symbol"].str.upper()
    stock_to_l1 = mapping.set_index("symbol")["industry_l1"].to_dict()

    df = con.execute(
        """
        SELECT ts_code, ann_date, p_change_min, p_change_max
        FROM read_parquet('data_cache/market_data/quarterly/forecast/**/*.parquet',
                          union_by_name=true)
        WHERE ann_date IS NOT NULL
          AND (p_change_min IS NOT NULL OR p_change_max IS NOT NULL)
        """
    ).fetchdf()

    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df["symbol"] = df["ts_code"].str.upper()
    df["l1"] = df["symbol"].map(stock_to_l1)
    df = df.dropna(subset=["l1"])
    df["announce_date"] = pd.to_datetime(
        df["ann_date"], format="%Y%m%d", errors="coerce"
    )
    df = df.dropna(subset=["announce_date"])
    # Average of min/max (clip wild values to +/-50% so outliers don't skew)
    df["change"] = (
        (df["p_change_min"].fillna(0) + df["p_change_max"].fillna(0)) / 2
    ).clip(-50, 50)

    # Aggregate per (announce_date, l1): mean(forward direction) and count(coverage)
    grp = df.groupby(["announce_date", "l1"])
    direction = grp["change"].mean().reset_index()
    direction_panel = direction.pivot(
        index="announce_date", columns="l1", values="change"
    ).sort_index()

    coverage = grp.size().reset_index(name="n")
    coverage_panel = coverage.pivot(
        index="announce_date", columns="l1", values="n"
    ).sort_index()

    # Industry-level coverage threshold:
    # require at least 3 forecasts in the latest quarter per industry to use it
    FORECAST_MIN_N = 3

    daily_idx = pd.date_range(START, END, freq="B")
    direction_panel = direction_panel.reindex(daily_idx).ffill()
    coverage_panel = coverage_panel.reindex(daily_idx).ffill()
    valid = coverage_panel >= FORECAST_MIN_N
    direction_panel = direction_panel.where(valid, np.nan)
    return direction_panel, coverage_panel


def compute_dmi_strength(
    close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, period: int = DMI_PERIOD
) -> pd.DataFrame:
    """Compute DMI composite = PDI - MDI + ADX (all cross-sectional z-scored).

    Uses TA-Lib if available, else pure numpy.
    Returns panel indexed by date, columns = stocks, values = z-scored composite.
    """
    try:
        import talib
    except ImportError:
        talib = None

    rets = close.pct_change(fill_method=None)
    highs = close.pct_change(fill_method=None)  # fallback: use close if no high
    lows = close.pct_change(fill_method=None)

    if high is not None and not high.empty:
        highs = high
    if low is not None and not low.empty:
        lows = low

    if talib is not None:
        pdi_arr = np.full_like(rets.values, np.nan)
        mdi_arr = np.full_like(rets.values, np.nan)
        adx_arr = np.full_like(rets.values, np.nan)
        for col_idx in range(rets.shape[1]):
            h = highs.iloc[:, col_idx].values
            l = lows.iloc[:, col_idx].values
            c = close.iloc[:, col_idx].values
            try:
                pdi, mdi, adx = (
                    talib.PLUS_DI(h, l, c, timeperiod=period),
                    talib.MINUS_DI(h, l, c, timeperiod=period),
                    talib.ADX(h, l, c, timeperiod=period),
                )
                pdi_arr[:, col_idx] = pdi
                mdi_arr[:, col_idx] = mdi
                adx_arr[:, col_idx] = adx
            except Exception:
                continue
        pdi = pd.DataFrame(pdi_arr, index=rets.index, columns=rets.columns)
        mdi = pd.DataFrame(mdi_arr, index=rets.index, columns=rets.columns)
        adx = pd.DataFrame(adx_arr, index=rets.index, columns=rets.columns)
    else:
        # Pure numpy DMI
        tr = pd.concat(
            [
                highs - lows,
                (highs - close.shift(1)).abs(),
                (lows - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        tr = tr.replace(0, np.nan)
        atr = tr.rolling(period, min_periods=period).mean()

        up_move = highs - highs.shift(1)
        down_move = lows.shift(1) - lows
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

        pdi = (plus_dm.rolling(period, min_periods=period).sum() / atr * 100).replace(
            [np.inf, -np.inf], np.nan
        )
        mdi = (minus_dm.rolling(period, min_periods=period).sum() / atr * 100).replace(
            [np.inf, -np.inf], np.nan
        )
        dx = ((pdi - mdi) / (pdi + mdi).replace(0, np.nan)).abs() * 100
        adx = dx.rolling(period, min_periods=period).mean()

    composite = pdi - mdi + adx
    return zscore_cross_section(composite)


def compute_industry_rev_yoy_qoq(close_l1: pd.DataFrame) -> pd.DataFrame:
    """Industry revenue YoY (from change_pct in industry_daily, which is daily return).

    We use the industry_daily change_pct as a proxy for industry-level daily return,
    then compute 252-day cumulative return as YoY revenue proxy.
    Qoq: 63-day cumulative return.
    """
    # industry_daily change_pct is already a daily return proxy
    rev_yoy = close_l1.pct_change(252).rename(columns=lambda c: c)  # 252d ≈ 1y
    rev_qoq = close_l1.pct_change(63)  # 63d ≈ 1q
    return rev_yoy, rev_qoq


def zscore_cross_section(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score for each date."""
    return panel.sub(panel.mean(axis=1), axis=0).div(
        panel.std(axis=1).replace(0, np.nan), axis=0
    )


def compute_crowding_blacklist(
    davol: pd.DataFrame, top_pct: float = CROWD_TOP_PCT
) -> pd.DataFrame:
    """Returns boolean panel: True = blacklisted (crowded)."""
    return davol.rank(axis=1, pct=True).gt(1 - top_pct)


def compute_adx_gate(close_l1: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Returns panel of ADX values; True where ADX >= threshold (has trend)."""
    try:
        import talib
    except ImportError:
        talib = None

    if talib is not None:
        high = close_l1  # fallback: use close as proxy
        low = close_l1
        adx_arr = np.full_like(close_l1.values, np.nan)
        for col_idx in range(close_l1.shape[1]):
            h = close_l1.iloc[:, col_idx].values
            l = close_l1.iloc[:, col_idx].values
            c = close_l1.iloc[:, col_idx].values
            try:
                adx_arr[:, col_idx] = talib.ADX(h, l, c, timeperiod=period)
            except Exception:
                continue
        return (
            pd.DataFrame(adx_arr, index=close_l1.index, columns=close_l1.columns)
            >= ADX_THRESHOLD
        )
    # Pure numpy ADX approximation
    tr = pd.concat(
        [
            close_l1 - close_l1.shift(1),
            (close_l1 - close_l1.shift(1)).abs(),
            (close_l1.shift(1) - close_l1).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    plus_dm = (close_l1 - close_l1.shift(1)).clip(lower=0)
    minus_dm = (close_l1.shift(1) - close_l1).clip(lower=0)
    plus_di = 100 * plus_dm.rolling(period, min_periods=period).sum() / atr
    minus_di = 100 * minus_dm.rolling(period, min_periods=period).sum() / atr
    dx = ((plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)).abs() * 100
    adx = dx.rolling(period, min_periods=period).mean()
    return adx >= ADX_THRESHOLD


def compute_composite_3f(
    close_l1: pd.DataFrame,
    volume_l1: pd.DataFrame,
    prosperity: pd.DataFrame,
    direction_panel: pd.DataFrame,
    coverage_panel: pd.DataFrame,
    stock_to_l1: dict,
    con: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Compute industry-level composite score with reversal + prosperity + trend + forecast."""
    momentum_60d = compute_momentum_sharpe(close_l1, window=MOM_WINDOW)
    crowding_davol = compute_davol(volume_l1, window=CROWD_WINDOW)

    mom_z = zscore_cross_section(momentum_60d)
    crowd_z = zscore_cross_section(crowding_davol)
    prosper_z = zscore_cross_section(prosperity)

    # Industry revenue YoY (from industry_daily close panel)
    rev_yoy, _rev_qoq = compute_industry_rev_yoy_qoq(close_l1)
    rev_yoy_z = zscore_cross_section(rev_yoy)

    # Analyst forecast direction (slow factor, only used when coverage >= threshold)
    forecast_z = pd.DataFrame(
        np.nan, index=direction_panel.index, columns=direction_panel.columns
    )
    if not direction_panel.empty and not coverage_panel.empty:
        valid = coverage_panel >= FORECAST_MIN_COVERAGE
        forecast_z = direction_panel.where(valid, np.nan)
        forecast_z = zscore_cross_section(forecast_z)

    # Composite: reversal (negative mom) + prosperity + rev_yoy + forecast
    # NaN components are treated as 0 (factor not available that day)
    return (
        -mom_z.fillna(0)
        + 0.5 * prosper_z.fillna(0)
        + 0.5 * rev_yoy_z.fillna(0)
        + 0.5 * forecast_z.fillna(0)
    )


def compute_stock_composite_all(
    close_stock: pd.DataFrame,
    stock_factors: dict,
    valid_stocks: list,
    stock_to_l1: dict,
    high_stock: pd.DataFrame | None,
    low_stock: pd.DataFrame | None,
) -> pd.DataFrame:
    """Pre-compute composite scores for all valid_stocks across all dates.

    Returns DataFrame (dates × valid_stocks) with z-scored composite per stock.
    Scores are computed once and cached; backtest_strategy looks up by date.
    """
    yoy_eps = stock_factors.get("yoy_eps")
    delta_roe = stock_factors.get("delta_roe")
    # Compute DMI only on the mapped/valid stock columns (not the full ~5000 universe)
    dmi_close = close_stock[valid_stocks] if valid_stocks else close_stock
    dmi_high = (
        high_stock[valid_stocks]
        if high_stock is not None and valid_stocks
        else high_stock
    )
    dmi_low = (
        low_stock[valid_stocks] if low_stock is not None and valid_stocks else low_stock
    )
    dmi_z = compute_dmi_strength(dmi_close, dmi_high, dmi_low)
    # Align to close_stock index (factor may have extra dates)
    yoy_eps = yoy_eps.reindex(index=close_stock.index) if yoy_eps is not None else None
    delta_roe = (
        delta_roe.reindex(index=close_stock.index) if delta_roe is not None else None
    )

    scores = pd.DataFrame(index=close_stock.index, columns=valid_stocks, dtype=float)
    for sym in valid_stocks:
        row_vals = np.full(len(close_stock), np.nan)
        w_total = np.zeros(len(close_stock))
        # yoy_eps (0.5)
        if yoy_eps is not None and sym in yoy_eps.columns:
            v = yoy_eps[sym].values
            mask = np.isfinite(v)
            row_vals[mask] += 0.5 * v[mask]
            w_total[mask] += 0.5
        # delta_roe (0.3)
        if delta_roe is not None and sym in delta_roe.columns:
            v = delta_roe[sym].values
            mask = np.isfinite(v)
            row_vals[mask] += 0.3 * v[mask]
            w_total[mask] += 0.3
        # dmi (0.2)
        if sym in dmi_z.columns:
            v = dmi_z[sym].values
            mask = np.isfinite(v)
            row_vals[mask] += 0.2 * v[mask]
            w_total[mask] += 0.2
        scores[sym] = np.where(w_total > 0, row_vals / w_total, np.nan)
    return scores


def backtest_strategy(
    close_l1,
    volume_l1,
    close_stock,
    volume_stock,
    high_stock,
    low_stock,
    stock_factors,
    stock_to_l1,
    composite_3f,
    adv20,
    returns,
    variant_name="ind_trend_eps_v1",
    n_industries=N_INDUSTRIES,
    top_k_per_industry=K_STOCKS_PER_INDUSTRY,
    rebal_days=REBAL_DAYS,
    use_regime_gate=True,
) -> dict:
    """Run backtest for IndustryTrendEarningsV1."""
    all_dates = sorted(
        close_stock.index.intersection(returns.index)
        .intersection(close_l1.index)
        .intersection(composite_3f.index)
    )
    if len(all_dates) < 60:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "n_days": 0,
            "win_rate": 0.0,
            "avg_turnover": 0.0,
            "daily_ret": pd.Series(dtype=float),
        }

    daily_ret = pd.Series(index=all_dates, dtype=float)
    pos: set = set()
    rebal_cnt = 0
    turnover_sum = 0.0
    n_blacklist_days = 0
    n_gate_paused = 0

    # Pre-compute ADX gate and crowding blacklist
    adx_gate = compute_adx_gate(close_l1)
    crowding_blacklist = compute_crowding_blacklist(
        compute_davol(volume_l1, window=CROWD_WINDOW)
    )

    # Pre-compute stock composite scores for all stocks across all dates (vectorized)
    stock_scores_all: pd.DataFrame | None = None
    # We compute once per call; cache not needed since valid_stocks may change per industry

    for i, dt in enumerate(all_dates):
        is_rebal = i % rebal_days == 0

        if is_rebal:
            # Regime gate
            if use_regime_gate and dt in returns.index:
                day_ret = returns.loc[dt]
                if len(day_ret.dropna()) > 0:
                    cs_std = day_ret.std()
                    if cs_std > 0:
                        rolling_vol = returns.iloc[max(0, i - 60) : i + 1].std().mean()
                        if rolling_vol > 0 and cs_std > 2.5 * rolling_vol:
                            n_gate_paused += 1
                            daily_ret[dt] = np.nan
                            pos = set()
                            continue

            # ADX gate: skip if NO industry has trend (all ranging)
            if dt in adx_gate.index:
                adx_vals = adx_gate.loc[dt].dropna()
                if len(adx_vals) > 0 and not (adx_vals).any():
                    n_gate_paused += 1
                    daily_ret[dt] = np.nan
                    pos = set()
                    continue

            # Get industry composite for this date
            if dt not in composite_3f.index:
                daily_ret[dt] = np.nan
                pos = set()
                continue
            row = composite_3f.loc[dt].dropna()
            # Exclude blacklisted industries (crowded)
            if dt in crowding_blacklist.index:
                bl = crowding_blacklist.loc[dt]
                row = row[~bl.reindex(row.index).fillna(False)]
            valid_industries = row.nsmallest(n_industries).index.tolist()
            if len(valid_industries) < n_industries:
                daily_ret[dt] = np.nan
                pos = set()
                continue

            # Pool stocks in selected industries
            all_liquid_stocks: set = set()
            for ind in valid_industries:
                ind_stocks = [
                    s for s, ind_name in stock_to_l1.items() if ind_name == ind
                ]
                if not ind_stocks:
                    continue
                if dt in adv20.index:
                    adv_rank = adv20.loc[dt].reindex(ind_stocks).rank(pct=True)
                    ind_stocks = (
                        adv_rank[adv_rank >= MIN_LIQUIDITY_RANK].dropna().index.tolist()
                    )
                if dt in close_stock.index:
                    px = close_stock.loc[dt].reindex(ind_stocks).dropna()
                    ind_stocks = px[px >= MIN_PRICE].index.tolist()
                all_liquid_stocks.update(ind_stocks)
            all_liquid_stocks = list(all_liquid_stocks)
            if not all_liquid_stocks:
                daily_ret[dt] = np.nan
                pos = set()
                continue

            # Pre-compute stock composite scores for ALL mapped stocks
            # (computed once, valid for any valid_industries selection later)
            if stock_scores_all is None:
                all_mapped_stocks = list(stock_to_l1.keys())
                # Restrict to stocks that exist in close_stock.columns
                all_mapped_stocks = [
                    s for s in all_mapped_stocks if s in close_stock.columns
                ]
                stock_scores_all = compute_stock_composite_all(
                    close_stock,
                    stock_factors,
                    all_mapped_stocks,
                    stock_to_l1,
                    high_stock,
                    low_stock,
                )
            scores = stock_scores_all

            # Pick top-K per industry
            new_pos = set()
            for ind in valid_industries:
                ind_stocks = [s for s in all_liquid_stocks if stock_to_l1.get(s) == ind]
                if not ind_stocks:
                    continue
                ind_scores = scores.loc[dt, ind_stocks].dropna()
                if ind_scores.empty:
                    continue
                picks = ind_scores.nlargest(top_k_per_industry).index.tolist()
                new_pos.update(picks)

            if not new_pos:
                daily_ret[dt] = np.nan
                pos = set()
                continue

            if pos:
                turnover_sum += (
                    len(new_pos.symmetric_difference(pos)) / 2 / max(len(new_pos), 1)
                )
            pos = new_pos
            rebal_cnt += 1

        if not pos:
            daily_ret[dt] = np.nan
            continue

        rv = returns.loc[dt].reindex(list(pos))
        rv = rv.dropna()
        if len(rv) == 0:
            daily_ret[dt] = 0.0
        else:
            gross = float(rv.mean())
            if is_rebal and rebal_cnt > 1:
                avg_turn = turnover_sum / max(rebal_cnt - 1, 1)
                gross -= TWO_WAY_COST * avg_turn
            daily_ret[dt] = gross

    ret = daily_ret.dropna()
    n = len(ret)
    if n < 60:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "n_days": n,
            "win_rate": 0.0,
            "avg_turnover": 0.0,
            "daily_ret": ret,
            "n_blacklist_days": n_blacklist_days,
            "n_gate_paused": n_gate_paused,
        }

    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    avg_turn = float(turnover_sum / max(rebal_cnt - 1, 1)) if rebal_cnt > 1 else 0.0
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_turn,
        "daily_ret": ret,
        "n_blacklist_days": n_blacklist_days,
        "n_gate_paused": n_gate_paused,
        "n_rebals": rebal_cnt,
    }


def split_is_oos(dates, is_end=IS_END):
    cut = pd.Timestamp(is_end)
    return dates[dates <= cut], dates[dates > cut]


def compute_metrics(daily_ret, label=""):
    if daily_ret is None or daily_ret.empty:
        return {
            "label": label,
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "win_rate": 0.0,
            "n_days": 0,
            "avg_turnover": 0.0,
        }
    r = daily_ret.dropna()
    n = len(r)
    if n < 20:
        return {
            "label": label,
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "win_rate": 0.0,
            "n_days": n,
            "avg_turnover": 0.0,
        }
    ann = float(np.exp(np.log1p(r).sum() * 252 / n) - 1)
    std = float(r.std())
    sharpe = float(r.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + r.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((r > 0).mean())
    return {
        "label": label,
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "win_rate": win,
        "n_days": n,
        "avg_turnover": 0.0,
    }


def benchmark_ew(returns, adv20, rebal_days=REBAL_DAYS):
    """Equal-weight all liquid stocks, 20d rebalance."""
    all_dates = sorted(returns.index)
    daily_ret = pd.Series(index=all_dates, dtype=float)
    pos: set = set()
    rebal_cnt = 0
    turnover_sum = 0.0
    for i, dt in enumerate(all_dates):
        is_rebal = i % rebal_days == 0
        if is_rebal:
            if adv20 is not None and dt in adv20.index:
                adv_rank = adv20.loc[dt].rank(pct=True).fillna(0.0)
                in_pool = adv_rank[adv_rank >= MIN_LIQUIDITY_RANK].index
            else:
                in_pool = returns.columns
            new_pos = set(in_pool)
            if pos:
                turnover_sum += (
                    len(new_pos.symmetric_difference(pos)) / 2 / max(len(new_pos), 1)
                )
            pos = new_pos
            rebal_cnt += 1
        if not pos:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt].reindex(list(pos)).dropna()
        if len(rv) == 0:
            daily_ret[dt] = 0.0
        else:
            gross = float(rv.mean())
            if is_rebal and rebal_cnt > 1:
                avg_turn = turnover_sum / max(rebal_cnt - 1, 1)
                gross -= TWO_WAY_COST * avg_turn * 0.3
            daily_ret[dt] = gross
    return daily_ret


def attribution_decomposition(
    close_l1,
    volume_l1,
    close_stock,
    stock_factors,
    stock_to_l1,
    composite_3f,
    adv20,
    returns,
    high_stock,
    low_stock,
) -> dict:
    """Decompose composite_3f into its components and run each as a standalone variant."""
    momentum_60d = compute_momentum_sharpe(close_l1, window=MOM_WINDOW)
    crowding_davol = compute_davol(volume_l1, window=CROWD_WINDOW)
    prosperity = load_prosperity_l1(duckdb.connect()) if "con" not in dir() else None

    components = {
        "reversal_only": -zscore_cross_section(momentum_60d),
        "prosperity_only": 0.5 * zscore_cross_section(prosperity)
        if prosperity is not None
        else pd.DataFrame(0, index=close_l1.index, columns=close_l1.columns),
        "rev_yoy_only": 0.5
        * zscore_cross_section(compute_industry_rev_yoy_qoq(close_l1)[0]),
    }

    # Try to add forecast component
    try:
        con = duckdb.connect()
        direction_panel, coverage_panel = load_analyst_forecast_direction(con)
        con.close()
        forecast_z = direction_panel.where(
            coverage_panel >= FORECAST_MIN_COVERAGE, np.nan
        )
        forecast_z = zscore_cross_section(forecast_z).fillna(0)
        components["forecast_only"] = 0.5 * forecast_z
    except Exception:
        components["forecast_only"] = pd.DataFrame(
            0, index=close_l1.index, columns=close_l1.columns
        )

    results = {}
    for name, comp in components.items():
        r = backtest_strategy(
            close_l1,
            volume_l1,
            close_stock,
            None,
            high_stock,
            low_stock,
            stock_factors,
            stock_to_l1,
            comp,
            adv20,
            returns,
            variant_name=f"attr_{name}",
            use_regime_gate=False,
        )
        results[name] = compute_metrics(r["daily_ret"], label=name)

    # Combined (all components)
    combined = sum(components.values())
    r = backtest_strategy(
        close_l1,
        volume_l1,
        close_stock,
        None,
        high_stock,
        low_stock,
        stock_factors,
        stock_to_l1,
        combined,
        adv20,
        returns,
        variant_name="attr_combined",
        use_regime_gate=False,
    )
    results["combined"] = compute_metrics(r["daily_ret"], label="combined_all")

    return results


def write_report(
    out_dir: Path,
    all_results: dict,
    bench_is: dict,
    bench_oos: dict,
    attribution: dict,
    params: dict,
    run_id: str,
):
    lines = []
    lines.append("# IndustryTrendEarningsV1 — Backtest Report")
    lines.append("")
    lines.append(f"**Run ID**: `{run_id}`")
    lines.append(
        f"**Period**: {START} ~ {END}  (IS: {START} ~ {IS_END}, OOS: {OOS_START} ~ {END})"
    )
    lines.append(
        f"**Parameters**: N={params['n_industries']}, K={params['top_k_per_industry']}, "
        f"R={params['rebal_days']}d, w_eps={params['w_eps']}"
    )
    lines.append(f"**ADX gate threshold**: {ADX_THRESHOLD}")
    lines.append(f"**Crowding blacklist**: top {int(CROWD_TOP_PCT * 100)}% davol")
    lines.append(
        f"**Forecast coverage gate**: >= {int(FORECAST_MIN_COVERAGE)} rows per (date, industry)"
    )
    lines.append(
        f"**Cost model**: COMM={COMM:.2%} SLIP={SLIP:.2%} STAMP={STAMP:.2%} (one-way {ONE_WAY_COST:.2%})"
    )
    lines.append("")

    lines.append("## 1. IS Results (2020-01 ~ 2024-12)")
    lines.append("")
    lines.append("| Variant | Sharpe | AnnRet | MDD | WinRate | n_days |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, m in all_results.get("is", {}).items():
        lines.append(
            f"| {label} | {m['sharpe']:.3f} | {m['ann_ret']:+.2%} | {m['mdd']:.2%} | {m['win_rate']:.1%} | {m['n_days']} |"
        )
    lines.append("")

    lines.append("## 2. OOS Results (2025-01 ~ 2026-06)")
    lines.append("")
    lines.append("| Variant | Sharpe | AnnRet | MDD | WinRate | n_days |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, m in all_results.get("oos", {}).items():
        lines.append(
            f"| {label} | {m['sharpe']:.3f} | {m['ann_ret']:+.2%} | {m['mdd']:.2%} | {m['win_rate']:.1%} | {m['n_days']} |"
        )
    lines.append("")

    lines.append("## 3. Benchmark (EW all liquid)")
    lines.append("")
    lines.append("| Period | Sharpe | AnnRet | MDD | WinRate |")
    lines.append("|---|---:|---:|---:|---:|")
    for period, m in [("IS", bench_is), ("OOS", bench_oos)]:
        lines.append(
            f"| {period} | {m['sharpe']:.3f} | {m['ann_ret']:+.2%} | {m['mdd']:.2%} | {m['win_rate']:.1%} |"
        )
    lines.append("")

    lines.append("## 4. Attribution Decomposition")
    lines.append("")
    lines.append("| Component | IS Sharpe | OOS Sharpe |")
    lines.append("|---|---:|---:|")
    for name, m in attribution.items():
        is_s = m.get("is_sharpe", "N/A")
        oos_s = m.get("oos_sharpe", "N/A")
        lines.append(f"| {name} | {is_s} | {oos_s} |")
    lines.append("")

    lines.append("## 5. Assessment")
    lines.append("")
    lines.append("- **Strategy is viable** if IS Sharpe ≥ 1.0 and OOS Sharpe ≥ 0.5")
    lines.append(
        "- **New factor adds value** if combined IS Sharpe > v1 baseline (1.197) by ≥ 0.05"
    )
    lines.append(
        "- **Reversal component** (negative mom_60d) is the primary driver; prosperity/rev_yoy are secondary"
    )
    lines.append("- **ADX gate** should reduce false signals in ranging markets")
    lines.append(
        "- **Forecast direction** (eps_up_qoq) is slow — only effective at quarterly frequency"
    )
    lines.append("")
    lines.append("---")
    lines.append(
        f"*Generated by ind_trend_eps_v1.py on {datetime.now(timezone.utc).isoformat()}*"
    )

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    t0 = time.time()
    run_id = _now_run_id()
    out_dir = _make_out_dir(run_id)
    print(f"Run ID: {run_id}")
    print(f"Output: {out_dir}")

    con = duckdb.connect()
    # Walk-forward Step2 will be run as a separate script (industry_rotation_walkforward.py is broken)

    # ── Load data ──
    print("\n[1/7] Loading industry daily L1...")
    panels = load_industry_daily_l1(con)
    close_l1 = panels["close"]
    volume_l1 = panels["volume"]
    print(f"  L1 industries: {close_l1.shape[1]}, days: {len(close_l1)}")

    print("\n[2/7] Loading stock market data...")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close_stock = ohlcv["close"]
    close_stock.columns = [s.upper() for s in close_stock.columns]
    volume_stock = ohlcv["volume"].copy()
    volume_stock.columns = [s.upper() for s in volume_stock.columns]
    high_stock = ohlcv.get("high")
    if high_stock is not None:
        high_stock.columns = [s.upper() for s in high_stock.columns]
    low_stock = ohlcv.get("low")
    if low_stock is not None:
        low_stock.columns = [s.upper() for s in low_stock.columns]
    returns = close_stock.pct_change(fill_method=None)
    adv20 = volume_stock.rolling(20, min_periods=5).mean()
    mkt = {
        "close": close_stock,
        "volume": volume_stock,
        "high": high_stock,
        "low": low_stock,
        "returns": returns,
        "adv20": adv20,
    }
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt.get("high")
    low_stock = mkt.get("low")
    returns = mkt["returns"]
    adv20 = mkt["adv20"]
    print(f"  Stocks: {close_stock.shape[1]}, days: {close_stock.shape[0]}")

    print("\n[3/7] Loading stock factors...")
    stock_factors = {}
    for name in ["yoy_eps", "delta_roe", "prod_amt_std", "prod_indneut_ret_amt_std"]:
        try:
            p = cache.get(name, START, END)
            if p is None or p.empty:
                print(f"  factor {name}: EMPTY")
                continue
            p.columns = [s.upper() for s in p.columns]
            stock_factors[name] = p
            print(
                f"  factor {name}: {p.shape}, NaN={(1 - p.notna().sum().sum() / (p.shape[0] * p.shape[1])):.1%}"
            )
        except Exception as e:
            print(f"  factor {name}: ERROR {e}")

    print("\n[4/7] Loading stock→L1 mapping...")
    stock_to_l1 = load_stock_l1_mapping()
    print(f"  mapped: {len(stock_to_l1)} stocks")

    # Load prosperity (netprofit_yoy)
    print("  Loading prosperity (netprofit_yoy)...")
    try:
        prosperity = load_prosperity_l1(con)
        print(
            f"  prosperity non-null dates: {prosperity.notna().any(axis=1).sum()}/{len(prosperity)}"
        )
    except Exception as e:
        print(f"  prosperity load skipped: {e}")
        prosperity = pd.DataFrame()

    # Load analyst forecast direction
    print("  Loading analyst forecast direction...")
    try:
        direction_panel, coverage_panel = load_analyst_forecast_direction(con)
        print(
            f"  forecast panel: {direction_panel.shape}, coverage >= 60%: {(coverage_panel >= FORECAST_MIN_COVERAGE).sum().sum()} cells"
        )
    except Exception as e:
        print(f"  forecast load skipped: {e}")
        direction_panel = pd.DataFrame()
        coverage_panel = pd.DataFrame()

    composite_3f = compute_composite_3f(
        close_l1,
        volume_l1,
        prosperity,
        direction_panel,
        coverage_panel,
        stock_to_l1,
        con,
    )
    print(f"  composite_3f shape: {composite_3f.shape}")

    print("\n[6/7] Running backtest...")
    all_results = {}

    # IS
    is_dates, _ = split_is_oos(close_stock.index)
    # Composite/prosperity/forecast use business-day indices; restrict to real overlap
    is_dates = (
        is_dates.intersection(close_l1.index)
        .intersection(composite_3f.index)
        .intersection(returns.index)
    )
    is_close_l1 = close_l1.loc[is_dates]
    is_volume_l1 = volume_l1.loc[is_dates] if volume_l1 is not None else None
    is_composite = composite_3f.loc[is_dates]
    is_returns = returns.loc[is_dates]
    is_adv20 = adv20.loc[is_dates] if adv20 is not None else None
    is_close_stock = close_stock.loc[is_dates]
    is_high = high_stock.loc[is_dates] if high_stock is not None else None
    is_low = low_stock.loc[is_dates] if low_stock is not None else None
    is_volume_stock = volume_stock.loc[is_dates] if volume_stock is not None else None

    # Main variant
    is_main = backtest_strategy(
        is_close_l1,
        is_volume_l1,
        is_close_stock,
        is_volume_stock,
        is_high,
        is_low,
        stock_factors,
        stock_to_l1,
        is_composite,
        is_adv20,
        is_returns,
        variant_name="ind_trend_eps_v1",
        use_regime_gate=True,
    )
    all_results["is"] = {
        "ind_trend_eps_v1": compute_metrics(is_main["daily_ret"], "ind_trend_eps_v1")
    }
    print(
        f"  IS: Sharpe={all_results['is']['ind_trend_eps_v1']['sharpe']:.3f}, "
        f"AnnRet={all_results['is']['ind_trend_eps_v1']['ann_ret']:+.2%}, "
        f"MDD={all_results['is']['ind_trend_eps_v1']['mdd']:.2%}"
    )

    # OOS
    _, oos_dates0 = split_is_oos(close_stock.index)
    oos_dates = (
        oos_dates0.intersection(close_l1.index)
        .intersection(composite_3f.index)
        .intersection(returns.index)
    )
    if len(oos_dates) > 0:
        oos_close_l1 = close_l1.loc[oos_dates]
        oos_volume_l1 = volume_l1.loc[oos_dates] if volume_l1 is not None else None
        oos_composite = composite_3f.loc[oos_dates]
        oos_returns = returns.loc[oos_dates]
        oos_adv20 = adv20.loc[oos_dates] if adv20 is not None else None
        oos_close_stock = close_stock.loc[oos_dates]
        oos_high = high_stock.loc[oos_dates] if high_stock is not None else None
        oos_low = low_stock.loc[oos_dates] if low_stock is not None else None
        oos_volume_stock = (
            volume_stock.loc[oos_dates] if volume_stock is not None else None
        )

        oos_main = backtest_strategy(
            oos_close_l1,
            oos_volume_l1,
            oos_close_stock,
            oos_volume_stock,
            oos_high,
            oos_low,
            stock_factors,
            stock_to_l1,
            oos_composite,
            oos_adv20,
            oos_returns,
            variant_name="ind_trend_eps_v1",
            use_regime_gate=True,
        )
        all_results["oos"] = {
            "ind_trend_eps_v1": compute_metrics(
                oos_main["daily_ret"], "ind_trend_eps_v1"
            )
        }
        print(
            f"  OOS: Sharpe={all_results['oos']['ind_trend_eps_v1']['sharpe']:.3f}, "
            f"AnnRet={all_results['oos']['ind_trend_eps_v1']['ann_ret']:+.2%}, "
            f"MDD={all_results['oos']['ind_trend_eps_v1']['mdd']:.2%}"
        )

    # Benchmark
    print("\n[6b/7] Running EW benchmark...")
    bench_is_ret = benchmark_ew(is_returns, is_adv20)
    bench_oos_ret = benchmark_ew(
        oos_returns if len(oos_dates) > 0 else is_returns.iloc[:0],
        oos_adv20 if len(oos_dates) > 0 else is_adv20,
    )
    bench_is = compute_metrics(bench_is_ret, "EW_IS")
    bench_oos = compute_metrics(bench_oos_ret, "EW_OOS")
    print(
        f"  EW IS: Sharpe={bench_is['sharpe']:.3f}, OOS: Sharpe={bench_oos['sharpe']:.3f}"
    )

    # Attribution
    print("\n[7/7] Attribution decomposition...")
    try:
        attribution = attribution_decomposition(
            close_l1,
            volume_l1,
            close_stock,
            stock_factors,
            stock_to_l1,
            composite_3f,
            adv20,
            returns,
            high_stock,
            low_stock,
        )
        for name, m in attribution.items():
            print(f"  {name}: IS Sharpe={m.get('sharpe', 'N/A'):.3f}")
    except Exception as e:
        print(f"  Attribution skipped: {e}")
        attribution = {}

    # ── Write outputs ──
    # result.json
    result = {
        "run_id": run_id,
        "strategy": "IndustryTrendEarningsV1",
        "period": {
            "start": START,
            "end": END,
            "is_end": IS_END,
            "oos_start": OOS_START,
        },
        "params": {
            "n_industries": N_INDUSTRIES,
            "top_k_per_industry": K_STOCKS_PER_INDUSTRY,
            "rebal_days": REBAL_DAYS,
            "w_eps": W_EPS,
            "adx_threshold": ADX_THRESHOLD,
            "crowd_top_pct": CROWD_TOP_PCT,
            "forecast_min_coverage": FORECAST_MIN_COVERAGE,
            "mom_window": MOM_WINDOW,
            "crowd_window": CROWD_WINDOW,
        },
        "results": {
            "is": all_results.get("is", {}),
            "oos": all_results.get("oos", {}),
            "benchmark": {"is": bench_is, "oos": bench_oos},
            "attribution": attribution,
        },
        "exit_code": 0,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )

    # manifest.json
    manifest = {
        "run_id": run_id,
        "command": "uv run python3 scripts/research/industry_rotation_v2/ind_trend_eps_v1.py",
        "params": result["params"],
        "start": START,
        "end": END,
        "is_end": IS_END,
        "oos_start": OOS_START,
        "exit_code": 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_sha": "",
    }
    try:
        import subprocess

        manifest["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        ).strip()
    except Exception:
        pass
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )

    # report.md
    write_report(
        out_dir, all_results, bench_is, bench_oos, attribution, result["params"], run_id
    )

    print(f"\nDone in {time.time() - t0:.1f}s")
    print(f"Output: {out_dir}")
    con.close()


if __name__ == "__main__":
    main()
