"""Candidate expansion: 4 new macro/regime signals NOT in the v1.0 set.

The v1.0 set covered: gold, oil, bond, fx, shibor, market_breadth,
industry_crowding, limit_up_count. This file adds 4 more orthogonal
macro signals per plan section 1:
    - m2_supply_growth   (liquidity)
    - cpi_inflation      (inflation pressure)
    - pmi_manufacturing  (growth cycle)
    - north_capital_flow (foreign risk appetite)

All four are pure macro time-series broadcast to all stock symbols,
plan-compliant (not cross-sectional, not alpha).

Outputs a `expansion_signals.json` consumed by p_expansion.py.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

MACRO_BASE = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily"
)


# Publication lag (calendar days) — used to construct known_at / PIT
PUBLISH_LAG = {
    "m2_supply_growth": 12,
    "cpi_inflation": 9,
    "pmi_manufacturing": 1,
    "north_capital_flow": 1,  # T+1 daily
}


def _read_macro_table(table_dir: str, value_col: str) -> pd.Series:
    """Read a (possibly schema-drifted) daily macro table.

    Bypasses pyarrow.dataset (which dies on inconsistent date column
    types across files). Reads each partition file individually,
    extracts value_col + partition date, and concatenates.
    """
    base = MACRO_BASE / table_dir
    if not base.is_dir():
        logger.warning("macro table not found: %s", base)
        return pd.Series(dtype=float)

    series_list: list[pd.Series] = []
    for date_dir in sorted(base.glob("date=*")):
        date_str = date_dir.name.replace("date=", "")
        for f in date_dir.glob("*.parquet"):
            try:
                pf = pq.ParquetFile(str(f))
                tbl = pf.read()
            except Exception as e:
                logger.debug("skip %s: %s", f, e)
                continue
            df = tbl.to_pandas()
            if value_col not in df.columns:
                continue
            v = df[value_col]
            # Some files have a `date` col, some don't (use partition)
            v = pd.to_numeric(v, errors="coerce")
            v = v.dropna()
            if v.empty:
                continue
            idx = pd.DatetimeIndex([pd.Timestamp(date_str)] * len(v))
            series_list.append(pd.Series(v.values, index=idx, name=value_col))

    if not series_list:
        return pd.Series(dtype=float)
    full = pd.concat(series_list).sort_index()
    return full[~full.index.duplicated(keep="last")]


def build_m2_supply_growth(start: str, end: str) -> pd.Series:
    """M2 year-on-year growth rate (%). Monthly macro, ffill to daily.

    Economic logic for gate: M2 YoY > 9% indicates accommodative monetary
    environment that supports risk-asset valuation. T-12 publish lag.
    """
    raw = _read_macro_table("m2_supply", "m2_yoy")
    if raw.empty:
        return raw
    raw = raw[~raw.index.duplicated(keep="last")]
    daily_idx = pd.date_range(start, end, freq="D")
    s = raw.reindex(daily_idx).ffill()
    s = s.rename("m2_supply_growth")
    return s.dropna()


def build_cpi_inflation(start: str, end: str) -> pd.Series:
    """CPI year-on-year (%). Monthly, ffill to daily.

    Economic logic for gate: CPI YoY < 3% is the soft-inflation zone
    that does not trigger monetary tightening. T-9 publish lag.
    """
    raw = _read_macro_table("cpi_data", "cpi_yoy")
    if raw.empty:
        return raw
    raw = raw[~raw.index.duplicated(keep="last")]
    daily_idx = pd.date_range(start, end, freq="D")
    s = raw.reindex(daily_idx).ffill()
    s = s.rename("cpi_inflation")
    return s.dropna()


def build_pmi_manufacturing(start: str, end: str) -> pd.Series:
    """NBS Manufacturing PMI (level). Monthly, ffill to daily.

    Economic logic for gate: PMI > 50 is the official expansion/contraction
    threshold. Above 50 = manufacturing expanding, risk-on. T-1 publish lag.
    """
    raw = _read_macro_table("pmi_index", "pmi_manufacturing")
    if raw.empty:
        return raw
    raw = raw[~raw.index.duplicated(keep="last")]
    daily_idx = pd.date_range(start, end, freq="D")
    s = raw.reindex(daily_idx).ffill()
    s = s.rename("pmi_manufacturing")
    return s.dropna()


def build_north_capital_flow(start: str, end: str) -> pd.Series:
    """20-day rolling net inflow of northbound capital (亿元).

    Economic logic for gate: cumulative 20d north_net_inflow > 0 indicates
    sustained foreign risk appetite, consistent with risk-on. T+1 known.
    """
    raw = _read_macro_table("north_money", "north_net_inflow")
    if raw.empty:
        # Fallback: sh + sz
        sh = _read_macro_table("north_money", "sh_north_net_inflow")
        sz = _read_macro_table("north_money", "sz_north_net_inflow")
        if sh.empty and sz.empty:
            return pd.Series(dtype=float)
        raw = sh.add(sz, fill_value=0)
    raw = raw[~raw.index.duplicated(keep="last")]
    # Daily: 20-day rolling sum
    s = raw.rolling(20, min_periods=5).sum().rename("north_capital_flow")
    return s.dropna()


# ── P1 freeze rules (on/off with economic logic) ──────────────

EXPANSION_FREEZE_RULES = {
    "m2_supply_growth": {
        "version": "v1.0",
        "rule": "gate_on = (m2_supply_growth > 9.0)",
        "threshold": 9.0,
        "frequency": "monthly_ffill_daily",
        "publish_lag_days": 12,
        "economic_logic": (
            "M2 YoY > 9% indicates accommodative monetary environment "
            "that supports risk-asset valuation. Below 9% = tightening, "
            "risk-off lean."
        ),
    },
    "cpi_inflation": {
        "version": "v1.0",
        "rule": "gate_on = (cpi_inflation < 3.0)",
        "threshold": 3.0,
        "frequency": "monthly_ffill_daily",
        "publish_lag_days": 9,
        "economic_logic": (
            "CPI YoY < 3% is the soft-inflation zone that does not trigger "
            "PBoC tightening. Above 3% raises rate-hike risk, risk-off lean."
        ),
    },
    "pmi_manufacturing": {
        "version": "v1.0",
        "rule": "gate_on = (pmi_manufacturing > 50.0)",
        "threshold": 50.0,
        "frequency": "monthly_ffill_daily",
        "publish_lag_days": 1,
        "economic_logic": (
            "PMI > 50 is the official manufacturing expansion/contraction "
            "threshold. Above 50 = manufacturing expanding, supports earnings."
        ),
    },
    "north_capital_flow": {
        "version": "v1.0",
        "rule": "gate_on = (north_capital_flow_20d > 0)",
        "threshold": 0.0,
        "frequency": "daily_20d_rolling_sum",
        "publish_lag_days": 1,
        "economic_logic": (
            "Cumulative 20d northbound net inflow > 0 indicates sustained "
            "foreign risk appetite; negative = foreign rotation out."
        ),
    },
}


# (name, builder, known_at_lag, description)
EXPANSION_CANDIDATES = [
    (
        "m2_supply_growth",
        build_m2_supply_growth,
        12,
        "M2 YoY growth (%, monthly ffill); liquidity cycle",
    ),
    (
        "cpi_inflation",
        build_cpi_inflation,
        9,
        "CPI YoY (%, monthly ffill); inflation pressure",
    ),
    (
        "pmi_manufacturing",
        build_pmi_manufacturing,
        1,
        "NBS Manufacturing PMI (level, monthly ffill); growth cycle",
    ),
    (
        "north_capital_flow",
        build_north_capital_flow,
        1,
        "Northbound 20d net inflow (亿, daily); foreign risk appetite",
    ),
]

# ── Wave 3: volatility regime, money flow, super-large order ─────


def _read_duckdb_table(
    table_dir: str,
    sql_agg: str,
    start: str,
    end: str,
) -> pd.Series:
    """Read a hive-partitioned daily table via DuckDB with aggregation.

    Args:
        table_dir: relative path under MARKET_DATA_DAILY, e.g. 'money_flow'
        sql_agg: DuckDB aggregation SQL (without SELECT or GROUP BY), e.g.
            'sum(net_inflow) as val'
        start, end: date range
    Returns:
        pd.Series indexed by date
    """

    import duckdb
    import pandas as pd

    root = MACRO_BASE / table_dir
    if not root.is_dir():
        return pd.Series(dtype=float)

    conn = duckdb.connect()
    try:
        sql = f"""
            SELECT date_trunc('day', date) as day, {sql_agg}
            FROM read_parquet('{root}/date=*/*.parquet',
                              hive_partitioning=true, union_by_name=true)
            WHERE date >= '{start}'::date AND date <= '{end}'::date
            GROUP BY date_trunc('day', date)
            ORDER BY day
        """
        df = conn.execute(sql).df()
    except Exception as e:
        logger.warning("DuckDB read %s failed: %s", table_dir, e)
        return pd.Series(dtype=float)
    finally:
        conn.close()

    if df.empty or "val" not in df.columns:
        return pd.Series(dtype=float)
    s = df.set_index("day")["val"].sort_index()
    s = s.dropna()
    # Clean infinite values
    return s.replace([np.inf, -np.inf], np.nan).dropna()


def build_csi300_vol_regime(start: str, end: str) -> pd.Series:
    """CSI300 20d realized vol z-score (60d window).

    Gate rule: z < 1.0 = normal vol regime, risk-on compatible.
    z >= 1.0 = high vol regime, gate off.

    Economic logic: realized vol is the most direct measure of market
    stress. When 20d vol exceeds 1-sigma above its 60d trailing mean,
    leverage-constrained strategies (market-making, trend-following)
    underperform regardless of direction.
    """
    import duckdb

    root = MACRO_BASE / "index_daily"
    conn = duckdb.connect()
    try:
        df = conn.execute(f"""
            SELECT date_trunc('day', date) as day, close
            FROM read_parquet('{root}/date=*/*.parquet',
                              hive_partitioning=true, union_by_name=true)
            WHERE ts_code = '000300.SH'
              AND date >= '{start}'::date AND date <= '{end}'::date
            ORDER BY day
        """).df()
    except Exception as e:
        logger.warning("CSI300 vol read failed: %s", e)
        return pd.Series(dtype=float)
    finally:
        conn.close()

    if df.empty:
        return pd.Series(dtype=float)
    close = df.set_index("day")["close"].sort_index()
    log_ret = np.log(close / close.shift(1)).dropna()
    vol_20 = log_ret.rolling(20, min_periods=10).std() * (252**0.5)
    # Rolling z-score
    mean = vol_20.rolling(60, min_periods=20).mean()
    std = vol_20.rolling(60, min_periods=20).std()
    z = (vol_20 - mean) / std.replace(0, np.nan)
    z = z.replace([np.inf, -np.inf], np.nan)
    return z.rename("csi300_vol_regime").dropna()


def build_money_flow_ratio(start: str, end: str) -> pd.Series:
    """Market-wide net money flow ratio, 5d smoothed.

    For each day: net_inflow / (total_buy + total_sell). Positive = buy
    pressure, negative = sell pressure. 5d rolling mean.
    5d smoothing.

    Gate rule: ratio > -0.05 = not extreme selling, gate on.
    ratio <= -0.05 = extreme selling regime, risk-off.

    Economic logic: when market-wide net flow ratio is deeply negative,
    broad-based selling pressure overwhelms stock-picking alpha.
    """
    s = _read_duckdb_table(
        "money_flow",
        "sum(net_inflow) / nullif(sum(abs(net_inflow)), 0) as val",
        start,
        end,
    )
    if s.empty:
        return s
    # 5d rolling mean
    s = s.rolling(5, min_periods=3).mean()
    return s.rename("money_flow_ratio").dropna()


def build_super_large_order_ratio(start: str, end: str) -> pd.Series:
    """Super-large order net inflow ratio, 5d smoothed.

    super_large_net_inflow / total_market_net_inflow_abs.

    Gate rule: ratio > 0 = super-large (institutional) buyers are net
    buying, risk-on. ratio <= 0 = institutions net selling, risk-off.

    Economic logic: 超级大户 order flow is the closest proxy to
    institutional A-share trading. When they are net buyers, the
    institutional channel is risk-on.
    """
    s = _read_duckdb_table(
        "money_flow",
        "sum(super_large_net_inflow) / nullif(sum(abs(net_inflow)), 0) as val",
        start,
        end,
    )
    if s.empty:
        return s
    s = s.rolling(5, min_periods=3).mean()
    return s.rename("super_large_order_ratio").dropna()


# ── Wave 3 freeze rules ──────────────────────────────────────────

EXPANSION_FREEZE_RULES.update(
    {
        "csi300_vol_regime": {
            "version": "v1.0",
            "rule": "gate_on = (csi300_vol_regime < 1.0)",
            "threshold": 1.0,
            "frequency": "daily",
            "publish_lag_days": 0,
            "economic_logic": (
                "CSI300 20d realized vol z-score < 1.0 indicates normal vol "
                "regime where leverage-constrained strategies can operate. "
                "z >= 1.0 = high vol stress, risk-off preferred."
            ),
        },
        "money_flow_ratio": {
            "version": "v1.0",
            "rule": "gate_on = (money_flow_ratio > -0.05)",
            "threshold": -0.05,
            "frequency": "daily_5d_rolling",
            "publish_lag_days": 0,
            "economic_logic": (
                "Market-wide net money flow ratio > -5% (5d smoothed) indicates "
                "selling pressure is not extreme. Below -5% = panic/forced selling, "
                "stock-picking alpha destroyed."
            ),
        },
        "super_large_order_ratio": {
            "version": "v1.0",
            "rule": "gate_on = (super_large_order_ratio > 0)",
            "threshold": 0.0,
            "frequency": "daily_5d_rolling",
            "publish_lag_days": 0,
            "economic_logic": (
                "Super-large (institutional) net inflow ratio > 0 means "
                "institutions are net buyers. This is the cleanest proxy for "
                "A-share institutional risk appetite."
            ),
        },
    }
)

EXPANSION_CANDIDATES.extend(
    [
        (
            "csi300_vol_regime",
            build_csi300_vol_regime,
            0,
            "CSI300 20d realized vol z-score (60d window); market-stress proxy",
        ),
        (
            "money_flow_ratio",
            build_money_flow_ratio,
            0,
            "Market-wide net money flow ratio, 5d smoothed; sell-pressure proxy",
        ),
        (
            "super_large_order_ratio",
            build_super_large_order_ratio,
            0,
            "Super-large order net inflow ratio, 5d smoothed; institutional flow proxy",
        ),
    ]
)
