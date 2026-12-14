"""JQ abstract factor name → FactorCache column mapping.

80 JQ abstract factor names used across 71 strategies.
Each maps to one of:
  - A direct FactorCache column name (e.g. "pb_ratio")
  - A ``_computed_`` prefix meaning "compute on the fly from OHLCV panels"
  - A ``_meta_`` prefix meaning "derive from stock_valuation meta panel"
  - ``None`` meaning "no mapping available — strategy un-runnable"

Usage::

    from analysis_v2.strategies.jq.factor_map import JQ_FACTOR_MAP, resolve_jq_factors
    mapped = JQ_FACTOR_MAP.get("low_vol")  # → "neg_close_vol_20"
"""

from __future__ import annotations

# ── Computed factor helper ──────────────────────────────────────────────────
# These are calculated on-the-fly from close/volume panels.
# The actual computation is in compute_computed_factors() below.

# ── The Map ─────────────────────────────────────────────────────────────────

JQ_FACTOR_MAP: dict[str, str | None] = {
    # ── Momentum / Return ──────────────────────────────────────────────
    "mom": "_computed_mom20",
    "mom5": "_computed_mom5",
    "mom_5d": "_computed_mom5",
    "mom10": "_computed_mom10",
    "mom20": "_computed_mom20",
    "mom_20d": "_computed_mom20",
    "mom60": "_computed_mom60",
    "mom_60d": "_computed_mom60",
    "momentum": "momentum",  # direct FactorCache hit
    "mom_log": "_computed_mom_log",
    "mom_1y": "mom_1y",
    # ── Reversal ───────────────────────────────────────────────────────
    "reversal": "_computed_rev10",
    "rev_1d": "_computed_rev1",
    "rev_5d": "_computed_rev5",
    "rev_20d": "_computed_rev20",
    "short_rev": "_computed_rev5",
    "rev_groupz": "_computed_rev10",
    # ── Volume / Liquidity ─────────────────────────────────────────────
    "davol": "_computed_davol",
    "tvstd": "_computed_tvstd",
    "cv_stable": "_computed_cv_stable",
    "vol_break": "_computed_vol_break",
    "vol_decay": "_computed_vol_decay",
    "volmom": "_computed_volmom",
    # ── Valuation / Meta ───────────────────────────────────────────────
    "value": "_meta_pb_rank",
    "pb": "_meta_pb_rank",
    "value_pb": "_meta_pb_rank",
    "ep": "_meta_ep_rank",
    "dividend": "dividend_yield_ratio",
    "small_cap": "_meta_small_cap_rank",
    "low_amount": "_meta_small_cap_rank",  # approximation: 小市值≈低成交额
    "cash": "cash_flow_to_price_ratio",
    # ── Quality / Growth / Profit ──────────────────────────────────────
    "quality": "dim_quality",
    "profit": "defense_profitability",
    "growth": "yoy_eps_q",
    "analyst": "yoy_eps_q",  # best-effort
    "debt": "debt_asset_ratio",
    # ── Money Flow ─────────────────────────────────────────────────────
    "money_flow": "raw_money_flow_large_net_inflow_lag0",
    "flow": "raw_money_flow_large_net_inflow_lag0",
    "flow_20": "raw_money_flow_large_net_inflow_lag0",  # best available: use lag0
    "flow_intensity": "raw_money_flow_large_net_inflow_lag0",
    "flow_reversal": "_computed_flow_reversal",
    "flow_surge": "raw_money_flow_super_large_net_inflow_lag0",
    "north_flow": "raw_money_flow_large_net_inflow_lag0",
    "smart_money": "raw_money_flow_large_net_inflow_lag0",
    "value_flow": "raw_money_flow_large_net_inflow_lag0",
    # ── Technical / Pattern ────────────────────────────────────────────
    "tech_break": "_computed_52w_close_rank",  # not in cache, compute
    "pv_corr": "corr_c10_amt20",
    "pv_bivar": "corr_c10_vol60",
    "corr_log": "_computed_corr_log",
    "atr": "_computed_atr14",
    "low_vol": "_computed_neg_atr14",
    "low_vol_long": "_computed_neg_atr6",
    "ema": "_computed_ema12",
    "old_ema_placeholder": "_computed_ema12",
    "vwap": "prod_vwap_price_std",
    "vwap_amount": "prod_vwap_vol_combo",
    "mcts": None,
    "mcts_cv": None,
    "mcts_ensemble": None,
    "ar": None,
    "residual": "residual_volatility",
    "resvol": "residual_volatility",
    # ── Market Micro / Event ───────────────────────────────────────────
    "lhb_sentiment": None,
    "lhb_buy_margin": None,
    "lhb_1m_margin": None,
    "cross_flow": None,
    "hsgt_delta": None,
    "margin_delta": None,
    "margin_repay": None,
    "north_div": None,
    "hold_mom": None,
    "hold_change": None,
    "value_mom": None,
    # ── Calendar / Special ─────────────────────────────────────────────
    "calendar_total": None,
    "month_end": None,
    "pre_holiday": None,
    # ── MPC / ML ───────────────────────────────────────────────────────
    "mpc": None,
    "mpc_pe": None,
    "mpc_voladj": None,
    "mpc_pe_voladj": None,
    "roe_reversal": None,
    "bps_indneut": None,
    "np_skew": None,
    # ── Turnover / Limit ───────────────────────────────────────────────
    "turnover_limit": "_computed_ln_turn",
}

# ── Helpers ─────────────────────────────────────────────────────────────────

COMPUTED_PREFIX = "_computed_"
META_PREFIX = "_meta_"


def is_mappable(abstract_name: str) -> bool:
    """Check if an abstract JQ factor name can be resolved."""
    mapped = JQ_FACTOR_MAP.get(abstract_name)
    return mapped is not None


def is_computed(abstract_name: str) -> bool:
    """Check if the resolved factor is computed (not in FactorCache)."""
    mapped = JQ_FACTOR_MAP.get(abstract_name, "")
    return isinstance(mapped, str) and mapped.startswith(COMPUTED_PREFIX)


def is_meta_derived(abstract_name: str) -> bool:
    mapped = JQ_FACTOR_MAP.get(abstract_name, "")
    return isinstance(mapped, str) and mapped.startswith(META_PREFIX)


def resolve_factor_name(abstract_name: str) -> str | None:
    """Resolve abstract JQ factor name to FactorCache column name or computed key."""
    return JQ_FACTOR_MAP.get(abstract_name)


# ── Computed Factor Computation ─────────────────────────────────────────────


def compute_computed_factors(
    close,
    volume=None,
    amount=None,
    pool: dict[str, object] | None = None,
) -> dict[str, object]:
    """Compute all ``_computed_`` factors from OHLCV panels.

    Parameters
    ----------
    close : pd.DataFrame
        Wide panel (date × symbol) of close prices.
    volume : pd.DataFrame, optional
        Wide panel of volume.
    amount : pd.DataFrame, optional
        Wide panel of trading amount.
    pool : dict, optional
        Existing factor pool to augment.

    Returns
    -------
    dict
        Factor pool with computed factors added.
    """
    if pool is None:
        pool = {}

    import numpy as np
    import pandas as pd

    # Returns-based
    pool["_computed_mom5"] = close.pct_change(5)
    pool["_computed_mom10"] = close.pct_change(10)
    pool["_computed_mom20"] = close.pct_change(20)
    pool["_computed_mom60"] = close.pct_change(60)
    pool["_computed_mom_log"] = np.log(close / close.shift(20))
    pool["_computed_rev1"] = -close.pct_change(1)
    pool["_computed_rev5"] = -close.pct_change(5)
    pool["_computed_rev10"] = -close.pct_change(10)
    pool["_computed_rev20"] = -close.pct_change(20)

    # Volume-based
    if volume is not None:
        vol_ma20 = volume.rolling(20, min_periods=5).mean()
        pool["_computed_davol"] = volume / vol_ma20.replace(0, np.nan)
        vol_std20 = volume.rolling(20, min_periods=5).std()
        pool["_computed_cv_stable"] = -(vol_std20 / vol_ma20.replace(0, np.nan))

    if amount is not None:
        pool["_computed_tvstd"] = -amount.rolling(10, min_periods=5).std()
        pool["_computed_vol_break"] = amount / amount.rolling(
            20, min_periods=5
        ).mean().replace(0, np.nan)

    # ATR (element-wise 2D True Range normalized by close; np.fmax avoids NaN propagation)
    high = pool.get("high", close)
    low = pool.get("low", close)
    prev_close = close.shift(1)
    tr = np.fmax(
        np.fmax(high - low, (high - prev_close).abs()),
        (low - prev_close).abs(),
    )
    rel_tr = tr / close.replace(0, np.nan)
    pool["_computed_atr14"] = rel_tr.rolling(14, min_periods=5).mean()
    pool["_computed_neg_atr14"] = -pool["_computed_atr14"]
    pool["_computed_neg_atr6"] = -rel_tr.rolling(6, min_periods=3).mean()

    # EMA bias (dimensionless relative deviation instead of raw price level)
    ema12 = close.ewm(span=12, adjust=False).mean()
    pool["_computed_ema12"] = close / ema12.replace(0, np.nan) - 1.0

    # 52-week close rank (fifty_two_week_close_rank)
    # rank of current close within past 252 days
    pool["_computed_52w_close_rank"] = close.rolling(252, min_periods=60).apply(
        lambda x: (
            (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-10)
            if x.max() > x.min()
            else 0.5
        ),
        raw=False,
    )

    # Flow reversal
    pool["_computed_flow_reversal"] = -pool.get(
        "raw_money_flow_large_net_inflow_lag0",
        pd.DataFrame(0.0, index=close.index, columns=close.columns),
    )
    pool["_computed_corr_log"] = np.log(
        close.rolling(20, min_periods=10)
        .corr(
            pool.get(
                "_computed_davol",
                pd.DataFrame(1.0, index=close.index, columns=close.columns),
            )
        )
        .clip(lower=0.001)
    )

    # Turnover
    pool["_computed_ln_turn"] = np.log(
        pool.get(
            "turnover_ratio",
            pd.DataFrame(1.0, index=close.index, columns=close.columns),
        ).clip(lower=0.001)
    )

    # Vol decay
    pool["_computed_vol_decay"] = -close.pct_change(20).rolling(20, min_periods=5).std()

    # Vol mom
    vol_series = pool.get(
        "_computed_davol",
        volume
        if volume is not None
        else pd.DataFrame(1.0, index=close.index, columns=close.columns),
    )
    pool["_computed_volmom"] = vol_series / vol_series.rolling(
        20, min_periods=5
    ).mean().replace(0, np.nan)

    return pool


def compute_meta_factors(
    meta_panel,
    close_index,
    pool: dict[str, object] | None = None,
) -> dict[str, object]:
    """Compute ``_meta_`` factors from stock_valuation meta panel.

    Parameters
    ----------
    meta_panel : dict of {str: pd.DataFrame}
        Output of FactorCache.load_meta_panel("stock_valuation", ...).
        Each DataFrame has columns: symbol, pb_ratio, pe_ratio, market_cap (, etc).
    close_index : pd.DatetimeIndex
        Date index to align meta factors to.
    pool : dict, optional
        Existing factor pool to augment.

    Returns
    -------
    dict
        Factor pool with meta-derived factors (``_meta_pb_rank``,
        ``_meta_ep_rank``, ``_meta_small_cap_rank``) added.
    """
    if pool is None:
        pool = {}

    import numpy as np
    import pandas as pd

    from analysis_v2.factors.cross_section_ops import safe_rank

    dates = sorted(meta_panel.keys())
    if not dates:
        return pool

    # Get symbols from first date
    first = meta_panel[dates[0]]
    all_symbols = sorted(
        set().union(*(set(df["symbol"].unique()) for df in meta_panel.values()))
    )

    pb_wide = pd.DataFrame(np.nan, index=close_index, columns=all_symbols)
    pe_wide = pd.DataFrame(np.nan, index=close_index, columns=all_symbols)
    mc_wide = pd.DataFrame(np.nan, index=close_index, columns=all_symbols)

    for d in dates:
        df = meta_panel[d]
        if d not in close_index:
            continue
        for _, row in df.iterrows():
            sym = str(row.get("symbol", ""))
            if sym in all_symbols:
                for col, val in zip(
                    ["pb_ratio", "pe_ratio", "market_cap"], [pb_wide, pe_wide, mc_wide], strict=False
                ):
                    v = row.get(col, np.nan)
                    if pd.notna(v) and v > 0:
                        val.loc[d, sym] = v

    for panel in [pb_wide, pe_wide, mc_wide]:
        panel.replace(0, np.nan, inplace=True)
        panel.ffill(inplace=True)
        panel.replace(0, np.nan, inplace=True)

    pool["_meta_pb_rank"] = -safe_rank(pb_wide.replace(0, np.nan))
    pool["_meta_ep_rank"] = safe_rank(1.0 / pe_wide.replace(0, np.nan).clip(lower=0.1))
    pool["_meta_small_cap_rank"] = -safe_rank(mc_wide.replace(0, np.nan))

    return pool


__all__ = [
    "COMPUTED_PREFIX",
    "JQ_FACTOR_MAP",
    "META_PREFIX",
    "compute_computed_factors",
    "is_computed",
    "is_mappable",
    "is_meta_derived",
    "resolve_factor_name",
]
