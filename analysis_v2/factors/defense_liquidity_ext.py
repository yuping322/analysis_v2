"""
流动性扩展因子 — 来自 evaluate_defense_alpha_theme.py add_liquidity_factors

因子:
    liquidity_turnover: 换手率
    liquidity_turnover_ma5/20: 换手率 MA
    liquidity_turnover_rank: 换手率百分位排名
    liquidity_turnover_price_corr: 量价背离
    liquidity_amihud: Amihud 非流动性
    liquidity_amihud_ma20: Amihud 滚动均值
    liquidity_amihud_rank: Amihud 百分位排名
    liquidity_amt_per_share: 每股成交额
    liquidity_amt_per_share_ma20: 每股成交额 MA
    liquidity_liq_beta_60/120: 流动性 beta

依赖: stock_daily + stock_valuation 数据
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core import FactorCache
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry
from .defense_panel_base import DefenseBatchFactor

WARMUP_MARGIN = 60

logger = logging.getLogger(__name__)


def _load_val_series(symbol, col, end_date=None, count=500):
    """从 valuation parquet 加载序列。"""
    cache = FactorCache()
    if end_date and count:
        from datetime import timedelta

        end_dt = pd.to_datetime(end_date)
        start_dt = end_dt - timedelta(days=int(count * 1.5))
        start = start_dt.strftime("%Y-%m-%d")
    else:
        start = "2000-01-01"

    panel = cache.load_meta_panel("stock_valuation", start, end_date)
    if not isinstance(panel, dict) or not panel:
        return None

    sym = symbol.lower().strip()
    items = []
    for date_str, df in panel.items():
        if col not in df.columns:
            continue
        sub = df[df["symbol"].str.lower().str.strip() == sym]
        if not sub.empty:
            items.append((pd.Timestamp(date_str), sub.iloc[0][col]))

    if not items:
        return None

    result = pd.Series(dict(items)).sort_index()
    if count and len(result) > count:
        result = result.iloc[-count:]
    return result


# ── 1. liquidity_turnover ─────────────────────────────────────


@FactorRegistry.register("liquidity_turnover", aliases=["LIQUIDITY_TURNOVER"])
class LiquidityTurnoverFactor(FactorBase):
    """换手率 (turnover_ratio)。"""

    name = "liquidity_turnover"
    category = "defense_liquidity"
    description = "流动性 — 换手率"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        s = _load_val_series(
            symbol, "turnover_ratio", end_date=end_date, count=count or 250
        )
        if s is None or s.empty:
            # Try turnover_rate from stock_daily
            s = _load_daily_turnover(symbol, end_date=end_date, count=count or 250)
        if s is None or s.empty:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


def _load_daily_turnover(symbol, end_date=None, count=500):
    """从 DataSourceContext 或 stock_daily 缓存加载换手率序列。"""
    from analysis_v2.data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()
    if ds is not None and hasattr(ds, "get_stock_daily"):
        try:
            fetch_n = max((count or 500) + WARMUP_MARGIN, 500)
            df = ds.get_stock_daily(symbol, end_date=end_date, count=fetch_n)
            if df is not None and not df.empty:
                for col in ("turnover_rate", "turnover", "turn", "turnover_ratio"):
                    if col in df.columns and df[col].notna().any():
                        s = df[col].astype(float).dropna()
                        if count and len(s) > count:
                            s = s.iloc[-count:]
                        return s
        except Exception:
            pass
    cache = FactorCache()
    if end_date and count:
        from datetime import timedelta

        end_dt = pd.to_datetime(end_date)
        start_dt = end_dt - timedelta(days=int(count * 1.5))
        start = start_dt.strftime("%Y-%m-%d")
    else:
        start = "2000-01-01"

    ohlcv = cache.load_market_panel(start, end_date, columns=["turnover_rate"])
    if "turnover_rate" not in ohlcv or ohlcv["turnover_rate"].empty:
        return None

    tr = ohlcv["turnover_rate"]
    sym = symbol.lower().strip()
    for col in tr.columns:
        if col.lower().strip() == sym:
            s = tr[col].dropna()
            if count and len(s) > count:
                s = s.iloc[-count:]
            return s
    return None


# ── 2. liquidity_turnover_ma5 ──────────────────────────────────


@FactorRegistry.register("liquidity_turnover_ma5", aliases=["LIQUIDITY_TURNOVER_MA5"])
class LiquidityTurnoverMa5Factor(FactorBase):
    """5日换手率移动平均。"""

    name = "liquidity_turnover_ma5"
    category = "defense_liquidity"
    description = "流动性 — 5日换手率 MA"
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        tr = LiquidityTurnoverFactor(
            name="liquidity_turnover", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if tr.empty:
            return pd.Series(dtype=float)
        result = tr.rolling(5, min_periods=2).mean()
        return _trim_result(result, count)


# ── 3. liquidity_turnover_ma20 ────────────────────────────────


@FactorRegistry.register("liquidity_turnover_ma20", aliases=["LIQUIDITY_TURNOVER_MA20"])
class LiquidityTurnoverMa20Factor(FactorBase):
    """20日换手率移动平均。"""

    name = "liquidity_turnover_ma20"
    category = "defense_liquidity"
    description = "流动性 — 20日换手率 MA"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        tr = LiquidityTurnoverFactor(
            name="liquidity_turnover", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if tr.empty:
            return pd.Series(dtype=float)
        result = tr.rolling(20, min_periods=5).mean()
        return _trim_result(result, count)


# ── 4. liquidity_turnover_rank ──────────────────────────────


@FactorRegistry.register("liquidity_turnover_rank", aliases=["LIQUIDITY_TURNOVER_RANK"])
class LiquidityTurnoverRankFactor(FactorBase):
    """换手率百分位排名 (时间序列 rank)。"""

    name = "liquidity_turnover_rank"
    category = "defense_liquidity"
    description = "流动性 — 换手率百分位排名"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        tr = LiquidityTurnoverFactor(
            name="liquidity_turnover", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if tr.empty:
            return pd.Series(dtype=float)
        result = tr.rolling(120, min_periods=20).rank(pct=True)
        return _trim_result(result, count)


# ── 5. liquidity_turnover_price_corr ───────────────────────


@FactorRegistry.register(
    "liquidity_turnover_price_corr", aliases=["LIQUIDITY_TURNOVER_PRICE_CORR"]
)
class LiquidityTurnoverPriceCorrFactor(FactorBase):
    """量价背离: 5日收益 vs 滞后5日换手率的滚动相关性。"""

    name = "liquidity_turnover_price_corr"
    category = "defense_liquidity"
    description = "流动性 — 换手率与价格变化的相关性"
    min_history = 60

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max((count or 250) + WARMUP_MARGIN, 350) if count else 350
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret_5 = df["close"].pct_change(5, fill_method=None)
        tr = LiquidityTurnoverFactor(
            name="liquidity_turnover", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if tr.empty:
            tr = df["volume"].pct_change(5)
        tr_lag5 = tr.shift(5)
        result = ret_5.rolling(20, min_periods=8).corr(tr_lag5)
        return _trim_result(result, count)


# ── 6. liquidity_amihud ───────────────────────────────────────


@FactorRegistry.register("liquidity_amihud_ext", aliases=["LIQUIDITY_AMIHUD_EXT"])
class LiquidityAmihudExtFactor(FactorBase):
    """Amihud 非流动性指标 — |ret|/amount。"""

    name = "liquidity_amihud_ext"
    category = "defense_liquidity"
    description = "流动性 — Amihud 非流动性"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret_abs = df["close"].pct_change().abs()
        safe_amt = df["amount"].replace(0, np.nan)
        result = ret_abs / safe_amt
        return _trim_result(result, count)


# ── 7. liquidity_amihud_ma20 ──────────────────────────────────


@FactorRegistry.register("liquidity_amihud_ma20", aliases=["LIQUIDITY_AMIHUD_MA20"])
class LiquidityAmihudMa20Factor(FactorBase):
    """Amihud 20日滚动均值。"""

    name = "liquidity_amihud_ma20"
    category = "defense_liquidity"
    description = "流动性 — Amihud 20日 MA"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        amihud = LiquidityAmihudExtFactor(
            name="liquidity_amihud_ext", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if amihud.empty:
            return pd.Series(dtype=float)
        result = amihud.rolling(20, min_periods=5).mean()
        return _trim_result(result, count)


# ── 8. liquidity_amihud_rank ──────────────────────────────


@FactorRegistry.register("liquidity_amihud_rank", aliases=["LIQUIDITY_AMIHUD_RANK"])
class LiquidityAmihudRankFactor(FactorBase):
    """Amihud 百分位排名。"""

    name = "liquidity_amihud_rank"
    category = "defense_liquidity"
    description = "流动性 — Amihud 百分位排名"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        amihud = LiquidityAmihudMa20Factor(
            name="liquidity_amihud_ma20", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if amihud.empty:
            return pd.Series(dtype=float)
        result = amihud.rolling(120, min_periods=20).rank(pct=True)
        return _trim_result(result, count)


# ── 9. liquidity_amt_per_share ────────────────────────────


@FactorRegistry.register("liquidity_amt_per_share", aliases=["LIQUIDITY_AMT_PER_SHARE"])
class LiquidityAmtPerShareFactor(FactorBase):
    """每股成交额 — amount / total_shares。"""

    name = "liquidity_amt_per_share"
    category = "defense_liquidity"
    description = "流动性 — 每股成交额"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ts = _load_val_series(
            symbol, "total_shares", end_date=end_date, count=count or 250
        )
        if ts is None or ts.empty:
            return pd.Series(dtype=float)
        # Align lengths
        amt = df["amount"].copy()
        amt.index = pd.to_datetime(amt.index)
        aligned = amt.reindex(ts.index).dropna()
        result = aligned / ts.replace(0, np.nan)
        return _trim_result(result, count)


# ── 10. liquidity_amt_per_share_ma20 ─────────────────


@FactorRegistry.register(
    "liquidity_amt_per_share_ma20", aliases=["LIQUIDITY_AMT_PER_SHARE_MA20"]
)
class LiquidityAmtPerShareMa20Factor(FactorBase):
    """每股成交额 20日 MA。"""

    name = "liquidity_amt_per_share_ma20"
    category = "defense_liquidity"
    description = "流动性 — 每股成交额 20日 MA"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        aps = LiquidityAmtPerShareFactor(
            name="liquidity_amt_per_share", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if aps.empty:
            return pd.Series(dtype=float)
        result = aps.rolling(20, min_periods=5).mean()
        return _trim_result(result, count)


# ── 11. liquidity_liq_beta_60 ────────────────────────────


@FactorRegistry.register("liquidity_liq_beta_60", aliases=["LIQUIDITY_LIQ_BETA_60"])
class LiquidityLiqBeta60Factor(FactorBase):
    """流动性 beta (60日) — 个股流动性变化 vs 市场流动性变化的敏感度。

    注: 需要全市场数据，单只股票模式返回 NaN。
    """

    name = "liquidity_liq_beta_60"
    category = "defense_liquidity"
    description = "流动性 — 流动性 beta 60日"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max((count or 250) + WARMUP_MARGIN, 350) if count else 350
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        logger.debug(
            f"liquidity_liq_beta requires cross-sectional data; {symbol} returns NaN"
        )
        return pd.Series(dtype=float, index=_trim_result(df["close"], None).index)


# ── 12. liquidity_liq_beta_120 ──────────────────────────


@FactorRegistry.register("liquidity_liq_beta_120", aliases=["LIQUIDITY_LIQ_BETA_120"])
class LiquidityLiqBeta120Factor(FactorBase):
    """流动性 beta (120日)。"""

    name = "liquidity_liq_beta_120"
    category = "defense_liquidity"
    description = "流动性 — 流动性 beta 120日"
    min_history = 240

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max((count or 250) + WARMUP_MARGIN, 500) if count else 500
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        logger.debug(
            f"liquidity_liq_beta requires cross-sectional data; {symbol} returns NaN"
        )
        return pd.Series(dtype=float, index=_trim_result(df["close"], None).index)


# ── Batch panel computation (added 2026-07-03) ─────────────


def compute_liquidity_panels(
    c: pd.DataFrame | None = None,
    v: pd.DataFrame | None = None,
    a: pd.DataFrame | None = None,
    rets: pd.DataFrame | None = None,
    turnover_ratio: pd.DataFrame | None = None,
    total_shares: pd.DataFrame | None = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """全量计算流动性因子面板，返回 {name: panel}

    匹配 evaluate_defense_alpha_theme.add_liquidity_factors 的公式和命名。
    """
    if c is None:
        from .defense_panel_base import load_ohlcv_panels_v2

        c, _o, _h, _l, v, a, _rets, _, _, _ = load_ohlcv_panels_v2(
            start_date=kwargs.get("warmup_start", "2025-07-01"),
            end_date=kwargs.get("end_date", "2026-06-30"),
        )

    panels: dict[str, pd.DataFrame] = {}
    _rets_clean = c.pct_change()  # concurrent returns (no look-ahead)

    # A. 换手率
    if turnover_ratio is not None and not turnover_ratio.empty:
        panels["liquidity_turnover"] = turnover_ratio
        panels["liquidity_turnover_ma5"] = turnover_ratio.rolling(
            5, min_periods=2
        ).mean()
        panels["liquidity_turnover_ma20"] = turnover_ratio.rolling(
            20, min_periods=5
        ).mean()
        panels["liquidity_turnover_rank"] = turnover_ratio.rank(axis=1, pct=True)
        ret_5 = c.pct_change(5, fill_method=None)
        turnover_lag5 = turnover_ratio.shift(5)
        panels["liquidity_turnover_price_corr"] = ret_5.rolling(20, min_periods=8).corr(
            turnover_lag5
        )

    # B. Amihud 非流动性
    if a is not None and not a.empty:
        amihud = _rets_clean.abs() / a.replace(0, np.nan)
        panels["liquidity_amihud"] = amihud
        amihud_ma = amihud.rolling(20, min_periods=5).mean()
        panels["liquidity_amihud_ma20"] = amihud_ma
        panels["liquidity_amihud_rank"] = amihud_ma.rank(axis=1, pct=True)

    # C. 流通股本调整
    if (
        turnover_ratio is not None
        and not turnover_ratio.empty
        and total_shares is not None
        and not total_shares.empty
    ):
        ts = total_shares.reindex(
            index=turnover_ratio.index, columns=turnover_ratio.columns
        )
        if a is not None and not a.empty:
            amt_per_share = a.reindex(index=ts.index, columns=ts.columns) / ts.replace(
                0, np.nan
            )
            panels["liquidity_amt_per_share"] = amt_per_share
            panels["liquidity_amt_per_share_ma20"] = amt_per_share.rolling(
                20, min_periods=5
            ).mean()

    # D. 流动性 beta
    if v is not None and not v.empty:
        market_vol = v.sum(axis=1)
        market_vol_pct = market_vol.pct_change(fill_method=None)
        if turnover_ratio is not None and not turnover_ratio.empty:
            tr = turnover_ratio.replace(0, np.nan)
            liq_change = tr.pct_change(fill_method=None)
            for w in [60, 120]:
                cov = liq_change.rolling(w, min_periods=30).cov(market_vol_pct)
                var_m = market_vol_pct.rolling(w, min_periods=30).var()
                beta = cov.div(var_m, axis=0).replace([np.inf, -np.inf], np.nan)
                panels[f"liquidity_liq_beta_{w}"] = beta

    return panels


class LiquidityBatch(DefenseBatchFactor):
    _compute_panels = staticmethod(compute_liquidity_panels)
