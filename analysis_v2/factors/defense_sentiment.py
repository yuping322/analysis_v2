"""
Defense 情绪与流动性因子

从 evaluate_defense_alpha_theme.add_sentiment_composite / add_liquidity_factors 移植。
所有因子使用 get_stock_daily() 返回的 OHLCV + turn 数据。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry
from .defense_panel_base import DefenseBatchFactor

logger = logging.getLogger(__name__)

# ── 辅助函数 ────────────────────────────────────────────────────

_STREAK_WINDOWS = (3, 5, 10)


def _fetch_ohlcv(symbol: str, end_date: str | None, count: int) -> pd.DataFrame:
    """获取个股OHLCV数据（含turn=换手率）"""
    from ..core.config import WARMUP_MARGIN
    from ..data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()
    fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
    return ds.get_stock_daily(
        symbol, end_date=end_date, count=fetch_count, adjust="qfq"
    )


def _compute_streaks(close: pd.Series, up: bool = True) -> dict[int, pd.Series]:
    """计算连续上涨/下跌收益

    匹配 evaluate_defense_alpha_theme.py add_sentiment_composite 公式:
        streak = _conc_rets.rolling(w).apply(
            lambda x: (x > 0).all() * x.sum() if len(x) == w else np.nan,
            raw=True)
    对于上涨: 连续 w 天上涨则返回这 w 天的总收益,否则 NaN.
    对于下跌: 连续 w 天下跌则返回这 w 天的总收益(负值),否则 NaN.
    """
    rets = close.pct_change()
    result = {}
    for w in _STREAK_WINDOWS:
        if up:
            series = rets.rolling(w).apply(
                lambda x: (x > 0).all() * x.sum() if len(x) == w else np.nan, raw=True
            )
        else:
            series = rets.rolling(w).apply(
                lambda x: (x < 0).all() * x.sum() if len(x) == w else np.nan, raw=True
            )
        result[w] = series
    return result


def _robust_zscore(s: pd.Series, cap: float = 5.0) -> pd.Series:
    """MAD-based robust z-score"""
    s = s.astype(float).copy()
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    capped = s.clip(med - cap * mad, med + cap * mad) if cap > 0 else s
    return (capped - capped.mean()) / (capped.std() + 1e-12)


# ── 情绪因子 (Volume/Amount-based) ──────────────────────────────


@FactorRegistry.register(
    "defense_vol_abnormality", aliases=["VOL_ABNORMALITY", "sent_vol_abnormality"]
)
class DefenseVolAbnormalityFactor(FactorBase):
    """成交量异常度: (v - v.rolling(20).mean()) / v.rolling(20).std()"""

    name = "defense_vol_abnormality"
    category = "defense_sentiment"
    description = "成交量异常度 — (v - 20dMA) / 20dStd"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        v = df["volume"].astype(float)
        ma20 = v.rolling(20, min_periods=10).mean()
        std20 = v.rolling(20, min_periods=10).std()
        result = (v - ma20) / std20.replace(0, np.nan)
        return _trim_result(result, count)


@FactorRegistry.register(
    "defense_vol_deviation", aliases=["VOL_DEVIATION", "sent_vol_deviation"]
)
class DefenseVolDeviationFactor(FactorBase):
    """成交量偏离度: (v - v.rolling(20).mean()) / v.rolling(20).mean()"""

    name = "defense_vol_deviation"
    category = "defense_sentiment"
    description = "成交量偏离度(vol_dev_ratio) — (v-20dMA)/20dMA"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        v = df["volume"].astype(float)
        ma20 = v.rolling(20, min_periods=10).mean()
        result = (v - ma20) / ma20.replace(0, np.nan)
        return _trim_result(result, count)


@FactorRegistry.register(
    "defense_amount_abnormality",
    aliases=["AMOUNT_ABNORMALITY", "sent_amount_abnormality"],
)
class DefenseAmountAbnormalityFactor(FactorBase):
    """成交额异常度: amount / amount.rolling(20).mean()"""

    name = "defense_amount_abnormality"
    category = "defense_sentiment"
    description = "成交额异常度 — amount / 20dMA（无1e8缩放）"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        a = df["amount"].astype(float)
        ma20 = a.rolling(20, min_periods=10).mean()
        result = a / ma20.replace(0, np.nan)
        return _trim_result(result, count)


@FactorRegistry.register(
    "defense_amount_trend", aliases=["AMOUNT_TREND", "sent_amount_trend"]
)
class DefenseAmountTrendFactor(FactorBase):
    """成交额趋势: amount.rolling(20).mean() / amount.rolling(60).mean()

    注: 与 evaluate_defense_alpha_theme 的 sent_amount_trend 一致（20/60 窗口）。
    """

    name = "defense_amount_trend"
    category = "defense_sentiment"
    description = "成交额趋势 — 20dMA / 60dMA"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        a = df["amount"].astype(float)
        ma20 = a.rolling(20, min_periods=10).mean()
        ma60 = a.rolling(60, min_periods=20).mean()
        result = ma20 / ma60.replace(0, np.nan)
        return _trim_result(result, count)


@FactorRegistry.register(
    "defense_turnover_change", aliases=["TURNOVER_CHANGE", "sent_turnover_change"]
)
class DefenseTurnoverChangeFactor(FactorBase):
    """换手率变化: turn.pct_change(20)"""

    name = "defense_turnover_change"
    category = "defense_sentiment"
    description = "换手率变化 — 20日z-score标准化"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        turn = df["turn"].astype(float)
        ma20 = turn.rolling(20, min_periods=10).mean()
        std20 = turn.rolling(20, min_periods=10).std()
        result = (turn - ma20) / std20.replace(0, np.nan)
        return _trim_result(result, count)


# ── 连续上涨/下跌天数 ──────────────────────────────────────────


class _DefenseStreakUpFactor(FactorBase):
    """连续上涨≥W天（窗口由 ``window`` 类属性决定）。"""

    window: int = 0
    description = "连续上涨≥W天"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        streaks = _compute_streaks(df["close"], up=True)
        result = streaks[self.window]
        return _trim_result(result, count)


class _DefenseStreakDownFactor(FactorBase):
    """连续下跌≥W天（窗口由 ``window`` 类属性决定）。"""

    window: int = 0
    description = "连续下跌≥W天"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        streaks = _compute_streaks(df["close"], up=False)
        result = streaks[self.window]
        return _trim_result(result, count)


def _make_streak_class(base: type, w: int) -> type:
    """工厂：为每个窗口 w 生成一个独立类，避免循环里闭包 + name mangling 抓不到 ``_w`` 的 bug。"""
    cls_name = f"{base.__name__[:-6]}{w}Factor"  # _DefenseStreakUp...Factor
    return type(
        cls_name,
        (base,),
        {
            "window": w,
            "name": f"defense_streak_{'up' if 'Up' in base.__name__ else 'down'}_{w}",
            "category": "defense_sentiment",
            "description": f"连续{'上涨' if 'Up' in base.__name__ else '下跌'}≥{w}天",
            "min_history": w + 10,
        },
    )


for _w in _STREAK_WINDOWS:
    _up_cls = _make_streak_class(_DefenseStreakUpFactor, _w)
    _down_cls = _make_streak_class(_DefenseStreakDownFactor, _w)
    FactorRegistry.register(
        f"defense_streak_up_{_w}",
        _up_cls(),
        aliases=[f"STREAK_UP_{_w}", f"sent_streak_up_{_w}"],
    )
    FactorRegistry.register(
        f"defense_streak_down_{_w}",
        _down_cls(),
        aliases=[f"STREAK_DOWN_{_w}", f"sent_streak_down_{_w}"],
    )


# ── 流动性因子 (Turnover-based) ────────────────────────────────

del _w  # clean up loop variable


@FactorRegistry.register("defense_turnover")
class DefenseTurnoverFactor(FactorBase):
    """换手率"""

    name = "defense_turnover"
    category = "defense_liquidity"
    description = "换手率"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(df["turn"].astype(float), count)


@FactorRegistry.register("defense_turnover_ma5", aliases=["TURNOVER_MA5"])
class DefenseTurnoverMa5Factor(FactorBase):
    """换手率 5日移动平均"""

    name = "defense_turnover_ma5"
    category = "defense_liquidity"
    description = "换手率 5日MA"
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        result = df["turn"].astype(float).rolling(5, min_periods=2).mean()
        return _trim_result(result, count)


@FactorRegistry.register("defense_turnover_ma20", aliases=["TURNOVER_MA20"])
class DefenseTurnoverMa20Factor(FactorBase):
    """换手率 20日移动平均"""

    name = "defense_turnover_ma20"
    category = "defense_liquidity"
    description = "换手率 20日MA"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        result = df["turn"].astype(float).rolling(20, min_periods=5).mean()
        return _trim_result(result, count)


@FactorRegistry.register("defense_turnover_price_corr", aliases=["TURNOVER_PRICE_CORR"])
class DefenseTurnoverPriceCorrFactor(FactorBase):
    """换手率与价格的滚动秩相关 (Spearman-like)"""

    name = "defense_turnover_price_corr"
    category = "defense_liquidity"
    description = "换手率-价格相关"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        turn = df["turn"].astype(float)
        close = df["close"].astype(float)
        ret_5 = close.pct_change(5, fill_method=None)
        turn_lag5 = turn.shift(5)
        corr = ret_5.rolling(20, min_periods=8).corr(turn_lag5)
        return _trim_result(corr.fillna(0), count)


@FactorRegistry.register("defense_amihud", aliases=["AMIHUD"])
class DefenseAmihudFactor(FactorBase):
    """Amihud 非流动性指标: |close.pct_change()| / amount * 1e8"""

    name = "defense_amihud"
    category = "defense_liquidity"
    description = "Amihud非流动性 — |收益|/成交额（无1e8缩放）"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        ret_abs = df["close"].pct_change().abs()
        safe_amt = df["amount"].replace(0, np.nan)
        result = ret_abs / safe_amt
        return _trim_result(result, count)


@FactorRegistry.register("defense_amihud_ma20", aliases=["AMIHUD_MA20"])
class DefenseAmihudMa20Factor(FactorBase):
    """Amihud非流动性 20日均值"""

    name = "defense_amihud_ma20"
    category = "defense_liquidity"
    description = "Amihud非流动性 20日MA（无1e8缩放）"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        ret_abs = df["close"].pct_change().abs()
        safe_amt = df["amount"].replace(0, np.nan)
        amihud = ret_abs / safe_amt
        result = amihud.rolling(20, min_periods=5).mean()
        return _trim_result(result, count)


# ── 面板批量计算 ────────────────────────────────────────────────


def compute_sentiment_panels(
    c: pd.DataFrame = None,
    o: pd.DataFrame = None,
    h: pd.DataFrame = None,
    l: pd.DataFrame = None,
    v: pd.DataFrame = None,
    a: pd.DataFrame = None,
    rets: pd.DataFrame = None,
    turnover_ratio: pd.DataFrame | None = None,
    mc: pd.DataFrame | None = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """全量计算 Sentiment 因子面板，返回 {name: panel}

    匹配 evaluate_defense_alpha_theme.add_sentiment_composite 公式。
    命名规则: sent_<name> (与 source 一致)。
    """
    if c is None:
        from .defense_panel_base import load_ohlcv_panels_v2

        c, _o, _h, _l, v, a, _rets, _, _, _ = load_ohlcv_panels_v2(
            start_date=kwargs.get("warmup_start", "2025-07-01"),
            end_date=kwargs.get("end_date", "2026-06-30"),
        )
    from .defense_panel_base import safe_div

    panels: dict[str, pd.DataFrame] = {}
    _N = "sent"
    _conc_rets = c.pct_change()

    # 1. Turnover Change (z-score)
    if turnover_ratio is not None and not turnover_ratio.empty:
        turn_change = (
            turnover_ratio - turnover_ratio.rolling(20, min_periods=10).mean()
        ) / turnover_ratio.rolling(20, min_periods=10).std().replace(0, np.nan)
        panels[f"{_N}_turnover_change"] = turn_change

    # 2. Vol Abnormality (volume z-score)
    vol_ma20 = v.rolling(20, min_periods=10).mean()
    vol_std20 = v.rolling(20, min_periods=10).std()
    panels[f"{_N}_vol_abnormality"] = safe_div(v - vol_ma20, vol_std20)

    # 3. Volatility Premium (return vol deviation)
    vol_20 = _conc_rets.rolling(20, min_periods=10).std()
    mkt_vol = vol_20.mean(axis=1)
    panels[f"{_N}_vol_deviation"] = vol_20.sub(mkt_vol, axis=0)
    panels[f"{_N}_vol_ratio"] = vol_20.div(mkt_vol, axis=0)

    # 4. Activity Level
    amount_ma20 = a.rolling(20, min_periods=10).mean()
    panels[f"{_N}_amount_abnormality"] = safe_div(a, amount_ma20)
    panels[f"{_N}_amount_trend"] = a.rolling(20, min_periods=10).mean() / a.rolling(
        60, min_periods=20
    ).mean().replace(0, np.nan)

    # 5. Advance-Decline Ratio
    adv_ratio = _conc_rets.apply(lambda x: (x > 0).mean(), axis=1)
    panels[f"{_N}_adv_ratio"] = pd.DataFrame(
        np.broadcast_to(
            adv_ratio.values[:, None], (len(adv_ratio), len(_conc_rets.columns))
        ),
        index=adv_ratio.index,
        columns=_conc_rets.columns,
    )
    adv_ma5 = adv_ratio.rolling(5).mean()
    panels[f"{_N}_adv_ma5"] = pd.DataFrame(
        np.broadcast_to(
            adv_ma5.values[:, None], (len(adv_ma5), len(_conc_rets.columns))
        ),
        index=adv_ma5.index,
        columns=_conc_rets.columns,
    )

    # 6. Composite (z-score → rank)
    sent_cols = [k for k in panels.keys() if k.startswith(f"{_N}_")]
    if len(sent_cols) >= 3:
        sent_panels = {k: panels[k] for k in sent_cols}
        z_scores = []
        for _sk, sp in sent_panels.items():
            z = sp.sub(sp.mean(axis=1), axis=0).div(
                sp.std(axis=1).replace(0, np.nan), axis=0
            )
            z_scores.append(z)
        composite = (
            pd.concat(
                [z.rank(axis=1, pct=True) for z in z_scores],
                axis=0,
                keys=list(sent_panels.keys()),
            )
            .groupby(level=1)
            .mean()
        )
        panels[f"{_N}_composite"] = composite

    # 7. Streaks
    for w in [3, 5, 10]:
        streak_up = _conc_rets.rolling(w).apply(
            lambda x: (x > 0).all() * x.sum() if len(x) == w else np.nan, raw=True
        )
        streak_down = _conc_rets.rolling(w).apply(
            lambda x: (x < 0).all() * x.sum() if len(x) == w else np.nan, raw=True
        )
        panels[f"{_N}_streak_up_{w}"] = streak_up
        panels[f"{_N}_streak_down_{w}"] = streak_down

    # 8. Limit Proximity
    panels[f"{_N}_limit_proximity"] = 0.1 - c.pct_change(fill_method=None).abs()

    return panels


class SentimentBatch(DefenseBatchFactor):
    _compute_panels = staticmethod(compute_sentiment_panels)
