"""
商业源因子桥接 — 将商业源的因子名称映射到现有因子系统

加载后，查询 "ATR14" 即得 talib ATR(14) 的结果
查询 "kurtosis20" 即得 gs_kurtosis 的 20日窗口结果
"""
from __future__ import annotations
import logging

logger = logging.getLogger(__name__)


def _register_all():
    from ..indicators.talib_wrapper import _TALIB_AVAILABLE
    from .base import FactorRegistry, ExpressionFactor

    if _TALIB_AVAILABLE:
        _register_talib(FactorRegistry)

    _register_moving_avg_bridge(FactorRegistry, ExpressionFactor)
    _register_tech_bridge(FactorRegistry, ExpressionFactor)
    _register_stats_bridge(FactorRegistry, ExpressionFactor)
    _register_data_bridge(FactorRegistry, ExpressionFactor)


# ================================================================
# TA-Lib 新参数
# ================================================================
def _register_talib(FactorRegistry):
    from ..indicators import (
        talib_ATR, talib_CCI, talib_ROC,
        talib_TRIX, talib_WILLR, talib_MFI,
        talib_MOM, talib_EMA, talib_SMA,
        talib_STDDEV, talib_LINEARREG_SLOPE,
    )

    # ATR
    for p in (6, 14):
        _r(FactorRegistry, f"ATR{p}", talib_ATR,
           inputs=["close", "high", "low"], params={"timeperiod": p})

    # CCI
    for p in (5, 10, 15, 20, 88):
        _r(FactorRegistry, f"CCI{p}", talib_CCI,
           inputs=["close", "high", "low"], params={"timeperiod": p})

    # ROC
    for p in (6, 12, 20, 60, 120):
        _r(FactorRegistry, f"ROC{p}", talib_ROC,
           inputs=["close"], params={"timeperiod": p})

    # MOM
    for p in (5, 10, 20, 60, 120):
        _r(FactorRegistry, f"MOM{p}", talib_MOM,
           inputs=["close"], params={"timeperiod": p})

    # TRIX
    for p in (5, 10, 15, 20):
        _r(FactorRegistry, f"TRIX{p}", talib_TRIX,
           inputs=["close"], params={"timeperiod": p})

    # WILLR / MFI
    _r(FactorRegistry, "WILLR14", talib_WILLR,
       inputs=["close", "high", "low"], params={"timeperiod": 14})
    _r(FactorRegistry, "MFI14", talib_MFI,
       inputs=["close", "high", "low", "volume"], params={"timeperiod": 14})

    # EMA (expanded windows)
    for p in (5, 10, 12, 20, 26, 120):
        _r(FactorRegistry, f"EMA{p}", talib_EMA,
           inputs=["close"], params={"timeperiod": p})

    # PLRC (linear regression slope) — 注意: PLRC 可能是指 slope
    for p in (6, 12, 24):
        _r(FactorRegistry, f"PLRC{p}", talib_LINEARREG_SLOPE,
           inputs=["close"], params={"timeperiod": p})

    # MOM_SMA variants
    for p in (5, 10, 20, 60, 120):
        _r(FactorRegistry, f"MAC{p}", talib_SMA,
           inputs=["close"], params={"timeperiod": p})

    # EMAC variants (same as EMA but commercial naming)
    for p in (5, 10, 12, 20, 26, 120):
        _r(FactorRegistry, f"EMAC{p}", talib_EMA,
           inputs=["close"], params={"timeperiod": p})

    # VSTD (volume std dev — use volume, not price)
    for p in (10, 20):
        _r(FactorRegistry, f"VSTD{p}", talib_STDDEV,
           inputs=["volume"], params={"timeperiod": p})


def _r(FactorRegistry, name, func, inputs, params):
    try:
        FactorRegistry.register(
            name, func, inputs=inputs, params=params,
            aliases=[name.lower()],
            description=f"Bridge: {name}",
        )
    except ValueError:
        pass


# ================================================================
# 均线类 (BIAS, DAVOL, VROC, VR etc.)
# ================================================================
def _register_moving_avg_bridge(FactorRegistry, ExpressionFactor):
    """均线偏离、成交量比等"""
    expressions = {
        # BIAS = (close - MA(n)) / MA(n) * 100
        "BIAS5": "(close - ts_mean(close, 5)) / ts_mean(close, 5) * 100",
        "BIAS10": "(close - ts_mean(close, 10)) / ts_mean(close, 10) * 100",
        "BIAS20": "(close - ts_mean(close, 20)) / ts_mean(close, 20) * 100",
        "BIAS60": "(close - ts_mean(close, 60)) / ts_mean(close, 60) * 100",
        # DAVOL = volume / MA(volume, n) or difference
        "DAVOL5": "volume / ts_mean(volume, 5) - 1",
        "DAVOL10": "volume / ts_mean(volume, 10) - 1",
        "DAVOL20": "volume / ts_mean(volume, 20) - 1",
        # VEMA (volume EMA)
        "VEMA5": "ts_mean(volume, 5)",
        "VEMA10": "ts_mean(volume, 10)",
        "VEMA12": "ts_mean(volume, 12)",
        "VEMA26": "ts_mean(volume, 26)",
        # VDIFF / VDEA (volume MACD-like)
        "VDIFF": "ts_mean(volume, 12) - ts_mean(volume, 26)",
        "VDEA": "ts_mean(ts_mean(volume, 12) - ts_mean(volume, 26), 9)",
        "VMACD": "(ts_mean(volume, 12) - ts_mean(volume, 26)) - ts_mean(ts_mean(volume, 12) - ts_mean(volume, 26), 9)",
        # VOSC = (short_vol_ma - long_vol_ma) / long_vol_ma
        "VOSC": "(ts_mean(volume, 12) - ts_mean(volume, 26)) / ts_mean(volume, 26) * 100",
        # VROC (volume rate of change)
        "VROC12": "(volume - volume.shift(12)) / volume.shift(12) * 100",
        # SVMA 系 (price / volume-weighted MA)
        "SVMA": "close / wma(close, volume, 5)",
        # Single day VPT
        "single_day_VPT": "(close - close.shift(1)) / close.shift(1) * volume",
        "single_day_VPT_6": "(close - close.shift(6)) / close.shift(6) * volume",
        "single_day_VPT_12": "(close - close.shift(12)) / close.shift(12) * volume",
        # WVAD (Williams Variable Accumulation Distribution)
        "WVAD": "(close - open) / (high - low) * volume where high != low",
        # MAWVAD (MA of WVAD)
        "MAWVAD": "ts_mean((close - open) / (high - low) * volume, 14) where high != low",
        # MASS (Mass Index)
        "MASS": "ts_sum(ts_mean(high - low, 9) / ts_mean(ts_mean(high - low, 9), 9), 25)",
        # AR, BR (人气/意愿指标)
        "AR": "(high - open) / (open - low) * 100",
        "BR": "(close - ts_min(close, 26)) / (ts_max(close, 26) - close) * 100",
        "ARBR": "(high - open) / (open - low) * 100 + (close - ts_min(close, 26)) / (ts_max(close, 26) - close) * 100",
        # TVMA (total volume MA — price * volume)
        "TVMA6": "close * volume * ts_mean(close, 6) / ts_mean(volume, 6)",
        "TVMA20": "close * volume * ts_mean(close, 20) / ts_mean(volume, 20)",
    }

    for name, expr in expressions.items():
        try:
            inst = ExpressionFactor(name=name, expression=expr)
            FactorRegistry.register(
                name, inst, aliases=[name.lower()],
                description=f"Bridge: {name} = {expr[:40]}...",
            )
        except ValueError:
            pass


# ================================================================
# 技术指标类 (CR, BBIC, Bollinger limits, PSY etc.)
# ================================================================
def _register_tech_bridge(FactorRegistry, ExpressionFactor):
    expressions = {
        # BBIC = BBI/close = (MA3+MA6+MA12+MA24)/4/close (BBI deviation rate)
        "BBIC": "(ts_mean(close, 3) + ts_mean(close, 6) + ts_mean(close, 12) + ts_mean(close, 24)) / 4 / close",
        # CR
        "CR20": "(close - ts_mean(close, 20)) / ts_mean(close, 20) * 100",
        # PSY
        "PSY": "ts_mean(close > close.shift(1), 12) * 100",
        # Price1M / 3M / 1Y
        "Price1M": "(close - close.shift(20)) / close.shift(20)",
        "Price3M": "(close - close.shift(60)) / close.shift(60)",
        "Price1Y": "(close - close.shift(250)) / close.shift(250)",
        "Rank1M": "ts_mean(close > close.shift(1), 20)",
        "Volume1M": "ts_mean(volume, 20)",
        # Bollinger upper/lower (coverage for boll_up/boll_down aliases)
        # Daily std dev / historical sigma / raw beta
        # "raw_beta": removed — our custom RawBetaFactor (OLS 252-day) provides real computation
        # Money flow 20
        "money_flow_20": "ts_mean((close - low) - (high - close) * volume, 20)",
    }

    # TVSTD (appears to be just vol std)
    for p in (6, 20):
        expressions[f"TVSTD{p}"] = f"ts_std(volume, {p})"

    # AROON (same as existing aroon with 25-day window)
    for name, expr in expressions.items():
        try:
            inst = ExpressionFactor(name=name, expression=expr)
            FactorRegistry.register(
                name, inst, aliases=[name.lower()],
                description=f"Bridge: {name}",
            )
        except ValueError:
            pass


# ================================================================
# 统计量类 (kurtosis, skewness, variance, sharpe)
# ================================================================
def _register_stats_bridge(FactorRegistry, ExpressionFactor):
    """Kurtosis/Skewness/Variance/Sharpe 不同窗口

    NOTE: Skewness20/60/120, Kurtosis20/60/120, sharpe_ratio_20/60/120
    are correctly computed by batch computation in computer.py with proper
    window-size differentiation (rolling(window=w).skew() etc.).
    Do NOT register them as ExpressionFactor aliases that would collapse
    all windows to a single gs_* value.
    """
    expressions = {}

    # Variance same as Vol^2 — each window independently correct
    for p in (20, 60, 120):
        expressions[f"Variance{p}"] = f"volatility_{p} ** 2"

    for name, expr in expressions.items():
        try:
            inst = ExpressionFactor(name=name, expression=expr)
            FactorRegistry.register(
                name, inst, aliases=[name.lower()],
                description=f"Bridge: {name} ≈ {expr}",
            )
        except ValueError:
            pass


# ================================================================
# 行情/元数据/标记
# ================================================================
def _register_data_bridge(FactorRegistry, ExpressionFactor):
    """直接行情数据 / 标记因子"""
    raw = {
        "close": "close", "open": "open", "high": "high",
        "low": "low", "volume": "volume", "amount": "amount",
    }
    derived = {
        "future_return_1d": "close.shift(-1) / close - 1",
        "fifty_two_week_close_rank": "(close - ts_min(close, 250)) / (ts_max(close, 250) - ts_min(close, 250))",
        "daily_standard_deviation": "volatility_20",
        "historical_sigma": "volatility_20",
        "bear_power": "(low - ema(close, 13)) / close",
        "bull_power": "(high - ema(close, 13)) / close",
        # "relative_strength": removed — our custom RelativeStrengthFactor provides real market-relative computation
    }

    for name, expr in {**raw, **derived}.items():
        try:
            inst = ExpressionFactor(name=name, expression=expr)
            FactorRegistry.register(
                name, inst, aliases=[name.lower()],
                description=f"Bridge: {name} = {expr}",
            )
        except ValueError:
            pass


_register_all()
