"""引擎委派因子：evaluate 委托给向量化引擎组计算，替代临时桥接层。

用法：各因子模块调用 ``register_engine_delegated_factors()`` 注册本组引擎独有因子，
待所有因子迁完后删除此文件与 ``ohlcv_batch_bridge.py``。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from analysis_v2.factor_batch.batch_vector_engine import get_engine_batch_groups
from .base import Factor, FactorRegistry

if TYPE_CHECKING:
    from .context import DataContext

logger = logging.getLogger(__name__)

ENGINE_PANEL_INPUTS: dict[str, tuple[str, str, str]] = {
    "open": ("ohlcv", "open", "qfq"),
    "high": ("ohlcv", "high", "qfq"),
    "low": ("ohlcv", "low", "qfq"),
    "close": ("ohlcv", "close", "qfq"),
    "volume": ("ohlcv", "volume", "qfq"),
    "amount": ("ohlcv", "amount", "qfq"),
    "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
    "turnover": ("ohlcv", "turnover", "qfq"),
    "outstanding_share": ("ohlcv", "outstanding_share", "qfq"),
}


class EngineDelegatedFactor(Factor):
    """基类：evaluate 委托给向量化引擎组函数。

    子类设置 _group_id / _batch_column 两个类变量。
    """

    _is_vector_bridge: ClassVar[bool] = True
    inputs = ENGINE_PANEL_INPUTS
    _group_id: ClassVar[str] = ""
    _batch_column: ClassVar[str] = ""

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        daily = _ctx_to_panel_df(ctx)
        if daily.empty or daily.shape[0] != len(ctx.group_labels):
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        fn, _ = get_engine_batch_groups()[self._group_id]
        try:
            full = fn(daily, only_columns={self._batch_column})
        except Exception:  # noqa: BLE001 — 与引擎路径一致容错
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        col = self._batch_column
        if col not in full.columns:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(full[col].to_numpy(), dtype=np.float32)


def _ctx_to_panel_df(ctx: DataContext) -> pd.DataFrame:
    n = len(ctx.group_labels)
    dt = ctx.get_field("__date__")
    sym = ctx.get_field("__symbol__")
    if dt is None or sym is None or len(dt) != n or len(sym) != n:
        return pd.DataFrame()
    dct: dict[str, Any] = {
        "date": pd.to_datetime(dt, errors="coerce"),
        "symbol": sym,
    }
    for k in ctx:
        if k in ("__date__", "__symbol__"):
            continue
        v = ctx[k]
        if len(v) != n:
            continue
        dct[k] = v
    return pd.DataFrame(dct)


# ── 引擎独有因子登记清单 ─────────────────────────────────────────────
# (规范名, group_id, batch_col, category, description)
#
# 本清单中的因子在引擎组输出中存在，但未在任何静态因子模块中注册 Factor。
# 注册后 ohlcv_batch_bridge.py 的第二轮扫描将跳过它们（already Factor），
# 待全部迁完后可删除桥接文件。

_ENGINE_ONLY_FACTORS: list[tuple[str, str, str, str, str]] = [
    # ── oscillators（含 6 个合成子列，原由 register_synthetic_vector_output_factors 注入）─
    ("macd_dif", "oscillators", "macd_dif", "technical", "MACD DIF"),
    ("macd_dea", "oscillators", "macd_dea", "technical", "MACD DEA"),
    ("macd_hist", "oscillators", "macd_hist", "technical", "MACD 柱状图"),
    ("kdj_k", "oscillators", "kdj_k", "technical", "KDJ K 值"),
    ("kdj_d", "oscillators", "kdj_d", "technical", "KDJ D 值"),
    ("kdj_j", "oscillators", "kdj_j", "technical", "KDJ J 值"),
    ("bull_power_raw", "oscillators", "bull_power_raw", "technical", "多头力量（原始）"),
    ("bear_power_raw", "oscillators", "bear_power_raw", "technical", "空头力量（原始）"),
    # ── ma_ema ──
    ("ema_120", "ma_ema", "ema_120", "technical", "120日指数移动平均"),
    # ── trend ──
    ("momentum_5", "trend", "momentum_5", "technical", "5日动量"),
    ("momentum_20", "trend", "momentum_20", "technical", "20日动量"),
    ("momentum_60", "trend", "momentum_60", "technical", "60日动量"),
    ("momentum_120", "trend", "momentum_120", "technical", "120日动量"),
    ("cci_5", "trend", "cci_5", "technical", "5日CCI"),
    ("cci_14", "trend", "cci_14", "technical", "14日CCI"),
    # ── vol_price ──
    ("vol_ma_5", "vol_price", "vol_ma_5", "technical", "5日均成交量"),
    ("vol_ma_10", "vol_price", "vol_ma_10", "technical", "10日均成交量"),
    ("vol_ma_20", "vol_price", "vol_ma_20", "technical", "20日均成交量"),
    ("amount_ma_5", "vol_price", "amount_ma_5", "technical", "5日均成交额"),
    ("amount_ma_10", "vol_price", "amount_ma_10", "technical", "10日均成交额"),
    ("amount_ma_20", "vol_price", "amount_ma_20", "technical", "20日均成交额"),
    ("vstd_6", "vol_price", "vstd_6", "technical", "6日成交量标准差"),
    # ── statistics ──
    ("sortino_ratio_20", "statistics", "sortino_ratio_20", "technical", "20日索提诺比率"),
    ("sortino_ratio_60", "statistics", "sortino_ratio_60", "technical", "60日索提诺比率"),
    ("sortino_ratio_120", "statistics", "sortino_ratio_120", "technical", "120日索提诺比率"),
    ("variance_250", "statistics", "variance_250", "technical", "250日方差"),
    # ── atr ──
    ("ATR14_raw", "atr", "ATR14_raw", "technical", "ATR14原始值"),
    ("ATR6_raw", "atr", "ATR6_raw", "technical", "ATR6原始值"),
    ("atr_norm_14", "atr", "atr_norm_14", "technical", "ATR归一化（14日）"),
    # ── trix_mass ──
    ("trix_15", "trix_mass", "trix_15", "technical", "15日TRIX"),
    ("trix_20", "trix_mass", "trix_20", "technical", "20日TRIX"),
    # ── wvad_vdiff_cr ──
    ("vdiff_ma_6", "wvad_vdiff_cr", "vdiff_ma_6", "technical", "VDIF 6日均线"),
    # ── money_flow ──
    ("mfi_14", "money_flow", "mfi_14", "technical", "14日资金流量指标"),
    ("obv", "money_flow", "obv", "technical", "能量潮"),
    # ── price_position ──
    ("distance_to_high_60", "price_position", "distance_to_high_60", "technical", "60日距最高价距离"),
    ("distance_to_low_60", "price_position", "distance_to_low_60", "technical", "60日距最低价距离"),
    # ── candlestick ──
    ("real_body", "candlestick", "real_body", "technical", "实体长度"),
    ("candle_direction", "candlestick", "candle_direction", "technical", "K线方向"),
    # ── aroon_rsrs ──
    ("aroon_up_14", "aroon_rsrs", "aroon_up_14", "technical", "14日阿隆上升"),
    ("aroon_down_14", "aroon_rsrs", "aroon_down_14", "technical", "14日阿隆下降"),
    ("willr_14", "aroon_rsrs", "willr_14", "technical", "14日威廉指标"),
    # ── momentum_quality ──
    ("price_momentum_strength_20", "momentum_quality", "price_momentum_strength_20", "technical", "20日价格动量强度"),
    # ── risk_metrics ──
    ("rogers_satchell_vol_20", "risk_metrics", "rogers_satchell_vol_20", "technical", "RS波动率20日"),
    ("downside_risk_20", "risk_metrics", "downside_risk_20", "technical", "20日下行风险"),
    # ── gs_quant ──
    ("gs_volatility_20", "gs_quant", "gs_volatility_20", "gs_quant", "GS20日波动率"),
    ("gs_volatility_60", "gs_quant", "gs_volatility_60", "gs_quant", "GS60日波动率"),
    ("gs_rolling_sharpe_20", "gs_quant", "gs_rolling_sharpe_20", "gs_quant", "GS滚动夏普20"),
    ("gs_rolling_sharpe_60", "gs_quant", "gs_rolling_sharpe_60", "gs_quant", "GS滚动夏普60"),
    ("gs_cagr_20", "gs_quant", "gs_cagr_20", "gs_quant", "GS CAGR 20"),
    ("gs_cagr_60", "gs_quant", "gs_cagr_60", "gs_quant", "GS CAGR 60"),
    ("gs_max_drawdown_20", "gs_quant", "gs_max_drawdown_20", "gs_quant", "GS最大回撤20"),
    ("gs_downside_deviation_20", "gs_quant", "gs_downside_deviation_20", "gs_quant", "GS下行偏差20"),
    ("gs_rolling_sortino_60", "gs_quant", "gs_rolling_sortino_60", "gs_quant", "GS滚动索提诺60"),
    # ── talib 引擎子列 ──
    ("talib_SMA_30", "talib", "talib_SMA_30", "talib", "TA-Lib SMA 30"),
    ("talib_EMA_5", "talib", "talib_EMA_5", "talib", "TA-Lib EMA 5"),
    ("talib_EMA_10", "talib", "talib_EMA_10", "talib", "TA-Lib EMA 10"),
    ("talib_EMA_20", "talib", "talib_EMA_20", "talib", "TA-Lib EMA 20"),
    ("talib_EMA_30", "talib", "talib_EMA_30", "talib", "TA-Lib EMA 30"),
    ("talib_EMA_60", "talib", "talib_EMA_60", "talib", "TA-Lib EMA 60"),
    ("talib_ROCP_120", "talib", "talib_ROCP_120", "talib", "TA-Lib ROCP 120"),
    ("talib_ROCR_120", "talib", "talib_ROCR_120", "talib", "TA-Lib ROCR 120"),
    ("talib_ROCR100_120", "talib", "talib_ROCR100_120", "talib", "TA-Lib ROCR100 120"),
    ("talib_CMO_120", "talib", "talib_CMO_120", "talib", "TA-Lib CMO 120"),
    ("talib_T3_120", "talib", "talib_T3_120", "talib", "TA-Lib T3 120"),
    ("talib_TRIX_120", "talib", "talib_TRIX_120", "talib", "TA-Lib TRIX 120"),
    ("talib_BBANDS_20_upper", "talib", "talib_BBANDS_20_upper", "talib", "布林上轨"),
    ("talib_BBANDS_20_middle", "talib", "talib_BBANDS_20_middle", "talib", "布林中轨"),
    ("talib_BBANDS_20_lower", "talib", "talib_BBANDS_20_lower", "talib", "布林下轨"),
    ("talib_MACD_dif", "talib", "talib_MACD_dif", "talib", "TA-Lib MACD DIF"),
    ("talib_MACD_dea", "talib", "talib_MACD_dea", "talib", "TA-Lib MACD DEA"),
    ("talib_MACD_hist", "talib", "talib_MACD_hist", "talib", "TA-Lib MACD 柱状图"),
    ("talib_MACDEXT_macd", "talib", "talib_MACDEXT_macd", "talib", "TA-Lib MACDEXT MACD"),
    ("talib_MACDEXT_signal", "talib", "talib_MACDEXT_signal", "talib", "TA-Lib MACDEXT Signal"),
    ("talib_MACDEXT_hist", "talib", "talib_MACDEXT_hist", "talib", "TA-Lib MACDEXT 柱状图"),
    ("talib_MACDFIX_macd", "talib", "talib_MACDFIX_macd", "talib", "TA-Lib MACDFIX MACD"),
    ("talib_MACDFIX_signal", "talib", "talib_MACDFIX_signal", "talib", "TA-Lib MACDFIX Signal"),
    ("talib_MACDFIX_hist", "talib", "talib_MACDFIX_hist", "talib", "TA-Lib MACDFIX 柱状图"),
    ("talib_STOCH_k", "talib", "talib_STOCH_k", "talib", "TA-Lib STOCH %K"),
    ("talib_STOCH_d", "talib", "talib_STOCH_d", "talib", "TA-Lib STOCH %D"),
    ("talib_STOCHF_k", "talib", "talib_STOCHF_k", "talib", "TA-Lib STOCHF %K"),
    ("talib_STOCHF_d", "talib", "talib_STOCHF_d", "talib", "TA-Lib STOCHF %D"),
    ("talib_STOCHRSI_k", "talib", "talib_STOCHRSI_k", "talib", "TA-Lib STOCHRSI %K"),
    ("talib_STOCHRSI_d", "talib", "talib_STOCHRSI_d", "talib", "TA-Lib STOCHRSI %D"),
    ("talib_AROON_14_up", "talib", "talib_AROON_14_up", "talib", "TA-Lib AROON 14 Up"),
    ("talib_AROON_14_down", "talib", "talib_AROON_14_down", "talib", "TA-Lib AROON 14 Down"),
    ("talib_HT_PHASOR_inphase", "talib", "talib_HT_PHASOR_inphase", "talib", "HT同相分量"),
    ("talib_HT_PHASOR_quadrature", "talib", "talib_HT_PHASOR_quadrature", "talib", "HT正交分量"),
    ("talib_HT_SINE_sine", "talib", "talib_HT_SINE_sine", "talib", "HT正弦波"),
    ("talib_HT_SINE_leadsine", "talib", "talib_HT_SINE_leadsine", "talib", "HT超前正弦波"),
]


def register_engine_delegated_factors() -> int:
    """将所有引擎独有因子注册为 EngineDelegatedFactor 实例。

    Returns: 本次实际注册的数量（已存在的跳过）。
    """
    n = 0
    for name, group_id, batch_col, category, description in _ENGINE_ONLY_FACTORS:
        try:
            FactorRegistry.get(name)
            continue  # already registered
        except ValueError:
            pass

        cls = type(
            f"_EngineDel_{group_id}_{name.replace('.', '_')}",
            (EngineDelegatedFactor,),
            {
                "_group_id": group_id,
                "_batch_column": batch_col,
                "category": category,
                "description": description,
                "detail": "",
            },
        )
        FactorRegistry.register(name, cls())
        n += 1

    if n > 0:
        logger.info("Registered %d engine-delegated factors", n)
    return n
