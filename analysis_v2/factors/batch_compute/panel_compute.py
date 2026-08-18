"""向量化因子工具模块：18 个 ``compute_*`` 组函数。"""

from __future__ import annotations

import concurrent.futures
import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from analysis_v2.data._error import API_EXCEPTIONS
from analysis_v2.indicators.indicators import (
    atr_norm as _ind_atr_norm,
)
from analysis_v2.indicators.indicators import (
    downside_risk as _ind_downside_risk,
)
from analysis_v2.indicators.indicators import (
    efficiency_ratio as _ind_efficiency_ratio,
)
from analysis_v2.indicators.indicators import (
    garman_klass_volatility as _ind_garman_klass,
)
from analysis_v2.indicators.indicators import (
    kama as _ind_kama,
)
from analysis_v2.indicators.indicators import (
    log_return as _ind_log_return,
)
from analysis_v2.indicators.indicators import (
    momentum_acceleration as _ind_momentum_acceleration,
)
from analysis_v2.indicators.indicators import (
    parkinson_volatility as _ind_parkinson,
)
from analysis_v2.indicators.indicators import (
    price_change as _ind_price_change,
)
from analysis_v2.indicators.indicators import (
    price_momentum_strength as _ind_price_momentum_strength,
)
from analysis_v2.indicators.indicators import (
    reversal as _ind_reversal,
)
from analysis_v2.indicators.indicators import (
    rogers_satchell_volatility as _ind_rogers_satchell,
)
from analysis_v2.indicators.indicators import (
    var_95 as _ind_var_95,
)
from analysis_v2.indicators.kernels.group_rolling import (
    pct_change as _rpct,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_dot as _rdot,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_ewm_alpha as _rewm,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_kurt as _rkurt,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_max as _rmax,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_mean as _rm,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_min as _rmin,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_rank as _rrank,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_skew as _rskew,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_std as _rs,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_sum as _rsum,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_var as _rvar,
)
from analysis_v2.indicators.kernels.group_rolling import (
    shift as _rshift,
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# 列名 → 组函数注册表
# ═══════════════════════════════════════════════════════════════

_GROUP_SPEC: list[tuple[str, list[str]]] = [
    (
        "ma_ema",
        [
            "ma_5",
            "ma_10",
            "ma_20",
            "ma_60",
            "ma_120",
            "ema_5",
            "ema_10",
            "ema_12",
            "ema_20",
            "ema_26",
            "ema_120",
            "emac_5",
            "emac_10",
            "emac_12",
            "emac_20",
            "emac_26",
            "emac_60",
            "emac_120",
            "MAC5",
            "MAC10",
            "MAC20",
            "MAC60",
            "MAC120",
        ],
    ),
    (
        "oscillators",
        [
            "rsi_6",
            "rsi_14",
            "macd_dif",
            "macd_dea",
            "macd_hist",
            "kdj_k",
            "kdj_d",
            "kdj_j",
            "macdc",
            "bull_power",
            "bear_power",
            "bull_power_raw",
            "bear_power_raw",
            "emac_5",
            "emac_10",
            "emac_12",
        ],
    ),
    (
        "atr",
        ["atr_14", "atr_6", "ATR14_raw", "ATR6_raw", "atr_norm_14"],
    ),
    (
        "bollinger",
        ["boll_up", "boll", "boll_down", "boll_width", "bbic"],
    ),
    (
        "trend",
        [
            "bias_5",
            "bias_6",
            "bias_10",
            "bias_12",
            "bias_20",
            "bias_24",
            "bias_60",
            "roc_6",
            "roc_10",
            "roc_12",
            "roc_20",
            "roc_60",
            "roc_120",
            "momentum_5",
            "momentum_10",
            "momentum_20",
            "momentum_60",
            "momentum_120",
            "cci_5",
            "cci_10",
            "cci_14",
            "cci_15",
            "cci_20",
            "cci_88",
            "price_1m",
            "price_3m",
            "price_1y",
            "rank_1m",
            "single_day_vpt",
            "single_day_vpt_6",
            "single_day_vpt_12",
        ],
    ),
    (
        "vol_price",
        [
            "vol_5",
            "vol_10",
            "vol_20",
            "vol_60",
            "vol_120",
            "vol_240",
            "vol_ma_5",
            "vol_ma_10",
            "vol_ma_20",
            "amount_ma_5",
            "amount_ma_10",
            "amount_ma_20",
            "vroc_6",
            "vroc_12",
            "vstd_6",
            "vstd_10",
            "vstd_20",
            "vema_5",
            "vema_10",
            "vema_12",
            "vema_26",
            "vosc",
            "davol_5",
            "davol_10",
            "davol_20",
            "vdea",
            "vmacd",
            "volume_zscore_20",
            "volume_ma_ratio",
            "vol_ratio",
            "amount_ratio",
            "volume_1m",
            "average_turnover_20d",
            "average_turnover_60d",
            "average_turnover_120d",
            "average_share_turnover_annual",
            "share_turnover_monthly",
            "average_share_turnover_quarterly",
            "turnover_volatility",
            "close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
        ],
    ),
    (
        "ar_br_psy_vr",
        ["ar", "br", "arbr", "psy", "vr"],
    ),
    (
        "wvad_vdiff_cr",
        [
            "wvad",
            "mawvad",
            "vdiff",
            "vdiff_ma_6",
            "cr_20",
            "plrc_6",
            "plrc_12",
            "plrc_24",
        ],
    ),
    (
        "trix_mass",
        ["trix_5", "trix_10", "trix_15", "trix_20", "mass"],
    ),
    (
        "statistics",
        [
            "sharpe_ratio_20",
            "sharpe_ratio_60",
            "sharpe_ratio_120",
            "sortino_ratio_20",
            "sortino_ratio_60",
            "sortino_ratio_120",
            "skewness_20",
            "skewness_60",
            "skewness_120",
            "kurtosis_20",
            "kurtosis_60",
            "kurtosis_120",
            "variance_20",
            "variance_60",
            "variance_120",
            "variance_250",
            "volatility_20",
            "volatility_60",
            "volatility_120",
            "volatility_250",
            "momentum",
            "cumulative_range",
            "historical_sigma",
            "fifty_two_week_close_rank",
        ],
    ),
    (
        "candlestick",
        [
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_location_value",
            "real_body",
            "candle_direction",
            "high_low_ratio",
            "close_open_ratio",
        ],
    ),
    (
        "price_position",
        [
            "percentile_20",
            "percentile_60",
            "distance_to_high_20",
            "distance_to_high_60",
            "distance_to_low_20",
            "distance_to_low_60",
            "max_drawdown_20",
            "breakout_strength_20",
        ],
    ),
    (
        "money_flow",
        [
            "cmf_20",
            "force_index",
            "force_index_ma",
            "vwap",
            "mfi_14",
            "obv",
            "obv_slope",
        ],
    ),
    (
        "aroon_rsrs",
        [
            "aroon_up_14",
            "aroon_down_14",
            "aroon_up_25",
            "aroon_down_25",
            "zscore",
            "willr_14",
            "zscore_slope",
        ],
    ),
    (
        "talib",
        [
            "talib_AD",
            "talib_ADOSC",
            "talib_ADXR_14",
            "talib_ADXR_21",
            "talib_ADX_14",
            "talib_APO",
            "talib_AROONOSC_14",
            "talib_AROON_14_down",
            "talib_AROON_14_up",
            "talib_ATR_14",
            "talib_ATR_21",
            "talib_AVGPRICE",
            "talib_BBANDS_20_lower",
            "talib_BBANDS_20_middle",
            "talib_BBANDS_20_upper",
            "talib_CCI_20",
            "talib_CMO_10",
            "talib_CMO_120",
            "talib_CMO_14",
            "talib_CMO_20",
            "talib_CMO_21",
            "talib_CMO_26",
            "talib_CMO_30",
            "talib_CMO_5",
            "talib_CMO_50",
            "talib_CMO_60",
            "talib_DX_14",
            "talib_DX_21",
            "talib_EMA_10",
            "talib_EMA_12",
            "talib_EMA_20",
            "talib_EMA_26",
            "talib_EMA_30",
            "talib_EMA_5",
            "talib_EMA_60",
            "talib_HT_DCPERIOD",
            "talib_HT_DCPHASE",
            "talib_HT_PHASOR_inphase",
            "talib_HT_PHASOR_quadrature",
            "talib_HT_SINE_leadsine",
            "talib_HT_SINE_sine",
            "talib_HT_TRENDMODE",
            "talib_LINEARREG_14",
            "talib_LINEARREG_ANGLE_14",
            "talib_LINEARREG_INTERCEPT_14",
            "talib_LINEARREG_SLOPE_14",
            "talib_MACDEXT_hist",
            "talib_MACDEXT_macd",
            "talib_MACDEXT_signal",
            "talib_MACDFIX_hist",
            "talib_MACDFIX_macd",
            "talib_MACDFIX_signal",
            "talib_MACD_dea",
            "talib_MACD_dif",
            "talib_MACD_hist",
            "talib_MAMA",
            "talib_MEDPRICE",
            "talib_MFI_14",
            "talib_MIDPOINT_14",
            "talib_MIDPOINT_20",
            "talib_MIDPOINT_30",
            "talib_MIDPRICE_14",
            "talib_MIDPRICE_20",
            "talib_MIDPRICE_30",
            "talib_MINUS_DI_14",
            "talib_MINUS_DM_14",
            "talib_MINUS_DM_21",
            "talib_MOM_10",
            "talib_NATR_14",
            "talib_NATR_21",
            "talib_OBV",
            "talib_PLUS_DI_14",
            "talib_PLUS_DM_14",
            "talib_PLUS_DM_21",
            "talib_PPO",
            "talib_ROCP_10",
            "talib_ROCP_120",
            "talib_ROCP_14",
            "talib_ROCP_20",
            "talib_ROCP_21",
            "talib_ROCP_26",
            "talib_ROCP_30",
            "talib_ROCP_5",
            "talib_ROCP_50",
            "talib_ROCP_60",
            "talib_ROCR100_10",
            "talib_ROCR100_120",
            "talib_ROCR100_14",
            "talib_ROCR100_20",
            "talib_ROCR100_21",
            "talib_ROCR100_26",
            "talib_ROCR100_30",
            "talib_ROCR100_5",
            "talib_ROCR100_50",
            "talib_ROCR100_60",
            "talib_ROCR_10",
            "talib_ROCR_120",
            "talib_ROCR_14",
            "talib_ROCR_20",
            "talib_ROCR_21",
            "talib_ROCR_26",
            "talib_ROCR_30",
            "talib_ROCR_5",
            "talib_ROCR_50",
            "talib_ROCR_60",
            "talib_ROC_12",
            "talib_RSI_14",
            "talib_RSI_21",
            "talib_RSI_6",
            "talib_SMA_10",
            "talib_SMA_20",
            "talib_SMA_30",
            "talib_SMA_5",
            "talib_SMA_60",
            "talib_STDDEV_20",
            "talib_STOCHF_d",
            "talib_STOCHF_k",
            "talib_STOCHRSI_d",
            "talib_STOCHRSI_k",
            "talib_STOCH_d",
            "talib_STOCH_k",
            "talib_T3_10",
            "talib_T3_120",
            "talib_T3_14",
            "talib_T3_20",
            "talib_T3_21",
            "talib_T3_26",
            "talib_T3_30",
            "talib_T3_5",
            "talib_T3_50",
            "talib_T3_60",
            "talib_TRANGE",
            "talib_TRIX_10",
            "talib_TRIX_120",
            "talib_TRIX_14",
            "talib_TRIX_20",
            "talib_TRIX_21",
            "talib_TRIX_26",
            "talib_TRIX_30",
            "talib_TRIX_5",
            "talib_TRIX_50",
            "talib_TRIX_60",
            "talib_TSF_14",
            "talib_TYPPRICE",
            "talib_VAR_20",
            "talib_WCLPRICE",
            "talib_WILLR_14",
        ],
    ),
    (
        "gs_quant",
        [
            "gs_volatility",
            "gs_rolling_volatility",
            "gs_rolling_sharpe",
            "gs_rolling_sortino",
            "gs_downside_deviation",
            "gs_rolling_returns",
            "gs_max_drawdown",
            "gs_cumulative_returns",
            "gs_cagr",
            "gs_drawdown_series",
            "gs_volatility_20",
            "gs_volatility_60",
            "gs_rolling_sharpe_20",
            "gs_rolling_sharpe_60",
            "gs_cagr_20",
            "gs_cagr_60",
            "gs_max_drawdown_20",
            "gs_downside_deviation_20",
            "gs_rolling_sortino_60",
            "gs_sharpe_ratio",
            "gs_sortino_ratio",
            "gs_calmar_ratio",
            "gs_mar_ratio",
            "gs_omega_ratio",
            "gs_var_historical",
            "gs_es_historical",
            "gs_drawdown_duration",
            "gs_average_drawdown",
            "gs_average_recovery_time",
            "gs_skewness",
            "gs_kurtosis",
            "gs_excess_kurtosis",
        ],
    ),
    (
        "risk_metrics",
        [
            "atr_norm_14",
            "parkinson_vol_20",
            "garman_klass_vol_20",
            "rogers_satchell_vol_20",
            "downside_risk_20",
            "var_95_20",
        ],
    ),
    (
        "momentum_quality",
        [
            "log_return_1",
            "log_return_5",
            "price_change_1",
            "price_change_5",
            "reversal_10",
            "momentum_acceleration",
            "price_momentum_strength_20",
            "efficiency_ratio_20",
            "kama_ratio_20",
            "ma_multi_align",
        ],
    ),
]

# 列名 → 组函数
_COLUMN_REGISTRY: dict[str, Callable[..., pd.DataFrame]] = {}


def _build_column_registry() -> None:
    """从 _GROUP_SPEC 构建列名 → 组函数的映射。"""
    _fn_map = {
        "ma_ema": compute_ma_ema_factors,
        "oscillators": compute_oscillator_factors,
        "atr": compute_atr_factors,
        "bollinger": compute_bollinger_factors,
        "trend": compute_trend_factors,
        "vol_price": compute_volume_price_factors,
        "ar_br_psy_vr": compute_arb_psy_vr_factors,
        "wvad_vdiff_cr": compute_wvad_vdiff_cr_factors,
        "trix_mass": compute_trix_mass_factors,
        "statistics": compute_stat_factors,
        "candlestick": compute_candlestick_factors,
        "price_position": compute_price_position_factors,
        "money_flow": compute_money_flow_factors,
        "aroon_rsrs": compute_aroon_rsrs_factors,
        "talib": compute_talib_factors,
        "gs_quant": compute_gs_quant_factors,
        "risk_metrics": compute_risk_metrics,
        "momentum_quality": compute_momentum_quality_factors,
    }
    for group_id, col_names in _GROUP_SPEC:
        fn = _fn_map.get(group_id)
        if fn is None:
            continue
        for col_name in col_names:
            _COLUMN_REGISTRY[col_name] = fn


def _get_group_labels(df: pd.DataFrame) -> np.ndarray:
    """从 DataFrame 的 symbol 列生成连续的整数组标签。"""
    return pd.factorize(df["symbol"].to_numpy(), sort=False)[0]


def _ret(df: pd.DataFrame) -> np.ndarray:
    """日收益率 (pct_change)。"""
    return np.asarray(_rpct(df["close"].to_numpy(), _get_group_labels(df), 1), dtype=float)


def _get_vol_base(daily: pd.DataFrame, gl: np.ndarray) -> np.ndarray:
    """获取量价因子计算用的基础序列。

    优先使用 turnover_rate（换手率），以匹配商业数据标准；
    然后回退到 turnover, volume/outstanding_share, 最后 raw volume。
    """
    if "turnover_rate" in daily.columns and daily["turnover_rate"].notna().any():
        return daily["turnover_rate"].to_numpy()
    if "turnover" in daily.columns:
        return daily["turnover"].to_numpy() * 100
    if "outstanding_share" in daily.columns:
        os_safe = daily["outstanding_share"].to_numpy().copy()
        os_safe[os_safe == 0] = np.nan
        return daily["volume"].to_numpy() / os_safe * 100
    return daily["volume"].to_numpy()


def _engine_wants(only_columns: frozenset[str] | None, *candidates: str) -> bool:
    if only_columns is None:
        return True
    return bool(only_columns.intersection(candidates))


def _prune_engine_columns(
    result: pd.DataFrame, only_columns: frozenset[str] | None
) -> pd.DataFrame:
    if only_columns is None:
        return result
    keep = [c for c in result.columns if c in ("date", "symbol") or c in only_columns]
    if len(keep) <= 2:
        return result[["date", "symbol"]].copy()
    return result[keep].copy()


def _apply_per_symbol(
    grouped: pd.core.groupby.generic.DataFrameGroupBy,
    func: Callable[..., pd.DataFrame | pd.Series],
    *,
    parallel: bool = True,
    max_workers: int | None = None,
) -> pd.DataFrame | pd.Series:
    """对每个 symbol 分组应用函数，返回对齐原始索引的结果（语义对齐旧实现）。"""
    if hasattr(grouped, "obj") and grouped.obj.empty:
        obj = grouped.obj
        sample = func(obj.iloc[:0]) if len(obj) == 0 else func(obj.iloc[:1])
        if isinstance(sample, pd.DataFrame):
            return pd.DataFrame(columns=sample.columns)
        return pd.Series(dtype=float)

    groups = list(grouped)
    if not parallel or len(groups) == 1:
        parts = []
        for _name, group in groups:
            result = func(group)
            result.index = group.index
            parts.append(result)
        return pd.concat(parts).reindex(grouped.obj.index)

    def process_group(
        name_group: tuple[object, pd.DataFrame],
    ) -> pd.DataFrame | pd.Series:
        _name, group = name_group
        result = func(group)
        result.index = group.index
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        parts = list(executor.map(process_group, groups))

    return pd.concat(parts).reindex(grouped.obj.index)


# ═══════════════════════════════════════════════════════════════
# 16 个 Group 函数
# ═══════════════════════════════════════════════════════════════


def compute_ma_ema_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """移动平均线组: MA5/10/20/60/120, EMA5/10/12/20/26/120"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].to_numpy()
    gl = _get_group_labels(daily)

    for w in [5, 10, 20, 60, 120]:
        cn = f"ma_{w}"
        if _engine_wants(only_columns, cn):
            result[cn] = _rm(close, gl, w, 1)
    for span in [5, 10, 12, 20, 26, 120]:
        cn = f"ema_{span}"
        if _engine_wants(only_columns, cn):
            alpha = 2.0 / (span + 1)
            result[cn] = _rewm(close, gl, alpha, 1)

    for span in [5, 10, 12, 20, 26, 60, 120]:
        cn = f"emac_{span}"
        if _engine_wants(only_columns, cn):
            alpha = 2.0 / (span + 1)
            ema_val = _rewm(close, gl, alpha, 1)
            result[cn] = np.where(close != 0, ema_val / close, 0.0)

    for w in [5, 10, 20, 60, 120]:
        cn = f"MAC{w}"
        if _engine_wants(only_columns, cn):
            ma_val = _rm(close, gl, w, 1)
            result[cn] = np.where(close != 0, ma_val / close, 0.0)

    return _prune_engine_columns(result, only_columns)


def compute_oscillator_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """摆动指标组: RSI(6/14), MACD, KDJ, EMAC, MACDC, Bear/Bull Power"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].to_numpy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    gl = _get_group_labels(daily)

    for w in [6, 14]:
        cn = f"rsi_{w}"
        if _engine_wants(only_columns, cn):
            result[cn] = _rsi(close, gl, w)

    need_macd_blk = _engine_wants(
        only_columns,
        "macd_dif",
        "macd_dea",
        "macd_hist",
        "macdc",
        "emac_12",
    )
    macd: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if need_macd_blk:
        macd = _macd(close, gl)
        if _engine_wants(only_columns, "macd_dif"):
            result["macd_dif"] = macd[0]
        if _engine_wants(only_columns, "macd_dea"):
            result["macd_dea"] = macd[1]
        if _engine_wants(only_columns, "macd_hist"):
            result["macd_hist"] = macd[2]
        if _engine_wants(only_columns, "macdc"):
            dif, dea, _hist = macd
            result["macdc"] = np.where(close != 0, (dif - dea) * 2 / close, 0.0)
        if _engine_wants(only_columns, "emac_12"):
            result["emac_12"] = np.where(close != 0, macd[0] / close, 0.0)

    if _engine_wants(only_columns, "kdj_k", "kdj_d", "kdj_j"):
        kdj = _kdj(high, low, close, gl)
        if _engine_wants(only_columns, "kdj_k"):
            result["kdj_k"] = kdj[0]
        if _engine_wants(only_columns, "kdj_d"):
            result["kdj_d"] = kdj[1]
        if _engine_wants(only_columns, "kdj_j"):
            result["kdj_j"] = kdj[2]

    need_bb = _engine_wants(
        only_columns,
        "bull_power_raw",
        "bear_power_raw",
        "bull_power",
        "bear_power",
    )
    if need_bb:
        ema13 = _rewm(close, gl, 2.0 / 14, 1)
        if _engine_wants(only_columns, "bull_power_raw"):
            result["bull_power_raw"] = high - ema13
        if _engine_wants(only_columns, "bear_power_raw"):
            result["bear_power_raw"] = low - ema13
        if _engine_wants(only_columns, "bull_power"):
            result["bull_power"] = np.where(close != 0, (high - ema13) / close, 0.0)
        if _engine_wants(only_columns, "bear_power"):
            result["bear_power"] = np.where(close != 0, (low - ema13) / close, 0.0)

    if _engine_wants(only_columns, "emac_5", "emac_10"):
        ema5 = _rewm(close, gl, 2.0 / 6, 1)
        ema10 = _rewm(close, gl, 2.0 / 11, 1)
        if _engine_wants(only_columns, "emac_5"):
            result["emac_5"] = np.where(close != 0, ema5 / close, 0.0)
        if _engine_wants(only_columns, "emac_10"):
            result["emac_10"] = np.where(close != 0, ema10 / close, 0.0)

    return _prune_engine_columns(result, only_columns)


def _rsi(close: np.ndarray, gl: np.ndarray, window: int) -> np.ndarray:
    """RSI 计算"""
    ret = _rpct(close, gl, 1)
    gain = np.where(ret > 0, ret, 0.0)
    loss = np.where(ret < 0, -ret, 0.0)
    avg_gain = _rewm(gain, gl, 1.0 / window, window)
    avg_loss = _rewm(loss, gl, 1.0 / window, window)
    rs = np.where(avg_loss == 0, 100.0, avg_gain / avg_loss)
    return 100.0 - 100.0 / (1.0 + rs)


def _macd(
    close: np.ndarray, gl: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD: DIF, DEA, HIST"""
    ema12 = _rewm(close, gl, 2.0 / 13, 1)
    ema26 = _rewm(close, gl, 2.0 / 27, 1)
    dif = ema12 - ema26
    dea = _rewm(dif, gl, 2.0 / 10, 1)
    hist = 2.0 * (dif - dea)
    return dif, dea, hist


def _kdj(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, gl: np.ndarray, n: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KDJ: K, D, J (group-aware)"""
    hh = _rmax(high, gl, n, 1)
    ll = _rmin(low, gl, n, 1)
    rsv = np.where(hh == ll, 50.0, (close - ll) / (hh - ll) * 100.0)
    k = np.full_like(rsv, 50.0)
    d = np.full_like(rsv, 50.0)
    ng = int(gl.max()) + 1
    for g in range(ng):
        mask = gl == g
        idx = np.where(mask)[0]
        for pos, i in enumerate(idx):
            if pos > 0:
                k[i] = 2.0 / 3 * k[idx[pos - 1]] + 1.0 / 3 * rsv[i]
                d[i] = 2.0 / 3 * d[idx[pos - 1]] + 1.0 / 3 * k[i]
    j = 3.0 * k - 2.0 * d
    return k, d, j


def compute_atr_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """ATR 组: ATR14, ATR6, ATR14_raw, ATR6_raw, ATR_NORM14"""
    result = daily[["date", "symbol"]].copy()
    labels_all = (
        "atr_14",
        "atr_6",
        "ATR14_raw",
        "ATR6_raw",
        "atr_norm_14",
    )
    if not _engine_wants(only_columns, *labels_all):
        return _prune_engine_columns(result, only_columns)
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    close = daily["close"].to_numpy()
    gl = _get_group_labels(daily)

    tr = _true_range(high, low, close, gl)
    for w, label in [(14, "atr_14"), (6, "atr_6")]:
        if _engine_wants(only_columns, label):
            result[label] = _rewm(tr, gl, 1.0 / w, 1)

    for w, label in [(14, "ATR14_raw"), (6, "ATR6_raw")]:
        if _engine_wants(only_columns, label):
            result[label] = _rewm(tr, gl, 1.0 / w, 1)

    if _engine_wants(only_columns, "atr_norm_14"):
        atr14 = _rewm(tr, gl, 1.0 / 14, 1)
        result["atr_norm_14"] = np.where(close != 0, atr14 / close, 0.0)

    return _prune_engine_columns(result, only_columns)


def _true_range(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, gl: np.ndarray
) -> np.ndarray:
    """True Range"""
    prev_close = _rshift(close, gl, 1)
    hml = high - low
    hmc = np.abs(high - prev_close)
    lmc = np.abs(low - prev_close)
    return np.maximum(np.maximum(hml, hmc), lmc)


def _mad(
    values: np.ndarray, center: np.ndarray, gl: np.ndarray, window: int
) -> np.ndarray:
    """Mean Absolute Deviation (vectorized)."""
    abs_dev = np.abs(values - center)
    return _rm(abs_dev, gl, window, 1)


def _cci_window(tp: np.ndarray, gl: np.ndarray, window: int) -> np.ndarray:
    tp_ma = _rm(tp, gl, window, 1)
    mad = _mad(tp, tp_ma, gl, window)
    denom = np.where(mad != 0, 0.015 * mad, np.nan)
    return (tp - tp_ma) / denom


def _rolling_beta_zscore_slope(daily: pd.DataFrame, window: int = 18) -> pd.Series:
    """High ~ Low 滚动回归斜率，与旧实现一致。"""
    grouped = daily.groupby("symbol", sort=False)

    def _group(g: pd.DataFrame) -> pd.Series:
        h = g["high"].to_numpy(dtype=float)
        l_ = g["low"].to_numpy(dtype=float)
        n = len(h)
        if n < window:
            return pd.Series(np.nan, index=g.index, dtype=float)
        h_win = np.lib.stride_tricks.sliding_window_view(h, window)
        l_win = np.lib.stride_tricks.sliding_window_view(l_, window)
        sum_x = l_win.sum(axis=1)
        sum_y = h_win.sum(axis=1)
        sum_xy = (l_win * h_win).sum(axis=1)
        sum_xx = (l_win * l_win).sum(axis=1)
        denom = window * sum_xx - sum_x * sum_x
        beta = np.where(denom != 0, (window * sum_xy - sum_x * sum_y) / denom, np.nan)
        result_series = pd.Series(index=g.index, dtype=float)
        result_series.iloc[window - 1 :] = beta
        return result_series

    out = _apply_per_symbol(grouped, _group)
    return out.reindex(daily.index)


def compute_bollinger_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """布林带组: BOLL_UP, BOLL, BOLL_DOWN, BOLL_WIDTH, BBIC"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].to_numpy()
    gl = _get_group_labels(daily)

    need_bb_band = _engine_wants(
        only_columns, "boll_up", "boll", "boll_down", "boll_width"
    )
    if need_bb_band:
        ma = _rm(close, gl, 20, 1)
        std = _rs(close, gl, 20, 2)
        upper = ma + 2 * std
        mid = ma
        lower = ma - 2 * std
        if _engine_wants(only_columns, "boll_up"):
            result["boll_up"] = np.where(close != 0, upper / close, 0.0)
        if _engine_wants(only_columns, "boll"):
            result["boll"] = np.where(close != 0, mid / close, 0.0)
        if _engine_wants(only_columns, "boll_down"):
            result["boll_down"] = np.where(close != 0, lower / close, 0.0)
        if _engine_wants(only_columns, "boll_width"):
            result["boll_width"] = np.where(close != 0, (upper - lower) / close, 0.0)

    if _engine_wants(only_columns, "bbic"):
        ma3 = _rm(close, gl, 3, 1)
        ma6 = _rm(close, gl, 6, 1)
        ma12 = _rm(close, gl, 12, 1)
        ma24 = _rm(close, gl, 24, 1)
        bbi = (ma3 + ma6 + ma12 + ma24) / 4
        result["bbic"] = np.where(close != 0, bbi / close, 0.0)

    return _prune_engine_columns(result, only_columns)


def compute_trend_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """趋势因子组: BIAS, ROC, Momentum, CCI, Price/Volume/Rank"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].to_numpy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    gl = _get_group_labels(daily)

    # BIAS
    for w in [5, 10, 20, 60]:
        ma = _rm(close, gl, w, 1)
        result[f"bias_{w}"] = np.where(ma != 0, (close - ma) / ma * 100, 0.0)

    # ROC
    for w in [6, 12, 20, 60, 120]:
        prev = _rshift(close, gl, w)
        result[f"roc_{w}"] = np.where(prev != 0, (close - prev) / prev * 100, 0.0)

    # Momentum
    for w in [5, 10, 20, 60, 120]:
        prev = _rshift(close, gl, w)
        result[f"momentum_{w}"] = close - prev

    # CCI (multi-window, 与 indicators 口径一致)
    tp = (high + low + close) / 3.0
    for w in [5, 10, 15, 20, 88]:
        result[f"cci_{w}"] = _cci_window(tp, gl, w)

    # ensure cci_14 is always available
    if "cci_14" not in result.columns:
        result["cci_14"] = _cci_window(tp, gl, 14)

    # Price 1M / 3M / 1Y
    for d, name in [(21, "price_1m"), (63, "price_3m")]:
        sma = _rm(close, gl, d, d)
        result[name] = np.where(sma != 0, close / sma - 1, 0.0)
    sma_250 = _rm(close, gl, 250, 250)
    result["price_1y"] = np.where(sma_250 != 0, close / sma_250 - 1, 0.0)

    # Rank 1M (cross-sectional percentile rank, inverted)
    # Rank 1M: 1 - pct_rank(ret_21), cross-sectional percentile rank per date
    ret_21 = _rpct(close, gl, 21)
    rank_1m = 1.0 - pd.Series(ret_21).groupby(daily["date"].to_numpy()).rank(pct=True)
    result["rank_1m"] = rank_1m.values

    # BIAS extended windows (6, 12, 24)
    for w in [6, 12, 24]:
        ma = _rm(close, gl, w, 1)
        result[f"bias_{w}"] = np.where(ma != 0, (close - ma) / ma * 100, 0.0)

    # ROC 10
    prev10 = _rshift(close, gl, 10)
    result["roc_10"] = np.where(prev10 != 0, (close - prev10) / prev10 * 100, 0.0)

    # Single Day VPT
    _pc = _rpct(close, gl, 1)
    _vpt_single = np.where(~np.isnan(_pc), _pc, 0.0) * daily["volume"].to_numpy()
    result["single_day_vpt"] = _vpt_single
    result["single_day_vpt_6"] = _rm(_vpt_single, gl, 6, 1)
    result["single_day_vpt_12"] = _rm(_vpt_single, gl, 12, 1)

    return _prune_engine_columns(result, only_columns)


def compute_volume_price_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """量价因子组: VOL, VROC, VSTD, VEMA, VOSC, TVMA/TVSTD, davol, VDEA/VMACD, volume_zscore, vwma"""
    result = daily[["date", "symbol"]].copy()
    gl = _get_group_labels(daily)
    close = daily["close"].to_numpy()

    # Volume base: prefer turnover_rate → turnover → volume/os → volume
    _vol_base = _get_vol_base(daily, gl)
    raw_vol = daily["volume"].to_numpy() if "volume" in daily.columns else _vol_base
    amount = daily["amount"].to_numpy() if "amount" in daily.columns else raw_vol * 0

    # VOL (moving average of vol_base)
    for w in [5, 10, 20, 60, 120, 240]:
        result[f"vol_{w}"] = _rm(_vol_base, gl, w, 1)

    # DAVOL: normalized volume (vol / vol_ma120)
    vol_ma_120 = _rm(_vol_base, gl, 120, 1)
    vol_ma_120_safe = np.where(vol_ma_120 == 0, np.nan, vol_ma_120)
    for w in [5, 10, 20]:
        vol_w = _rm(_vol_base, gl, w, 1)
        result[f"davol_{w}"] = np.where(
            vol_ma_120_safe != 0, vol_w / vol_ma_120_safe, 0.0
        )

    # VROC (shift w-1 to match commercial standard)
    for w in [6, 12]:
        shifted = _rshift(_vol_base, gl, w - 1)
        result[f"vroc_{w}"] = np.where(
            shifted != 0, (_vol_base - shifted) / shifted * 100, 0.0
        )

    # VSTD
    for w in [6, 10, 20]:
        result[f"vstd_{w}"] = _rs(_vol_base, gl, w, 2)

    # VEMA
    for span in [5, 10, 12, 26]:
        alpha = 2.0 / (span + 1)
        result[f"vema_{span}"] = _rewm(_vol_base, gl, alpha, 1)

    # VOSC: (EMA12 - EMA26) / EMA26 * 100 (matching commercial standard)
    vema12 = _rewm(_vol_base, gl, 2.0 / 13, 1)
    vema26 = _rewm(_vol_base, gl, 2.0 / 27, 1)
    result["vosc"] = np.where(vema26 != 0, (vema12 - vema26) / vema26 * 100, 0.0)

    # VDEA / VMACD (volume MACD)
    vdif = vema12 - vema26
    vdea = _rewm(vdif, gl, 2.0 / 10, 1)
    result["vdea"] = vdea
    result["vmacd"] = 2.0 * (vdif - vdea)

    # TVMA / TVSTD (use amount directly)
    if "amount" in daily.columns:
        for w in [6, 20]:
            result[f"tvma_{w}"] = _rm(amount, gl, w, 1)
            result[f"tvstd_{w}"] = _rs(amount, gl, w, 2)

    # Volume Z-score
    vol_ma = _rm(raw_vol, gl, 20, 1)
    vol_std = _rs(raw_vol, gl, 20, 2)
    result["volume_zscore_20"] = np.where(
        vol_std != 0, (raw_vol - vol_ma) / vol_std, 0.0
    )

    # Volume MA Ratio
    vol_ma5 = _rm(raw_vol, gl, 5, 1)
    result["volume_ma_ratio"] = np.where(vol_ma5 != 0, raw_vol / vol_ma5, 0.0)

    # VWMA / Price-VWMA Ratio (VWAP-based)
    if "amount" in daily.columns:
        tp = (daily["high"].to_numpy() + daily["low"].to_numpy() + close) / 3.0
        vwap_20 = _rsum(tp * raw_vol, gl, 20, 1) / (_rsum(raw_vol, gl, 20, 1) + 1e-10)
        result["vwma_20"] = vwap_20
        result["price_vwma_ratio"] = np.where(vwap_20 != 0, close / vwap_20, 0.0)

    # Volume 1M (21-day sum of raw volume)
    result["volume_1m"] = _rsum(raw_vol, gl, 21, 1)

    # Average turnover
    for w, name in [
        (20, "average_turnover_20d"),
        (60, "average_turnover_60d"),
        (120, "average_turnover_120d"),
    ]:
        result[name] = _rm(_vol_base, gl, w, 1)
    result["turnover_volatility"] = _rs(_vol_base, gl, 20, 2)

    # vol_ma (raw volume MA)
    for w in [5, 10, 20]:
        result[f"vol_ma_{w}"] = _rm(raw_vol, gl, w, 1)

    # amount_ma
    if "amount" in daily.columns:
        for w in [5, 10, 20]:
            result[f"amount_ma_{w}"] = _rm(amount, gl, w, 1)

    # vol_ratio / amount_ratio
    result["vol_ratio"] = np.where(vol_ma5 != 0, raw_vol / vol_ma5, 0.0)
    if "amount" in daily.columns:
        amt_ma5 = _rm(amount, gl, 5, 1)
        result["amount_ratio"] = np.where(amt_ma5 != 0, amount / amt_ma5, 0.0)

    # Turnover extended (annual, monthly, quarterly)
    result["average_share_turnover_annual"] = _rm(_vol_base, gl, 252, 1)
    result["share_turnover_monthly"] = _rm(_vol_base, gl, 21, 1)
    result["average_share_turnover_quarterly"] = _rm(_vol_base, gl, 60, 1)

    # OHLCV raw fields (for expression factors / commercial alignment)
    result["close"] = close
    if "open" in daily.columns:
        result["open"] = daily["open"].to_numpy()
    if "high" in daily.columns:
        result["high"] = daily["high"].to_numpy()
    if "low" in daily.columns:
        result["low"] = daily["low"].to_numpy()
    if "volume" in daily.columns:
        result["volume"] = daily["volume"].to_numpy()
    if "amount" in daily.columns:
        result["amount"] = daily["amount"].to_numpy()

    return _prune_engine_columns(result, only_columns)


def _turnover_rate(daily: pd.DataFrame, gl: np.ndarray) -> np.ndarray | None:
    if "turnover_rate" in daily.columns:
        return daily["turnover_rate"].to_numpy()

    return None


def compute_arb_psy_vr_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """AR/BR/PSY/VR 因子组 + ARBR"""
    result = daily[["date", "symbol"]].copy()
    open_p = daily["open"].to_numpy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    close = daily["close"].to_numpy()
    volume = daily["volume"].to_numpy()
    gl = _get_group_labels(daily)

    # AR
    h_o = _rsum(high - open_p, gl, 26, 1)
    o_l = np.where(
        _rsum(open_p - low, gl, 26, 1) != 0, _rsum(open_p - low, gl, 26, 1), np.nan
    )
    result["ar"] = h_o / o_l * 100

    # BR
    prev_close = _rshift(close, gl, 1)
    h_c = _rsum(high - prev_close, gl, 26, 1)
    c_l_val = _rsum(prev_close - low, gl, 26, 1)
    c_l_safe = np.where(c_l_val != 0, c_l_val, np.nan)
    result["br"] = h_c / c_l_safe * 100

    # ARBR
    result["arbr"] = result["ar"].to_numpy() - result["br"].to_numpy()

    # PSY
    up_days = _rsum((close > _rshift(close, gl, 1)).astype(float), gl, 12, 1)
    result["psy"] = up_days / 12.0 * 100

    # VR
    vol_up = _rsum(np.where(close > _rshift(close, gl, 1), volume, 0.0), gl, 26, 1)
    vol_down_raw = _rsum(
        np.where(close < _rshift(close, gl, 1), volume, 0.0), gl, 26, 1
    )
    vol_down_safe = np.where(vol_down_raw != 0, vol_down_raw, np.nan)
    result["vr"] = vol_up / vol_down_safe * 100

    return _prune_engine_columns(result, only_columns)


def compute_wvad_vdiff_cr_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """WVAD/MAWVAD/VDIFF/CR/PLRC 因子组"""
    result = daily[["date", "symbol"]].copy()
    open_p = daily["open"].to_numpy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    close = daily["close"].to_numpy()
    volume = daily["volume"].to_numpy()
    gl = _get_group_labels(daily)

    # WVAD (window=6 matching commercial standard)
    hl = high - low
    wvad = np.where(hl != 0, (close - open_p) / hl * volume, 0.0)
    result["wvad"] = _rsum(wvad, gl, 6, 1)
    result["mawvad"] = _rm(wvad, gl, 6, 1)

    # VDIFF (volume diff)
    v_diff = volume - _rshift(volume, gl, 1)
    result["vdiff"] = v_diff
    result["vdiff_ma_6"] = _rm(v_diff, gl, 6, 1)

    # CR20 (window=20, using previous mid price, matching commercial standard)
    prev_mid = (_rshift(high, gl, 1) + _rshift(low, gl, 1)) / 2.0
    cr_up = _rsum(np.where(high > prev_mid, high - prev_mid, 0.0), gl, 20, 1)
    cr_down = _rsum(np.where(low < prev_mid, prev_mid - low, 0.0), gl, 20, 1)
    result["cr_20"] = np.where(cr_down != 0, cr_up / cr_down * 100, np.nan)

    # PLRC (normalized linear regression slope)
    for w in [6, 12, 24]:
        x_arr = np.arange(w, dtype=np.float64)
        x_mean = x_arr.mean()
        x_centered = x_arr - x_mean
        denom = np.dot(x_centered, x_centered)
        close_s = pd.Series(close, index=daily.index)
        gl_s = pd.Series(gl, index=daily.index)
        rolling_dot = _rdot(close_s, gl_s, x_centered, w)
        rolling_mean = _rm(close, gl, w, w)
        result[f"plrc_{w}"] = np.where(
            rolling_mean != 0,
            rolling_dot.values / rolling_mean / denom,
            0.0,
        )

    return _prune_engine_columns(result, only_columns)


def compute_trix_mass_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """TRIX / MASS 因子组 (multi-window TRIX)"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].to_numpy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    gl = _get_group_labels(daily)

    # TRIX (multi-window)
    for w in [5, 10, 15, 20]:
        alpha = 2.0 / (w + 1)
        tr = _rewm(_rewm(_rewm(close, gl, alpha, 1), gl, alpha, 1), gl, alpha, 1)
        tr_prev = _rshift(tr, gl, 1)
        result[f"trix_{w}"] = np.where(
            tr_prev != 0, (tr - tr_prev) / tr_prev * 100, 0.0
        )

    # MASS: EMA(diff) / EMA(EMA(diff))
    diff = high - low
    ema9 = _rewm(diff, gl, 2.0 / 10, 1)
    ema9_2 = _rewm(ema9, gl, 2.0 / 10, 1)
    ratio = np.where(ema9_2 != 0, ema9 / ema9_2, 1.0)
    result["mass"] = _rsum(ratio, gl, 25, 1)

    return _prune_engine_columns(result, only_columns)


def compute_stat_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """统计因子组: Sharpe(20/60/120), Sortino(20/60/120), Skewness, Kurtosis,
    Momentum(Barra), CumulativeRange, HistoricalSigma"""
    result = daily[["date", "symbol"]].copy()
    gl = _get_group_labels(daily)
    ret = _ret(daily)
    close = daily["close"].to_numpy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()

    _rf_daily = 0.03 / 252

    for w in [20, 60, 120]:
        mean_ret = _rm(ret, gl, w, 1)
        std_ret = _rs(ret, gl, w, 2)
        result[f"sharpe_ratio_{w}"] = np.where(
            std_ret != 0,
            (mean_ret - _rf_daily) / std_ret * np.sqrt(252),
            0.0,
        )
        result[f"skewness_{w}"] = _rskew(ret, gl, w, 5)
        result[f"kurtosis_{w}"] = _rkurt(ret, gl, w, 5)

    for w in [20, 60, 120]:
        down = np.where(ret < 0, ret, 0.0)
        down_std = _rs(down, gl, w, 2)
        mean_ret = _rm(ret, gl, w, 1)
        result[f"sortino_ratio_{w}"] = np.where(
            down_std != 0,
            (mean_ret - _rf_daily) / down_std * np.sqrt(252),
            0.0,
        )

    # Momentum (Barra: lag=21, halflife=126)
    shifted_close = _rshift(close, gl, 1)
    log_ret = pd.Series(np.log(np.where(shifted_close > 0, close / shifted_close, 1.0)))
    lagged_ret = _rshift(log_ret.values, gl, 21)
    hl_alpha = 1.0 - np.exp(np.log(0.5) / 126.0)
    try:
        momentum_val = _rewm(lagged_ret, gl, hl_alpha, 1)
        result["momentum"] = momentum_val
    except API_EXCEPTIONS as e:
        logger.debug("compute_stat_factors: momentum failed: %s", e)

    # Cumulative Range: mean((H-L)/prev_close, 120)
    prev_close = _rshift(close, gl, 1)
    daily_range = np.where(prev_close != 0, (high - low) / prev_close, 0.0)
    result["cumulative_range"] = _rm(daily_range, gl, 120, 1)

    # Historical Sigma: 252-day rolling vol * sqrt(252)
    result["historical_sigma"] = _rs(ret, gl, 252, 2) * np.sqrt(252)

    # Variance (annualized)
    for w in [20, 60, 120, 250]:
        result[f"variance_{w}"] = _rvar(ret, gl, w, 2) * 252
        result[f"volatility_{w}"] = _rs(ret, gl, w, 2)

    # Fifty-two week close rank (percentile rank, inverted)
    result["fifty_two_week_close_rank"] = 1.0 - _rrank(close, gl, 252, 1)

    return _prune_engine_columns(result, only_columns)


def compute_candlestick_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """K 线形态因子组"""
    result = daily[["date", "symbol"]].copy()
    open_p = daily["open"].to_numpy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    close = daily["close"].to_numpy()

    body = np.abs(close - open_p)
    hlo = high - low

    result["body_ratio"] = np.where(hlo != 0, body / hlo, 0.0)
    upper = high - np.maximum(close, open_p)
    result["upper_shadow_ratio"] = np.where(hlo != 0, upper / hlo, 0.0)
    lower = np.minimum(close, open_p) - low
    result["lower_shadow_ratio"] = np.where(hlo != 0, lower / hlo, 0.0)
    result["close_location_value"] = np.where(hlo != 0, (close - low) / hlo, 0.5)
    result["real_body"] = body
    result["candle_direction"] = np.sign(close - open_p)
    result["high_low_ratio"] = np.where(low != 0, high / low, 0.0)
    result["close_open_ratio"] = np.where(open_p != 0, close / open_p, 0.0)

    return _prune_engine_columns(result, only_columns)


def compute_price_position_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """价格位置因子组: Percentile(20/60), MaxDrawdown, DistanceToHigh/Low"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].to_numpy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    gl = _get_group_labels(daily)

    for w in [20, 60]:
        hh = _rmax(high, gl, w, 1)
        ll = _rmin(low, gl, w, 1)
        result[f"percentile_{w}"] = np.where(
            hh != ll, (close - ll) / (hh - ll) * 100, 50.0
        )
        result[f"distance_to_high_{w}"] = np.where(
            hh != 0, (close - hh) / hh * 100, 0.0
        )
        result[f"distance_to_low_{w}"] = np.where(ll != 0, (close - ll) / ll * 100, 0.0)

    # Max Drawdown
    peak = _rmax(close, gl, 20, 1)
    result["max_drawdown_20"] = np.where(peak != 0, (close - peak) / peak * 100, 0.0)

    # Breakout strength
    close_rank = _rrank(close, gl, 20, 1)
    result["breakout_strength_20"] = close_rank

    return _prune_engine_columns(result, only_columns)


def compute_money_flow_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """资金流因子组: CMF, ForceIndex, VWAP, MFI, OBV, OBV_Slope, ForceIndexMA"""
    result = daily[["date", "symbol"]].copy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    close = daily["close"].to_numpy()
    volume = daily["volume"].to_numpy()
    gl = _get_group_labels(daily)

    # CMF
    clv = ((close - low) - (high - close)) / (high - low + 1e-10) * volume
    result["cmf_20"] = _rsum(clv, gl, 20, 1) / (_rsum(volume, gl, 20, 1) + 1e-10)

    # Force Index
    ret = (close - _rshift(close, gl, 1)) * volume
    result["force_index"] = ret
    result["force_index_ma"] = _rm(ret, gl, 13, 1)

    # VWAP
    tp = (high + low + close) / 3.0
    vwap_20 = _rsum(tp * volume, gl, 20, 1) / (_rsum(volume, gl, 20, 1) + 1e-10)
    result["vwap"] = vwap_20

    # MFI
    tp_ret = tp - _rshift(tp, gl, 1)
    pos_flow = _rsum(np.where(tp_ret > 0, tp * volume, 0.0), gl, 14, 1)
    neg_flow = _rsum(np.where(tp_ret < 0, tp * volume, 0.0), gl, 14, 1)
    mfr = np.where(neg_flow != 0, pos_flow / neg_flow, 100.0)
    result["mfi_14"] = 100.0 - 100.0 / (1.0 + mfr)

    # OBV (cumulative, not rolling)
    obv_signed = np.where(close > _rshift(close, gl, 1), volume, 0.0)
    obv_signed -= np.where(close < _rshift(close, gl, 1), volume, 0.0)
    obv_val = pd.Series(obv_signed).groupby(gl).cumsum().values
    result["obv"] = obv_val

    # OBV Slope（5 日：obv.shift(5) - obv）
    obv_lag5 = pd.Series(obv_val).groupby(gl).shift(5).values
    result["obv_slope"] = obv_lag5 - obv_val

    # Money Flow (rolling sum of amount)
    if "amount" in daily.columns:
        result["money_flow_20"] = _rsum(daily["amount"].to_numpy(), gl, 20, 1)

    return _prune_engine_columns(result, only_columns)


def compute_aroon_rsrs_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """Aroon / RSRS / WillR 因子组"""
    result = daily[["date", "symbol"]].copy()
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    close = daily["close"].to_numpy()
    gl = _get_group_labels(daily)

    # Aroon
    for w in [14, 25]:
        a_up, a_down = _aroon(high, low, gl, w)
        result[f"aroon_up_{w}"] = a_up
        result[f"aroon_down_{w}"] = a_down

    # RSRS z-score
    result["zscore"] = compute_zscore(daily)

    # RSRS zscore_slope (rolling beta high~low)
    result["zscore_slope"] = _rolling_beta_zscore_slope(daily, window=18).values

    # WillR
    for w in [14]:
        hh = _rmax(high, gl, w, 1)
        ll = _rmin(low, gl, w, 1)
        result[f"willr_{w}"] = np.where(
            hh != ll, (hh - close) / (hh - ll) * -100, -50.0
        )

    return _prune_engine_columns(result, only_columns)


def _aroon(
    high: np.ndarray, low: np.ndarray, gl: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Aroon Up / Down"""
    n = len(high)
    a_up = np.full(n, np.nan)
    a_down = np.full(n, np.nan)
    ng = int(gl.max()) + 1
    for g in range(ng):
        mask = gl == g
        idx = np.where(mask)[0]
        for pos, i in enumerate(idx):
            if pos < window:
                continue
            window_idx = idx[pos - window + 1 : pos + 1]
            hh_pos = np.argmax(high[window_idx])
            ll_pos = np.argmin(low[window_idx])
            a_up[i] = (window - 1 - hh_pos) / (window - 1) * 100
            a_down[i] = (window - 1 - ll_pos) / (window - 1) * 100
    return a_up, a_down


def compute_zscore(daily: pd.DataFrame, window: int = 18) -> np.ndarray:
    """Z-score (RSRS 用)"""
    close = daily["close"].to_numpy()
    gl = _get_group_labels(daily)
    ma = _rm(close, gl, window, 1)
    std = _rs(close, gl, window, 2)
    return np.where(std != 0, (close - ma) / std, 0.0)


def _compute_expanding_risk_factors(
    close: np.ndarray, gids: np.ndarray, ng: int, ret: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute expanding-window risk/statistics factors for gs_quant group.

    These compute full-history (expanding window) statistics: sharpe_ratio,
    sortino_ratio, calmar_ratio, omega_ratio, VaR, ES, skewness, kurtosis,
    drawdown_duration, average_drawdown, average_recovery_time.
    """
    n = len(close)
    rf_daily = 0.03 / 252

    names = [
        "gs_sharpe_ratio",
        "gs_sortino_ratio",
        "gs_calmar_ratio",
        "gs_mar_ratio",
        "gs_omega_ratio",
        "gs_var_historical",
        "gs_es_historical",
        "gs_drawdown_duration",
        "gs_average_drawdown",
        "gs_average_recovery_time",
        "gs_skewness",
        "gs_kurtosis",
        "gs_excess_kurtosis",
    ]
    out = {k: np.full(n, np.nan, dtype=np.float64) for k in names}

    for g in range(ng):
        mask = gids == g
        idx = np.where(mask)[0]
        c = close[mask]
        r = ret[mask]

        n_sym = len(c)
        if n_sym < 3:
            continue

        r_eff = r[1:]

        cum_ret = np.cumsum(r_eff)
        cum_ret2 = np.cumsum(r_eff**2)
        cum_ret3 = np.cumsum(r_eff**3)
        cum_ret4 = np.cumsum(r_eff**4)

        down = np.where(r_eff < 0, r_eff, 0.0)
        cum_down2 = np.cumsum(down**2)
        cum_down_count = np.cumsum((r_eff < 0).astype(np.float64))

        cum_pos = np.cumsum(np.where(r_eff > 0, r_eff, 0.0))
        cum_neg = np.cumsum(np.where(r_eff < 0, -r_eff, 0.0))

        cummax_c = np.maximum.accumulate(c)
        dd = np.where(cummax_c != 0, c / cummax_c - 1, 0.0)

        peak_idx = 0
        in_dd = False
        trough_idx = 0
        dd_durations: list[int] = []
        recovery_times: list[int] = []

        for i in range(2, n_sym):
            j = i - 1
            n_ret = j + 1

            mean_r = cum_ret[j] / n_ret
            samp_var = 0.0
            if n_ret >= 2:
                samp_var = (cum_ret2[j] - cum_ret[j] ** 2 / n_ret) / (n_ret - 1)

            if samp_var > 1e-15:
                std_r = np.sqrt(samp_var)
                out["gs_sharpe_ratio"][idx[i]] = (
                    (mean_r - rf_daily) / std_r * np.sqrt(252)
                )

                if n_ret >= 3:
                    pop_var = samp_var * (n_ret - 1) / n_ret
                    m3 = (
                        cum_ret3[j] / n_ret
                        - 3 * mean_r * cum_ret2[j] / n_ret
                        + 2 * mean_r**3
                    )
                    if pop_var > 1e-15:
                        g1 = m3 / pop_var**1.5
                        out["gs_skewness"][idx[i]] = (
                            np.sqrt(n_ret * (n_ret - 1)) / (n_ret - 2) * g1
                        )

                if n_ret >= 4:
                    pop_var2 = samp_var * (n_ret - 1) / n_ret
                    m4 = (
                        cum_ret4[j] / n_ret
                        - 4 * mean_r * cum_ret3[j] / n_ret
                        + 6 * mean_r**2 * cum_ret2[j] / n_ret
                        - 3 * mean_r**4
                    )
                    if pop_var2 > 1e-15:
                        g2 = m4 / pop_var2**2 - 3
                        adj_kurt = (
                            (n_ret - 1)
                            / ((n_ret - 2) * (n_ret - 3))
                            * ((n_ret + 1) * g2 + 6)
                        )
                        out["gs_kurtosis"][idx[i]] = adj_kurt
                        out["gs_excess_kurtosis"][idx[i]] = adj_kurt

            if cum_down_count[j] >= 2:
                down_var = cum_down2[j] / cum_down_count[j]
                if down_var > 1e-15:
                    out["gs_sortino_ratio"][idx[i]] = (
                        (mean_r - rf_daily) / np.sqrt(down_var) * np.sqrt(252)
                    )

            if cum_neg[j] > 1e-15:
                out["gs_omega_ratio"][idx[i]] = cum_pos[j] / cum_neg[j]

            min_dd = np.min(dd[1 : i + 1])
            if min_dd < -1e-15 and n_ret >= 20:
                total_ret = c[i] / c[0] - 1
                if total_ret > -1:
                    cagr = (1 + total_ret) ** (252.0 / i) - 1
                    out["gs_calmar_ratio"][idx[i]] = cagr / abs(min_dd)
                    out["gs_mar_ratio"][idx[i]] = out["gs_calmar_ratio"][idx[i]]

            if n_ret >= 20:
                rets = r_eff[: j + 1]
                var_val = np.percentile(rets, 5)
                out["gs_var_historical"][idx[i]] = -var_val
                tail = rets[rets <= var_val]
                if len(tail) > 0:
                    out["gs_es_historical"][idx[i]] = -np.mean(tail)

            if c[i] > c[peak_idx]:
                if in_dd:
                    recovery_times.append(i - trough_idx)
                    dd_durations.append(trough_idx - peak_idx)
                    in_dd = False
                peak_idx = i
                trough_idx = i
            elif c[i] < c[peak_idx]:
                if not in_dd:
                    in_dd = True
                    trough_idx = i
                elif c[i] < c[trough_idx]:
                    trough_idx = i

            neg_dd = dd[1 : i + 1][dd[1 : i + 1] < -1e-10]
            if len(neg_dd) > 0:
                out["gs_average_drawdown"][idx[i]] = np.mean(np.abs(neg_dd))

            if dd_durations:
                out["gs_drawdown_duration"][idx[i]] = float(max(dd_durations))

            if recovery_times:
                out["gs_average_recovery_time"][idx[i]] = float(np.mean(recovery_times))

    return {k: v.astype(np.float32) for k, v in out.items()}


def compute_gs_quant_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """GS Quant 因子组 — 公式/窗口/命名对齐 factor_compute。"""
    if not daily.empty:
        daily = daily.sort_values(["symbol", "date"], kind="mergesort").reset_index(
            drop=True
        )
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].to_numpy()
    gl = _get_group_labels(daily)
    ng = gl.max() + 1 if len(gl) > 0 else 0
    ret = _ret(daily)

    _rf_daily = 0.03 / 252

    # gs_volatility / gs_rolling_volatility: annualized 20-day std
    vol_20 = _rs(ret, gl, 20, 2) * np.sqrt(252)
    result["gs_volatility"] = vol_20
    result["gs_rolling_volatility"] = vol_20

    # gs_rolling_sharpe: (mean_60 - rf) / std_60 * sqrt(252)
    mean_60 = _rm(ret, gl, 60, 5)
    std_60 = _rs(ret, gl, 60, 2)
    result["gs_rolling_sharpe"] = np.where(
        std_60 != 0, (mean_60 - _rf_daily) / std_60 * np.sqrt(252), 0.0
    )

    # gs_rolling_sortino: (mean_60 - rf) / downside_std_60 * sqrt(252)
    down_ret_60 = np.where(ret < 0, ret, 0.0)
    down_std_60 = np.sqrt(_rm(down_ret_60**2, gl, 60, 2))
    result["gs_rolling_sortino"] = np.where(
        down_std_60 != 0,
        (mean_60 - _rf_daily) / down_std_60 * np.sqrt(252),
        0.0,
    )

    # gs_downside_deviation: sqrt(mean(down_ret^2, 20))
    down_ret_20 = np.where(ret < 0, ret, 0.0)
    result["gs_downside_deviation"] = np.sqrt(_rm(down_ret_20**2, gl, 20, 2))

    # gs_rolling_returns: mean(ret, 20)
    result["gs_rolling_returns"] = _rm(ret, gl, 20, 5)

    # gs_max_drawdown: groupwise running max (cummax) → rolling 252d min
    cummax_s = pd.Series(close).groupby(gl).cummax().values
    dd = np.where(cummax_s != 0, close / cummax_s - 1, 0.0)
    result["gs_max_drawdown"] = (
        pd.Series(dd)
        .groupby(gl)
        .transform(lambda x: x.rolling(252, min_periods=20).min())
        .values
    )

    # gs_cumulative_returns: close / shift(close, 20) - 1
    shifted_20 = _rshift(close, gl, 20)
    result["gs_cumulative_returns"] = np.where(
        shifted_20 != 0, close / shifted_20 - 1, 0.0
    )

    # gs_cagr: close / shift(close, 252) - 1
    shifted_252 = _rshift(close, gl, 252)
    result["gs_cagr"] = np.where(shifted_252 != 0, close / shifted_252 - 1, 0.0)

    # gs_drawdown_series: close / cummax(close) - 1
    cummax_all = pd.Series(close).groupby(gl).cummax().values
    result["gs_drawdown_series"] = np.where(
        cummax_all != 0, close / cummax_all - 1, 0.0
    )

    # 保留带窗口后缀的别名（向后兼容）
    result["gs_volatility_20"] = result["gs_volatility"]
    result["gs_volatility_60"] = _rs(ret, gl, 60, 2) * np.sqrt(252)
    result["gs_rolling_sharpe_20"] = np.where(
        _rs(ret, gl, 20, 2) != 0,
        (_rm(ret, gl, 20, 1) - _rf_daily) / _rs(ret, gl, 20, 2) * np.sqrt(252),
        0.0,
    )
    result["gs_rolling_sharpe_60"] = result["gs_rolling_sharpe"]
    result["gs_cagr_20"] = np.where(shifted_20 != 0, close / shifted_20 - 1, 0.0)
    result["gs_cagr_60"] = result["gs_cagr"]
    result["gs_max_drawdown_20"] = compute_max_drawdown(close, gl, 20)
    result["gs_downside_deviation_20"] = result["gs_downside_deviation"]
    result["gs_rolling_sortino_60"] = result["gs_rolling_sortino"]

    # Expanding-window risk factors (migrated from Phase 2 serial path)
    if ng > 0:
        expanding = _compute_expanding_risk_factors(close, gl, ng, ret)
        for k, v in expanding.items():
            result[k] = v

    return _prune_engine_columns(result, only_columns)


def compute_max_drawdown(values: np.ndarray, gl: np.ndarray, window: int) -> np.ndarray:
    """滚动最大回撤"""
    peak = _rmax(values, gl, window, 1)
    return np.where(peak != 0, (values - peak) / peak, 0.0)


def compute_risk_metrics(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """风险指标组: atr_norm, parkinson_vol, garman_klass_vol,
    rogers_satchell_vol, downside_risk, var_95_20"""
    result = daily[["date", "symbol"]].copy()
    if daily.empty:
        return _prune_engine_columns(result, only_columns)

    grouped_sym = daily.groupby("symbol", sort=False)

    def _atr_g(g: pd.DataFrame) -> pd.Series:
        return _ind_atr_norm(g["high"], g["low"], g["close"], 14)

    result["atr_norm_14"] = _apply_per_symbol(grouped_sym, _atr_g).reindex(daily.index)

    def _pk_g(g: pd.DataFrame) -> pd.Series:
        return _ind_parkinson(g["high"], g["low"], 20, True)

    result["parkinson_vol_20"] = _apply_per_symbol(grouped_sym, _pk_g).reindex(
        daily.index
    )

    def _gk_g(g: pd.DataFrame) -> pd.Series:
        return _ind_garman_klass(g["open"], g["high"], g["low"], g["close"], 20, True)

    result["garman_klass_vol_20"] = _apply_per_symbol(grouped_sym, _gk_g).reindex(
        daily.index
    )

    def _rs_g(g: pd.DataFrame) -> pd.Series:
        return _ind_rogers_satchell(
            g["open"], g["high"], g["low"], g["close"], 20, True
        )

    result["rogers_satchell_vol_20"] = _apply_per_symbol(grouped_sym, _rs_g).reindex(
        daily.index
    )

    result["downside_risk_20"] = grouped_sym["close"].transform(
        lambda x: _ind_downside_risk(x, 20, True),
    )
    result["var_95_20"] = grouped_sym["close"].transform(
        lambda x: _ind_var_95(x, 20),
    )

    return _prune_engine_columns(result, only_columns)


def compute_momentum_quality_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """动量质量因子组: log_return, price_change, reversal, efficiency_ratio,
    kama_ratio, ma_multi_align"""
    result = daily[["date", "symbol"]].copy()
    gl = _get_group_labels(daily)
    close = daily["close"].to_numpy()

    if daily.empty:
        return _prune_engine_columns(result, only_columns)

    gclose = daily.groupby("symbol", sort=False)["close"]

    for w in [1, 5]:
        result[f"log_return_{w}"] = gclose.transform(
            lambda x, ww=w: _ind_log_return(x, ww),
        )
        result[f"price_change_{w}"] = gclose.transform(
            lambda x, ww=w: _ind_price_change(x, ww),
        )

    result["reversal_10"] = gclose.transform(lambda x: _ind_reversal(x, 10))
    result["momentum_acceleration"] = gclose.transform(
        lambda x: _ind_momentum_acceleration(x),
    )
    result["price_momentum_strength_20"] = gclose.transform(
        lambda x: _ind_price_momentum_strength(x, 20),
    )
    result["efficiency_ratio_20"] = gclose.transform(
        lambda x: _ind_efficiency_ratio(x, 20),
    )
    kama_20 = gclose.transform(lambda x: _ind_kama(x, 20))
    result["kama_ratio_20"] = np.where(
        kama_20 != 0, daily["close"].to_numpy() / kama_20.to_numpy() - 1.0, np.nan
    )

    ma5 = _rm(close, gl, 5, 5)
    ma10 = _rm(close, gl, 10, 10)
    ma20 = _rm(close, gl, 20, 20)
    ma60 = _rm(close, gl, 60, 60)
    result["ma_multi_align"] = (
        (ma5 > ma10).astype(float)
        + (ma10 > ma20).astype(float)
        + (ma20 > ma60).astype(float)
    ) / 3.0

    return _prune_engine_columns(result, only_columns)


# ═══════════════════════════════════════════════════════════════
# TA-Lib 组
# ═══════════════════════════════════════════════════════════════


def _talib_per_group_bv(
    ng: int,
    gl: np.ndarray,
    col_map: dict[str, np.ndarray],
    fn,
    input_cols: list[str],
    nan_arr: np.ndarray,
    **kwargs,
) -> np.ndarray:
    arr = nan_arr.copy()
    for g in range(ng):
        mask = gl == g
        g_arrs = [col_map[c][mask] for c in input_cols]
        min_len = kwargs.get("min_len", max(kwargs.get("timeperiod", 0) + 1, 2))
        if len(g_arrs[0]) < min_len:
            continue
        result_arr = fn(*g_arrs, **kwargs)
        if result_arr is not None:
            if isinstance(result_arr, tuple):
                result_arr = result_arr[0]
            arr[mask] = result_arr
    return arr


def compute_talib_factors(
    daily: pd.DataFrame, *, only_columns: frozenset[str] | None = None
) -> pd.DataFrame:
    """TA-Lib 因子组 (单次 groupby, 批量调用)"""
    result = daily[["date", "symbol"]].copy()
    try:
        import talib
    except ImportError:
        logger.warning("TA-Lib not installed, skipping talib factors")
        # 返回空 DataFrame，下游写文件时会跳过
        return result.iloc[:0]

    close = daily["close"].to_numpy()
    open_ = daily.get("open")
    high = daily["high"].to_numpy()
    low = daily["low"].to_numpy()
    volume = daily["volume"].to_numpy()
    gl = _get_group_labels(daily)
    ng = int(gl.max()) + 1
    nan = np.full(len(close), np.nan)

    col_map: dict[str, np.ndarray] = {
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
    }
    if open_ is not None:
        col_map["open"] = open_.values

    pg = lambda fn, cols, **kw: _talib_per_group_bv(
        ng, gl, col_map, fn, list(cols), nan, **kw
    )

    _CT = ["close"]
    _HC = ["high", "low", "close"]
    _HL = ["high", "low"]
    _HCV = ["high", "low", "close", "volume"]
    _OC = ["close", "volume"]
    _OC4 = ["open", "high", "low", "close"]
    _P5914 = [5, 10, 14, 20, 21, 26, 30, 50, 60, 120]

    _BW = only_columns

    _TP_SPECS: list[tuple] = [
        (talib.SMA, [5, 10, 20, 30, 60], "talib_SMA", _CT),
        (talib.EMA, [5, 10, 12, 20, 26, 30, 60], "talib_EMA", _CT),
        (talib.RSI, [6, 14, 21], "talib_RSI", _CT),
        (talib.MOM, [10], "talib_MOM", _CT),
        (talib.ROC, [12], "talib_ROC", _CT),
        (talib.STDDEV, [20], "talib_STDDEV", _CT),
        (talib.VAR, [20], "talib_VAR", _CT),
        (talib.LINEARREG, [14], "talib_LINEARREG", _CT),
        (talib.LINEARREG_SLOPE, [14], "talib_LINEARREG_SLOPE", _CT),
        (talib.LINEARREG_ANGLE, [14], "talib_LINEARREG_ANGLE", _CT),
        (talib.LINEARREG_INTERCEPT, [14], "talib_LINEARREG_INTERCEPT", _CT),
        (talib.TSF, [14], "talib_TSF", _CT),
        (talib.CMO, _P5914, "talib_CMO", _CT),
        (talib.ROCP, _P5914, "talib_ROCP", _CT),
        (talib.ROCR, _P5914, "talib_ROCR", _CT),
        (talib.ROCR100, _P5914, "talib_ROCR100", _CT),
        (talib.TRIX, _P5914, "talib_TRIX", _CT),
        (talib.MIDPOINT, [14, 20, 30], "talib_MIDPOINT", _CT),
        (talib.ATR, [14, 21], "talib_ATR", _HC),
        (talib.NATR, [14, 21], "talib_NATR", _HC),
        (talib.ADX, [14], "talib_ADX", _HC),
        (talib.ADXR, [14, 21], "talib_ADXR", _HC),
        (talib.DX, [14, 21], "talib_DX", _HC),
        (talib.PLUS_DI, [14], "talib_PLUS_DI", _HC),
        (talib.MINUS_DI, [14], "talib_MINUS_DI", _HC),
        (talib.CCI, [20], "talib_CCI", _HC),
        (talib.WILLR, [14], "talib_WILLR", _HC),
        (talib.MFI, [14], "talib_MFI", _HCV),
        (talib.AROONOSC, [14], "talib_AROONOSC", _HL),
        (talib.PLUS_DM, [14, 21], "talib_PLUS_DM", _HL),
        (talib.MINUS_DM, [14, 21], "talib_MINUS_DM", _HL),
        (talib.MIDPRICE, [14, 20, 30], "talib_MIDPRICE", _HL),
        (talib.TRANGE, [], "talib_TRANGE", _HC),
        (talib.TYPPRICE, [], "talib_TYPPRICE", _HC),
        (talib.WCLPRICE, [], "talib_WCLPRICE", _HC),
        (talib.MEDPRICE, [], "talib_MEDPRICE", _HL),
        (talib.AVGPRICE, [], "talib_AVGPRICE", _OC4) if open_ is not None else None,
        (talib.OBV, [], "talib_OBV", _OC),
        (talib.AD, [], "talib_AD", _HCV),
    ]

    for spec in _TP_SPECS:
        if spec is None:
            continue
        fn, windows, prefix, input_cols = spec
        if not windows:
            col_name = prefix
            if _engine_wants(_BW, col_name):
                result[col_name] = pg(fn, input_cols)
        else:
            for w in windows:
                col_name = f"{prefix}_{w}"
                if not _engine_wants(_BW, col_name):
                    continue
                result[col_name] = pg(fn, input_cols, timeperiod=w)

    # ── 特殊参数因子 ──
    for p in _P5914:
        cn = f"talib_T3_{p}"
        if _engine_wants(_BW, cn):
            result[cn] = pg(talib.T3, _CT, timeperiod=p, vfactor=0.7)

    for fn, prefix in [(talib.PPO, "talib_PPO"), (talib.APO, "talib_APO")]:
        if _engine_wants(_BW, prefix):
            result[prefix] = pg(fn, _CT, fastperiod=12, slowperiod=26, matype=0)

    if _engine_wants(_BW, "talib_MAMA"):
        result["talib_MAMA"] = pg(talib.MAMA, _CT, fastlimit=0.5, slowlimit=0.05)

    if _engine_wants(_BW, "talib_ADOSC"):
        result["talib_ADOSC"] = pg(talib.ADOSC, _HCV, fastperiod=3, slowperiod=10)

    for fn, prefix in [
        (talib.HT_DCPERIOD, "talib_HT_DCPERIOD"),
        (talib.HT_DCPHASE, "talib_HT_DCPHASE"),
        (talib.HT_TRENDMODE, "talib_HT_TRENDMODE"),
    ]:
        if _engine_wants(_BW, prefix):
            result[prefix] = pg(fn, _CT)

    # ── 多输出因子 ──
    need_bb = _engine_wants(
        _BW,
        "talib_BBANDS_20_upper",
        "talib_BBANDS_20_middle",
        "talib_BBANDS_20_lower",
    )
    if need_bb:
        arr_up, arr_mid, arr_low_arr = nan.copy(), nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            gv = close[mask]
            if len(gv) < 21:
                continue
            up, mid, low_b = talib.BBANDS(gv, timeperiod=20, nbdevup=2, nbdevdn=2)
            if up is not None:
                arr_up[mask] = up
                arr_mid[mask] = mid
                arr_low_arr[mask] = low_b
        if _engine_wants(_BW, "talib_BBANDS_20_upper"):
            result["talib_BBANDS_20_upper"] = arr_up
        if _engine_wants(_BW, "talib_BBANDS_20_middle"):
            result["talib_BBANDS_20_middle"] = arr_mid
        if _engine_wants(_BW, "talib_BBANDS_20_lower"):
            result["talib_BBANDS_20_lower"] = arr_low_arr

    need_macd = _engine_wants(
        _BW,
        "talib_MACD_dif",
        "talib_MACD_dea",
        "talib_MACD_hist",
    )
    if need_macd:
        a_dif, a_dea, a_hist = nan.copy(), nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            gv = close[mask]
            if len(gv) < 27:
                continue
            dif, dea, hist = talib.MACD(
                gv,
                fastperiod=12,
                slowperiod=26,
                signalperiod=9,
            )
            if dif is not None:
                a_dif[mask] = dif
                a_dea[mask] = dea
                a_hist[mask] = hist
        if _engine_wants(_BW, "talib_MACD_dif"):
            result["talib_MACD_dif"] = a_dif
        if _engine_wants(_BW, "talib_MACD_dea"):
            result["talib_MACD_dea"] = a_dea
        if _engine_wants(_BW, "talib_MACD_hist"):
            result["talib_MACD_hist"] = a_hist

    need_stoch = _engine_wants(_BW, "talib_STOCH_k", "talib_STOCH_d")
    if need_stoch:
        a_sk, a_sd = nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            if len(high[mask]) < 15:
                continue
            k, d = talib.STOCH(
                high[mask],
                low[mask],
                close[mask],
                fastk_period=14,
                slowk_period=3,
                slowd_period=3,
            )
            if k is not None:
                a_sk[mask] = k
                a_sd[mask] = d
        if _engine_wants(_BW, "talib_STOCH_k"):
            result["talib_STOCH_k"] = a_sk
        if _engine_wants(_BW, "talib_STOCH_d"):
            result["talib_STOCH_d"] = a_sd

    need_stochf = _engine_wants(_BW, "talib_STOCHF_k", "talib_STOCHF_d")
    if need_stochf:
        a_skf, a_sdf = nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            if len(high[mask]) < 15:
                continue
            k, d = talib.STOCHF(
                high[mask],
                low[mask],
                close[mask],
                fastk_period=14,
                fastd_period=3,
            )
            if k is not None:
                a_skf[mask] = k
                a_sdf[mask] = d
        if _engine_wants(_BW, "talib_STOCHF_k"):
            result["talib_STOCHF_k"] = a_skf
        if _engine_wants(_BW, "talib_STOCHF_d"):
            result["talib_STOCHF_d"] = a_sdf

    need_srsi = _engine_wants(_BW, "talib_STOCHRSI_k", "talib_STOCHRSI_d")
    if need_srsi:
        a_srk, a_srd = nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            gv = close[mask]
            if len(gv) < 30:
                continue
            k, d = talib.STOCHRSI(
                gv,
                timeperiod=14,
                fastk_period=14,
                fastd_period=3,
                fastd_matype=0,
            )
            if k is not None:
                a_srk[mask] = k
                a_srd[mask] = d
        if _engine_wants(_BW, "talib_STOCHRSI_k"):
            result["talib_STOCHRSI_k"] = a_srk
        if _engine_wants(_BW, "talib_STOCHRSI_d"):
            result["talib_STOCHRSI_d"] = a_srd

    need_aroon = _engine_wants(
        _BW,
        "talib_AROON_14_down",
        "talib_AROON_14_up",
    )
    if need_aroon:
        a_adown, a_aup = nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            if len(high[mask]) < 15:
                continue
            down, up = talib.AROON(high[mask], low[mask], timeperiod=14)
            if down is not None:
                a_adown[mask] = down
                a_aup[mask] = up
        if _engine_wants(_BW, "talib_AROON_14_down"):
            result["talib_AROON_14_down"] = a_adown
        if _engine_wants(_BW, "talib_AROON_14_up"):
            result["talib_AROON_14_up"] = a_aup

    need_hp = _engine_wants(
        _BW,
        "talib_HT_PHASOR_inphase",
        "talib_HT_PHASOR_quadrature",
    )
    if need_hp:
        a_hpi, a_hpq = nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            gv = close[mask]
            if len(gv) < 2:
                continue
            ip, qd = talib.HT_PHASOR(gv)
            if ip is not None:
                a_hpi[mask] = ip
                a_hpq[mask] = qd
        if _engine_wants(_BW, "talib_HT_PHASOR_inphase"):
            result["talib_HT_PHASOR_inphase"] = a_hpi
        if _engine_wants(_BW, "talib_HT_PHASOR_quadrature"):
            result["talib_HT_PHASOR_quadrature"] = a_hpq

    need_hs = _engine_wants(
        _BW,
        "talib_HT_SINE_sine",
        "talib_HT_SINE_leadsine",
    )
    if need_hs:
        a_hss, a_hsl = nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            gv = close[mask]
            if len(gv) < 2:
                continue
            sn, ls = talib.HT_SINE(gv)
            if sn is not None:
                a_hss[mask] = sn
                a_hsl[mask] = ls
        if _engine_wants(_BW, "talib_HT_SINE_sine"):
            result["talib_HT_SINE_sine"] = a_hss
        if _engine_wants(_BW, "talib_HT_SINE_leadsine"):
            result["talib_HT_SINE_leadsine"] = a_hsl

    need_macdext = _engine_wants(
        _BW,
        "talib_MACDEXT_macd",
        "talib_MACDEXT_signal",
        "talib_MACDEXT_hist",
    )
    if need_macdext:
        a_xm, a_xs, a_xh = nan.copy(), nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            gv = close[mask]
            if len(gv) < 27:
                continue
            m, s, h = talib.MACDEXT(
                gv,
                fastperiod=12,
                slowperiod=26,
                signalperiod=9,
                fastmatype=0,
                slowmatype=0,
                signalmatype=0,
            )
            if m is not None:
                a_xm[mask] = m
                a_xs[mask] = s
                a_xh[mask] = h
        if _engine_wants(_BW, "talib_MACDEXT_macd"):
            result["talib_MACDEXT_macd"] = a_xm
        if _engine_wants(_BW, "talib_MACDEXT_signal"):
            result["talib_MACDEXT_signal"] = a_xs
        if _engine_wants(_BW, "talib_MACDEXT_hist"):
            result["talib_MACDEXT_hist"] = a_xh

    need_macdfix = _engine_wants(
        _BW,
        "talib_MACDFIX_macd",
        "talib_MACDFIX_signal",
        "talib_MACDFIX_hist",
    )
    if need_macdfix:
        a_fm, a_fs, a_fh = nan.copy(), nan.copy(), nan.copy()
        for g in range(ng):
            mask = gl == g
            gv = close[mask]
            if len(gv) < 27:
                continue
            m, s, h = talib.MACDFIX(gv, signalperiod=9)
            if m is not None:
                a_fm[mask] = m
                a_fs[mask] = s
                a_fh[mask] = h
        if _engine_wants(_BW, "talib_MACDFIX_macd"):
            result["talib_MACDFIX_macd"] = a_fm
        if _engine_wants(_BW, "talib_MACDFIX_signal"):
            result["talib_MACDFIX_signal"] = a_fs
        if _engine_wants(_BW, "talib_MACDFIX_hist"):
            result["talib_MACDFIX_hist"] = a_fh

    return _prune_engine_columns(result, only_columns)


def compute_batch_factors(
    daily: pd.DataFrame,
    requested: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """批量计算因子列，按组函数分组调用。

    Parameters
    ----------
    daily : pd.DataFrame
        OHLCV 数据，包含 date, symbol, open, high, low, close, volume 等列。
    requested : list[str]
        请求的因子列名。支持别名（如 MA5 → ma_5）。

    Returns
    -------
    result : pd.DataFrame
        包含 [date, symbol] + 请求的因子列。
    errors : list[str]
        计算过程中的错误信息。
    """
    alias_map: dict[str, str] = {}
    normalized: list[str] = []

    def _key_match(name: str) -> str | None:
        if name in _COLUMN_REGISTRY:
            return name
        name_lower = name.lower().replace("_", "")
        for key in _COLUMN_REGISTRY:
            if key == name:
                return key
            if key.lower().replace("_", "") == name_lower:
                return key
        return None

    for name in requested:
        match = _key_match(name)
        if match is not None:
            if match != name:
                alias_map[name] = match
            normalized.append(match)

    if not normalized:
        return daily[["date", "symbol"]].copy(), []

    groups: dict[str, list[str]] = {}
    for name in normalized:
        fn = _COLUMN_REGISTRY[name]
        fn_name = fn.__name__
        groups.setdefault(fn_name, []).append(name)

    base_cols = ["date", "symbol"]
    result = daily[base_cols].copy()
    errors: list[str] = []

    for fn_name, cols in groups.items():
        try:
            fn = _COLUMN_REGISTRY[cols[0]]
            group_result = fn(daily, only_columns=set(cols))
            for col in cols:
                if col in group_result.columns:
                    result[col] = group_result[col]
        except Exception as e:
            errors.append(f"{fn_name}: {e}")

    for alias, target in alias_map.items():
        if target in result.columns:
            result[alias] = result[target]

    return result, errors


# ═══════════════════════════════════════════════════════════════
# 模块初始化：构建列名 → 组函数映射
# ═══════════════════════════════════════════════════════════════

_build_column_registry()
