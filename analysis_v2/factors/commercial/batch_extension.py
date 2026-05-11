"""
Batch 计算扩展 — MAC比值, ATR原始值, 商业名别名映射
"""

import pandas as pd


def compute_mac_ratios(daily: pd.DataFrame) -> dict:
    """计算 MAC5~MAC120 比值并返回列字典

    结果: {"MAC5": Series, "MAC10": Series, ...}
    """
    result = {}
    for w in [5, 10, 20, 60, 120]:
        ma_val = daily.groupby("symbol")["close"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=ww).mean()
        )
        result[f"MAC{w}"] = ma_val / daily["close"]
    return result


def compute_atr_raw_batch(daily: pd.DataFrame) -> dict:
    """计算 ATR6_raw, ATR14_raw 返回列字典

    结果: {"ATR6_raw": Series, "ATR14_raw": Series}
    """
    result = {}

    def _atr_raw(group, window):
        high = group["high"]
        low = group["low"]
        close = group["close"]
        prev_close = close.shift(1)
        tr = pd.concat(
            [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        return tr.ewm(span=window, adjust=False, min_periods=window).mean()

    for w, name in [(6, "ATR6_raw"), (14, "ATR14_raw")]:
        result[name] = daily.groupby("symbol", group_keys=False).apply(
            lambda g, ww=w: _atr_raw(g, ww), include_groups=False
        )
    return result


# 商业命名 → 我方命名 别名映射
# 使用方式: for our_name, comm_name in BATCH_ALIAS_MAP.items()
BATCH_ALIAS_MAP = {
    # Volume
    "vol_5": "VOL5",
    "vol_10": "VOL10",
    "vol_20": "VOL20",
    "vol_60": "VOL60",
    "vol_120": "VOL120",
    "vol_240": "VOL240",
    "davol_5": "DAVOL5",
    "davol_10": "DAVOL10",
    "davol_20": "DAVOL20",
    "vroc_6": "VROC6",
    "vroc_12": "VROC12",
    "vstd_10": "VSTD10",
    "vstd_20": "VSTD20",
    "vema_5": "VEMA5",
    "vema_10": "VEMA10",
    "vema_12": "VEMA12",
    "vema_26": "VEMA26",
    "vosc": "VOSC",
    "tvma_6": "TVMA6",
    "tvma_20": "TVMA20",
    "tvstd_6": "TVSTD6",
    "tvstd_20": "TVSTD20",
    # Technical
    "trix_5": "TRIX5",
    "trix_10": "TRIX10",
    "mass": "MASS",
    "psy": "PSY",
    "vr": "VR",
    "rank_1m": "Rank1M",
    "price_1m": "Price1M",
    "price_3m": "Price3M",
    "price_1y": "Price1Y",
    # Statistical
    "variance_20": "Variance20",
    "variance_60": "Variance60",
    "variance_120": "Variance120",
    "skewness_20": "Skewness20",
    "skewness_60": "Skewness60",
    "skewness_120": "Skewness120",
    "kurtosis_20": "Kurtosis20",
    "kurtosis_60": "Kurtosis60",
    "kurtosis_120": "Kurtosis120",
    "sharpe_ratio_20": "sharpe_ratio_20",
    "sharpe_ratio_60": "sharpe_ratio_60",
    "sharpe_ratio_120": "sharpe_ratio_120",
    # Already-exact matches (same name in both systems)
    "bear_power": "bear_power",
    "bull_power": "bull_power",
    "boll_up_ratio": "boll_up",
    "boll_down_ratio": "boll_down",
    "bbic": "BBIC",
    "macdc": "MACDC",
    "emac_10": "EMAC10",
    "emac_12": "EMAC12",
    "emac_20": "EMAC20",
    "emac_26": "EMAC26",
    "emac_60": "EMAC60",
    "emac_120": "EMAC120",
    "circulating_market_cap": "circulating_market_cap",
    "market_cap": "market_cap",
    "natural_log_of_market_cap": "natural_log_of_market_cap",
    "cube_of_size": "cube_of_size",
    "fifty_two_week_close_rank": "fifty_two_week_close_rank",
    "money_flow_20": "money_flow_20",
    "average_share_turnover_annual": "average_share_turnover_annual",
    "share_turnover_monthly": "share_turnover_monthly",
    "single_day_vpt": "single_day_VPT",
    "single_day_vpt_6": "single_day_VPT_6",
    "single_day_vpt_12": "single_day_VPT_12",
    "volume_1m": "Volume1M",
    "aroon_up_25": "arron_up_25",
    "aroon_down_25": "arron_down_25",
    "boll_up": "boll_up",
    "boll_down": "boll_down",
    # BIAS / ROC / CCI (add commercial names)
    "bias_5": "BIAS5",
    "bias_10": "BIAS10",
    "bias_20": "BIAS20",
    "bias_60": "BIAS60",
    "roc_6": "ROC6",
    "roc_12": "ROC12",
    "roc_20": "ROC20",
    "roc_60": "ROC60",
    "roc_120": "ROC120",
    "cci_10": "CCI10",
    "cci_15": "CCI15",
    "cci_20": "CCI20",
    "cci_88": "CCI88",
    # ATR existing (already computed, just add alias)
    "atr_14": "ATR14",
    "atr_6": "ATR6",
    "atr_norm": "atr_norm",
    # EMA already (emac series are already available)
    "ema_5": "EMA5",
    # Price
    "price_no_fq": "price_no_fq",
}

# Batch computable factor扩展列表: 需要添加到 _BATCH_COMPUTABLE_FACTORS 的已有因子
BATCH_EXTRA_FACTORS = [
    # MAC比值 (新)
    "MAC5",
    "MAC10",
    "MAC20",
    "MAC60",
    "MAC120",
    # ATR原始 (新)
    "ATR6_raw",
    "ATR14_raw",
    # 换手率 (新)
    "average_share_turnover_quarterly",
]

# 需要添加到 _BATCH_COMPUTABLE_FACTORS 的商业名别名
BATCH_ALIAS_FACTORS = sorted(list(set(BATCH_ALIAS_MAP.values())))


def apply_alias_mapping(result: pd.DataFrame) -> pd.DataFrame:
    """将已有列复制为商业命名列"""
    for our_name, comm_name in BATCH_ALIAS_MAP.items():
        if our_name in result.columns and comm_name not in result.columns:
            result[comm_name] = result[our_name]
    return result


_BATCH_COMPUTABLE_EXTENSIONS = sorted(set(BATCH_EXTRA_FACTORS + BATCH_ALIAS_FACTORS))
