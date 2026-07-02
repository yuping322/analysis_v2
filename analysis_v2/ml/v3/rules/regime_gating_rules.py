"""市场状态 → 风格乘数契约层 (Regime → style_multiplier)。

定位
----
`signals/regime.py` 已有 RegimeVolatilitySignal / RegimeTrendSignal 两个 detector,
但 detector 产出的 `high_volatility_regime / trending_up ...` 标签没有被上层消费。
本模块把 detector 的输出契约化, 直接生成 v3/rules 可消费的 per-style multiplier
矩阵, 让组合层能根据当前 regime 自动调节风格权重 (e.g. 高波动 → 减动量/趋势/小盘,
加重质量/红利/低波)。

约定
----
- 输出 schema 与 v3/rules 同侪一致:
    trade_date / instrument / pass_flag / reject_reason / rule_id / rule_level
- 但本模块的语义不是 "通过/拒绝", 而是 "门控 → 输出调节器":
    pass_flag=1 表示该行有有效 multiplier, 0 表示缺列降级 (multiplier 全 NaN)。
- 新增列:
    regime          : str, 当前 regime 标签
    mult_<style>    : float, 各风格 multiplier (1.0 = 不动, <1 = 减仓, >1 = 加仓)

调用方拿到该层结果后:
    mult_x = out[f"mult_{x}"].values   # 与 df 同长度,可直接 broadcast
    factor_x *= mult_x
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── 风格枚举 (收敛自报告 §2.1 11 大 alpha 源) ────────────────────────────────


STYLES: tuple[str, ...] = (
    "momentum",
    "trend",
    "small_cap",
    "quality",
    "value",
    "low_vol",
    "dividend",
    "reversal",
)


# ── Regime → style multiplier 映射 ──────────────────────────────────────────
# 设计依据 (报告 §二 / §2.1):
#   high_volatility   → 防御: 减动量/趋势/小盘, 加重质量/红利/低波
#   low_volatility    → 进攻: 加重动量/趋势/小盘, 减质量/红利/低波
#   trending_up       → 加动量/趋势, 减反转
#   trending_down     → 减动量/趋势, 加重防御
#   ranging           → 加反转, 减动量/趋势
#   neutral           → 不动 (multiplier 全部 1.0)

STYLE_MULTIPLIER_BY_REGIME: dict[str, dict[str, float]] = {
    "high_volatility": {
        "momentum": 0.5,
        "trend": 0.5,
        "small_cap": 0.6,
        "quality": 1.2,
        "value": 1.1,
        "low_vol": 1.3,
        "dividend": 1.2,
        "reversal": 0.9,
    },
    "low_volatility": {
        "momentum": 1.2,
        "trend": 1.1,
        "small_cap": 1.1,
        "quality": 0.9,
        "value": 0.9,
        "low_vol": 0.7,
        "dividend": 0.8,
        "reversal": 1.1,
    },
    "trending_up": {
        "momentum": 1.3,
        "trend": 1.3,
        "small_cap": 1.0,
        "quality": 1.0,
        "value": 0.9,
        "low_vol": 0.8,
        "dividend": 0.9,
        "reversal": 0.7,
    },
    "trending_down": {
        "momentum": 0.5,
        "trend": 0.4,
        "small_cap": 0.7,
        "quality": 1.2,
        "value": 1.2,
        "low_vol": 1.2,
        "dividend": 1.3,
        "reversal": 0.8,
    },
    "ranging": {
        "momentum": 0.7,
        "trend": 0.7,
        "small_cap": 1.0,
        "quality": 1.0,
        "value": 1.0,
        "low_vol": 0.9,
        "dividend": 1.0,
        "reversal": 1.3,
    },
}

_NEUTRAL_MULTIPLIER: dict[str, float] = dict.fromkeys(STYLES, 1.0)
STYLE_MULTIPLIER_BY_REGIME["neutral"] = _NEUTRAL_MULTIPLIER


# ── 共用工具 ────────────────────────────────────────────────────────────────


def _empty_out(df: pd.DataFrame, reason: str) -> pd.DataFrame:
    """构造缺列情形下的占位输出。"""
    out = pd.DataFrame(index=df.index)
    if {"trade_date", "instrument"}.issubset(df.columns):
        out["trade_date"] = df["trade_date"].values
        out["instrument"] = df["instrument"].values
    else:
        out["trade_date"] = pd.NaT
        out["instrument"] = ""
    out["pass_flag"] = 0
    out["reject_reason"] = reason
    out["rule_id"] = "regime_style_gate"
    out["rule_level"] = "L1"
    out["regime"] = ""
    for style in STYLES:
        out[f"mult_{style}"] = np.nan
    return out


def _per_instrument_rolling(
    s: pd.Series, instrument: pd.Series, window: int, agg: str = "std"
) -> pd.Series:
    """按 instrument 独立 rolling(window).std / .mean, 避免跨股票 leak。"""
    grp = s.groupby(instrument).rolling(window, min_periods=window)
    return getattr(grp, agg)().reset_index(level=0, drop=True).reindex(s.index)


# ── 内联 detector (panel-native) ────────────────────────────────────────────


def compute_volatility_regime(
    df: pd.DataFrame,
    *,
    short_window: int = 20,
    long_window: int = 60,
    threshold: float = 1.2,
) -> pd.Series:
    """波动率状态标签 (panel-native 版本, 镜像 signals/regime.py 的 vol_ratio 逻辑)。

    对每只 instrument 独立计算短/长窗口收益 std 之比, 标签:
        vol_ratio >= threshold          → "high_volatility"
        vol_ratio <= 1 / threshold      → "low_volatility"
        其它 / 缺列                     → "neutral"

    缺 close 或 instrument 时全返回 "neutral"。
    """
    out = pd.Series("neutral", index=df.index, dtype=object)
    if "close" not in df.columns or "instrument" not in df.columns:
        return out
    if short_window <= 0 or long_window <= short_window or threshold <= 1.0:
        logger.warning(
            "compute_volatility_regime: 参数非法 (short=%d, long=%d, threshold=%.2f), 返回 neutral",
            short_window,
            long_window,
            threshold,
        )
        return out

    ret = df["close"].pct_change()
    short_vol = _per_instrument_rolling(ret, df["instrument"], short_window, "std")
    long_vol = _per_instrument_rolling(ret, df["instrument"], long_window, "std")
    ratio = short_vol / long_vol.replace(0, np.nan)

    out = out.copy()
    out[ratio >= threshold] = "high_volatility"
    out[ratio <= 1.0 / threshold] = "low_volatility"
    return out


def compute_trend_regime(
    df: pd.DataFrame,
    *,
    ma_short: int = 20,
    ma_long: int = 60,
) -> pd.Series:
    """趋势状态标签 (panel-native, MA 排列判定, 不依赖 ADX 避免额外 import)。

    对每只 instrument 独立计算 MA(short) / MA(long), 标签:
        MA(s) > MA(l)  → "trending_up"
        MA(s) < MA(l)  → "trending_down"
        其它 / 缺列    → "neutral"

    注: signals/regime.py 的 RegimeTrendSignal 用 MA + ADX, ADX 判定
    "ranging" 更精确。本函数为了 panel-native 不引入 ADX, 仅作粗筛。
    如需 ADX 精筛, 调用方应改用 RegimeTrendSignal.detect(symbol)。
    """
    out = pd.Series("neutral", index=df.index, dtype=object)
    if "close" not in df.columns or "instrument" not in df.columns:
        return out
    if ma_short <= 0 or ma_long <= ma_short:
        logger.warning(
            "compute_trend_regime: 参数非法 (short=%d, long=%d), 返回 neutral",
            ma_short,
            ma_long,
        )
        return out

    ma_s = _per_instrument_rolling(df["close"], df["instrument"], ma_short, "mean")
    ma_l = _per_instrument_rolling(df["close"], df["instrument"], ma_long, "mean")
    out = out.copy()
    out[ma_s > ma_l] = "trending_up"
    out[ma_s < ma_l] = "trending_down"
    return out


# ── 一站式入口 (RegimeCondition → style_multiplier 契约) ──────────────────────


def apply_regime_style_gate(
    df: pd.DataFrame,
    *,
    regime_col: str = "regime",
) -> pd.DataFrame:
    """把 df[regime_col] (regime 标签) 翻译成 v3/rules schema + per-style multiplier。

    输出列:
        trade_date, instrument, pass_flag, reject_reason, rule_id, rule_level,
        regime, mult_momentum, mult_trend, mult_small_cap, mult_quality,
        mult_value, mult_low_vol, mult_dividend, mult_reversal

    缺列降级:
        - df 缺 trade_date/instrument → pass_flag=0, reject_reason="missing_cols ..."
        - df 缺 regime 列            → pass_flag=0, reject_reason="missing_cols regime",
                                         multiplier 全 NaN

    注: 不在 detector 的标签体系内的 regime 字符串 (e.g. 用户传入 'bull',
    'sideways') 会被静默回退到 neutral (multiplier 全 1.0), pass_flag=1
    (因为 regime 列存在)。这样契约对未来扩展是 open 的。
    """
    if not {"trade_date", "instrument"}.issubset(df.columns):
        return _empty_out(df, "missing_cols trade_date/instrument")
    if regime_col not in df.columns:
        return _empty_out(df, f"missing_cols {regime_col}")

    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 1
    out["reject_reason"] = ""
    out["rule_id"] = "regime_style_gate"
    out["rule_level"] = "L1"
    out["regime"] = df[regime_col].astype(str).values

    regime_str = df[regime_col].astype(str)
    for style in STYLES:
        out[f"mult_{style}"] = regime_str.map(
            lambda r, s=style: STYLE_MULTIPLIER_BY_REGIME.get(r, _NEUTRAL_MULTIPLIER)[s]
        ).values
    return out


def compose_regime(
    df: pd.DataFrame,
    *,
    vol_kw: dict | None = None,
    trend_kw: dict | None = None,
) -> pd.DataFrame:
    """一站式: 内联检测 volatility + trend, 然后透传到 apply_regime_style_gate。

    优先级: trend > volatility
        - trending_up    / trending_down    → 透传 trend 标签
        - neutral (trend) + high_volatility → 透传 high_volatility
        - neutral (trend) + low_volatility  → 透传 low_volatility
        - 其余 → neutral

    参数
    ----
    vol_kw : dict, optional
        传给 compute_volatility_regime 的 kwargs (short_window, long_window, threshold)。
    trend_kw : dict, optional
        传给 compute_trend_regime 的 kwargs (ma_short, ma_long)。

    注: 这是简化版 (regime 不重叠, 取 max), 不做 v2/regime_overlay 那样的
    权重叠加。如需权重叠加, 调用方应在 apply_regime_style_gate 之前
    自己合成 regime 列。
    """
    vol = compute_volatility_regime(df, **(vol_kw or {}))
    trend = compute_trend_regime(df, **(trend_kw or {}))

    composed = pd.Series("neutral", index=df.index, dtype=object)
    composed = composed.mask(trend != "neutral", trend)
    composed = composed.mask(
        (composed == "neutral") & (vol != "neutral"), vol
    )

    df2 = df.copy()
    df2["regime"] = composed
    return apply_regime_style_gate(df2)


__all__ = [
    "STYLES",
    "STYLE_MULTIPLIER_BY_REGIME",
    "apply_regime_style_gate",
    "compose_regime",
    "compute_trend_regime",
    "compute_volatility_regime",
]
