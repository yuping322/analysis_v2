"""Entry Overlay — 入场叠加引擎（15 TA 因子 + 打分系统）

从 scripts/entry_overlay_ta.py 迁移而来。算法逻辑保持不变，仅替换数据加载路径：
  - v1（已删）：曾用 duckdb 直读 stock_daily 分区
  - v2（当前）：FactorCache.load_market_panel() 统一行情入口
  - 任何直接读取 parquet/duckdb 的路径都已删除，禁止新增

引用结构：
  - EntryOverlayConfig / EntryDecision / EntryOverlayEngine  → CLI 与脚本共用
  - compute_15_ta_factors / build_profile_weights / PROFILES → 配套常量与函数
  - analyze_symbol / run_grid_search                       → 高层分析入口
  - load_stock_bars                                         → 走 FactorCache

ourg 用法：
  from analysis_v2.signals.entry_overlay import (
      EntryOverlayEngine, EntryOverlayConfig, build_profile_weights,
      compute_15_ta_factors, analyze_symbol, run_grid_search,
      load_stock_bars, PROFILES, TA_FACTOR_NAMES,
  )
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Iterable

try:
    import talib

    HAS_TALIB = True
except Exception:
    HAS_TALIB = False

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore")

# ── 帮助函数 ────────────────────────────────────────────────────────────


def _norm_clip(
    series: pd.Series, low_q: float = 0.03, high_q: float = 0.97
) -> pd.Series:
    """归一化 + 去极值到 [0, 1] 区间。"""
    s = series.replace([np.inf, -np.inf], np.nan).copy()
    lo, hi = s.quantile(low_q), s.quantile(high_q)
    s = s.clip(lo, hi)
    denom = s.max() - s.min()
    if pd.isna(denom) or denom == 0:
        return pd.Series(0.5, index=s.index)
    return (s - s.min()) / denom


TA_FACTOR_NAMES = [
    "rsi",
    "macd_hist",
    "stoch_kd",
    "cci",
    "willr",
    "adx",
    "plus_di_minus_di",
    "mfi",
    "obv_slope",
    "adosc",
    "bb_pos",
    "atr_pct",
    "mom",
    "trix",
    "ultosc",
]

# Profile 权重映射（从 entry_overlay/profiles.py 移植）
PROFILES: dict[str, dict[str, float]] = {
    "general": {
        "rsi": 1.0,
        "macd_hist": 1.0,
        "stoch_kd": 1.0,
        "cci": 1.0,
        "willr": 1.0,
        "adx": 1.0,
        "plus_di_minus_di": 1.0,
        "mfi": 1.0,
        "obv_slope": 1.0,
        "adosc": 1.0,
        "bb_pos": 1.0,
        "atr_pct": 1.0,
        "mom": 1.0,
        "trix": 1.0,
        "ultosc": 1.0,
    },
    "trend": {
        "rsi": 1.5,
        "macd_hist": 2.0,
        "stoch_kd": 0.5,
        "cci": 1.0,
        "willr": 0.5,
        "adx": 2.0,
        "plus_di_minus_di": 2.0,
        "mfi": 0.5,
        "obv_slope": 1.5,
        "adosc": 0.5,
        "bb_pos": 1.5,
        "atr_pct": 1.0,
        "mom": 1.5,
        "trix": 2.0,
        "ultosc": 0.5,
    },
    "reversal": {
        "rsi": 2.0,
        "macd_hist": 1.5,
        "stoch_kd": 2.0,
        "cci": 2.0,
        "willr": 2.0,
        "adx": 0.5,
        "plus_di_minus_di": 0.5,
        "mfi": 1.5,
        "obv_slope": 0.5,
        "adosc": 1.0,
        "bb_pos": 2.0,
        "atr_pct": 0.5,
        "mom": 0.5,
        "trix": 0.5,
        "ultosc": 1.5,
    },
}


def build_profile_weights(
    profile: str = "general", normalize: bool = True
) -> dict[str, float]:
    """构建 profile 权重。"""
    weights = dict(PROFILES.get(profile, PROFILES["general"]))
    if normalize:
        total = sum(weights.values()) or 1.0
        weights = {k: v / total for k, v in weights.items()}
    return weights


def _fallback_factors(df: pd.DataFrame) -> pd.DataFrame:
    """无 talib 时的 fallback 实现。"""
    close, high, low, vol = df["close"], df["high"], df["low"], df["volume"]
    out = pd.DataFrame(index=df.index)

    out["rsi"] = _norm_clip(close.pct_change(6).rolling(14).mean())
    out["macd_hist"] = _norm_clip(close.ewm(span=12).mean() - close.ewm(span=26).mean())
    kd_num = close - low.rolling(9).min()
    kd_den = high.rolling(9).max() - low.rolling(9).min() + 1e-9
    out["stoch_kd"] = _norm_clip(kd_num / kd_den)
    out["cci"] = _norm_clip(
        (close - close.rolling(14).mean()) / (close.rolling(14).std() + 1e-9)
    )
    out["willr"] = _norm_clip(
        (high.rolling(14).max() - close)
        / (high.rolling(14).max() - low.rolling(14).min() + 1e-9)
    )
    out["adx"] = 0.5
    out["plus_di_minus_di"] = _norm_clip(close.pct_change(3))
    out["mfi"] = _norm_clip((close.diff().fillna(0) * vol).rolling(14).mean())
    out["obv_slope"] = _norm_clip(
        ((close.diff().apply(np.sign)).fillna(0) * vol).cumsum().diff(5)
    )
    adosc_num = (close - low) - (high - close)
    adosc_den = high - low + 1e-9
    out["adosc"] = _norm_clip(adosc_num / adosc_den * vol)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std() + 1e-9
    out["bb_pos"] = _norm_clip((close - bb_mid) / bb_std)
    out["atr_pct"] = 1 - _norm_clip((high - low).rolling(14).mean() / (close + 1e-9))
    out["mom"] = _norm_clip(close.pct_change(10))
    out["trix"] = _norm_clip(close.ewm(span=15).mean().pct_change())
    out["ultosc"] = _norm_clip(kd_num / kd_den)

    return out.fillna(0.5)


def compute_15_ta_factors(df: pd.DataFrame) -> pd.DataFrame:
    """计算 15 个 TA 因子，归一化到 [0, 1] 区间。

    移植自 entry_overlay/factors.py 的 compute_15_ta_factors。
    有 talib 时用原生实现做精确计算，否则用 pandas fallback。
    """
    if HAS_TALIB:
        out = _talib_compute(df)
    else:
        out = _fallback_factors(df)

    # 确保所有因子列都存在
    for col in TA_FACTOR_NAMES:
        if col not in out.columns:
            out[col] = 0.5

    return out[TA_FACTOR_NAMES]


def _talib_compute(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].to_numpy().astype(np.float64)
    high = df["high"].to_numpy().astype(np.float64)
    low = df["low"].to_numpy().astype(np.float64)
    vol = df["volume"].to_numpy().astype(np.float64) if "volume" in df.columns else None

    out = pd.DataFrame(index=df.index)

    out["rsi"] = talib.RSI(close, 14)
    _, _, macdh = talib.MACD(close, 12, 26, 9)
    out["macd_hist"] = macdh
    k, d = talib.STOCH(high, low, close, 9, 3, 0, 3, 0)
    out["stoch_kd"] = k - d
    out["cci"] = talib.CCI(high, low, close, 14)
    out["willr"] = -talib.WILLR(high, low, close, 14)
    out["adx"] = talib.ADX(high, low, close, 14)
    out["plus_di_minus_di"] = talib.PLUS_DI(high, low, close, 14) - talib.MINUS_DI(
        high, low, close, 14
    )

    if vol is not None:
        out["mfi"] = talib.MFI(high, low, close, vol, 14)
        obv = pd.Series(talib.OBV(close, vol), index=df.index)
        out["obv_slope"] = obv.diff(5)
        out["adosc"] = talib.ADOSC(high, low, close, vol, 3, 10)
    else:
        out["mfi"] = np.nan
        out["obv_slope"] = np.nan
        out["adosc"] = np.nan

    up, _mid, lowb = talib.BBANDS(close, 20, 2, 2, 0)
    out["bb_pos"] = (close - lowb) / (up - lowb + 1e-9)
    out["atr_pct"] = 1 - talib.ATR(high, low, close, 14) / (close + 1e-9)
    out["mom"] = talib.MOM(close, 10)
    out["trix"] = talib.TRIX(close, 15)
    out["ultosc"] = talib.ULTOSC(high, low, close, 7, 14, 28)

    for c in out.columns:
        out[c] = _norm_clip(pd.Series(out[c], index=df.index))

    return out.fillna(0.5)


# ── 引擎 ────────────────────────────────────────────────────────────────


@dataclass
class EntryOverlayConfig:
    """入场叠加配置。"""

    mode: str = "rank_filter"  # "rank_filter" | "timing_only"
    profile: str = "general"
    min_score_to_buy: float = 0.58
    bar_count: int = 240
    top_k_minutes: int = 5
    wait_minutes_open: int = 3


@dataclass
class EntryDecision:
    """入场决策。"""

    score: float
    should_buy: bool
    best_times: list[tuple[pd.Timestamp, float]]
    factor_contrib: dict[str, float]


class EntryOverlayEngine:
    """通用买点叠加引擎（移植自 entry_overlay/engine.py）。

    入口签名：
        engine = EntryOverlayEngine(EntryOverlayConfig(profile="trend"))
        decision = engine.decide(bars_df)
    """

    def __init__(
        self,
        conf: EntryOverlayConfig | None = None,
        weights: dict[str, float] | None = None,
    ):
        self.conf = conf or EntryOverlayConfig()
        self.weights = weights or build_profile_weights(self.conf.profile, True)

    def score_latest(self, bars: pd.DataFrame) -> tuple[float, dict[str, float]]:
        """对最新 bar 打分。"""
        factors = compute_15_ta_factors(bars.tail(self.conf.bar_count))
        if factors.empty:
            return 0.5, {}
        row = factors.iloc[-1]
        contrib = {
            k: float(row.get(k, 0.5)) * self.weights.get(k, 1.0)
            for k in TA_FACTOR_NAMES
        }
        denom = sum(self.weights.values()) or 1.0
        score = sum(contrib.values()) / denom
        return score, contrib

    def rank_candidate_times(
        self,
        bars: pd.DataFrame,
        candidate_idx: Iterable[pd.Timestamp] | None = None,
    ) -> list[tuple[pd.Timestamp, float]]:
        """对候选时点排序，返回 (时间, 分数) 列表。"""
        factors = compute_15_ta_factors(bars.tail(self.conf.bar_count))
        if candidate_idx is None:
            candidate_idx = factors.index

        scores: list[tuple[pd.Timestamp, float]] = []
        denom = sum(self.weights.values()) or 1.0
        for ts in candidate_idx:
            if ts not in factors.index:
                continue
            row = factors.loc[ts]
            s = (
                sum(
                    float(row.get(k, 0.5)) * self.weights.get(k, 1.0)
                    for k in TA_FACTOR_NAMES
                )
                / denom
            )
            scores.append((ts, s))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[: self.conf.top_k_minutes]

    def decide(
        self,
        bars: pd.DataFrame,
        candidate_idx: Iterable[pd.Timestamp] | None = None,
    ) -> EntryDecision:
        """做出入场决策。"""
        score, contrib = self.score_latest(bars)
        best_times = self.rank_candidate_times(bars, candidate_idx)

        should_buy = (
            True
            if self.conf.mode == "timing_only"
            else score >= self.conf.min_score_to_buy
        )

        return EntryDecision(
            score=score,
            should_buy=should_buy,
            best_times=best_times,
            factor_contrib=contrib,
        )


# ── 数据加载 ────────────────────────────────────────────────────────────


def load_stock_bars(
    symbol: str,
    start: str,
    end: str,
    adjust: str | None = None,
    max_bars: int = 500,
) -> pd.DataFrame:
    """从 FactorCache 加载行情数据作为 bar 数据。

    实现说明：
      - 通过 FactorCache.load_market_panel() 获取 {col: DataFrame(date×symbol)}
      - 抽取指定 symbol 的列，拼成单标的 OHLCV DataFrame(date-indexed)
      - 不依赖 adjust 列；FactorCache 加载的即为最终计算用的行情
      - 兼容大小写 symbol：FactorCache 内部统一 lower()
    """
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    panels = cache.load_market_panel(start=start, end=end)
    if not panels or "close" not in panels:
        logger.warning("No market panel loaded for %s (%s → %s)", symbol, start, end)
        return pd.DataFrame()

    sym = symbol.lower()
    cols_needed = ["open", "high", "low", "close", "volume", "amount"]
    col_map: dict[str, pd.Series] = {}
    for c in cols_needed:
        if c in panels and sym in panels[c].columns:
            col_map[c] = panels[c][sym]

    if "close" not in col_map:
        logger.warning(
            "Symbol %s not found in market panel (available=%d symbols)",
            sym,
            len(panels.get("close", pd.DataFrame()).columns),
        )
        return pd.DataFrame()

    df = pd.DataFrame(col_map)
    df = df.dropna(subset=["close"]).sort_index().tail(max_bars)

    # change_pct：衍生字段，若未直接提供则计算
    if "change_pct" not in df.columns:
        df["change_pct"] = df["close"].pct_change() * 100.0

    # adjust 占位列（脚本旧接口有该字段读）
    if adjust is not None:
        df.attrs["adjust"] = adjust

    return df


# ── 高层分析入口 ────────────────────────────────────────────────────────


def analyze_symbol(
    symbol: str,
    start: str,
    end: str,
    profile: str = "general",
    bar_count: int = 240,
) -> dict[str, Any]:
    """分析单个标的。"""
    bars = load_stock_bars(symbol, start, end, max_bars=bar_count + 20)
    if bars.empty or len(bars) < 60:
        return {"symbol": symbol, "error": "数据不足"}

    engine = EntryOverlayEngine(
        EntryOverlayConfig(profile=profile, bar_count=bar_count),
        build_profile_weights(profile, True),
    )

    factors = compute_15_ta_factors(bars.tail(bar_count))
    decision = engine.decide(bars)

    latest_factors: dict[str, float] = {}
    if not factors.empty:
        row = factors.iloc[-1]
        for col in TA_FACTOR_NAMES:
            latest_factors[col] = float(row.get(col, 0.5))

    contrib_ranked = sorted(
        decision.factor_contrib.items(), key=lambda x: x[1], reverse=True
    )

    return {
        "symbol": symbol,
        "date_range": f"{start} → {end}",
        "n_bars": len(bars),
        "latest_close": float(bars["close"].iloc[-1]),
        "latest_change_pct": (
            float(bars["change_pct"].iloc[-1]) if "change_pct" in bars.columns else 0.0
        ),
        "score": decision.score,
        "should_buy": decision.should_buy,
        "profile": profile,
        "factors": latest_factors,
        "top_contributors": [
            {"factor": k, "contribution": round(v, 4)} for k, v in contrib_ranked[:5]
        ],
    }


def run_grid_search(
    symbols: list[str],
    start: str,
    end: str,
    profiles: Iterable[str] = ("general", "trend", "reversal"),
    thresholds: Iterable[float] = (0.55, 0.58, 0.60, 0.62),
) -> list[dict[str, Any]]:
    """参数搜索：各 profile + 阈值组合在各标的下的表现。"""
    results: list[dict[str, Any]] = []

    for symbol in symbols:
        bars = load_stock_bars(symbol, start, end, max_bars=500)
        if bars.empty or len(bars) < 100:
            continue

        for profile, th in product(profiles, thresholds):
            engine = EntryOverlayEngine(
                EntryOverlayConfig(profile=profile, min_score_to_buy=th),
                build_profile_weights(profile, True),
            )
            decision = engine.decide(bars)
            results.append(
                {
                    "symbol": symbol,
                    "profile": profile,
                    "threshold": th,
                    "score": round(decision.score, 4),
                    "should_buy": decision.should_buy,
                }
            )

    return results


__all__ = [
    "PROFILES",
    "TA_FACTOR_NAMES",
    "EntryDecision",
    "EntryOverlayConfig",
    "EntryOverlayEngine",
    "analyze_symbol",
    "build_profile_weights",
    "compute_15_ta_factors",
    "load_stock_bars",
    "run_grid_search",
]
