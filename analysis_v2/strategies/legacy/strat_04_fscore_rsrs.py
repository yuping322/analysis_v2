"""F-Score 选股 + RSRS 择时 (Strategy #4).

基于 JoinQuant 开源策略《FSCORE选股与RSRS择时》:
  - Piotroski F-Score 9-signal 基本面评分 (ROA, OCFOA, accrual, leverage, liquidity, equity, margin, turnover)
  - ROA 改善叠加过滤
  - RSRS (Rescaled Range Slope) 择时信号带 state machine hysteresis

Porting notes (vs JoinQuant original):
  - 无全局状态 g.* — 所有参数在 __init__ 中配置
  - check_stock() → fscore_9_signals() 纯函数, pandas-in/pandas-out
  - get_timing_signal() → rsrs_timing_hysteresis() 纯函数
  - ROA 排名在 4d/8d/15d 报告维度中, 此处按 ROE 排名 (原文实现)
  - industry exclusion 简化为可配置参数
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


# ── 纯函数 ─────────────────────────────────────────────────


def fscore_9_signals(financial_data: pd.DataFrame) -> pd.Series:
    """Compute Piotroski F-Score 9 signals from financial data.

    Expects columns:
        roa, ocfoa, roa_chg, ocfoa_roa, ltdr_chg, cr_chg, spo, gpm_chg, tat_chg

    Each column should be boolean or numeric (True/False or 1/0).

    Returns:
        Series (stock → total score 0-9).
    """
    required = [
        "roa",
        "ocfoa",
        "roa_chg",
        "ocfoa_roa",
        "ltdr_chg",
        "cr_chg",
        "spo",
        "gpm_chg",
        "tat_chg",
    ]
    missing = [c for c in required if c not in financial_data.columns]
    if missing:
        msg = f"Missing columns: {missing}"
        raise ValueError(msg)

    return (
        financial_data["roa"].astype(bool).astype(int)
        + financial_data["ocfoa"].astype(bool).astype(int)
        + financial_data["roa_chg"].astype(bool).astype(int)
        + financial_data["ocfoa_roa"].astype(bool).astype(int)
        + financial_data["ltdr_chg"].astype(bool).astype(int)
        + financial_data["cr_chg"].astype(bool).astype(int)
        + financial_data["spo"].astype(bool).astype(int)
        + financial_data["gpm_chg"].astype(bool).astype(int)
        + financial_data["tat_chg"].astype(bool).astype(int)
    )


def roa_change_screen(
    financial_data: pd.DataFrame,
    roa_chg_min: float = 0.002,
) -> pd.Index:
    """Filter stocks with ROA improvement above threshold.

    Args:
        financial_data: Must contain 'roa_chg' column.
        roa_chg_min: Minimum ROA change to pass (default 0.002).

    Returns:
        Index of passing stocks, sorted by roa_chg descending.
    """
    if "roa_chg" not in financial_data.columns:
        msg = "Missing 'roa_chg' column"
        raise ValueError(msg)
    valid = financial_data["roa_chg"].dropna()
    passing = valid[valid > roa_chg_min]
    return passing.sort_values(ascending=False).index


def rsrs_timing_hysteresis(
    slope_series: pd.Series,
    r2: float,
    score_threshold: float = 0.7,
    threshold_band: float = 0.03,
    state: str = "KEEP",
) -> str:
    """RSRS timing signal with threshold hysteresis state machine.

    State machine:
      - KEEP → BUY  if rsrs_score > threshold
      - KEEP → SELL if rsrs_score < -threshold
      - SELL → KEEP if rsrs_score > -(threshold * (1 - band))
      - BUY  → KEEP if rsrs_score < threshold * (1 - band)

    Args:
        slope_series: Historical RSRS slope values (at least M periods).
        r2: R² of current OLS fit.
        score_threshold: RSRS z-score threshold (default 0.7).
        threshold_band: Hysteresis band ratio (default 0.03).
        state: Current state ('KEEP', 'BUY', 'SELL').

    Returns:
        Next state string ('KEEP', 'BUY', or 'SELL').
    """
    if len(slope_series) < 2:
        return "KEEP"

    mean = np.mean(slope_series)
    std = np.std(slope_series)
    if std < 1e-12:
        return state

    zscore = (slope_series.iloc[-1] - mean) / std
    rsrs_score = zscore * r2

    if state == "KEEP":
        if rsrs_score > score_threshold:
            return "BUY"
        if rsrs_score < -score_threshold:
            return "SELL"
        return "KEEP"

    if state == "SELL":
        if rsrs_score <= -score_threshold * (1 - threshold_band):
            return "SELL"
        return "KEEP"

    if state == "BUY":
        if rsrs_score >= score_threshold * (1 - threshold_band):
            return "BUY"
        return "KEEP"

    return "KEEP"


def compute_rsrs_slope(
    high: pd.Series,
    low: pd.Series,
    window: int = 18,
) -> tuple[float, float, float]:
    """OLS regression of low → high over window.

    Returns:
        (intercept, slope, r2).
    """
    n = min(window, len(high), len(low))
    x = low.iloc[-n:].values.astype(float)
    y = high.iloc[-n:].values.astype(float)
    if len(x) < 2:
        return 0.0, 0.0, 0.0
    slope, intercept = np.polyfit(x, y, 1)
    residuals = y - (slope * x + intercept)
    ss_res = np.sum(residuals**2)
    ss_tot = (len(y) - 1) * np.var(y, ddof=1)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(intercept), float(slope), float(r2)


# ── Strategy 类 ────────────────────────────────────────────────


class Strat04_FScore_RSRS(BaseStrategy):
    """F-Score 选股 + RSRS 择时.

    流程:
      1. 计算 F-Score 9 信号, 筛选 >= score_threshold (默认 6)
      2. ROA 改善叠加过滤 (roa_chg > roa_chg_min)
      3. ROE 排名 (后接 top_k 截断)
      4. RSRS 择时: 若信号为 SELL 则空仓, 否则持仓

    Examples:
        >>> strat = Strat04_FScore_RSRS()
        >>> strat.score_threshold
        6
    """

    name = "Strat04_FScore_RSRS"
    version = "1.0.0"
    author = "JoinQuant / 美吉姆 -> analysis_v2"
    description = (
        "F-Score 选股 + RSRS 择时 — Piotroski 9-signal + RSRS timing with hysteresis"
    )
    tags = ["fscore", "fundamental", "rsrs", "quality"]

    def __init__(
        self,
        score_threshold: int = 6,
        roa_chg_min: float = 0.002,
        top_k: int = 30,
        rsrs_n: int = 18,
        rsrs_m: int = 600,
        rsrs_score_threshold: float = 0.7,
        rsrs_threshold_band: float = 0.03,
    ):
        self.score_threshold = score_threshold
        self.roa_chg_min = roa_chg_min
        self.top_k = top_k
        self.rsrs_n = rsrs_n
        self.rsrs_m = rsrs_m
        self.rsrs_score_threshold = rsrs_score_threshold
        self.rsrs_threshold_band = rsrs_threshold_band
        self._slope_history: list[float] = []
        self._rsrs_state: str = "KEEP"
        self.rsrs_n = rsrs_n
        self.rsrs_m = rsrs_m

    # ── BaseStrategy interface ──────────────────────────────

    def on_start(self, data: pd.DataFrame | None = None) -> None:
        self._slope_history.clear()
        self._rsrs_state = "KEEP"

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate signals: RSRS timing + F-Score ranking.

        Requires kwargs:
          - "ohlcv": DataFrame with columns [high, low, close] (for RSRS)
          - "financial": DataFrame with f-score columns (for scoring)
          - "close": close panel (for backtest alignment)
        """
        ohlcv = kwargs.get("ohlcv")
        financial = kwargs.get("financial")
        close_panel = kwargs.get("close")

        # ── RSRS 择时 ──
        if ohlcv is not None:
            high = ohlcv["high"].iloc[-self.rsrs_n :] if "high" in ohlcv else None
            low = ohlcv["low"].iloc[-self.rsrs_n :] if "low" in ohlcv else None
            if high is not None and low is not None and len(high) >= 2:
                _, slope, r2 = compute_rsrs_slope(high, low, self.rsrs_n)
                self._slope_history.append(slope)
                slope_series = pd.Series(self._slope_history[-self.rsrs_m :])
                self._rsrs_state = rsrs_timing_hysteresis(
                    slope_series=slope_series,
                    r2=r2,
                    score_threshold=self.rsrs_score_threshold,
                    threshold_band=self.rsrs_threshold_band,
                    state=self._rsrs_state,
                )

        if self._rsrs_state == "SELL":
            return pd.Series(0, index=factor.index)

        # ── F-Score 选股 ──
        if financial is None:
            return pd.Series(0, index=factor.index)

        scores = fscore_9_signals(financial)
        passing = scores[scores >= self.score_threshold]

        if passing.empty:
            return pd.Series(0, index=factor.index)

        # ROA 改善过滤
        roa_passing = roa_change_screen(financial, self.roa_chg_min)
        passing = passing[passing.index.isin(roa_passing)]
        if passing.empty:
            return pd.Series(0, index=factor.index)

        # ROE 排名 — 用 factor 作为代理 (外部传入 roe 排名)
        valid = passing.index.intersection(factor.dropna().index)
        if len(valid) == 0:
            return pd.Series(0, index=factor.index)

        k = min(self.top_k, len(valid))
        ranked = factor.loc[valid].sort_values(ascending=False).head(k)
        signals = pd.Series(0.0, index=factor.index)
        signals[ranked.index] = 1.0
        return signals

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal-weight selected signals."""
        selected = signals[signals > 0]
        if len(selected) == 0:
            return signals
        return signals / len(selected)
