"""
非价量 / 截面正交原子信号桥接模块 (Non-Price & Cross-Sectional Orthogonal Signals)

提供 3 个低参数、严格因果、与传统量价信号低相关的原子 SignalBase 实现：
1. RelativeStrengthBreakoutSignal (rs_vs_benchmark)
   — 相对基准指数 (HS300) 的 20 日超额收益突破 60 日极值 + 放量确认（机构领涨/领跌代理）
2. InstitutionalAbsorptionSignal (inst_absorption)
   — 机构静默吸筹/派发足迹：连续放量 + 相对量能的窄幅承接（振幅增速低于放量倍数）+ 上升/下降 CLV + 回撤/拉升背景（零均线/RSI）
3. ConsensusRevisionBridgeSignal (consensus_revision_bridge)
   — 桥接数据源的研报/一致预期修正 (get_consensus_revision / get_analyst_report)，
     在基本面数据缺失时优雅降级为严格因果的事件后量价漂移 (Post-Event Drift) 信号
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .base import SignalBase, SignalRegistry

logger = logging.getLogger(__name__)

_SIGNAL_COLS = ["date", "type", "direction", "strength", "metadata"]

_RATING_SCORE_MAP: dict[str, float] = {
    "买入": 1.0,
    "强烈推荐": 1.0,
    "强推": 1.0,
    "buy": 1.0,
    "strong buy": 1.0,
    "增持": 0.5,
    "推荐": 0.5,
    "审慎推荐": 0.5,
    "跑赢行业": 0.5,
    "outperform": 0.5,
    "overweight": 0.5,
    "中性": 0.0,
    "持有": 0.0,
    "观望": 0.0,
    "neutral": 0.0,
    "hold": 0.0,
    "减持": -0.5,
    "弱于大市": -0.5,
    "underperform": -0.5,
    "underweight": -0.5,
    "卖出": -1.0,
    "回避": -1.0,
    "sell": -1.0,
}


def _score_rating(rating: Any) -> float:
    if rating is None or (isinstance(rating, float) and np.isnan(rating)):
        return 0.0
    text = str(rating).strip()
    if text in _RATING_SCORE_MAP:
        return _RATING_SCORE_MAP[text]
    low = text.lower()
    if low in _RATING_SCORE_MAP:
        return _RATING_SCORE_MAP[low]
    for key, val in _RATING_SCORE_MAP.items():
        if key in text or key in low:
            return val
    return 0.0


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by normalized DatetimeIndex sorted ascending."""
    out = df.copy()
    if "date" in out.columns:
        out["_dt"] = pd.to_datetime(out["date"]).dt.normalize()
        out = out.sort_values("_dt").drop_duplicates(subset="_dt", keep="last")
        out = out.set_index("_dt", drop=True)
    else:
        out.index = pd.to_datetime(out.index).normalize()
        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]
    return out


# =====================================================================
# 1. RelativeStrengthBreakoutSignal (rs_vs_benchmark)
# =====================================================================


@SignalRegistry.register
class RelativeStrengthBreakoutSignal(SignalBase):
    """纯截面相对强弱突破信号 (vs 沪深300基准)。

    逻辑（严格因果）：
    - 计算标的 20 日收益率减去基准 (000300.SH) 20 日收益率得到超额收益 excess_ret
    - 当 excess_ret 突破过去 60 日滚动最高值（shift(1)），且 excess_ret >= min_excess，
      同时当日成交量 >= 1.2x 过去 20 日均量（shift(1)） → buy（机构领涨/板块龙头启动）
    - 当 excess_ret 跌破过去 60 日滚动最低值（shift(1)），且 excess_ret <= -min_excess，
      同时当日成交量 >= 1.2x 过去 20 日均量（shift(1)） → sell（相对强弱破位）
    """

    name = "rs_vs_benchmark"
    signal_type = "cross_sectional"
    description = "相对沪深300超额收益突破信号"
    tags = ["cross_sectional", "relative_strength", "orthogonal"]

    def __init__(
        self,
        benchmark: str = "000300.SH",
        rs_window: int = 20,
        breakout_window: int = 60,
        min_vol_ratio: float = 1.2,
        min_excess: float = 0.01,
        data_source=None,
    ):
        super().__init__(data_source)
        self.benchmark = benchmark
        self.rs_window = rs_window
        self.breakout_window = breakout_window
        self.min_vol_ratio = min_vol_ratio
        self.min_excess = min_excess

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need = self.breakout_window + self.rs_window + 40
        stock_df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need
        )
        if stock_df is None or stock_df.empty:
            return pd.DataFrame(columns=_SIGNAL_COLS)
        try:
            bench_df = self.data_source.get_index_daily(
                self.benchmark, end_date=end_date, count=need
            )
        except Exception as exc:
            logger.debug("RelativeStrengthBreakoutSignal benchmark load failed: %s", exc)
            return pd.DataFrame(columns=_SIGNAL_COLS)
        if bench_df is None or bench_df.empty:
            return pd.DataFrame(columns=_SIGNAL_COLS)
        return self.detect_from_dfs(stock_df, bench_df)

    def detect_from_dfs(
        self, stock_df: pd.DataFrame, bench_df: pd.DataFrame
    ) -> pd.DataFrame:
        if (
            stock_df is None
            or stock_df.empty
            or bench_df is None
            or bench_df.empty
            or "close" not in stock_df.columns
            or "volume" not in stock_df.columns
            or "close" not in bench_df.columns
        ):
            return pd.DataFrame(columns=_SIGNAL_COLS)

        s_df = _normalize_ohlcv(stock_df)
        b_df = _normalize_ohlcv(bench_df)
        common_idx = s_df.index.intersection(b_df.index)
        if len(common_idx) < self.rs_window + self.breakout_window + 1:
            return pd.DataFrame(columns=_SIGNAL_COLS)

        s_close = s_df.loc[common_idx, "close"].astype(float)
        s_vol = s_df.loc[common_idx, "volume"].astype(float)
        b_close = b_df.loc[common_idx, "close"].astype(float)

        stock_ret = s_close / s_close.shift(self.rs_window) - 1.0
        bench_ret = b_close / b_close.shift(self.rs_window) - 1.0
        excess_ret = stock_ret - bench_ret

        prev_high = (
            excess_ret.shift(1)
            .rolling(self.breakout_window, min_periods=self.breakout_window)
            .max()
        )
        prev_low = (
            excess_ret.shift(1)
            .rolling(self.breakout_window, min_periods=self.breakout_window)
            .min()
        )
        vol_ma20 = s_vol.shift(1).rolling(20, min_periods=10).mean()

        signals = []
        for i in range(len(common_idx)):
            er = excess_ret.iloc[i]
            ph = prev_high.iloc[i]
            pl = prev_low.iloc[i]
            vm = vol_ma20.iloc[i]
            vol = s_vol.iloc[i]
            if (
                pd.isna(er)
                or pd.isna(ph)
                or pd.isna(pl)
                or pd.isna(vm)
                or vm <= 0
                or pd.isna(vol)
            ):
                continue

            vr = float(vol / vm)
            if vr < self.min_vol_ratio:
                continue

            dt = common_idx[i]
            if er > ph and er >= self.min_excess:
                strength = float(
                    np.clip(0.45 + float(er - ph) * 6.0 + (vr - 1.0) * 0.12, 0.45, 1.0)
                )
                signals.append(
                    {
                        "date": dt,
                        "type": "rs_benchmark_breakout",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "excess_ret": float(er),
                            "prev_60d_high": float(ph),
                            "vol_ratio": vr,
                            "benchmark": self.benchmark,
                        },
                    }
                )
            elif er < pl and er <= -self.min_excess:
                strength = float(
                    np.clip(0.45 + float(pl - er) * 6.0 + (vr - 1.0) * 0.12, 0.45, 1.0)
                )
                signals.append(
                    {
                        "date": dt,
                        "type": "rs_benchmark_breakdown",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "excess_ret": float(er),
                            "prev_60d_low": float(pl),
                            "vol_ratio": vr,
                            "benchmark": self.benchmark,
                        },
                    }
                )

        return (
            pd.DataFrame(signals, columns=_SIGNAL_COLS)
            if signals
            else pd.DataFrame(columns=_SIGNAL_COLS)
        )


# =====================================================================
# 2. InstitutionalAbsorptionSignal (inst_absorption)
# =====================================================================


@SignalRegistry.register
class InstitutionalAbsorptionSignal(SignalBase):
    """机构静默吸筹/派发足迹信号（零均线/零RSI逻辑）。

    逻辑（严格因果，Wyckoff Effort-vs-Result / Kyle's Lambda 压缩）：
    - 收盘位置值 CLV = (close - low) / (high - low)
    - 成交量/换手率 >= 1.3x 过去 20 日均量（shift(1)）
    - 窄幅承接：当日振幅倍数 range_ratio = range_pct / 20日中位振幅，满足
      range_ratio <= max_range_mult 且 range_ratio < vol_ratio（放量但振幅受控，大资金承接而非情绪暴走）
    - 静默吸筹 (buy)：在距离过去 20 日高点回撤 >= min_drawdown 背景下，连续 consec_days 日
      出现高量能 + 窄幅承接，且 CLV 连续抬升并于当日突破 > 0.65
    - 静默派发 (sell)：在距离过去 20 日低点上涨 >= min_drawdown 背景下，连续 consec_days 日
      出现高量能 + 窄幅承接，且 CLV 连续走弱并于当日跌破 < 0.35
    """

    name = "inst_absorption"
    signal_type = "institutional_flow"
    description = "机构静默吸筹/派发足迹信号(CLV+量能+窄幅)"
    tags = ["institutional", "smart_money", "orthogonal"]

    def __init__(
        self,
        vol_ratio_min: float = 1.3,
        clv_min: float = 0.65,
        consec_days: int = 2,
        drawdown_window: int = 20,
        min_drawdown: float = 0.04,
        max_range_mult: float = 1.6,
        data_source=None,
    ):
        super().__init__(data_source)
        self.vol_ratio_min = vol_ratio_min
        self.clv_min = clv_min
        self.consec_days = max(2, int(consec_days))
        self.drawdown_window = drawdown_window
        self.min_drawdown = min_drawdown
        self.max_range_mult = max_range_mult

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need = max(self.drawdown_window, 20) + 40
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=need)
        return self.detect_from_df(df)

    def detect_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        needed = {"high", "low", "close", "volume"}
        if df is None or df.empty or not needed.issubset(df.columns) or len(df) < 25:
            return pd.DataFrame(columns=_SIGNAL_COLS)

        data = _normalize_ohlcv(df)
        high = data["high"].astype(float)
        low = data["low"].astype(float)
        close = data["close"].astype(float)
        prev_close = close.shift(1)

        # Prefer turnover_rate when available and populated, else volume
        if (
            "turnover_rate" in data.columns
            and data["turnover_rate"].notna().sum() >= 20
        ):
            flow = data["turnover_rate"].astype(float)
        else:
            flow = data["volume"].astype(float)

        flow_base = flow.shift(1).rolling(20, min_periods=10).mean()
        vol_ratio = flow / flow_base

        span = high - low
        clv = pd.Series(
            np.where(span > 0, (close - low) / span, 0.5),
            index=data.index,
            dtype=float,
        )

        intraday_range = span / prev_close.replace(0, np.nan)
        range_med = intraday_range.shift(1).rolling(20, min_periods=10).median()
        range_ratio = intraday_range / range_med.replace(0, np.nan)
        # Effort-vs-result absorption: heavy volume with contained intraday range
        tight_absorption = (range_ratio <= self.max_range_mult) & (range_ratio < vol_ratio)

        # Pure peak/trough drawdown context (no moving average, no RSI)
        prior_peak = (
            high.shift(1).rolling(self.drawdown_window, min_periods=10).max()
        )
        prior_trough = (
            low.shift(1).rolling(self.drawdown_window, min_periods=10).min()
        )
        drawdown = close / prior_peak - 1.0
        runup = close / prior_trough - 1.0

        active_flow_bar = (vol_ratio >= self.vol_ratio_min) & tight_absorption
        consec_flow = active_flow_bar.rolling(
            self.consec_days, min_periods=self.consec_days
        ).sum()

        clv_rising = clv > clv.shift(1)
        clv_falling = clv < clv.shift(1)

        signals = []
        for i in range(len(data)):
            cf = consec_flow.iloc[i]
            dd = drawdown.iloc[i]
            ru = runup.iloc[i]
            vr = vol_ratio.iloc[i]
            c_val = clv.iloc[i]
            rr = range_ratio.iloc[i]
            if pd.isna(cf) or pd.isna(vr) or pd.isna(c_val) or pd.isna(rr):
                continue

            if cf < self.consec_days:
                continue

            dt = data.index[i]
            if (
                c_val > self.clv_min
                and bool(clv_rising.iloc[i])
                and not pd.isna(dd)
                and dd <= -self.min_drawdown
            ):
                strength = float(
                    np.clip(
                        0.45 + (float(c_val) - self.clv_min) * 1.2 + (float(vr) - 1.0) * 0.15,
                        0.45,
                        1.0,
                    )
                )
                signals.append(
                    {
                        "date": dt,
                        "type": "inst_quiet_absorption",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "clv": float(c_val),
                            "vol_ratio": float(vr),
                            "range_ratio": float(rr),
                            "drawdown": float(dd),
                        },
                    }
                )
            elif (
                c_val < (1.0 - self.clv_min)
                and bool(clv_falling.iloc[i])
                and not pd.isna(ru)
                and ru >= self.min_drawdown
            ):
                strength = float(
                    np.clip(
                        0.45
                        + ((1.0 - self.clv_min) - float(c_val)) * 1.2
                        + (float(vr) - 1.0) * 0.15,
                        0.45,
                        1.0,
                    )
                )
                signals.append(
                    {
                        "date": dt,
                        "type": "inst_quiet_distribution",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "clv": float(c_val),
                            "vol_ratio": float(vr),
                            "range_ratio": float(rr),
                            "runup": float(ru),
                        },
                    }
                )

        return (
            pd.DataFrame(signals, columns=_SIGNAL_COLS)
            if signals
            else pd.DataFrame(columns=_SIGNAL_COLS)
        )


# =====================================================================
# 3. ConsensusRevisionBridgeSignal (consensus_revision_bridge)
# =====================================================================


@SignalRegistry.register
class ConsensusRevisionBridgeSignal(SignalBase):
    """一致预期修正桥接信号（基本面优先 + 严格因果事件后量价漂移兜底）。

    优先级：
    1. 若 data_source 提供 `get_consensus_revision(symbol, end_date)` 且返回有效数据，
       直接基于 EPS/一致预期修正幅度触发 buy/sell；
    2. 若 data_source 提供 `get_analyst_report(symbol, end_date)` 且返回有效研报数据，
       基于券商评级/目标价边际上修或下修触发 buy/sell（严格按 pub_date <= end_date 因果过滤）；
    3. 当上述基本面/研报源不可用或为空时，降级至严格因果的「事件后量价漂移」(Post-Event Drift)：
       在过去 [drift_min_lag, drift_max_lag] 日内曾发生显著放量冲击日（|ret| >= max(0.012, min(min_impulse_ret, 1.8*sigma20))
       且 vol >= 1.5x 20日均量），随后在 T+2~T+5 日守住冲击日实体中位并创事件后收盘新高/新低（每个冲击事件仅触发一次）。
    """

    name = "consensus_revision_bridge"
    signal_type = "fundamental_bridge"
    description = "一致预期修正桥接信号(研报/预期+事件后漂移兜底)"
    tags = ["fundamental", "consensus", "event_drift", "orthogonal"]

    def __init__(
        self,
        min_revision: float = 0.05,
        min_rating_change: float = 0.5,
        min_impulse_ret: float = 0.025,
        min_impulse_vol_ratio: float = 1.5,
        drift_min_lag: int = 2,
        drift_max_lag: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.min_revision = min_revision
        self.min_rating_change = min_rating_change
        self.min_impulse_ret = min_impulse_ret
        self.min_impulse_vol_ratio = min_impulse_vol_ratio
        self.drift_min_lag = drift_min_lag
        self.drift_max_lag = drift_max_lag

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        # 1) Try consensus revision feed if available
        rev_df = self._try_consensus_revision(symbol, end_date)
        if rev_df is not None:
            return rev_df

        # 2) Try analyst report feed if available
        rep_df = self._try_analyst_reports(symbol, end_date)
        if rep_df is not None:
            return rep_df

        # 3) Strictly causal post-event volume-price drift fallback
        price_df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=90)
        return self.detect_fallback_from_df(price_df)

    def _try_consensus_revision(
        self, symbol: str, end_date: str | None
    ) -> pd.DataFrame | None:
        fn = getattr(self.data_source, "get_consensus_revision", None)
        if not callable(fn):
            return None
        try:
            raw = fn(symbol=symbol, end_date=end_date)
        except Exception as exc:
            logger.debug("get_consensus_revision unavailable for %s: %s", symbol, exc)
            return None
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            return None
        return self.detect_from_consensus_df(raw, end_date=end_date)

    def _try_analyst_reports(
        self, symbol: str, end_date: str | None
    ) -> pd.DataFrame | None:
        fn = getattr(self.data_source, "get_analyst_report", None)
        if not callable(fn):
            return None
        try:
            raw = fn(symbol=symbol, end_date=end_date)
        except Exception as exc:
            logger.debug("get_analyst_report unavailable for %s: %s", symbol, exc)
            return None
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            return None
        return self.detect_from_analyst_df(raw, end_date=end_date)

    def detect_from_consensus_df(
        self, df: pd.DataFrame, end_date: str | None = None
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=_SIGNAL_COLS)

        data = df.copy()
        date_col = "date" if "date" in data.columns else None
        if date_col is None:
            data["_dt"] = pd.to_datetime(data.index).normalize()
        else:
            data["_dt"] = pd.to_datetime(data[date_col]).dt.normalize()
        if end_date is not None:
            data = data[data["_dt"] <= pd.to_datetime(end_date).normalize()]
        data = data.sort_values("_dt")

        rev_col = next(
            (
                c
                for c in ("consensus_eps_revision_20d", "eps_revision_20d", "revision", "eps_revision")
                if c in data.columns
            ),
            None,
        )
        if rev_col is None:
            return pd.DataFrame(columns=_SIGNAL_COLS)

        signals = []
        for _, row in data.iterrows():
            val = row[rev_col]
            if pd.isna(val):
                continue
            r = float(val)
            if r >= self.min_revision:
                signals.append(
                    {
                        "date": row["_dt"],
                        "type": "consensus_eps_up_revision",
                        "direction": "buy",
                        "strength": float(np.clip(0.5 + r * 2.5, 0.5, 1.0)),
                        "metadata": {"source": "consensus_revision", "revision": r},
                    }
                )
            elif r <= -self.min_revision:
                signals.append(
                    {
                        "date": row["_dt"],
                        "type": "consensus_eps_down_revision",
                        "direction": "sell",
                        "strength": float(np.clip(0.5 + abs(r) * 2.5, 0.5, 1.0)),
                        "metadata": {"source": "consensus_revision", "revision": r},
                    }
                )
        return (
            pd.DataFrame(signals, columns=_SIGNAL_COLS)
            if signals
            else pd.DataFrame(columns=_SIGNAL_COLS)
        )

    def detect_from_analyst_df(
        self, df: pd.DataFrame, end_date: str | None = None
    ) -> pd.DataFrame:
        if df is None or df.empty or "rating" not in df.columns:
            return pd.DataFrame(columns=_SIGNAL_COLS)

        data = df.copy()
        if data.index.names != [None] and any(
            n in data.columns for n in data.index.names if n is not None
        ):
            data = data.reset_index(drop=True)

        date_col = "pub_date" if "pub_date" in data.columns else ("date" if "date" in data.columns else None)
        if date_col is None:
            return pd.DataFrame(columns=_SIGNAL_COLS)

        data["_dt"] = pd.to_datetime(data[date_col]).dt.normalize()
        if end_date is not None:
            data = data[data["_dt"] <= pd.to_datetime(end_date).normalize()]
        if data.empty:
            return pd.DataFrame(columns=_SIGNAL_COLS)

        data = data.sort_values("_dt").reset_index(drop=True)
        data["_score"] = data["rating"].apply(_score_rating)
        if "broker" in data.columns:
            data["_prev_score"] = data.groupby("broker")["_score"].shift(1)
        else:
            data["_prev_score"] = data["_score"].shift(1)

        data["_change"] = data["_score"] - data["_prev_score"]
        if "target_price" in data.columns:
            tp = pd.to_numeric(data["target_price"], errors="coerce")
            prev_tp = (
                tp.groupby(data["broker"]).shift(1)
                if "broker" in data.columns
                else tp.shift(1)
            )
            data["_tp_rev"] = tp / prev_tp - 1.0
        else:
            data["_tp_rev"] = np.nan

        signals = []
        for _, row in data.iterrows():
            chg = row["_change"]
            tp_rev = row["_tp_rev"]
            up_by_rating = (not pd.isna(chg)) and float(chg) >= self.min_rating_change
            dn_by_rating = (not pd.isna(chg)) and float(chg) <= -self.min_rating_change
            up_by_tp = (not pd.isna(tp_rev)) and float(tp_rev) >= self.min_revision
            dn_by_tp = (not pd.isna(tp_rev)) and float(tp_rev) <= -self.min_revision

            if up_by_rating or up_by_tp:
                mag = max(float(chg) if up_by_rating else 0.0, float(tp_rev) * 4.0 if up_by_tp else 0.0)
                signals.append(
                    {
                        "date": row["_dt"],
                        "type": "analyst_consensus_up_revision",
                        "direction": "buy",
                        "strength": float(np.clip(0.5 + mag * 0.4, 0.5, 1.0)),
                        "metadata": {
                            "source": "analyst_report",
                            "broker": str(row.get("broker", "")),
                            "rating": str(row.get("rating", "")),
                            "rating_change": None if pd.isna(chg) else float(chg),
                            "tp_revision": None if pd.isna(tp_rev) else float(tp_rev),
                        },
                    }
                )
            elif dn_by_rating or dn_by_tp:
                mag = max(abs(float(chg)) if dn_by_rating else 0.0, abs(float(tp_rev)) * 4.0 if dn_by_tp else 0.0)
                signals.append(
                    {
                        "date": row["_dt"],
                        "type": "analyst_consensus_down_revision",
                        "direction": "sell",
                        "strength": float(np.clip(0.5 + mag * 0.4, 0.5, 1.0)),
                        "metadata": {
                            "source": "analyst_report",
                            "broker": str(row.get("broker", "")),
                            "rating": str(row.get("rating", "")),
                            "rating_change": None if pd.isna(chg) else float(chg),
                            "tp_revision": None if pd.isna(tp_rev) else float(tp_rev),
                        },
                    }
                )

        return (
            pd.DataFrame(signals, columns=_SIGNAL_COLS)
            if signals
            else pd.DataFrame(columns=_SIGNAL_COLS)
        )

    def detect_fallback_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """严格因果事件后量价漂移 (Post-Event Volume-Price Drift) 兜底信号。"""
        needed = {"open", "close", "volume"}
        if df is None or df.empty or not needed.issubset(df.columns) or len(df) < 25:
            return pd.DataFrame(columns=_SIGNAL_COLS)

        data = _normalize_ohlcv(df)
        open_s = data["open"].astype(float)
        close_s = data["close"].astype(float)
        vol_s = data["volume"].astype(float)

        ret = close_s.pct_change()
        ret_std20 = ret.shift(1).rolling(20, min_periods=10).std()
        vol_ma20 = vol_s.shift(1).rolling(20, min_periods=10).mean()
        vol_ratio = vol_s / vol_ma20

        eff_thresh = np.maximum(
            0.012,
            np.minimum(self.min_impulse_ret, 1.8 * ret_std20.fillna(self.min_impulse_ret)),
        )

        is_up_impulse = (ret >= eff_thresh) & (vol_ratio >= self.min_impulse_vol_ratio)
        is_dn_impulse = (ret <= -eff_thresh) & (vol_ratio >= self.min_impulse_vol_ratio)

        signals = []
        triggered_impulses: set[tuple[int, str]] = set()
        n = len(data)
        close_arr = close_s.to_numpy()
        open_arr = open_s.to_numpy()
        up_arr = is_up_impulse.fillna(False).to_numpy()
        dn_arr = is_dn_impulse.fillna(False).to_numpy()
        ret_arr = ret.to_numpy()
        vr_arr = vol_ratio.to_numpy()

        for i in range(20 + self.drift_min_lag, n):
            start_k = max(20, i - self.drift_max_lag)
            end_k = i - self.drift_min_lag
            if end_k < start_k:
                continue

            for k in range(end_k, start_k - 1, -1):
                if up_arr[k] and (k, "buy") not in triggered_impulses:
                    mid_k = 0.5 * (open_arr[k] + close_arr[k])
                    prev_max = float(np.max(close_arr[k:i]))
                    if float(np.min(close_arr[k + 1 : i + 1])) >= mid_k and close_arr[i] > prev_max:
                        triggered_impulses.add((k, "buy"))
                        drift_gain = float(close_arr[i] / close_arr[k] - 1.0)
                        strength = float(
                            np.clip(0.45 + abs(float(ret_arr[k])) * 5.0 + drift_gain * 5.0, 0.45, 1.0)
                        )
                        signals.append(
                            {
                                "date": data.index[i],
                                "type": "post_event_drift_up",
                                "direction": "buy",
                                "strength": strength,
                                "metadata": {
                                    "source": "post_event_drift_fallback",
                                    "impulse_date": str(data.index[k].date()),
                                    "impulse_ret": float(ret_arr[k]),
                                    "impulse_vol_ratio": float(vr_arr[k]),
                                    "drift_lag": int(i - k),
                                    "drift_gain": drift_gain,
                                },
                            }
                        )
                        break
                if dn_arr[k] and (k, "sell") not in triggered_impulses:
                    mid_k = 0.5 * (open_arr[k] + close_arr[k])
                    prev_min = float(np.min(close_arr[k:i]))
                    if float(np.max(close_arr[k + 1 : i + 1])) <= mid_k and close_arr[i] < prev_min:
                        triggered_impulses.add((k, "sell"))
                        drift_drop = float(close_arr[i] / close_arr[k] - 1.0)
                        strength = float(
                            np.clip(0.45 + abs(float(ret_arr[k])) * 5.0 + abs(drift_drop) * 5.0, 0.45, 1.0)
                        )
                        signals.append(
                            {
                                "date": data.index[i],
                                "type": "post_event_drift_down",
                                "direction": "sell",
                                "strength": strength,
                                "metadata": {
                                    "source": "post_event_drift_fallback",
                                    "impulse_date": str(data.index[k].date()),
                                    "impulse_ret": float(ret_arr[k]),
                                    "impulse_vol_ratio": float(vr_arr[k]),
                                    "drift_lag": int(i - k),
                                    "drift_drop": drift_drop,
                                },
                            }
                        )
                        break

        return (
            pd.DataFrame(signals, columns=_SIGNAL_COLS)
            if signals
            else pd.DataFrame(columns=_SIGNAL_COLS)
        )
