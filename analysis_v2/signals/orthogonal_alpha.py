"""
正交 Alpha 信号模块 (Orthogonal Alpha Signals)

将 analysis_v2/factors 中经过验证的非传统量价因子桥接为 timing_engine 标准 SignalBase 信号：
1. SmartMoneyAccumulationSignal (smart_money_accum) — 聪明钱 2.0 订单流吸筹/派发
2. CapitalGainOverhangSignal (cgo_overhang)         — Grinblatt-Han 筹码获利盘极值反转
3. GapDriftPEADSignal (gap_drift_pead)              — 事件驱动放量跳空缺口漂移 (PEAD)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SignalBase, SignalRegistry


def _calc_smart_money_q(
    close: pd.Series,
    volume: pd.Series,
    amount: pd.Series | None = None,
    window: int = 10,
    top_pct: float = 0.2,
) -> pd.Series:
    """计算严格因果滚动聪明钱 Q 因子 (VWAP_smart / VWAP_all)。"""
    c = close.astype(float)
    v = volume.astype(float).replace(0, np.nan)
    amt = amount.astype(float) if amount is not None else (c * v)

    ret = c.pct_change()
    amt_safe = amt.fillna(0.0).clip(lower=1.0)
    # 聪明度 S = |R| / ln(Amount)
    s_val = ret.abs() / np.log(amt_safe + 1.0)
    vwap = amt / v

    n = len(c)
    q = np.full(n, np.nan)
    s_arr = s_val.to_numpy()
    v_arr = v.fillna(0.0).to_numpy()
    vwap_arr = vwap.to_numpy()

    for t in range(window - 1, n):
        sl = slice(t - window + 1, t + 1)
        sw = s_arr[sl]
        vw = v_arr[sl]
        pw = vwap_arr[sl]

        valid = np.isfinite(sw) & np.isfinite(pw) & (vw > 0)
        if valid.sum() < max(3, window // 3):
            continue
        sw, vw, pw = sw[valid], vw[valid], pw[valid]

        order = np.argsort(sw)[::-1]
        vw_s = vw[order]
        pw_s = pw[order]

        total_v = vw_s.sum()
        if total_v <= 0:
            continue
        cum_v = np.cumsum(vw_s)
        cut = min(int(np.searchsorted(cum_v, total_v * top_pct, side="right")) + 1, len(vw_s))

        smart_vwap = (pw_s[:cut] * vw_s[:cut]).sum() / vw_s[:cut].sum()
        all_vwap = (pw * vw).sum() / total_v
        if all_vwap > 0 and np.isfinite(smart_vwap):
            q[t] = smart_vwap / all_vwap

    return pd.Series(q, index=close.index, name="smart_money_q")


def _calc_cgo_series(
    close: pd.Series,
    volume: pd.Series,
    turnover: pd.Series | None = None,
    window: int = 60,
) -> pd.Series:
    """计算严格因果滚动筹码获利盘比例 CGO = close / ref_cost - 1。

    若未提供 turnover_rate，使用相对成交量代理换手率（裁剪至 [0.5%, 20%]），
    保证在纯 OHLCV 数据源下也可无偏差运行。
    """
    c = close.astype(float).to_numpy()
    v = volume.astype(float).fillna(0.0).to_numpy()
    n = len(c)

    if turnover is not None and turnover.notna().sum() >= window:
        tr = (turnover.astype(float).fillna(0.0).to_numpy() / 100.0).clip(0.001, 0.5)
    else:
        med_v = pd.Series(v).rolling(20, min_periods=5).median().bfill().to_numpy()
        med_v = np.where(med_v > 0, med_v, 1.0)
        # 代理换手率：基准 2% × (当日成交量 / 20日中位成交量)
        tr = (0.02 * (v / med_v)).clip(0.005, 0.20)

    cgo = np.full(n, np.nan)
    for t in range(window - 1, n):
        sl = slice(t - window + 1, t + 1)
        tr_w = tr[sl]
        c_w = c[sl]
        cum = 1.0
        weights = np.empty(len(tr_w))
        for i in range(len(tr_w) - 1, -1, -1):
            weights[i] = tr_w[i] * cum
            cum *= 1.0 - tr_w[i]
        w_sum = weights.sum()
        if w_sum <= 0 or not np.isfinite(w_sum):
            continue
        ref_cost = float(np.sum(c_w * (weights / w_sum)))
        if ref_cost > 0 and np.isfinite(ref_cost):
            cgo[t] = c[t] / ref_cost - 1.0

    return pd.Series(cgo, index=close.index, name="cgo")


@SignalRegistry.register
class SmartMoneyAccumulationSignal(SignalBase):
    """聪明钱 2.0 订单流吸筹/派发信号（低频正交微观结构信号）。

    逻辑：
    - Q = VWAP_smart / VWAP_all 跌破过去 60 日滚动 15% 分位 → 聪明钱低位吸筹 (buy)
    - Q 突破过去 60 日滚动 85% 分位 → 聪明钱高位派发 (sell)
    """

    name = "smart_money_accum"
    signal_type = "smart_money"
    description = "聪明钱2.0订单流吸筹与派发信号"

    def __init__(
        self,
        q_window: int = 10,
        rank_window: int = 60,
        low_pct: float = 0.15,
        high_pct: float = 0.85,
        data_source=None,
    ):
        super().__init__(data_source)
        self.q_window = q_window
        self.rank_window = rank_window
        self.low_pct = low_pct
        self.high_pct = high_pct

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.rank_window + self.q_window + 20
        )
        return self.detect_from_df(df)

    def detect_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = ["date", "type", "direction", "strength", "metadata"]
        if df.empty or "close" not in df.columns or "volume" not in df.columns:
            return pd.DataFrame(columns=cols)

        amt = df["amount"] if "amount" in df.columns else None
        q = _calc_smart_money_q(df["close"], df["volume"], amt, window=self.q_window)
        q_pct = q.rolling(self.rank_window, min_periods=max(20, self.rank_window // 2)).rank(pct=True)

        signals = []
        dates = df["date"] if "date" in df.columns else df.index
        for i in range(len(df)):
            val = q_pct.iloc[i]
            if pd.isna(val):
                continue
            if val <= self.low_pct:
                strength = float(np.clip((self.low_pct - val) / max(self.low_pct, 1e-6), 0.35, 1.0))
                signals.append(
                    {
                        "date": dates.iloc[i] if hasattr(dates, "iloc") else dates[i],
                        "type": "smart_money_accumulation",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"q": float(q.iloc[i]), "q_pct": float(val)},
                    }
                )
            elif val >= self.high_pct:
                strength = float(
                    np.clip((val - self.high_pct) / max(1.0 - self.high_pct, 1e-6), 0.35, 1.0)
                )
                signals.append(
                    {
                        "date": dates.iloc[i] if hasattr(dates, "iloc") else dates[i],
                        "type": "smart_money_distribution",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"q": float(q.iloc[i]), "q_pct": float(val)},
                    }
                )
        return pd.DataFrame(signals, columns=cols) if signals else pd.DataFrame(columns=cols)


@SignalRegistry.register
class CapitalGainOverhangSignal(SignalBase):
    """Grinblatt-Han 筹码获利盘 (CGO) 极低频极值反转信号。

    逻辑（处置效应）：
    - CGO 跌破过去 60 日 10% 分位且绝对值 <= -8%，同时量能萎缩（<= 20日均量 0.9x）
      → 筹码深度套牢惜售、抛压枯竭 (buy)
    - CGO 突破过去 60 日 90% 分位且绝对值 >= +10%
      → 获利盘拥挤、兑现压力大 (sell)
    """

    name = "cgo_overhang"
    signal_type = "behavioral"
    description = "筹码获利盘(CGO)极值出清反转信号"

    def __init__(
        self,
        cgo_window: int = 60,
        rank_window: int = 60,
        buy_cgo_cap: float = -0.08,
        sell_cgo_floor: float = 0.10,
        data_source=None,
    ):
        super().__init__(data_source)
        self.cgo_window = cgo_window
        self.rank_window = rank_window
        self.buy_cgo_cap = buy_cgo_cap
        self.sell_cgo_floor = sell_cgo_floor

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.cgo_window + self.rank_window + 20
        )
        return self.detect_from_df(df)

    def detect_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = ["date", "type", "direction", "strength", "metadata"]
        if df.empty or "close" not in df.columns or "volume" not in df.columns:
            return pd.DataFrame(columns=cols)

        tr = df["turnover_rate"] if "turnover_rate" in df.columns else None
        cgo = _calc_cgo_series(df["close"], df["volume"], tr, window=self.cgo_window)
        cgo_pct = cgo.rolling(self.rank_window, min_periods=20).rank(pct=True)
        vol_ma20 = df["volume"].astype(float).rolling(20, min_periods=10).mean()

        signals = []
        dates = df["date"] if "date" in df.columns else df.index
        for i in range(len(df)):
            c_val = cgo.iloc[i]
            p_val = cgo_pct.iloc[i]
            v_ma = vol_ma20.iloc[i]
            if pd.isna(c_val) or pd.isna(p_val) or pd.isna(v_ma) or v_ma <= 0:
                continue
            vol_ratio = float(df["volume"].iloc[i]) / float(v_ma)
            if p_val <= 0.10 and c_val <= self.buy_cgo_cap and vol_ratio <= 0.95:
                strength = float(np.clip(abs(c_val) * 3.0, 0.4, 1.0))
                signals.append(
                    {
                        "date": dates.iloc[i] if hasattr(dates, "iloc") else dates[i],
                        "type": "cgo_capitulation_buy",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"cgo": float(c_val), "cgo_pct": float(p_val), "vol_ratio": vol_ratio},
                    }
                )
            elif p_val >= 0.90 and c_val >= self.sell_cgo_floor:
                strength = float(np.clip(abs(c_val) * 3.0, 0.4, 1.0))
                signals.append(
                    {
                        "date": dates.iloc[i] if hasattr(dates, "iloc") else dates[i],
                        "type": "cgo_crowded_sell",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"cgo": float(c_val), "cgo_pct": float(p_val), "vol_ratio": vol_ratio},
                    }
                )
        return pd.DataFrame(signals, columns=cols) if signals else pd.DataFrame(columns=cols)


@SignalRegistry.register
class GapDriftPEADSignal(SignalBase):
    """事件驱动放量跳空缺口漂移信号 (PEAD Footprint)。

    逻辑：
    - 向上跳空 >= min_gap_pct + 放量 >= min_vol_ratio + 收盘守住缺口上沿（不回补）
      → 机构一致预期上修/公告超预期漂移 (buy)
    - 向下跳空 <= -min_gap_pct + 放量 >= min_vol_ratio + 收盘未能回补缺口
      → 利空破位延续 (sell)
    """

    name = "gap_drift_pead"
    signal_type = "event_drift"
    description = "放量不补跳空缺口漂移信号(PEAD)"

    def __init__(
        self,
        min_gap_pct: float = 0.015,
        min_vol_ratio: float = 1.4,
        data_source=None,
    ):
        super().__init__(data_source)
        self.min_gap_pct = min_gap_pct
        self.min_vol_ratio = min_vol_ratio

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        return self.detect_from_df(df)

    def detect_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = ["date", "type", "direction", "strength", "metadata"]
        needed = {"open", "close", "volume"}
        if df.empty or not needed.issubset(df.columns) or len(df) < 22:
            return pd.DataFrame(columns=cols)

        prev_close = df["close"].astype(float).shift(1)
        gap_pct = df["open"].astype(float) / prev_close - 1.0
        vol_ma20 = df["volume"].astype(float).shift(1).rolling(20, min_periods=10).mean()

        signals = []
        dates = df["date"] if "date" in df.columns else df.index
        for i in range(20, len(df)):
            g = gap_pct.iloc[i]
            vm = vol_ma20.iloc[i]
            pc = prev_close.iloc[i]
            if pd.isna(g) or pd.isna(vm) or vm <= 0 or pd.isna(pc) or pc <= 0:
                continue
            vr = float(df["volume"].iloc[i]) / float(vm)
            op = float(df["open"].iloc[i])
            cl = float(df["close"].iloc[i])

            if g >= self.min_gap_pct and vr >= self.min_vol_ratio:
                # 收盘守住至少 75% 的跳空幅度（未回补）
                if cl >= pc + 0.75 * (op - pc):
                    strength = float(np.clip(g * 15.0 + (vr - 1.0) * 0.2, 0.45, 1.0))
                    signals.append(
                        {
                            "date": dates.iloc[i] if hasattr(dates, "iloc") else dates[i],
                            "type": "gap_up_pead_drift",
                            "direction": "buy",
                            "strength": strength,
                            "metadata": {"gap_pct": float(g), "vol_ratio": vr},
                        }
                    )
            elif g <= -self.min_gap_pct and vr >= self.min_vol_ratio:
                if cl <= pc + 0.75 * (op - pc):
                    strength = float(np.clip(abs(g) * 15.0 + (vr - 1.0) * 0.2, 0.45, 1.0))
                    signals.append(
                        {
                            "date": dates.iloc[i] if hasattr(dates, "iloc") else dates[i],
                            "type": "gap_down_pead_drift",
                            "direction": "sell",
                            "strength": strength,
                            "metadata": {"gap_pct": float(g), "vol_ratio": vr},
                        }
                    )
        return pd.DataFrame(signals, columns=cols) if signals else pd.DataFrame(columns=cols)
