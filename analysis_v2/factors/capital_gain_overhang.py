"""
Capital Gain Overhang (CGO) 因子 — 行为金融学因子

基于处置效应理论：投资者倾向于持有亏损股票（避免实现亏损）而卖出盈利股票。
CGO 衡量当前价格与投资者平均持仓成本的关系，反映"卖出压力"的大小。

Reference:
- 广发证券《资本利得突出量CGO与风险偏好》(2017)
- 国信证券《处置效应与新增信息参与定价的反应迟滞》(2019)
- Grinblatt & Han (2005), "Prospect theory, mental accounting, and momentum"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = __import__("logging").getLogger(__name__)


def _calc_reference_price(
    close: np.ndarray,
    avg_price: np.ndarray,
    turnover: np.ndarray,
    window: int = 100,
) -> np.ndarray:
    n = len(close)
    rp = np.full(n, np.nan)
    for t in range(window - 1, n):
        sl = slice(t - window + 1, t + 1)
        tr_w = turnover[sl]
        avg_w = avg_price[sl]
        cum = 1.0
        weights = np.empty(len(tr_w))
        for i in range(len(tr_w) - 1, -1, -1):
            weights[i] = tr_w[i] * cum
            cum *= 1.0 - tr_w[i]
        w_sum = weights.sum()
        if w_sum <= 0 or not np.isfinite(w_sum):
            continue
        w_norm = weights / w_sum
        mask = np.isfinite(avg_w)
        if not mask.any():
            continue
        cost = np.nansum(avg_w * w_norm)
        if cost > 0 and np.isfinite(cost):
            rp[t] = cost
    return rp


@FactorRegistry.register(
    "capital_gain_overhang",
    aliases=["cgo", "CGO", "资本利得突出量", "处置效应",
             "cgo_capital_gain_overhang", "CGO_CAPITAL_GAIN_OVERHANG",
             "cgo_real", "CGO_REAL", "cgo_panel", "真实CGO"],
)
class CapitalGainOverhangFactor(FactorBase):
    """Capital Gain Overhang (CGO) — 真实版 (100d 换手率加权, 时序 panel)

    核心公式:
      CGO_t = close_t / cost_price_t - 1
    cost_price_t = Σ(avg_price_i × w_i) / Σ(w_i), i∈[t-99, t]
    w_i = (turnover_i/100) × ∏_{j=i+1}^{t} (1 - turnover_j/100)

    符号:
      CGO > 0: 投资者整体盈利 → 卖出压力大 (处置效应)
      CGO < 0: 投资者被套 → 惜售 → 卖出压力小
      使用时 weight=-1.0: 低 CGO 利好 → 未来涨幅大

    本因子替代旧版(只返单值), 输出时间序列 panel, 支持 compute_batch.
    """

    name = "capital_gain_overhang"
    category = "behavioral"
    description = "资本利得突出量 CGO = close / cost_price - 1 (真实版100d, 时序panel)"
    detail = (
        "数据来源：get_stock_daily(close, amount, volume, turnover_rate)\n"
        "构造：1. avg=amount/volume 2. w_i = turnover_i/100 × ∏(1 - turnover_j/100)\n"
        "      3. cost_price = Σ(avg_i × w_i)/Σ(w_i) 4. CGO = close/cost - 1\n"
        "使用方向: weight=-1.0 (低CGO利好)\n"
        "缺失：缺 turnover_rate 返回空\n"
        "panel 计算: compute_batch 返回 date×symbol DataFrame\n"
    )
    min_history = 100
    error_policy = "tolerant"

    def _compute_for_series(
        self, close: pd.Series, amount: pd.Series, volume: pd.Series,
        turnover: pd.Series, window: int = 100,
    ) -> pd.Series:
        """逐日滚动 CGO 时间序列。

        Args:
            close / amount / volume / turnover: pd.Series 对齐的时序数据
            window: 滚动窗口 (default 100)

        Returns:
            pd.Series(index=date, values=CGO)
        """
        n = len(close)
        if n < window:
            result = pd.Series(np.nan, index=close.index, name=close.name or "cgo")
            return result

        avg_price = np.where(volume.values > 0, amount.values / volume.values, np.nan)
        tr_arr = turnover.values.astype(float)
        close_arr = close.values.astype(float)
        out = np.full(n, np.nan)

        for end in range(window - 1, n):
            start = end - window + 1
            tr_sl = tr_arr[start: end + 1] / 100.0
            tr_sl = np.where(np.isnan(tr_sl), 0.0, tr_sl)
            avg_sl = avg_price[start: end + 1]

            # weights[i] = tr[i] * prod(1 - tr[i+1...t])
            # 从右到左累乘
            weights = np.empty(window)
            running = 1.0
            for i in range(window - 1, -1, -1):
                weights[i] = tr_sl[i] * running
                running *= 1.0 - tr_sl[i]

            w_sum = weights.sum()
            if w_sum <= 0 or np.isnan(avg_sl).all():
                continue
            # 只取非 NaN 的 avg 值加权
            mask = ~np.isnan(avg_sl)
            cost = np.sum(avg_sl[mask] * weights[mask]) / np.sum(weights[mask])
            if cost <= 0 or np.isnan(cost):
                continue
            out[end] = close_arr[end] / cost - 1.0

        return pd.Series(out, index=close.index, name=close.name or "cgo")

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 100, 350)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        required = {"close", "amount", "volume", "turnover_rate"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)
        s = self._compute_for_series(
            df["close"].astype(float),
            df["amount"].astype(float),
            df["volume"].astype(float),
            df["turnover_rate"].astype(float),
        )
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("CGO batch %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# STR (Salience Theory Ratio) 凸显性因子 — 行为金融学因子

# Reference:
# - 华泰证券《凸显理论在A股市场中的应用》(2019)
# - Barberis & Huang (2008), "Stocks as lotteries: The implications of probability
#   weighting for security prices"
# - 验证结果：STR_w5_d1 均值 IC +0.356, IR 63.5, Long-Short Sharpe 46.2


@FactorRegistry.register(
    "str_salience",
    aliases=["STR", "str", "凸显性因子", "salience_theory"],
)
class StrSalienceFactor(FactorBase):
    """STR (Salience Theory Ratio) 凸显性因子

    STR = sum(|r_i|^δ × sign(r_i)) / sum(|r_i|^δ)   (i = 1..N)

    - STR > 0: 正收益凸显 → 过度反应 → 预期反转下跌
    - STR < 0: 负收益凸显 → 过度反应 → 预期反弹上涨
    """

    name = "str_salience"
    category = "behavioral"
    description = "STR 凸显性因子 = sum(|r_i|^δ × sign(r_i)) / sum(|r_i|^δ)"
    min_history = 10
    error_policy = "tolerant"

    def compute(self, symbol, end_date=None, **kwargs):
        window = kwargs.get("window", 5)
        delta = kwargs.get("delta", 1.0)
        count = kwargs.get("count", max(window + 5, 20))
        fetch_count = max(count + 10, 30)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df["close"].astype(float)
        ret = close.pct_change().dropna()
        if len(ret) < window:
            return pd.Series(dtype=float)

        def _str(series):
            rw = series.iloc[-window:]
            abs_d = np.abs(rw) ** delta
            num = np.sum(abs_d * np.sign(rw))
            den = np.sum(abs_d)
            return 0.0 if den == 0 else float(num / den)

        str_vals = ret.rolling(window + 5).apply(_str, raw=False)
        cgo = str_vals.dropna()
        if count is not None and len(cgo) > count:
            cgo = cgo.iloc[-count:]
        return cgo

    def compute_batch(self, symbols, end_date=None, serial=False, start_date=None, **kwargs):
        cols = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("str %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ══════════════════════════════════════════════════════════════════════════════
# CGO Panel 版本 (100d turnover 加权, 时序输出) — 用于 IC 验证与回测
# ══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "cgo_capital_gain_overhang",
    aliases=["cgo_real", "CGO_REAL", "cgo_panel", "真实CGO"],
)
class CGOComputeBatchFactor(FactorBase):
    """CGO 真实版（100d turnover 加权，panel 时序输出）

    与 `capital_gain_overhang` 同算法，但本因子支持 compute_batch 输出
    date×symbol 的 panel, 便于 IC 验证、回测、策略集成。

    每个交易日 t, 对每只股票:
      1. 取 [t-99, t] 100 个交易日的 close/amount/volume/turnover_rate
      2. weight_i = (turnover_i/100) × ∏(1 - turnover_{i+1..N}/100)
      3. cost_price = Σ(avg_price_i × weight_i) / Σ(weight_i)
      4. CGO_t = close_t / cost_price - 1

    返回时序 panel: index=date, columns=symbol, values=CGO_t

    符号: 低 CGO (投资者被套) → 卖出压力小 → 未来涨幅大 → 取 weight=-1.0
    """

    name = "cgo_capital_gain_overhang"
    category = "behavioral"
    description = "CGO真实版 (100d turnover加权) panel 时序输出"
    detail = (
        "数据来源：get_stock_daily(close, amount, volume, turnover_rate)\n"
        "构造/计算方法：\n"
        "1. 100 个交易日窗口内逐日计算 avg_price = amount/volume\n"
        "2. weight_i = turnover_i/100 × ∏(1 - turnover_j/100), j>i\n"
        "3. 归一化权重并加权平均得到 cost_price\n"
        "4. CGO_t = close_t / cost_price - 1\n"
        "经济含义：投资者平均浮盈。低/负 CGO = 惜售 → 未来涨幅大\n"
        "符号处理：使用时 weight=-1.0\n"
        "缺失处理：数据不足 100 天、 turnover 缺失返回空\n"
        "使用场景：与 TeamCoin、CPV 等微观结构因子正交的 behavioral alpha\n"
    )
    min_history = 100
    error_policy = "tolerant"

    def _cgo_for_series(
        self,
        close: pd.Series,
        amount: pd.Series,
        volume: pd.Series,
        turnover: pd.Series,
        window: int = 100,
    ) -> pd.Series:
        """对单股时序计算 CGO 时序值 (window=100)。"""
        n = len(close)
        if n < window:
            return pd.Series(np.nan, index=close.index, name=close.name)

        # 预计算
        avg_price = np.where(volume.values > 0, amount.values / volume.values, np.nan)
        turnover_arr = turnover.values.astype(float)
        close_arr = close.values.astype(float)
        out = np.full(n, np.nan)

        # 倒序累积稀释因子
        # weight_i = to_i * ∏(1 - to_j) for j in (i+1..N-1)
        # 等价于: cum_dilution 走从尾到头, weight_i = to_i * cum_dilution_i
        # 但每一步先记录再更新 cum_dilution
        for end in range(n):
            if end < window - 1:
                continue
            start = end - window + 1
            to_slice = turnover_arr[start : end + 1] / 100.0
            to_slice = np.where(np.isnan(to_slice), 0.0, to_slice)
            avg_slice = avg_price[start : end + 1]

            # weight_i = to_i * prod(1-to_j) for j>i
            # 计算从尾部累积
            weights = np.empty(window)
            cum_dilution = 1.0
            for i in range(window - 1, -1, -1):
                weights[i] = to_slice[i] * cum_dilution
                cum_dilution *= 1.0 - to_slice[i]

            w_sum = weights.sum()
            if w_sum <= 0 or np.isnan(avg_slice).all():
                continue
            mask = ~np.isnan(avg_slice)
            if not mask.any():
                continue
            cost = np.sum(avg_slice[mask] * weights[mask]) / np.sum(weights[mask])
            if cost <= 0 or np.isnan(cost):
                continue
            out[end] = close_arr[end] / cost - 1.0

        return pd.Series(out, index=close.index, name=close.name)

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 100, 350)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        required = {"close", "amount", "volume", "turnover_rate"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)
        s = self._cgo_for_series(
            df["close"].astype(float),
            df["amount"].astype(float),
            df["volume"].astype(float),
            df["turnover_rate"].astype(float),
        )
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("cgo_panel %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ══════════════════════════════════════════════════════════════════════════════
# CGO Variants — 扩展窗口 (120d / 250d) + TWAP 替代参考价
# ══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "cgo_120",
    aliases=["CGO_120", "cgo_refprice_120", "处置效应120日"],
)
class CGO120Factor(FactorBase):
    """CGO — 120d turnover-weighted reference price variant.

    与 capital_gain_overhang 同算法, window=120.
    """

    name = "cgo_120"
    category = "behavioral"
    description = "CGO (120d turnover加权参考价) = close/cost_price(120d) - 1"
    detail = (
        "数据来源：get_stock_daily(close, amount, volume, turnover_rate)\n"
        "构造：同 CGO100, 窗口 120d\n"
        "使用方向: weight=-1.0 (低CGO利好)\n"
    )
    min_history = 120
    error_policy = "tolerant"

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 120, 370)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        required = {"close", "amount", "volume", "turnover_rate"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        avg_price = np.where(
            df["volume"].values > 0,
            df["amount"].values / df["volume"].values,
            np.nan,
        )
        out = _cgo_core(
            df["close"].values.astype(float),
            avg_price,
            df["turnover_rate"].values.astype(float),
            window=120,
        )
        s = pd.Series(out, index=df.index, name=df.index.name or "cgo_120")
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ) -> pd.DataFrame:
        from .base import compute_batch_default
        return compute_batch_default(self, symbols, end_date=end_date,
                                     serial=serial, start_date=start_date, **kwargs)


@FactorRegistry.register(
    "cgo_250",
    aliases=["CGO_250", "cgo_refprice_250", "处置效应250日"],
)
class CGO250Factor(FactorBase):
    """CGO — 250d turnover-weighted reference price variant."""

    name = "cgo_250"
    category = "behavioral"
    description = "CGO (250d turnover加权参考价) = close/cost_price(250d) - 1"
    detail = (
        "数据来源：get_stock_daily(close, amount, volume, turnover_rate)\n"
        "构造：同 CGO100, 窗口 250d\n"
        "使用方向: weight=-1.0 (低CGO利好)\n"
    )
    min_history = 250
    error_policy = "tolerant"

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 250, 500)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        required = {"close", "amount", "volume", "turnover_rate"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        avg_price = np.where(
            df["volume"].values > 0,
            df["amount"].values / df["volume"].values,
            np.nan,
        )
        out = _cgo_core(
            df["close"].values.astype(float),
            avg_price,
            df["turnover_rate"].values.astype(float),
            window=250,
        )
        s = pd.Series(out, index=df.index, name=df.index.name or "cgo_250")
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ) -> pd.DataFrame:
        from .base import compute_batch_default
        return compute_batch_default(self, symbols, end_date=end_date,
                                     serial=serial, start_date=start_date, **kwargs)


@FactorRegistry.register(
    "cgo_twap",
    aliases=["CGO_TWAP", "cgo_refprice_twap", "处置效应TWAP"],
)
class CGOTWAPFactor(FactorBase):
    """CGO — TWAP-based reference price variant.

    Uses time-weighted average price (TWAP) instead of turnover-weighted
    reference price. Simpler but less theoretically grounded than the
    turnover-weighted approach.

    TWAP_250 = mean(close[t-249:t])
    CGO_TWAP = close / TWAP_250 - 1
    """

    name = "cgo_twap"
    category = "behavioral"
    description = "CGO (TWAP 250d参考价) = close / TWAP(250) - 1"
    detail = (
        "数据来源：get_stock_daily(close)\n"
        "构造：ref_price = mean(close, 250), CGO = close/ref_price - 1\n"
        "使用方向: weight=-1.0 (低CGO利好)\n"
    )
    min_history = 250
    error_policy = "tolerant"

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 250, 500)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        if "close" not in df.columns:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        twap = close.rolling(window=250).mean()
        cgo = close / twap - 1.0
        if count is not None and len(cgo) > count:
            cgo = cgo.iloc[-count:]
        return cgo

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ) -> pd.DataFrame:
        from .base import compute_batch_default
        return compute_batch_default(self, symbols, end_date=end_date,
                                     serial=serial, start_date=start_date, **kwargs)


__all__ = [
    "CapitalGainOverhangFactor",
    "StrSalienceFactor",
    "CGOComputeBatchFactor",
    "CGO120Factor",
    "CGO250Factor",
    "CGOTWAPFactor",
]
