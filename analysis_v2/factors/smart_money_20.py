"""
Smart Money Factor 2.0 — 聪明钱因子（聪明钱/机构订单流识别）

核心逻辑（日频近似版，原方案基于日内30分钟线）：
1. 计算每个交易日的"聪明度"指标 S = |R| / ln(V)
   其中 R = 日收益率, V = 日成交额（或成交量）
2. 滚动 N 个交易日（默认 10），按 S 降序排列
3. 取 S 最高的 20% 成交量对应的交易日作为"聪明钱"交易
4. Q = VWAP_聪明钱 / VWAP_全部

Reference:
- 天风证券《聪明钱因子 2.0 — 基于高频数据的机构订单流识别》(2019)
- 广发证券《从聪明钱到聪明投资者》(2020)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = __import__("logging").getLogger(__name__)


def _smart_money_q(
    close: pd.Series,
    amount: pd.Series,
    volume: pd.Series,
    window: int = 10,
    top_pct: float = 0.2,
) -> pd.Series:
    """计算单只股票聪明钱Q因子时间序列。

    参数:
        close: 收盘价序列
        amount: 成交额序列
        volume: 成交量序列
        window: 滚动窗口天数，默认10
        top_pct: 聪明钱成交量占比，默认0.2（取最聪明的20%）

    返回:
        Q因子序列（聪明钱VWAP / 全部VWAP）
    """
    df = pd.DataFrame(
        {
            "close": close.astype(float),
            "amount": amount.astype(float),
            "volume": volume.astype(float).replace(0, np.nan),
        }
    )

    # 日收益率
    ret = df["close"].pct_change()

    # 聪明度 S = |R| / ln(V+1)，用成交额
    vol_safe = df["amount"].fillna(0).clip(lower=1)
    S = ret.abs() / np.log(vol_safe)

    # 日成交均价
    vwap = df["amount"] / df["volume"]

    n = len(df)
    q_series = np.full(n, np.nan, dtype=float)
    if n <= window:
        return pd.Series(q_series, index=close.index, name="smart_money_q")

    S_arr = np.where(np.isfinite(S.to_numpy(dtype=float)), S.to_numpy(dtype=float), -np.inf)
    vol_arr = np.where(np.isfinite(df["volume"].to_numpy(dtype=float)), df["volume"].to_numpy(dtype=float), 0.0)
    amt_arr = np.where(np.isfinite(df["amount"].to_numpy(dtype=float)), df["amount"].to_numpy(dtype=float), 0.0)

    # Windows covering [t-window, t) for t in range(window, n)
    S_win = np.lib.stride_tricks.sliding_window_view(S_arr[:-1], window)
    vol_win = np.lib.stride_tricks.sliding_window_view(vol_arr[:-1], window)
    amt_win = np.lib.stride_tricks.sliding_window_view(amt_arr[:-1], window)

    order = np.argsort(-S_win, axis=1)
    vol_sorted = np.take_along_axis(vol_win, order, axis=1)
    amt_sorted = np.take_along_axis(amt_win, order, axis=1)

    cum_vol = np.cumsum(vol_sorted, axis=1)
    total_vol = cum_vol[:, -1]
    threshold = total_vol * top_pct
    # Include the element that crosses threshold (equivalent to searchsorted(..., side='right') + 1)
    prev_cum = np.concatenate([np.zeros((len(cum_vol), 1)), cum_vol[:, :-1]], axis=1)
    mask = prev_cum <= threshold[:, None]
    mask[:, 0] = True

    smart_vol = np.where(mask, vol_sorted, 0.0).sum(axis=1)
    smart_amt = np.where(mask, amt_sorted, 0.0).sum(axis=1)
    total_amt = amt_win.sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        smart_vwap = smart_amt / np.where(smart_vol > 0, smart_vol, np.nan)
        all_vwap = total_amt / np.where(total_vol > 0, total_vol, np.nan)
        q_vals = smart_vwap / np.where((all_vwap > 0) & np.isfinite(all_vwap), all_vwap, np.nan)

    q_series[window:] = q_vals
    return pd.Series(q_series, index=close.index, name="smart_money_q")


def _smart_money_20d_q(
    close: pd.Series,
    amount: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """20日滚动Q因子 (固定窗口20天)。"""
    return _smart_money_q(close, amount, volume, window=20)


def _smart_money_5d_q(
    close: pd.Series,
    amount: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """5日滚动Q因子 (固定窗口5天)。"""
    return _smart_money_q(close, amount, volume, window=5)


@FactorRegistry.register(
    "smart_money_q",
    aliases=["SMART_MONEY_Q", "聪明钱Q因子", "smart_q"],
)
class SmartMoneyQFactor(FactorBase):
    """聪明钱Q因子 — 日内30分钟级机构订单流识别的日频近似。

    识别"聪明钱"（机构/知情交易者）参与的交易日，通过比较聪明钱VWAP
    与全部VWAP的比值衡量聪明钱对价格的主导程度。

    Q = VWAP_smart / VWAP_all

    经济含义：
    - Q > 1: 聪明钱在推动价格上涨（买入意愿强）
    - Q < 1: 聪明钱在压低价格（卖出意愿强）
    - Q ≈ 1: 聪明钱与普通投资者方向一致

    符号约定：Q 越高越好（聪明钱看多），正向选股。
    """

    name = "smart_money_q"
    category = "smart_money"
    description = "聪明钱Q因子 — 聪明钱VWAP/全部VWAP"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取日K线数据\n"
        "（close、amount、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 R = close_t / close_{t-1} - 1\n"
        "2. 聪明度 S_t = |R_t| / ln(amount_t + 1)\n"
        "3. 窗口 N=10 天，按 S 降序排列，取 top 20% 成交量的交易日\n"
        "4. Q = 聪明钱VWAP / 全部VWAP\n"
        "经济含义：聪明钱参与的交易日中，其成交均价与全量均价的比值。\n"
        "  Q>1 表示聪明钱在推高价格，Q<1 表示在压低价格。\n"
        "缺失处理：数据不足 window+1 个交易日返回空 Series。\n"
        "使用场景：与量价因子低相关，正交Alpha来源。"
    )
    min_history = 11

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count or 60, 60)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required = {"close", "amount", "volume"}
        if not required.issubset(df.columns):
            missing = required - set(df.columns)
            logger.debug("smart_money_q: symbol=%s missing: %s", symbol, missing)
            return pd.Series(dtype=float)

        q_series = _smart_money_q(
            df["close"].astype(float),
            df["amount"].astype(float),
            df["volume"].astype(float),
        )

        if count is not None and len(q_series) > count:
            q_series = q_series.iloc[-count:]
        return q_series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from ._vectorize import get_or_create_ctx

        window = kwargs.get("window", 10)
        top_pct = kwargs.get("top_pct", 0.2)

        ctx = get_or_create_ctx(
            None,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history + window,
            **kwargs,
        )
        if ctx is None or ctx.daily is None or ctx.daily.empty:
            cols: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols[sym] = s
                except Exception as exc:
                    logger.debug("smart_q batch %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols)

        daily = ctx.daily.sort_values(["symbol", "date"]).reset_index(drop=True)
        required = {"close", "amount", "volume"}
        if not required.issubset(daily.columns):
            cols2: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols2[sym] = s
                except Exception as exc:
                    logger.debug("smart_q batch %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols2)

        def _rolling_q(g: pd.DataFrame) -> pd.Series:
            g = g.sort_values("date").reset_index(drop=True)
            return _smart_money_q(
                g["close"],
                g["amount"],
                g["volume"],
                window=window,
                top_pct=top_pct,
            )

        results = []
        for sym, g in daily.groupby("symbol"):
            if len(g) < window + 1:
                continue
            try:
                s = _rolling_q(g)
                results.append(s)
            except Exception as exc:
                logger.debug("smart_q batch %s: %s", sym, exc)
                continue

        if not results:
            return pd.DataFrame()
        wide = pd.concat(results, axis=1)
        wide.index = pd.to_datetime(wide.index)
        if start_date:
            wide = wide.loc[wide.index >= pd.Timestamp(start_date)]
        return wide


@FactorRegistry.register(
    "smart_money_5d",
    aliases=["SMART_MONEY_5D", "聪明钱5日"],
)
class SmartMoney5dFactor(FactorBase):
    """聪明钱因子 5日滚动窗口版。"""

    name = "smart_money_5d"
    category = "smart_money"
    description = "聪明钱Q因子 — 5日滚动窗口"
    min_history = 6

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count or 60, 60)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or not {"close", "amount", "volume"}.issubset(df.columns):
            return pd.Series(dtype=float)
        q = _smart_money_5d_q(
            df["close"].astype(float),
            df["amount"].astype(float),
            df["volume"].astype(float),
        )
        if count is not None and len(q) > count:
            q = q.iloc[-count:]
        return q

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        return SmartMoneyQFactor().compute_batch(
            symbols,
            end_date=end_date,
            serial=serial,
            start_date=start_date,
            window=5,
            **kwargs,
        )


@FactorRegistry.register(
    "smart_money_20d",
    aliases=["SMART_MONEY_20D", "聪明钱20日"],
)
class SmartMoney20dFactor(FactorBase):
    """聪明钱因子 20日滚动窗口版。"""

    name = "smart_money_20d"
    category = "smart_money"
    description = "聪明钱Q因子 — 20日滚动窗口"
    min_history = 21

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count or 120, 120)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or not {"close", "amount", "volume"}.issubset(df.columns):
            return pd.Series(dtype=float)
        q = _smart_money_20d_q(
            df["close"].astype(float),
            df["amount"].astype(float),
            df["volume"].astype(float),
        )
        if count is not None and len(q) > count:
            q = q.iloc[-count:]
        return q

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        return SmartMoneyQFactor().compute_batch(
            symbols,
            end_date=end_date,
            serial=serial,
            start_date=start_date,
            window=20,
            **kwargs,
        )


@FactorRegistry.register(
    "smart_money_60d",
    aliases=["SMART_MONEY_60D", "聪明钱60日"],
)
class SmartMoney60dFactor(FactorBase):
    """聪明钱因子 60日滚动窗口版。"""

    name = "smart_money_60d"
    category = "smart_money"
    description = "聪明钱Q因子 — 60日滚动窗口"
    min_history = 61

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count or 200, 200)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or not {"close", "amount", "volume"}.issubset(df.columns):
            return pd.Series(dtype=float)
        q = _smart_money_q(
            df["close"].astype(float),
            df["amount"].astype(float),
            df["volume"].astype(float),
            window=60,
        )
        if count is not None and len(q) > count:
            q = q.iloc[-count:]
        return q

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        return SmartMoneyQFactor().compute_batch(
            symbols,
            end_date=end_date,
            serial=serial,
            start_date=start_date,
            window=60,
            **kwargs,
        )


__all__ = [
    "SmartMoney5dFactor",
    "SmartMoney20dFactor",
    "SmartMoney60dFactor",
    "SmartMoneyQFactor",
]
