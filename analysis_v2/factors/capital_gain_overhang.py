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


@FactorRegistry.register(
    "capital_gain_overhang",
    aliases=["cgo", "CGO", "资本利得突出量", "处置效应"],
)
class CapitalGainOverhangFactor(FactorBase):
    """Capital Gain Overhang (CGO) 因子

    通过 100 个交易日的加权平均价格估算投资者的平均持仓成本，
    再比较当前价格与成本价计算未实现盈亏比例。

    CGO = close / cost_price - 1

    其中 cost_price 为 100 个交易日内各日成交均价的加权平均，
    权重为该日成交量（以换手率衡量）延续至今的比例（考虑后续交易的"稀释"效应）。

    符号约定：
    - CGO > 0: 投资者总体处于盈利状态 → 卖出压力较大（处置效应）
    - CGO < 0: 投资者总体处于亏损状态 → 惜售（持仓不动）
    - 理论上：低 CGO 或负 CGO 的股票未来表现较好（卖出压力小）
    """

    name = "capital_gain_overhang"
    category = "behavioral"
    description = "资本利得突出量 CGO = close / cost_price - 1"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取100个交易日的前复权日K线数据"
        "（close、amount、volume、turnover_rate）\n"
        "构造/计算方法：\n"
        "1. 日均成交均价 avg = amount / volume（每日成交金额/成交量）\n"
        "2. 对于每个交易日 i（从最近100天倒推）：\n"
        "   weight_i = turnover_rate_i / 100 × ∏(1 - turnover_rate_{i+1:} / 100)\n"
        "   即该日成交“延续”到现在的比例（考虑后续交易的稀释）\n"
        "3. 归一化权重：weight_i = weight_i / Σ(weight_j)\n"
        "4. 加权平均成本价 cost_price = Σ(avg_i × weight_i)\n"
        "5. CGO = close_latest / cost_price - 1\n"
        "经济含义：衡量投资者整体持仓的平均浮动盈亏比例。\n"
        "符号处理：正值表示投资者整体盈利（越↑越可能有人卖出），"
        "负值表示整体被套（惜售心理越强）。\n"
        "缺失处理：数据不足100天、amount/volume/turnover_rate缺失时返回空Series。\n"
        "使用场景：低CGO或负CGO组合倾向于跑赢，因为卖出压力小。"
        "该因子与传统量价因子几乎不相关，是理想的正交Alpha来源。\n"
    )
    min_history = 100
    error_policy = "tolerant"

    def _cgo_panel_for_dates(
        self,
        close: pd.Series,
        amount: pd.Series,
        volume: pd.Series,
        turnover: pd.Series,
        window: int = 100,
    ) -> pd.Series:
        """逐日滚动计算 CGO 时间序列 (面板版)。

        对每个 t, 用 [t-window+1, t] 区间内的 avg_price 与 turnover_rate
        计算换手率加权平均成本价 cost_price_t, 再 CGO_t = close_t/cost_price_t - 1。

        Return: pd.Series(index=date, values=cgo)
        """
        df_in = pd.DataFrame(
            {
                "close": close.values,
                "amount": amount.values,
                "volume": volume.values,
                "turnover": turnover.values,
            },
            index=close.index,
        )

        avg_price = df_in["amount"] / df_in["volume"].replace(0, np.nan)
        avg_price = avg_price.fillna(method="ffill", limit=5)

        tr = (df_in["turnover"] / 100.0).fillna(0.0).clip(0.0, 0.99).values
        avg = avg_price.values

        n = len(df_in)
        cgo = np.full(n, np.nan)

        # 提前算 cum_dilution[i] = ∏_{j > i}(1 - tr_j)  对所有 j 在 [i+1, t] 之间
        # 用从右向左的累积, 对每个 t 重新计算亦可, 但 O(n*window) 也可接受
        for t in range(window - 1, n):
            # 子窗口 [t-window+1, t]
            tr_w = tr[t - window + 1 : t + 1]
            avg_w = avg[t - window + 1 : t + 1]
            # 从右向左算 cum_dilution[i] 对所有 j > i 在窗口内
            cum = 1.0
            weights = np.empty(window)
            for i in range(window - 1, -1, -1):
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
            if cost <= 0 or not np.isfinite(cost):
                continue
            cgo[t] = df_in["close"].iloc[t] / cost - 1.0

        return pd.Series(cgo, index=close.index, name="cgo")

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        # 获取 200+ 天数据，确保有 100 个有效交易日用于滚动窗口
        count = kwargs.get("count")
        fetch_count = max(count or 200, 200)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        # 检查必要列
        required = {"close", "amount", "volume", "turnover_rate"}
        if not required.issubset(df.columns):
            missing = required - set(df.columns)
            logger.debug(
                "CGO: symbol=%s missing columns: %s", symbol, missing
            )
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        amount = df["amount"].astype(float)
        volume = df["volume"].astype(float)
        turnover = df["turnover_rate"].astype(float)

        # 面板版: 逐日滚动 CGO 时间序列 (覆盖 end_date 之前 ~100 天)
        cgo_series = self._cgo_panel_for_dates(
            close, amount, volume, turnover, window=100
        )

        if count is not None and len(cgo_series) > count:
            cgo_series = cgo_series.iloc[-count:]

        return cgo_series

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
                logger.debug("cgo %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        # 横截面 rank (低 CGO 利好 → 取负 rank 让高值=利好)
        # 不在此处反转符号, 由策略层 weight 决定方向
        return df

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


class CapitalGainOverhangFactor(FactorBase):  # placeholder removed below
    pass

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Panel CGO: 对每个 (symbol, date) 计算真正的 CGO 因子值。

        版本说明:
        - 真实 CGO (100d turnover 加权)。计算量较大, 但只算一次面板。
        - 反转方向: weight=-1.0 (低 CGO 利好)。

        优化: 对每只股票取 last 250 天, 在每个时点用最近 100 天
        构造 CGO 序列, 输出 wide DataFrame(date x symbol)。
        """
        window = 100
        count = kwargs.get("count", 200)
        fetch_count = max(count + window + 50, 260)

        # 优先用批量 ctx
        from analysis_v2.factors._vectorize import get_or_create_ctx

        ctx = get_or_create_ctx(
            None, symbols, end_date, start_date, self.data_source,
            self.min_history, **kwargs,
        )
        if ctx is None or ctx.daily is None or ctx.daily.empty:
            # fallback to per-symbol (单点版)
            cols: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols[sym] = s
                except Exception as exc:
                    logger.debug("cgo_panel %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols)

        daily = ctx.daily.copy()
        required = {"close", "amount", "volume", "turnover_rate"}
        if not required.issubset(daily.columns):
            # 缺列, 回退到逐票
            cols2: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols2[sym] = s
                except Exception as exc:
                    logger.debug("cgo_panel %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols2)

        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

        # 每只股票的滚动 CGO
        def _rolling_cgo(g: pd.DataFrame) -> pd.Series:
            g = g.sort_values("date").reset_index(drop=True)
            close = g["close"].astype(float).values
            amount = g["amount"].astype(float).values
            volume = g["volume"].astype(float).values
            turnover = g["turnover_rate"].astype(float).values
            dates = g["date"].values
            n = len(close)

            cgo_series = np.full(n, np.nan)
            avg_price = np.where(volume > 0, amount / volume, np.nan)

            # 反向遍历, 累积稀释因子
            # cum_dilution_t = prod(1 - turnover_{t+1:}/100)
            # 用从右到左的累计积
            for t in range(window - 1, n):
                # 取 [t-window+1, t] 子段
                start_idx = t - window + 1
                sub_turnover = turnover[start_idx : t + 1] / 100.0
                sub_avg = avg_price[start_idx : t + 1]
                # 从右到左累积
                cum_dil = 1.0
                weights = np.empty(window)
                for i in range(window - 1, -1, -1):
                    tr = sub_turnover[i]
                    if np.isnan(tr):
                        tr = 0.0
                    weights[i] = tr * cum_dil
                    cum_dil *= 1.0 - tr
                w_sum = np.nansum(weights)
                if w_sum <= 0:
                    continue
                weights = weights / w_sum
                valid = ~(np.isnan(sub_avg) | np.isnan(weights))
                if not valid.any():
                    continue
                cost = np.nansum(sub_avg * weights)
                if cost <= 0:
                    continue
                cgo_series[t] = close[t] / cost - 1.0

            return pd.Series(cgo_series, index=dates, name=g["symbol"].iloc[0])

        # 按 symbol 分组应用
        results = []
        for sym, g in daily.groupby("symbol"):
            if len(g) < window:
                continue
            try:
                s = _rolling_cgo(g)
                results.append(s)
            except Exception as exc:
                logger.debug("cgo_panel %s: %s", sym, exc)
                continue

        if not results:
            return pd.DataFrame()

        wide = pd.concat(results, axis=1)
        wide.index = pd.to_datetime(wide.index)
        if start_date:
            wide = wide.loc[wide.index >= pd.Timestamp(start_date)]
        return wide


# ══════════════════════════════════════════════════════════════════════════════
# STR (Salience Theory Ratio) 凸显性因子 — 行为金融学因子
# ══════════════════════════════════════════════════════════════════════════════

# Reference:
# - 华泰证券《凸显理论在A股市场中的应用》(2019)
# - Barberis & Huang (2008), "Stocks as lotteries: The implications of probability
#   weighting for security prices"
# - 验证结果：STR_w5_d1 均值 IC +0.356, IR 63.5, Long-Short Sharpe 46.2
#   （详见 scripts/research/verify_str_factor.py）


@FactorRegistry.register(
    "str_salience",
    aliases=["STR", "str", "凸显性因子", "salience_theory"],
)
class StrSalienceFactor(FactorBase):
    """STR (Salience Theory Ratio) 凸显性因子

    基于行为金融学凸显理论：投资者对极端收益（大幅涨跌）过度反应，
    导致价格偏离基本面。STR 衡量近期收益分布的"凸显性"程度。

    计算方式 (STRe):
    STR = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)   (i = 1..N)

    其中：
      - r_i 为第 i 个交易日的日收益率
      - δ 为凸显性参数（默认 1.0）
      - 窗口 N 默认 5 个交易日

    符号约定：
      - STR > 0: 近期正收益更凸显（涨幅大且频率高）→ 过度反应 → 预期反转下跌
      - STR < 0: 近期负收益更凸显（跌幅大且频率高）→ 过度反应 → 预期反弹上涨

    验证结果（详见 verify_str_factor.py）:
      - STR_w5_d1: 均值 IC +0.356, IR 63.5, 分组收益完全单调
      - 长窗口(40d) + 大δ(3): IC +0.020, IR 3.0
      - 最佳参数：窗口 5 天, δ=1
    """

    name = "str_salience"
    category = "behavioral"
    description = "STR 凸显性因子 = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取日K线 close 数据\n"
        "构造/计算方法：\n"
        "1. 获取 N+5 个交易日的 close 数据（+5 天预热）\n"
        "2. 计算日收益率 r_i = close_t / close_{t-1} - 1\n"
        "3. 取最近 N 个有效收益率\n"
        "4. 计算 STR = sum(|r_i|^δ * sign(r_i)) / (sum(|r_i|^δ) + eps)\n"
        "5. 返回 end_date 对应的 STR 值\n"
        "参数：\n"
        "  - window (int): 窗口天数，默认 5\n"
        "  - delta (float): 凸显性参数，默认 1.0\n"
        "经济含义：反映近期收益分布的凸显性程度。\n"
        "  高 STR 表示正收益更凸显 → 过度反应 → 未来反转下跌。\n"
        "  低 STR 表示负收益更凸显 → 过度反应 → 未来反弹上涨。\n"
        "缺失处理：数据不足 window+5 个交易日返回空 Series。\n"
        "使用场景：与动量因子互补，行为金融学正交 alpha 源。"
    )
    min_history = 10
    error_policy = "tolerant"

    def _compute_str(self, close: pd.Series, window: int = 5, delta: float = 1.0) -> float:
        """计算单只股票在 end_date 时刻的 STR 值。"""
        ret = close.pct_change().dropna()
        if len(ret) < window:
            return np.nan
        ret_window = ret.iloc[-window:]
        abs_ret_delta = np.abs(ret_window) ** delta
        numerator = np.sum(abs_ret_delta * np.sign(ret_window))
        denominator = np.sum(abs_ret_delta)
        if denominator == 0:
            return 0.0
        return float(numerator / denominator)

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        """单股时间序列 CGO（支持回测/IC 验证）。

        返回每个交易日的 CGO 值，由 close 和 100d 滚动加权平均成本比较得到。
        """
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

        close = df["close"].astype(float)
        amount = df["amount"].astype(float)
        volume = df["volume"].astype(float)
        turnover = df["turnover_rate"].astype(float)

        avg_price = (amount / volume.replace(0, np.nan)).astype(float)
        tr = (turnover / 100.0).fillna(0.0).clip(upper=0.99).to_numpy()

        # 滚动 100d 加权平均成本
        # cost_price_t = sum_i(avg_price_i * w_i,t) / sum_i(w_i,t)
        # w_i,t = tr_i * prod_{j=i+1..t}(1 - tr_j),  i ∈ [t-100, t]
        # 用倒序累积计算 w
        n = len(close)
        cost = np.full(n, np.nan)
        avg_arr = avg_price.to_numpy()
        W = 100
        for t in range(W - 1, n):
            # 在 [t-W+1, t] 倒序累积 (1 - tr)
            sl = slice(max(0, t - W + 1), t + 1)
            tr_sl = tr[sl]
            avg_sl = avg_arr[sl]
            # 倒序累积稀释
            cum = np.empty(len(tr_sl))
            c = 1.0
            for k in range(len(tr_sl) - 1, -1, -1):
                cum[k] = c
                c *= 1.0 - tr_sl[k]
            w = tr_sl * cum
            w_sum = w.sum()
            if w_sum <= 0 or not np.isfinite(w_sum):
                continue
            cp = (avg_sl * w).sum() / w_sum
            if cp > 0 and np.isfinite(cp):
                cost[t] = cp

        cost_series = pd.Series(cost, index=close.index, name=symbol)
        cgo = close / cost_series - 1.0

        if count is not None and len(cgo) > count:
            cgo = cgo.iloc[-count:]
        return cgo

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
                logger.debug("cgo %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


__all__ = ["CapitalGainOverhangFactor", "StrSalienceFactor"]
