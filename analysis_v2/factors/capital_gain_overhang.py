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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        # 获取 150 天数据（+50 预热），确保有 100 个有效交易日
        count = kwargs.get("count")
        fetch_count = max(count or 150, 150)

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

        # 计算日成交均价（处理 volume=0 的情况）
        avg_price = np.where(volume > 0, amount / volume, np.nan)

        # 取最后 100 个有效数据点（dtype 已为 float）
        # 但由于 NaN 可能打乱位置，直接取最后 100 行
        n = min(100, len(close))
        avg_price_arr = avg_price[-n:].copy()
        turnover_arr = turnover[-n:].copy()
        if len(avg_price_arr) < 100:
            logger.debug(
                "CGO: symbol=%s only has %d days of data (need 100)", symbol, len(avg_price_arr)
            )
        close_latest = close.iloc[-1]

        # 计算加权换手率（核心公式）
        # weight_i = turnover_i/100 * prod(1 - turnover_{i+1:}/100)
        n_eff = len(avg_price_arr)
        weights = np.full(n_eff, np.nan)
        cum_dilution = 1.0
        for i in range(n_eff - 1, -1, -1):
            tr = turnover_arr[i] / 100.0
            if np.isnan(tr):
                tr = 0.0
            weights[i] = tr * cum_dilution
            cum_dilution *= 1.0 - tr

        w_sum = np.nansum(weights)
        if w_sum <= 0:
            return pd.Series(dtype=float)

        weights_norm = weights / w_sum

        # 加权平均成本价
        valid = ~(np.isnan(avg_price_arr) | np.isnan(weights_norm))
        if not valid.any():
            return pd.Series(dtype=float)

        cost_price = np.nansum(avg_price_arr * weights_norm)

        if cost_price <= 0:
            return pd.Series(dtype=float)

        cgo = close_latest / cost_price - 1.0

        # 返回一个只有 end_date 的单值 Series（因子值为 time-series 上最末端）
        # 如果要和历史对齐，用 pd.Series([cgo], index=[close.index[-1]], name=symbol)
        result = pd.Series(cgo, index=[close.index[-1]], name=symbol)
        return result


__all__ = ["CapitalGainOverhangFactor"]
