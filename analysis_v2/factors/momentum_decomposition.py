"""
Momentum Decomposition 动量分解因子 — "球队硬币" 因子

将动量分解为日内收益 (in-day) 和隔夜收益 (between-day) 两部分，
并通过横截面标准化合成多空信号。

Reference:
- 长江证券《动量分解与"球队硬币"因子的选股逻辑》(2021)
- Heston & Sadka (2008), "Seasonality in the cross-section of stock returns"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = __import__("logging").getLogger(__name__)


@FactorRegistry.register(
    "momentum_decomposition",
    aliases=["球队硬币", "md_composite", "momentum_decomp", "动量分解"],
)
class MomentumDecompositionFactor(FactorBase):
    """动量分解因子 — "球队硬币"

    核心思想：将传统动量分解为日内收益 (daytime) 和隔夜收益 (overnight) 两部分，
    发现其预测能力存在显著差异，基于此构建合成得分。

    计算流程：
    1. 计算 20 日收益率及各分量（日内、隔夜、跳空等）
    2. 横截面标准化（Z-score）
    3. 复合信号合成

    Reference:
    - 长江证券《动量分解与"球队硬币"因子的选股逻辑》
    - Heston & Sadka (2008) Seasonality in the cross-section of stock returns
    """

    name = "momentum_decomposition"
    category = "momentum"
    description = "动量分解因子 — 将动量拆分为日内/隔夜收益并合成信号"
    detail = (
        "数据来源：从 PanelContext 获取日K线数据（close, open, high, low, volume, "
        "amount, turnover_rate）\n"
        "构造/计算方法：\n"
        "1. 基础指标（20日滚动）：\n"
        "   - ret = close / pre_close - 1\n"
        "   - ret_in_day = close / open - 1\n"
        "   - ret_between_day = open / pre_close - 1\n"
        "   - Vol_between_day = open/low - 1（开盘后下探幅度）\n"
        "   - Vol_in_day = high/low - 1（日内振幅）\n"
        "   - Vol_after_night = high/open - 1（开盘拉升幅度）\n"
        "   - turnover_rate_change = turnover_rate / 20日均值 - 1\n"
        "2. 横截面均值居中（market_cs_mean）：按日期 groupby 计算市场均值\n"
        "3. 条件标志（vol_20_flag, vol_in_day_flag, turnover_flag）：\n"
        "   - 波动率/换手率低的股票条件更高的预期收益\n"
        "4. 构造 fac1~fac6：各基础指标 × 条件标志\n"
        "5. Z-score 标准化\n"
        "6. composite = fac1_z + fac2_z（合成得分）\n"
        "经济含义：\n"
        '  低波动/低换手的日内、隔夜收益信号更强，合成因子在"球队硬币"效应下'
        "预测能力稳定\n"
        "缺失处理：数据不足60个交易日返回空\n"
        "使用场景/局限：\n"
        "  适用于全市场选股，与传统动量因子正交性好\n"
        "  需要全市场横截面数据，单只股票无法计算\n"
    )
    min_history = 60
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        msg = (
            "MomentumDecomposition 需要全市场横截面数据，单只股票无法计算。"
            " 请使用 compute_batch(symbols=[...]) 获取全市场截面计算结果。"
        )
        raise NotImplementedError(
            msg
        )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        if ctx is None or ctx.daily is None or ctx.daily.empty:
            return pd.DataFrame()

        daily = ctx.daily.copy()
        # Ensure sorted
        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

        # ── 1. 基础列 ────────────────────────────────────────
        # pre_close 不来自 API → 用 close.shift(1) 按 symbol 组内计算
        daily["pre_close"] = daily.groupby("symbol")["close"].shift(1)

        # 20 日滚动收益率
        daily["ret_20"] = daily.groupby("symbol")["close"].transform(
            lambda x: x.pct_change(20)
        )

        # 日内收益
        daily["ret_in_day"] = daily["close"] / daily["open"] - 1.0

        # 隔夜收益（跳空）
        daily["ret_between_day"] = daily["open"] / daily["pre_close"] - 1.0

        # 开盘后下探幅度
        daily["Vol_between_day"] = daily["open"] / daily["low"] - 1.0

        # 日内振幅
        daily["Vol_in_day"] = daily["high"] / daily["low"] - 1.0

        # 开盘拉升幅度
        daily["Vol_after_night"] = daily["high"] / daily["open"] - 1.0

        # 换手率变化
        daily["turnover_rate_20ma"] = daily.groupby("symbol")[
            "turnover_rate"
        ].transform(lambda x: x.rolling(20, min_periods=10).mean())
        daily["turnover_rate_change"] = (
            daily["turnover_rate"] / daily["turnover_rate_20ma"] - 1.0
        )

        # ── 2. 横截面均值（按日期 groupby）────────────────
        cs_cols = [
            "ret_20",
            "ret_in_day",
            "ret_between_day",
            "Vol_between_day",
            "Vol_in_day",
            "Vol_after_night",
            "turnover_rate_change",
        ]
        for col in cs_cols:
            daily[f"{col}_cs_mean"] = daily.groupby("date")[col].transform("mean")
            daily[f"{col}_cs_std"] = daily.groupby("date")[col].transform("std")

        # ── 3. 波动率/换手率 20 日滚动条件标志 ────────────
        window = 20

        daily["vol_20"] = daily.groupby("symbol")["ret_in_day"].transform(
            lambda x: x.rolling(window, min_periods=window).std()
        )
        daily["vol_in_day_20"] = daily.groupby("symbol")["Vol_in_day"].transform(
            lambda x: x.rolling(window, min_periods=window).mean()
        )
        daily["turnover_20"] = daily.groupby("symbol")["turnover_rate"].transform(
            lambda x: x.rolling(window, min_periods=window).mean()
        )

        # Cross-sectional 分位数（按日期）
        daily["vol_20_median"] = daily.groupby("date")["vol_20"].transform("median")
        daily["vol_in_day_20_median"] = daily.groupby("date")[
            "vol_in_day_20"
        ].transform("median")
        daily["turnover_20_median"] = daily.groupby("date")["turnover_20"].transform(
            "median"
        )

        # 条件标志：低波动/低换手 = 1
        daily["vol_20_flag"] = (daily["vol_20"] < daily["vol_20_median"]).astype(float)
        daily["vol_in_day_flag"] = (
            daily["vol_in_day_20"] < daily["vol_in_day_20_median"]
        ).astype(float)
        daily["turnover_flag"] = (
            daily["turnover_20"] < daily["turnover_20_median"]
        ).astype(float)

        # ── 4. 构造 fac1~fac6 ─────────────────────────────
        # fac1: ret_in_day_mkt_adj * vol_20_flag
        daily["ret_in_day_mkt_adj"] = daily["ret_in_day"] - daily["ret_in_day_cs_mean"]
        daily["fac1"] = daily["ret_in_day_mkt_adj"] * daily["vol_20_flag"]

        # fac2: ret_between_day_mkt_adj * turnover_flag
        daily["ret_between_day_mkt_adj"] = (
            daily["ret_between_day"] - daily["ret_between_day_cs_mean"]
        )
        daily["fac2"] = daily["ret_between_day_mkt_adj"] * daily["turnover_flag"]

        # fac3: Vol_between_day_mkt_adj * vol_in_day_flag
        daily["Vol_between_day_mkt_adj"] = (
            daily["Vol_between_day"] - daily["Vol_between_day_cs_mean"]
        )
        daily["fac3"] = daily["Vol_between_day_mkt_adj"] * daily["vol_in_day_flag"]

        # fac4: Vol_in_day_mkt_adj * vol_in_day_flag
        daily["Vol_in_day_mkt_adj"] = daily["Vol_in_day"] - daily["Vol_in_day_cs_mean"]
        daily["fac4"] = daily["Vol_in_day_mkt_adj"] * daily["vol_in_day_flag"]

        # fac5: Vol_after_night_mkt_adj * vol_20_flag
        daily["Vol_after_night_mkt_adj"] = (
            daily["Vol_after_night"] - daily["Vol_after_night_cs_mean"]
        )
        daily["fac5"] = daily["Vol_after_night_mkt_adj"] * daily["vol_20_flag"]

        # fac6: turnover_rate_change_mkt_adj * turnover_flag
        daily["turnover_rate_change_mkt_adj"] = (
            daily["turnover_rate_change"] - daily["turnover_rate_change_cs_mean"]
        )
        daily["fac6"] = daily["turnover_rate_change_mkt_adj"] * daily["turnover_flag"]

        # ── 5. Z-score 标准化（横截面）────────────────────
        fac_cols = ["fac1", "fac2", "fac3", "fac4", "fac5", "fac6"]
        for col in fac_cols:
            mean = daily.groupby("date")[col].transform("mean")
            std = daily.groupby("date")[col].transform("std").replace(0, np.nan)
            daily[f"{col}_z"] = (daily[col] - mean) / std

        # ── 6. Composite = fac1_z + fac2_z ────────────────
        daily["composite"] = daily["fac1_z"] + daily["fac2_z"]

        # ── 7. 过滤日期范围，构建输出 ──────────────────────
        if start_date:
            daily = daily[daily["date"] >= pd.Timestamp(start_date)]

        # 行数检查
        if daily.empty:
            return pd.DataFrame()

        # Pivot to wide: index=date, columns=symbol, values=composite
        result = daily.pivot_table(
            index="date", columns="symbol", values="composite", aggfunc="last"
        )
        result.index = pd.to_datetime(result.index)

        # 确保所有请求的 symbol 都在结果中
        for sym in symbols:
            if sym not in result.columns:
                result[sym] = np.nan

        # 按 symbols 顺序排列列
        result = result[[s for s in symbols if s in result.columns]]

        return result


__all__ = ["MomentumDecompositionFactor"]
