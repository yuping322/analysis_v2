"""
JK2BT 因子集 — 来自 jk2bt-main 研报复现仓库的 Tier S 微观结构价量因子

Implementation:
- team_coin_cond_mom: 球队硬币条件动量因子 (方正多因子四 #81)
- cpv_pv_corr: 高频价量相关性 (华泰 #96, 日线近似)
- cgo_capital_gain_overhang: 真实 CGO 处置效应因子 (广发 #37)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = __import__("logging").getLogger(__name__)


def _rank_series(s: pd.Series) -> pd.Series:
    """时点安全的扩展窗口百分位排名，[0, 1]。

    调用方均按列（单只股票的时间序列）调用此函数，并非跨股票的
    横截面排名（尽管旧文档如此声称）。原实现用 s.rank(pct=True) 对
    整条序列一次性排名，导致 t 日的值依赖 t 之后的数据，属于前视
    偏差（与 qlib_alpha.py 的 rank() 是同一类 bug，见 P0-1）。
    """
    return s.expanding().rank(pct=True)


# ── TeamCoin ───────────────────────────────────────────────────


@FactorRegistry.register(
    "team_coin_cond_mom",
    aliases=["TEAM_COIN", "team_coin"],
)
class TeamCoinCondMomFactor(FactorBase):
    """球队硬币条件动量因子 (Team Coin Conditional Momentum)

    核心思想：将动量分解为日内收益 (close/open) 和隔夜收益 (open/prev_close)，
    利用日内波动率的环境依赖性来切换动量/反转信号。

    公式：
      1. ret_intraday = close / open - 1
      2. vol_intraday_20d = STD(ret_intraday, 20)
      3. market_avg_vol = cross-sectional median of vol_intraday_20d
      4. flag_vol = 1 if vol > market_avg_vol else -1
      5. ret_20d_intra = SMA(ret_intraday, 20)
      6. factor_raw = ret_20d_intra * flag_vol
      7. team_coin_cond_mom = rank(factor_raw)

    高波动环境 → 日内动量延续 (flag=+1)
    低波动环境 → 日内反转 (flag=-1)
    """

    name = "team_coin_cond_mom"
    category = "momentum"
    description = "球队硬币条件动量因子"
    detail = (
        "数据来源：get_stock_daily(close, open)\n"
        "构造/计算方法：\n"
        "1. 日内收益 = close/open - 1\n"
        "2. 20日日内波动率 = STD(intraday_ret, 20)\n"
        "3. 横截面波动率中位数 = median(vol_20d) per date\n"
        "4. flag_vol = 1 if vol > median else -1\n"
        "5. 20日均值日内收益 = SMA(intraday_ret, 20)\n"
        "6. factor = ret_20d * flag_vol\n"
        "7. 最终：rank(factor)\n"
        "高波动环境动量有效，低波动环境反转\n"
    )
    min_history = 30
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        # 单股只算两个组件, flag_vol 的横截面中位数需在 compute_batch 计算
        count = kwargs.get("count", 250)
        fetch_count = max(count + 30, 280)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        if not {"close", "open"}.issubset(df.columns):
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        open_ = df["open"].astype(float)
        intraday_ret = close / open_ - 1

        vol_20d = intraday_ret.rolling(20, min_periods=10).std()
        ret_20d = intraday_ret.rolling(20, min_periods=10).mean()

        # 单股返回 ret_20d 和 vol_20d, 实际合成在 compute_batch 横截面完成
        # 但为兼容某些只调用 compute() 的工具, 这里返回 ret_20d (无 flag 调整)
        if count is not None and len(ret_20d) > count:
            ret_20d = ret_20d.iloc[-count:]
        return ret_20d

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        # 横截面计算: factor_i,t = ret_20d_intra_i,t × flag_vol_i,t
        # flag_vol = +1 if vol_20d_i,t > cross_sectional_median(vol_20d_t) else -1
        from analysis_v2.factors._vectorize import get_or_create_ctx

        ctx = get_or_create_ctx(
            None,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        if ctx is None or ctx.daily is None or ctx.daily.empty:
            # 回退到逐票计算 (无 flag 调整)
            cols: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols[sym] = s
                except Exception as exc:
                    logger.debug("team_coin %s: %s", sym, exc)
                    continue
            if not cols:
                return pd.DataFrame()
            df = pd.DataFrame(cols)
            if start_date:
                df = df.loc[df.index >= pd.Timestamp(start_date)]
            for col in df.columns:
                df[col] = _rank_series(df[col])
            return df

        daily = ctx.daily.copy()
        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

        # 日内收益
        daily["intraday_ret"] = daily["close"] / daily["open"] - 1.0

        # 20d 日内收益均值/标准差
        daily["ret_20d_intra"] = daily.groupby("symbol")["intraday_ret"].transform(
            lambda x: x.rolling(20, min_periods=10).mean()
        )
        daily["vol_20d_intra"] = daily.groupby("symbol")["intraday_ret"].transform(
            lambda x: x.rolling(20, min_periods=10).std()
        )

        # 横截面中位数 (每个日期)
        daily["vol_median"] = daily.groupby("date")["vol_20d_intra"].transform("median")
        # flag_vol: 高波 = +1 (动量延续), 低波 = -1 (反转)
        daily["flag_vol"] = (daily["vol_20d_intra"] > daily["vol_median"]).astype(
            float
        ) * 2 - 1

        # 复合因子
        daily["factor_raw"] = daily["ret_20d_intra"] * daily["flag_vol"]

        if start_date:
            daily = daily[daily["date"] >= pd.Timestamp(start_date)]
        if daily.empty:
            return pd.DataFrame()

        # pivot → wide format
        result = daily.pivot_table(
            index="date", columns="symbol", values="factor_raw", aggfunc="last"
        )
        result.index = pd.to_datetime(result.index)

        # 横截面 rank
        for col in result.columns:
            result[col] = _rank_series(result[col])
        return result


# ── CPV: 价量相关性 ──────────────────────────────────────────


@FactorRegistry.register(
    "cpv_pv_corr",
    aliases=["CPV_PV_CORR", "高频价量相关性"],
)
class CPVPVCorrFactor(FactorBase):
    """CPV 价量相关性因子 (日线近似版)

    公式: factor = -rank(corr(close, volume, 20))

    取低值：价量关系崩坏(低corr) = 信息非效率 = 未来超配
    日线近似版，预期 IC 低于分钟线版本。
    """

    name = "cpv_pv_corr"
    category = "price_volume"
    description = "CPV价量相关性因子 -rank(corr(close,volume,20))"
    detail = (
        "数据来源：get_stock_daily(close, volume)\n"
        "构造/计算方法：\n"
        "1. 20日滚动 corr(close, volume)\n"
        "2. 横截面 rank\n"
        "3. 取负值\n"
        "经济含义：价量背离 -> 信息非效率 -> 未来修复\n"
    )
    min_history = 30
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 30, 280)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        if not {"close", "volume"}.issubset(df.columns):
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        corr = close.rolling(20, min_periods=10).corr(volume)

        if count is not None and len(corr) > count:
            corr = corr.iloc[-count:]
        return corr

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
                logger.debug("cpv %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]

        for col in df.columns:
            df[col] = -_rank_series(df[col])

        return df


# ── Alpha191 子集 ─────────────────────────────────────────────


def _alpha191_006(close: pd.Series, open_: pd.Series, volume: pd.Series) -> pd.Series:
    """alpha191#006: (open - close_5d_mean) / close × -1 × rank(volume)"""
    return (open_ - close.rolling(5).mean()) / close.replace(0, np.nan) * -1


def _alpha191_015(close: pd.Series, high: pd.Series, volume: pd.Series) -> pd.Series:
    """alpha191#015: (high / close - 1) × rank(volume)"""
    return (high / close.replace(0, np.nan) - 1) * _rank_series(volume)


def _alpha191_026(close: pd.Series, volume: pd.Series) -> pd.Series:
    """alpha191#026: (sum_5d(close) - sum_5d(close.shift(1))) × rank(volume_sum_20d) × -1"""
    mom = close.rolling(5).sum() - close.shift(1).rolling(5).sum()
    vol_sum = volume.rolling(20).sum()
    return mom * _rank_series(vol_sum) * -1


@FactorRegistry.register(
    "jk2bt_alpha191_006",
    # 注：不要用 "ALPHA191_006" 作为别名——qlib_alpha.py 已把 "alpha191_006"
    # 注册为其 WorldQuant Alpha191 #6 官方实现的canonical名，公式与本文件
    # 的 _alpha191_006 完全不同。别名查找优先于 canonical 查找（见
    # FactorRegistry.get），加上这个别名会让 get("alpha191_006") 静默拿到
    # 这里的因子而不是 qlib_alpha.py 的实现。
)
class Alpha191_006Factor(FactorBase):
    name = "jk2bt_alpha191_006"
    category = "alpha191"
    description = "Alpha191#006: (open - close_5d_mean) / close × -1 × rank(volume)"
    min_history = 15
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 20, 270)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or not {"close", "open", "volume"}.issubset(df.columns):
            return pd.Series(dtype=float)
        result = _alpha191_006(
            df["close"].astype(float),
            df["open"].astype(float),
            df["volume"].astype(float),
        )
        if count is not None and len(result) > count:
            result = result.iloc[-count:]
        return result


@FactorRegistry.register(
    "jk2bt_alpha191_015",
    # 注：不要用 "ALPHA191_015" 作为别名，理由同上（见 jk2bt_alpha191_006）。
)
class Alpha191_015Factor(FactorBase):
    name = "jk2bt_alpha191_015"
    category = "alpha191"
    description = "Alpha191#015: (high / close - 1) × rank(volume)"
    min_history = 15
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 20, 270)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or not {"close", "high", "volume"}.issubset(df.columns):
            return pd.Series(dtype=float)
        result = _alpha191_015(
            df["close"].astype(float),
            df["high"].astype(float),
            df["volume"].astype(float),
        )
        if count is not None and len(result) > count:
            result = result.iloc[-count:]
        return result


@FactorRegistry.register(
    "jk2bt_alpha191_026",
    # 注：不要用 "ALPHA191_026" 作为别名，理由同上（见 jk2bt_alpha191_006）。
)
class Alpha191_026Factor(FactorBase):
    name = "jk2bt_alpha191_026"
    category = "alpha191"
    description = (
        "Alpha191#026: (sum5_close - sum5_close_shift1) × rank(vol_sum20) × -1"
    )
    min_history = 30
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 30, 280)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or not {"close", "volume", "amount"}.issubset(df.columns):
            return pd.Series(dtype=float)
        result = _alpha191_026(
            df["close"].astype(float),
            df["volume"].astype(float),
        )
        if count is not None and len(result) > count:
            result = result.iloc[-count:]
        return result


# ── CGO: 资本利得突出量 ───────────────────────────────────────


@FactorRegistry.register(
    "cgo_capital_gain_overhang",
    aliases=["cgo", "CGO", "cgo_real", "CGO_REAL", "处置效应"],
)
class CGOCapitalGainOverhangFactor(FactorBase):
    """CGO (Capital Gain Overhang) — 真实版 (100d turnover 加权)

    反转方向: weight=-1.0 (低 CGO 利好)

    真实 CGO 公式:
        w_i = (turnover_i/100) * Π_{j>i}(1 - turnover_j/100)
        cost_price = Σ(avg_price_i × w_i) / Σ w_i
        CGO = close / cost_price - 1

    fallback: 缺 turnover_rate → close/SMA(close,20)-1
    """

    name = "cgo_capital_gain_overhang"
    category = "behavioral"
    description = "CGO真实版 (100d turnover 加权); 缺数据则退至 SMA20 简化版"
    detail = (
        "数据来源：get_stock_daily(close, amount, volume, turnover_rate)\n"
        "构造/计算方法：\n"
        "1. avg_price = amount / volume (每日均价)\n"
        "2. w_i = (turnover_i/100) × Π_{j>i}(1 - turnover_j/100)\n"
        "3. weight 归一化\n"
        "4. cost_price = Σ(avg_i × w_i)\n"
        "5. CGO = close / cost_price - 1\n"
        "经济含义: 真实交易加权成本。低/负 CGO → 投资者被套 → 卖出压力小 → 未来涨幅大。\n"
        "符号处理: 使用时建议 weight=-1.0 (低 CGO 利好)\n"
        "缺失处理: turnover_rate 缺失则 fallback 至 close/SMA(20)-1\n"
        "面板计算: compute_batch() 调用真实版面板实现。\n"
    )
    min_history = 100
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        # 优先: 真实 CGO 单点
        try:
            real = self._compute_real(symbol, end_date=end_date, **kwargs)
            if not real.empty:
                return real
        except Exception as exc:
            logger.debug("cgo_real %s: %s", symbol, exc)

        # fallback: SMA20 简化版时间序列
        count = kwargs.get("count", 250)
        fetch_count = max(count + 30, 280)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df["close"].astype(float)
        sma_20 = close.rolling(20, min_periods=10).mean()
        cgo = close / sma_20 - 1
        if count is not None and len(cgo) > count:
            cgo = cgo.iloc[-count:]
        return cgo

    def _compute_real(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        """真实 CGO 单股时间序列 (逐日滚 100d)。"""
        count = kwargs.get("count", 250)
        window = 100
        fetch_count = max(count + window + 50, 260)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        required = {"close", "amount", "volume", "turnover_rate"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        close = df["close"].astype(float).values
        amount = df["amount"].astype(float).values
        volume = df["volume"].astype(float).values
        turnover = df["turnover_rate"].astype(float).values
        dates = df["date"].values if "date" in df.columns else df.index.values
        n = len(close)

        avg_price = np.where(volume > 0, amount / volume, np.nan)
        cgo_series = np.full(n, np.nan)

        for t in range(window - 1, n):
            sub_turnover = turnover[t - window + 1 : t + 1] / 100.0
            sub_avg = avg_price[t - window + 1 : t + 1]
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

        result = pd.Series(cgo_series, index=pd.to_datetime(dates), name=symbol)
        if count is not None and len(result) > count:
            result = result.iloc[-count:]
        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        # 面板版：逐票调用 _compute_real 时间序列, 拼 wide
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self._compute_real(sym, end_date=end_date, **kwargs)
                if not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("cgo_panel %s: %s", sym, exc)
                continue
        if not cols:
            # 最终 fallback 仍为空 -> 简化版逐票
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols[sym] = s
                except Exception as exc:
                    logger.debug("cgo_fallback %s: %s", sym, exc)
                    continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


__all__ = [
    "Alpha191_006Factor",
    "Alpha191_015Factor",
    "Alpha191_026Factor",
    "CGOCapitalGainOverhangFactor",
    "CPVPVCorrFactor",
    "TeamCoinCondMomFactor",
]
