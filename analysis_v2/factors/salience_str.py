"""
凸显理论 (Salience Theory) STR 因子

基于行为金融学中 Barberis, Shleifer & Wurgler (2016) 的凸显理论,
以及 Cosemans & Frehen (2021) 的 Salience Theory Ratio (STR) 构造方法。

核心逻辑:
  Step 1: sigma(r_i,d) = |r_i,d - r_m,d| / (|r_i,d| + |r_m,d| + 0.1)
          r_i,d = stock i return, r_m,d = market average return (截面等权平均)
  Step 2: rank sigma descending over N-day window → omega weights
          omega_k = delta^k / sum(delta^k / N), delta=0.7
  Step 3: STR = RollingCov(omega, returns) over N days
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from analysis_v2.core.config import WARMUP_MARGIN
from analysis_v2.factors.base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


# ── 核心计算函数 ──────────────────────────────────────────────────────


def calc_sigma(pct_chg: pd.DataFrame) -> pd.DataFrame:
    """计算每日每只股票的凸显度 sigma。

    sigma(r_i,d) = |r_i,d - r_m,d| / (|r_i,d| + |r_m,d| + 0.1)

    Args:
        pct_chg: (N, M) DataFrame, index=date, columns=symbol, values=pct_chg

    Returns:
        同形状 sigma DataFrame
    """
    bench: pd.Series = pct_chg.mean(axis=1)
    a: pd.DataFrame = pct_chg.sub(bench, axis=0).abs()
    b: pd.DataFrame = pct_chg.abs().add(bench.abs(), axis=0) + 0.1
    return a.div(b)


def calc_weight(sigma: pd.DataFrame, delta: float = 0.7) -> pd.DataFrame:
    """根据凸显度排序计算权重 omega。

    omega_k = delta^k / mean(delta^k)

    Args:
        sigma: sigma DataFrame (date × symbol)
        delta: salience distortion parameter (default 0.7)

    Returns:
        同形状 omega DataFrame
    """
    rank: pd.DataFrame = sigma.rank(axis=1, ascending=False)
    powers: pd.DataFrame = rank.apply(lambda x: np.power(delta, x), axis=1)
    bias: pd.Series = powers.mean(axis=1)
    return powers.div(bias, axis=0)


def compute_str_panel(
    pct_chg: pd.DataFrame, window: int = 20, delta: float = 0.7
) -> pd.DataFrame:
    """计算 STR 因子面板。

    STR = RollingCov(omega, returns)  over `window` days

    Args:
        pct_chg: (N, M) DataFrame, index=date, columns=symbol, values=pct_chg
        window: rolling window (default 20)
        delta: salience distortion parameter (default 0.7)

    Returns:
        同形状 STR DataFrame
    """
    w: pd.DataFrame = calc_sigma(pct_chg).pipe(calc_weight, delta=delta)
    str_df: pd.DataFrame = w.rolling(window).cov(pct_chg)
    return str_df


# ── 因子类 ────────────────────────────────────────────────────────────


class SalienceSTRFactorBase(FactorBase):
    """STR 因子基类 — 3步: sigma → weights → rolling covariance"""

    name = "salience_str"
    category = "salience"
    description = "凸显理论STR因子 — 基于行为金融学的显著性加权收益协方差"
    detail = (
        "数据来源：日频 close（前复权），截面等权市场平均收益\n"
        "构造/计算方法：1. sigma=|r_i - r_m|/(|r_i|+|r_m|+0.1) "
        "2. rank→omega=delta^k/mean(delta^k), delta=0.7 "
        "3. STR = RollingCov(omega, returns) over N days\n"
        "经济含义：度量股票收益相对全市场凸显程度对投资者决策的扭曲；"
        "STR>0 表示正收益更凸显（过度买入风险），"
        "STR<0 表示负收益更凸显（恐慌卖出），"
        "两者均预示未来收益反转\n"
        "缺失处理：交易日不足 window×2 返回空序列\n"
        "使用场景/局限：需全截面数据计算市场平均，CLI command / PanelFactorBase 模式更高效"
    )
    cross_sectional: bool = True
    phase: int = 1
    min_history: int = 40

    # 子类覆写此窗口
    _window: int = 20

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """批量计算 — 全截面读取后一次性向量化计算。"""
        count = kwargs.get("count", 250)
        fetch_count = max(count + WARMUP_MARGIN, 250)

        ds = self.data_source
        n_est = 0
        min_length = self._window * 2
        valid_symbols = []

        for sym in symbols:
            df_sym = ds.get_stock_daily(
                sym, end_date=end_date, count=fetch_count, adjust="qfq"
            )
            if df_sym is None or df_sym.empty:
                continue
            n_rows = len(df_sym)
            if n_rows >= min_length:
                valid_symbols.append(sym)
                n_est = max(n_est, n_rows)
        if not valid_symbols:
            return pd.DataFrame()

        pct_chg = pd.DataFrame(
            {sym: pd.Series(dtype=float) for sym in valid_symbols},
            index=pd.DatetimeIndex([], name="date"),
        )
        closes = {}
        base_date = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()

        for sym in valid_symbols:
            df = ds.get_stock_daily(sym, end_date=end_date, count=n_est, adjust="qfq")
            if df is None or df.empty:
                continue
            closes[sym] = df["close"].rename(sym)
        if not closes:
            return pd.DataFrame()

        panel = pd.concat(closes.values(), axis=1)
        panel = panel.sort_index()
        pct_chg = panel.pct_change()

        available = pct_chg.dropna(how="all", thresh=2).index.tolist()
        if not available:
            return pd.DataFrame()
        pct_chg = pct_chg.loc[available[0] :]

        str_df = compute_str_panel(pct_chg, window=self._window)

        base_ts = pd.Timestamp(end_date) if end_date else str_df.index[-1]
        return str_df.loc[:base_ts].iloc[-count:]

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """单只接口：走 compute_batch 取全截面再抽 column。"""
        count = kwargs.get("count", 250)
        result = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if result.empty or symbol not in result.columns:
            return pd.Series(dtype=float)
        return result[symbol]


@FactorRegistry.register("salience_str", aliases=["STR"])
class SalienceSTRFactor(SalienceSTRFactorBase):
    name = "salience_str"
    category = "salience"
    description = "凸显理论STR因子 (20日) — 显著性加权收益协方差"
    _window = 20
    min_history = 40


@FactorRegistry.register("salience_str_5d")
class SalienceSTR5dFactor(SalienceSTRFactorBase):
    name = "salience_str_5d"
    category = "salience"
    description = "凸显理论STR因子 (5日窗口)"
    _window = 5
    min_history = 20


@FactorRegistry.register("salience_str_20d")
class SalienceSTR20dFactor(SalienceSTRFactorBase):
    name = "salience_str_20d"
    category = "salience"
    description = "凸显理论STR因子 (20日窗口)"
    _window = 20
    min_history = 40
