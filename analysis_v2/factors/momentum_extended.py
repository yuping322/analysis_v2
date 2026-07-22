"""动量精细化因子 — 残差动量 / 信息离散度

覆盖 docs/factors/economic_completeness_audit.md 的动量 P1 缺口。均为日频价格
（+市场指数）即可构建，无需新数据。

因子:
    - residual_momentum_12_1: 残差动量（Blitz-Huij-Martens 2011，单因子市场模型版）
    - info_discreteness_12_1: 信息离散度（Da-Gurun-Warachka 2014）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

_BENCHMARK = "000300.SH"
_SKIP = 21  # 跳过最近约1个月，避免短期反转污染
_FORM = 231  # 形成期约11个月（12-1）


@FactorRegistry.register(
    "residual_momentum_12_1",
    aliases=["RESIDUAL_MOMENTUM_12_1", "残差动量", "residual_momentum"],
)
class ResidualMomentum121Factor(FactorBase):
    """残差动量（Blitz-Huij-Martens 2011）— 市场模型残差的12-1动量，标准化。"""

    name = "residual_momentum_12_1"
    category = "momentum"
    description = "残差动量（Blitz 2011，单因子市场模型残差12-1动量，按残差波动标准化）"
    min_history = 300
    detail = (
        "数据来源：get_stock_daily(close)，get_index_daily(000300.SH close)\n"
        "构造/计算方法（Blitz-Huij-Martens 2011 的单因子简化版）：\n"
        "1. 用250日滚动 Cov/Var 估计市场beta，残差 ε_t = r_i,t - β_t·r_m,t\n"
        "2. 在形成期（跳过最近21日、往前231日≈12-1个月）对ε求和，\n"
        "   再除以同窗口残差标准差×√窗口长度做标准化\n"
        "经济含义：剔除市场系统性暴露后的纯个股动量。相比原始动量，残差动量在"
        "风格轮动/市场反转期更稳健（不含被动的市场beta暴露）\n"
        "注：系统 gs_ivol 的FF3残差为截面多因子版；此处用单因子市场模型以保持"
        "个股级可算、无需SMB/HML面板\n"
        "缺失处理：历史不足或残差波动为0时返回NaN；截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        need = (count + self.min_history if count else self.min_history) + WARMUP_MARGIN
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        idx_df = self.data_source.get_index_daily(
            _BENCHMARK, end_date=end_date, count=need
        )
        if idx_df.empty or "close" not in idx_df.columns:
            return pd.Series(dtype=float)

        r_i = df["close"].astype(float).pct_change(fill_method=None)
        r_m = idx_df["close"].astype(float).pct_change(fill_method=None)
        common = r_i.index.intersection(r_m.index)
        if len(common) < self.min_history:
            return pd.Series(dtype=float)
        r_i, r_m = r_i.loc[common], r_m.loc[common]

        cov = (r_i * r_m).rolling(250).mean() - (
            r_i.rolling(250).mean() * r_m.rolling(250).mean()
        )
        var_m = r_m.rolling(250).var()
        beta = safe_divide(cov, var_m)
        resid = r_i - beta * r_m

        cum = resid.rolling(_FORM).sum().shift(_SKIP)
        sd = resid.rolling(_FORM).std().shift(_SKIP) * np.sqrt(_FORM)
        result = safe_divide(cum, sd)
        return _trim_result(result, count)


@FactorRegistry.register(
    "info_discreteness_12_1",
    aliases=["INFO_DISCRETENESS_12_1", "信息离散度", "info_discreteness"],
)
class InfoDiscreteness121Factor(FactorBase):
    """信息离散度（Da-Gurun-Warachka 2014）— 动量的"连续/离散"信息形态。"""

    name = "info_discreteness_12_1"
    category = "momentum"
    description = "信息离散度（Da-Gurun-Warachka 2014）= sign(过去收益)×(%负日-%正日)"
    min_history = 260
    detail = (
        "数据来源：get_stock_daily(close)\n"
        "构造/计算方法（Da-Gurun-Warachka 2014, Frog-in-the-Pan）：\n"
        "在形成期（跳过最近21日、往前231日）内：\n"
        "PRET = 该期累计收益；%pos/%neg = 上涨/下跌交易日占比；\n"
        "ID = sign(PRET) × (%neg - %pos)\n"
        "经济含义：ID<0（连续型信息，每日小步慢涨）的动量比 ID>0（离散型信息，"
        "少数大跳）的动量更持续——投资者对连续信息反应不足更明显。ID 用于"
        "区分/增强动量的持续性，通常与动量联用（低ID动量更强）\n"
        "缺失处理：历史不足时返回NaN；截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        need = (count + self.min_history if count else self.min_history) + WARMUP_MARGIN
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        ret = df["close"].astype(float).pct_change(fill_method=None)
        pos = (ret > 0).astype(float)
        neg = (ret < 0).astype(float)
        valid = ret.notna().astype(float)

        pct_pos = safe_divide(
            pos.rolling(_FORM).sum().shift(_SKIP),
            valid.rolling(_FORM).sum().shift(_SKIP),
        )
        pct_neg = safe_divide(
            neg.rolling(_FORM).sum().shift(_SKIP),
            valid.rolling(_FORM).sum().shift(_SKIP),
        )
        # 累计收益（形成期）：用对数收益求和近似
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ret = np.log1p(ret)
        pret = log_ret.rolling(_FORM).sum().shift(_SKIP)

        result = np.sign(pret) * (pct_neg - pct_pos)
        return _trim_result(result, count)
