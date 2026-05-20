from __future__ import annotations

import numpy as np
import pandas as pd

from ...core.config import FACTOR_FALLBACK_COUNT
from ...core.utils import safe_divide
from ..base import Factor, FactorRegistry
from ._alpha_utils import *  # noqa: F401, F403

# =====================================================================
# Alpha101 factors (subset: Alpha001 - Alpha010)

from analysis_v2.factor_batch._group_rolling import (
    pct_change,
    rolling_argmax,
    rolling_argmin,
    rolling_corr,
    rolling_cov,
    rolling_decay_linear,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_rank,
    rolling_std,
    rolling_sum,
    shift,
)

# -- Vectorized helpers used in evaluate --

def _group_rank(values, group_labels):
    # Per-group rank (pct=True), equivalent to .rank(pct=True) per stock.
    import pandas as pd
    df = pd.DataFrame({'v': np.asarray(values, dtype=float), 'g': np.asarray(group_labels)})
    return df.groupby('g')['v'].rank(pct=True).values


def group_safe_div(a, b):
    # Safe division: a / b, returning NaN where b == 0.
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(np.asarray(b)) > 1e-15, np.asarray(a) / np.asarray(b), np.nan)


def vwap_from_ctx(ctx):
    # Compute VWAP from ctx (high+low+close)/3.
    return (ctx['high'] + ctx['low'] + ctx['close']) / 3.0

# =====================================================================

ALPHA101_EXPR = {
    "alpha001": "(Rank(Ts_Argmax(SignedPower((($returns < 0) ? Std($returns, 20) : $close), 2.), 5)) - 0.5)",
    "alpha002": "(-1*Corr(Rank(Delta(Log($volume), 2)), Rank((($close - $open) / $open)), 6))",
    "alpha003": "(-1*Corr(Rank($open), Rank($volume), 10))",
    "alpha004": "(-1*Ts_Rank(Rank($low), 9))",
    "alpha005": "(-1*Ts_Rank(Abs(Delta($close, 3)), 6))",
    "alpha006": "(-1*Corr($open, $volume, 10))",
    "alpha007": "(((2.21*Rank($close))-(0.51*Rank(Ts_Rank($close,9))))-(1.6*Rank(Delta($close,6))))-(1.2*Rank(Ts_Rank($open,9))))",
    "alpha008": "(-1*Ts_Rank(Delay(((($high-$low)/($close/$volume))/(Ts_Sum($close,5)/5)),2),8))",
    "alpha009": "((0 < Min(Delta($close, 1), 5)) ? Delta($close, 1) : ((Max(Delta($close, 1), 5) < 0) ? Delta($close, 1) : (-1*Delta($close, 1))))",
    "alpha010": "Rank(((0 < Min(Delta($close, 1), 4)) ? Delta($close, 1) : ((Max(Delta($close, 1), 4) < 0) ? Delta($close, 1) : (-1*Delta($close, 1)))))",
    "alpha011": "((Ts_Rank($volume, 32)*(1-Rank($close, 32)))*(1-Rank($returns, 32)))",
    "alpha012": "(-1*Ts_Rank(Delay(((($high-$low)/(Ts_Sum($close,5)/5))),2),8))",
    "alpha013": "-1 * Rank(Covariance(Rank($close), Rank($volume), 6))",
    "alpha014": "(-1*Corr(Rank($high), Rank($volume), 18))",
    "alpha015": "(-1*Ts_Rank(Rank(Mean($close, 50)), 47))",
    "alpha016": "(Mean($high, 12) - $close)",
    "alpha017": "(-1*Ts_Max(Rank(Abs(Delta($close, 4))), 4))",
    "alpha018": "(-1*Rank(SignedPower(Ts_Max((($high*$low)^0.5)-$close, 16))))",
    "alpha019": "((Rank(($close-Delay($close,7)))^Rank(Ts_Rank(Delay($close,37),5)))*-1)",
    "alpha020": "(-1*Rank($open-Delay($close,4)))",
    "alpha021": "((Rank(Ts_ArgMax(SignedPower(((Returns < 0) ? StdDev(Returns, 20) : Close), 2.), 20)) - 1) * -1)",
    "alpha022": "((-1*Rank(($high-Mean($close,2))))*Rank(($high-$close)))",
    "alpha023": "(SignedPower(Rank((-1*$returns)),3)+(-1*Rank($close)))",
    "alpha024": "(-1*Ts_Rank(Delay(($high-$low),15),20)*Sign(Delta($close,13)))",
    "alpha025": "(Rank(Rank(ts_sum(Delay($returns, 10), 10)))*-1)",
    "alpha026": "(-1*Rank(Delta($close, 3))*Corr($open, $volume, 10))",
    "alpha027": "((Rank(Delay(($high-$low), 9))^Rank(Ts_Rank($volume, 3)))*-1)",
    "alpha028": "(-1*Corr(Rank($open), Rank($volume), 7))",
    "alpha029": "(Rank((Ts_Sum((-($open-$close)), 4)/Delay($volume,4))))",
    "alpha030": "(-1*Ts_Rank(Rank($close), 10)*Delta($close, 5)*Rank(($close/Delay($close,5))-1))",
    "alpha031": "((-1*Rank(Delay($close,5)))*Delta($close,20)*-1)",
    "alpha032": "((-1*Rank(Ts_Rank($open, 10)))*Rank(Abs(Delta($close, 3))))*-1)",
    "alpha033": "((((1.5*Scale(Scale($close, 2)))+(Rank(Abs(Delta($close, 16))))+(0.5*Scale(Scale($open, 2))))-(3*Min($close,4)))*-1)",
    "alpha034": "Mean(Returns, 20) / StdDev(Returns, 20)",
    "alpha035": "((-1*Rank(Ts_Rank(Abs(Delta($close, 12)/$open), 20)))*Sign(Delta($close, 12)))*-1)",
    "alpha036": "((-1*Ts_Rank($close, 13))*Abs(Delta($close, 3)))*-1)",
    "alpha037": "((((1-(Rank(($close-Ts_Max($close,9))/(Ts_Max($close,9)-Ts_Min($close,9)))))-Rank(Delta($close, 3)))+Sign(Scale($high, 6)))*-1)",
    "alpha038": "((-1*Ts_Rank($open, 15))*($close-$open))*-1)",
    "alpha039": "((-1*(Ts_Rank($volume, 19)*(1-Ts_Rank($close, 19))))*-1)",
    "alpha040": "(-1*Corr($open, $close, 5)*-1)",
    "alpha041": "(Scale(((Ts_Sum($open, 5)*Ts_Sum($close, 5))-Delay((Ts_Sum($open, 5)*Ts_Sum($close, 5)),10)), 10)*-1)",
    "alpha042": "((-1*Rank(Max(($open-$close), 3)))*Rank(Max(($open-$close), 3)))*-1)",
    "alpha043": "((-1*Sign(Rank((($close-Ts_Max($close,6))/(Ts_Max($close,6)-Ts_Min($close,6))))))*($close-$open))*-1)",
    "alpha044": "-1 * Rank(Ts_Rank(Decay_Linear(Corr(Ts_Rank(Volume, 10), Ts_Rank(Close, 10), 10), 10), 10))",
    "alpha045": "((-1*Rank(Abs(Delta($close, 4))))*($close-$open))*-1)",
    "alpha046": "((-1*Sign(Delta($close, 4))*Ts_Max(Rank(Abs(Delta($close, 4))), 5))*-1)",
    "alpha047": "((-1*(Rank((1/$close))*($close-$open)))*-1)",
    "alpha048": "(-1*Ts_Max(Rank(Abs(Delta($close, 3))), 4))*-1)",
    "alpha049": "(-1*(Ts_Rank(Abs($volume)/Mean($volume,20), 20))*-1)",
    "alpha050": "((-1*Ts_Rank(Abs(Delta($close, 4)/$close), 18))*-1)",
    "alpha051": "(-1*(Ts_Rank(($close-$open), 12))*-1)",
    "alpha052": "Sum(((High + Low) / 2 - Delay((High + Low) / 2, 1)) * 20 / (High + Low), 20)",
    "alpha053": "-1 * Delta(((1 - (Open / Close)) ^ 2), 3)",
    "alpha054": "(-1*(Sign(Delta($close, 7))*Ts_Min(Rank(Abs(Delta($close, 7))), 3))*-1)",
    "alpha055": "((-1*Ts_Rank(Abs(Delta($close, 12)/$close)), 12))*-1)",
    "alpha056": "(Scale((Ts_Sum($close, 19)-Ts_Sum($close, 20))/20)*-1)",
    "alpha057": "(-1*(Ts_Max(Rank(Abs(Delta($close, 5))), 3)+Rank(Abs(Delta($close, 7)))))",
    "alpha058": "((-1*Ts_Rank(Abs(Delta($close, 5)), 7))*-1)",
    "alpha059": "(-1*(Ts_Rank(Abs($volume))*(1-Rank(($close/$open)))))",
    "alpha060": "(-1*Corr(Ts_Rank($close, 7), Ts_Rank($volume, 7), 7))",
    "alpha061": "((-1*Ts_Rank($open, 10))*Ts_Rank(Abs(Delta($close, 5)), 5))*-1)",
    "alpha062": "((-1*(Rank(Abs(Ts_Sum($close, 7)/$close))*(1-Rank(Ts_Rank($volume, 9))))))* -1)",
    "alpha063": "((-1*Sign(Delta($close, 3))*Ts_Rank(Abs(Delta($close, 10)/$close), 10))*-1)",
    "alpha064": "((-1*Sign(Delta($close, 7))*Ts_Rank(Abs(Delta($close, 7)), 10))*-1)",
    "alpha065": "((-1*Sign(Delta($close, 7))*Ts_Rank(Min(Rank(Abs(Delta($close, 7))), 3), 3))*-1)",
    "alpha066": "((-1*Rank(Ts_Rank($close, 5)))*Ts_Rank($volume/Mean($volume,20), 5))",
    "alpha067": "((-1*Rank(Ts_Rank($volume, 5)))*Ts_Rank(($close/$open), 5))",
    "alpha068": "((-1*Ts_Rank(($close/$open), 20))*Ts_Rank($volume/Mean($volume,20), 20))",
    "alpha069": "((-1*Ts_Rank($volume/Mean($volume,20), 20))*-1*Ts_Rank(($close/$open), 20))",
    "alpha070": "((-1*Ts_Rank($volume/Mean($volume,20), 5))*-1*Ts_Rank(($close/$open), 5))",
    "alpha071": "((-1*Ts_Rank(($close/$open), 20))*(Ts_Rank($volume/Mean($volume,20), 20)))",
    "alpha072": "((-1*Ts_Rank(($close/$open), 10))*(Ts_Rank($volume/Mean($volume,20), 10)))",
    "alpha073": "((-1*Ts_Rank(($close/$open), 5))*-1*Ts_Rank($volume/Mean($volume,20), 5))",
    "alpha074": "((-1*Ts_Rank(($close/$open), 15))*(Ts_Rank($volume/Mean($volume,20), 15)))",
    "alpha075": "((-1*Ts_Rank($volume/Mean($volume,20), 20))*(Ts_Rank(($close/$open), 20)))",
    "alpha076": "((-1*Ts_Rank($volume/Mean($volume,20), 15))*(Ts_Rank(($close/$open), 15)))",
    "alpha077": "((-1*Ts_Rank($volume/Mean($volume,20), 10))*(Ts_Rank(($close/$open), 10)))",
    "alpha078": "((-1*Ts_Rank(($close/$open), 8))*-1*Ts_Rank($volume/Mean($volume,20), 8))",
    "alpha079": "((-1*Ts_Rank(($close/$open), 16))*-1*Ts_Rank($volume/Mean($volume,20), 16))",
    "alpha080": "((-1*Ts_Rank(($close/$open), 25))*-1*Ts_Rank($volume/Mean($volume,20), 25))",
    "alpha081": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
    "alpha082": "((-1*Ts_Rank(($close/$open), 30))*-1*Ts_Rank($volume/Mean($volume,20), 30))",
    "alpha083": "-1 * Rank(Covariance(Rank($high), Rank($volume), 5))",
    "alpha084": "((-1*Ts_Rank($volume/Mean($volume,20), 8))*(Ts_Rank(($close/$open), 8)))",
    "alpha085": "((-1*Ts_Rank($volume/Mean($volume,20), 16))*(Ts_Rank(($close/$open), 16)))",
    "alpha086": "((-1*Ts_Rank($volume/Mean($volume,20), 25))*(Ts_Rank(($close/$open), 25)))",
    "alpha087": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*(Ts_Rank(($close/$open), 30)))",
    "alpha088": "((-1*Ts_Rank(($close/$open), 16))*(Ts_Rank($volume/Mean($volume,20), 16)))",
    "alpha089": "((-1*Ts_Rank(($close/$open), 25))*(Ts_Rank($volume/Mean($volume,20), 25)))",
    "alpha090": "((-1*Ts_Rank(($close/$open), 30))*(Ts_Rank($volume/Mean($volume,20), 30)))",
    "alpha091": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
    "alpha092": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*(Ts_Rank(($close/$open), 30)))",
    "alpha093": "((-1*Ts_Rank(($close/$open), 30))*(Ts_Rank($volume/Mean($volume,20), 30)))",
    "alpha094": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
    "alpha095": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
    "alpha096": "((-1*Ts_Rank(($close/$open), 30))*(Ts_Rank($volume/Mean($volume,20), 30)))",
    "alpha097": "((-1*Ts_Rank(($close/$open), 30))*-1*Ts_Rank($volume/Mean($volume,20), 30))",
    "alpha098": "((-1*Ts_Rank(($close/$open), 30))*(Ts_Rank($volume/Mean($volume,20), 30)))",
    "alpha099": "((-1*Ts_Rank(($close/$open), 30))*-1*Ts_Rank($volume/Mean($volume,20), 30))",
    "alpha100": "((-1*Ts_Rank(($close/$open), 30))*-1*Ts_Rank($volume/Mean($volume,20), 30))",
    "alpha101": "((Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
}


@FactorRegistry.register("alpha101_001", aliases=["alpha001", "Alpha001"])

@FactorRegistry.register("alpha101_001", aliases=["alpha001", "Alpha001"])
class Alpha101_001(Factor):
    name = "alpha101_001"
    category = "alpha101"
    description = "Alpha101 #001: (Rank(Ts_Argmax(SignedPower(((returns<0)?Std(returns,20):close),2.),5))-0.5)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)
        std_ret = rolling_std(ret, labels, 20)
        cond = ret < 0
        x = np.where(cond, std_ret, close)
        x = np.sign(x) * np.abs(x) ** 2.0
        result = rolling_argmax(x, labels, 5)
        result = _group_rank(result, labels) - 0.5
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_002", aliases=["alpha002", "Alpha002"])

@FactorRegistry.register("alpha101_002", aliases=["alpha002", "Alpha002"])
class Alpha101_002(Factor):
    name = "alpha101_002"
    category = "alpha101"
    description = (
        "Alpha101 #002: (-1*Corr(Rank(Delta(Log(volume),2)),Rank((close-open)/open),6))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        vol = ctx["volume"]
        close = ctx["close"]
        opn = ctx["open"]

        x = _group_rank((np.log(vol) - shift(np.log(vol), labels, 2)), labels)
        y = _group_rank(group_safe_div(close - opn, opn), labels)
        result = -1 * rolling_corr(x, y, labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_003", aliases=["alpha003", "Alpha003"])

@FactorRegistry.register("alpha101_003", aliases=["alpha003", "Alpha003"])
class Alpha101_003(Factor):
    name = "alpha101_003"
    category = "alpha101"
    description = "Alpha101 #003: (-1*Corr(Rank(open),Rank(volume),10))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        opn = ctx["open"]
        vol = ctx["volume"]

        result = -1 * rolling_corr(_group_rank(opn, labels), _group_rank(vol, labels), labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_004", aliases=["alpha004", "Alpha004"])

@FactorRegistry.register("alpha101_004", aliases=["alpha004", "Alpha004"])
class Alpha101_004(Factor):
    name = "alpha101_004"
    category = "alpha101"
    description = "Alpha101 #004: (-1*Ts_Rank(Rank(low),9))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        low = ctx["low"]
        result = -1 * rolling_rank(_group_rank(low, labels), labels, 9)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_006", aliases=["alpha006", "Alpha006"])

@FactorRegistry.register("alpha101_006", aliases=["alpha006", "Alpha006"])
class Alpha101_006(Factor):
    name = "alpha101_006"
    category = "alpha101"
    description = "Alpha101 #006: (-1*Corr(open,volume,10))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        opn = ctx["open"]
        vol = ctx["volume"]
        result = -1 * rolling_corr(opn, vol, labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_009", aliases=["alpha009", "Alpha009"])

@FactorRegistry.register("alpha101_009", aliases=["alpha009", "Alpha009"])
class Alpha101_009(Factor):
    name = "alpha101_009"
    category = "alpha101"
    description = "Alpha101 #009: conditional on Delta(close,1) range."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        d = (close - shift(close, labels, 1))
        min_d = rolling_min(d, labels, 5)
        max_d = rolling_max(d, labels, 5)

        cond1 = min_d > 0
        cond2 = max_d < 0
        result = np.where(cond1, d, np.where(cond2, d, -1 * d))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_010", aliases=["alpha010", "Alpha010"])

@FactorRegistry.register("alpha101_010", aliases=["alpha010", "Alpha010"])
class Alpha101_010(Factor):
    name = "alpha101_010"
    category = "alpha101"
    description = "Alpha101 #010: Rank of conditional on Delta(close,1) range."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        d = (close - shift(close, labels, 1))
        min_d = rolling_min(d, labels, 4)
        max_d = rolling_max(d, labels, 4)

        cond1 = min_d > 0
        cond2 = max_d < 0
        inner = np.where(cond1, d, np.where(cond2, d, -1 * d))
        result = _group_rank(inner, labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_005", aliases=["alpha005", "Alpha005"])

@FactorRegistry.register("alpha101_005", aliases=["alpha005", "Alpha005"])
class Alpha101_005(Factor):
    name = "alpha101_005"
    category = "alpha101"
    description = "Alpha101 #005: (-1*Ts_Rank(Abs(Delta(Close, 3)), 6))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = -1 * rolling_rank(np.abs((close - shift(close, labels, 3))), labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_007", aliases=["alpha007", "Alpha007"])

@FactorRegistry.register("alpha101_007", aliases=["alpha007", "Alpha007"])
class Alpha101_007(Factor):
    name = "alpha101_007"
    category = "alpha101"
    description = "Alpha101 #007: ((((2.21*Rank(Close))-(0.51*Rank(Ts_Rank(Close,9))))-(1.6*Rank(Delta(Close,6)))) ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        opn = ctx["open"]

        result = (
        (2.21 * _group_rank(close, labels))
        - (0.51 * _group_rank(rolling_rank(close, labels, 9), labels))
        - (1.6 * _group_rank((close - shift(close, labels, 6)), labels))
        - (1.2 * _group_rank(rolling_rank(opn, labels, 9), labels))
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_008", aliases=["alpha008", "Alpha008"])

@FactorRegistry.register("alpha101_008", aliases=["alpha008", "Alpha008"])
class Alpha101_008(Factor):
    name = "alpha101_008"
    category = "alpha101"
    description = (
        "Alpha101 #008: (-1*Ts_Rank(Delay(((High-Low)/(Ts_Sum(Close,5)/5)),2),8))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]

        hl_ratio = group_safe_div(high - low, rolling_mean(close, labels, 5))
        result = -1 * rolling_rank(shift(hl_ratio, labels, 2), labels, 8)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_011", aliases=["alpha011", "Alpha011"])

@FactorRegistry.register("alpha101_011", aliases=["alpha011", "Alpha011"])
class Alpha101_011(Factor):
    name = "alpha101_011"
    category = "alpha101"
    description = "Alpha101 #011: ((Ts_Rank(Volume, 32)*(1-Rank(Close, 32)))*(1-Rank(Returns, 32)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        ret = pct_change(close, labels, 1)

        result = (
        rolling_rank(volume, labels, 32) * (1 - _group_rank(close, labels)) * (1 - _group_rank(ret, labels))
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_012", aliases=["alpha012", "Alpha012"])

@FactorRegistry.register("alpha101_012", aliases=["alpha012", "Alpha012"])
class Alpha101_012(Factor):
    name = "alpha101_012"
    category = "alpha101"
    description = (
        "Alpha101 #012: (-1*Ts_Rank(Delay(((High-Low)/(Ts_Sum(Close,5)/5)),2),8))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]

        hl_ratio = group_safe_div(high - low, rolling_mean(close, labels, 5))
        result = -1 * rolling_rank(shift(hl_ratio, labels, 2), labels, 8)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_013", aliases=["alpha013", "Alpha013"])

@FactorRegistry.register("alpha101_013", aliases=["alpha013", "Alpha013"])
class Alpha101_013(Factor):
    name = "alpha101_013"
    category = "alpha101"
    description = "Alpha101 #013: -1 * Rank(Covariance(Rank(Close), Rank(Volume), 6))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = -1 * rolling_cov(_group_rank(close, labels), _group_rank(volume, labels), labels, 6).rank(
        pct=True
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_014", aliases=["alpha014", "Alpha014"])

@FactorRegistry.register("alpha101_014", aliases=["alpha014", "Alpha014"])
class Alpha101_014(Factor):
    name = "alpha101_014"
    category = "alpha101"
    description = "Alpha101 #014: (-1*Corr(Rank(High), Rank(Volume), 18))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        volume = ctx["volume"]

        result = -1 * rolling_corr(_group_rank(high, labels), _group_rank(volume, labels), labels, 18)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_015", aliases=["alpha015", "Alpha015"])

@FactorRegistry.register("alpha101_015", aliases=["alpha015", "Alpha015"])
class Alpha101_015(Factor):
    name = "alpha101_015"
    category = "alpha101"
    description = "Alpha101 #015: (-1*Ts_Rank(Rank(Sma(Close, 50)), 47))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        fetch_count = count + 100

        close = ctx["close"]
        result = -1 * rolling_rank(_group_rank(rolling_mean(close, 50), labels), labels, 47)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_016", aliases=["alpha016", "Alpha016"])

@FactorRegistry.register("alpha101_016", aliases=["alpha016", "Alpha016"])
class Alpha101_016(Factor):
    name = "alpha101_016"
    category = "alpha101"
    description = "Alpha101 #016: (SMA(High, 12) - Close)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        close = ctx["close"]

        result = rolling_mean(high, labels, 12) - close
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_017", aliases=["alpha017", "Alpha017"])

@FactorRegistry.register("alpha101_017", aliases=["alpha017", "Alpha017"])
class Alpha101_017(Factor):
    name = "alpha101_017"
    category = "alpha101"
    description = "Alpha101 #017: (-1*Ts_Max(Rank(Abs(Delta(Close, 4))), 4))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = -1 * rolling_max(_group_rank(np.abs((close - shift(close, labels, 4))), labels), labels, 4)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_018", aliases=["alpha018", "Alpha018"])

@FactorRegistry.register("alpha101_018", aliases=["alpha018", "Alpha018"])
class Alpha101_018(Factor):
    name = "alpha101_018"
    category = "alpha101"
    description = (
        "Alpha101 #018: (-1*Rank(SignedPower(Ts_Max(((High*Low)^0.5)-Close, 16))))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]

        hl_sqrt = (high * low) ** 0.5
        result = -1 * np.sign(rolling_max(hl_sqrt - close, labels, 16)) * np.abs(rolling_max(hl_sqrt - close, labels, 16)) ** _group_rank(1, labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_019", aliases=["alpha019", "Alpha019"])

@FactorRegistry.register("alpha101_019", aliases=["alpha019", "Alpha019"])
class Alpha101_019(Factor):
    name = "alpha101_019"
    category = "alpha101"
    description = "Alpha101 #019: ((Rank((Close-Delay(Close,7)))^Rank(Ts_Rank(Delay(Close,37),5)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = (
        _group_rank((close - shift(close, labels, 7)), labels)
        ** _group_rank(rolling_rank(shift(close, labels, 37), labels, 5), labels)
        ) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_020", aliases=["alpha020", "Alpha020"])

@FactorRegistry.register("alpha101_020", aliases=["alpha020", "Alpha020"])
class Alpha101_020(Factor):
    name = "alpha101_020"
    category = "alpha101"
    description = "Alpha101 #020: (-1*Rank(Open-Delay(Close,4)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * _group_rank((open_ - shift(close, labels, 4)), labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_021", aliases=["alpha021", "Alpha021"])

@FactorRegistry.register("alpha101_021", aliases=["alpha021", "Alpha021"])
class Alpha101_021(Factor):
    name = "alpha101_021"
    category = "alpha101"
    description = "Alpha101 #021: ((Rank(Ts_ArgMax(SignedPower(((Returns < 0) ? StdDev(Returns, 20) : Close), ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)
        std_ret = rolling_std(ret, labels, 20)
        cond = ret < 0
        x = np.where(cond, std_ret, close)
        x = np.sign(x) * np.abs(x) ** 2.0
        result = (_group_rank(rolling_argmax(x, labels, 20), labels) - 1) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_022", aliases=["alpha022", "Alpha022"])

@FactorRegistry.register("alpha101_022", aliases=["alpha022", "Alpha022"])
class Alpha101_022(Factor):
    name = "alpha101_022"
    category = "alpha101"
    description = "Alpha101 #022: ((-1*Rank((High-SMA(Close,2))))*Rank((High-Close)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        close = ctx["close"]

        result = (-1 * _group_rank((high - rolling_mean(close, labels, 2)), labels)) * (high - close).rank(
        pct=True
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_023", aliases=["alpha023", "Alpha023"])

@FactorRegistry.register("alpha101_023", aliases=["alpha023", "Alpha023"])
class Alpha101_023(Factor):
    name = "alpha101_023"
    category = "alpha101"
    description = "Alpha101 #023: (SignedPower(Rank((-1*Returns)),3)+(-1*Rank(Close)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)

        result = np.sign(_group_rank((-1 * ret), labels)) * np.abs(_group_rank((-1 * ret), labels)) ** 3 + (
        -1 * _group_rank(close, labels)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_024", aliases=["alpha024", "Alpha024"])

@FactorRegistry.register("alpha101_024", aliases=["alpha024", "Alpha024"])
class Alpha101_024(Factor):
    name = "alpha101_024"
    category = "alpha101"
    description = (
        "Alpha101 #024: (-1*Ts_Rank(Delay((High-Low),15),20)*Sign(Delta(Close,13)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]

        result = -1 * rolling_rank(shift(high - low, labels, 15), labels, 20) * np.sign((close - shift(close, labels, 13)))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_025", aliases=["alpha025", "Alpha025"])

@FactorRegistry.register("alpha101_025", aliases=["alpha025", "Alpha025"])
class Alpha101_025(Factor):
    name = "alpha101_025"
    category = "alpha101"
    description = "Alpha101 #025: (Rank(Rank(ts_sum(Delay(Returns, 10), 10)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)

        result = _group_rank(_group_rank(rolling_sum(shift(ret, labels, 10), labels, 10), labels), labels) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_026", aliases=["alpha026", "Alpha026"])

@FactorRegistry.register("alpha101_026", aliases=["alpha026", "Alpha026"])
class Alpha101_026(Factor):
    name = "alpha101_026"
    category = "alpha101"
    description = (
        "Alpha101 #026: (-1*Rank(Delta(Close, 3))*Correlation(Open, Volume, 10))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        open_ = ctx["open"]
        volume = ctx["volume"]

        result = -1 * _group_rank((close - shift(close, labels, 3)), labels) * rolling_corr(open_, volume, labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_027", aliases=["alpha027", "Alpha027"])

@FactorRegistry.register("alpha101_027", aliases=["alpha027", "Alpha027"])
class Alpha101_027(Factor):
    name = "alpha101_027"
    category = "alpha101"
    description = (
        "Alpha101 #027: ((Rank(Delay((High-Low), 9)) ^ Rank(Ts_Rank(Volume, 3)))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]

        result = (
        (_group_rank(shift(high - low, labels, 9), labels)) ** _group_rank(rolling_rank(volume, labels, 3), labels)
        ) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_028", aliases=["alpha028", "Alpha028"])

@FactorRegistry.register("alpha101_028", aliases=["alpha028", "Alpha028"])
class Alpha101_028(Factor):
    name = "alpha101_028"
    category = "alpha101"
    description = "Alpha101 #028: (-1*Correlation(Rank(Open), Rank(Volume), 7))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        volume = ctx["volume"]

        result = -1 * rolling_corr(_group_rank(open_, labels), _group_rank(volume, labels), labels, 7)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_029", aliases=["alpha029", "Alpha029"])

@FactorRegistry.register("alpha101_029", aliases=["alpha029", "Alpha029"])
class Alpha101_029(Factor):
    name = "alpha101_029"
    category = "alpha101"
    description = "Alpha101 #029: (Rank((Ts_Sum((-(Open-Close)), 4)/Delay(Volume,4))))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = _group_rank((rolling_sum(-(open_ - close), labels, 4) / shift(volume, labels, 4)), labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_030", aliases=["alpha030", "Alpha030"])

@FactorRegistry.register("alpha101_030", aliases=["alpha030", "Alpha030"])
class Alpha101_030(Factor):
    name = "alpha101_030"
    category = "alpha101"
    description = "Alpha101 #030: (-1*Ts_Rank(Rank(Close), 10)*Delta(Close, 5)*Rank(Close/Delay(Close,5)-1))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * rolling_rank(_group_rank(close, labels), labels, 10)
        * (close - shift(close, labels, 5))
        * _group_rank((group_safe_div(close, shift(close, labels, 5)) - 1), labels)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_031", aliases=["alpha031", "Alpha031"])

@FactorRegistry.register("alpha101_031", aliases=["alpha031", "Alpha031"])
class Alpha101_031(Factor):
    name = "alpha101_031"
    category = "alpha101"
    description = "Alpha101 #031: ((-1*Rank(Delay(Close,5)))*Delta(Close,20)*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * _group_rank(shift(close, labels, 5), labels) * (close - shift(close, labels, 20)) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_032", aliases=["alpha032", "Alpha032"])

@FactorRegistry.register("alpha101_032", aliases=["alpha032", "Alpha032"])
class Alpha101_032(Factor):
    name = "alpha101_032"
    category = "alpha101"
    description = (
        "Alpha101 #032: (((-1*Rank(Ts_Rank(Open, 10)))*Rank(Abs(Delta(Close, 3))))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = (
        -1
        * rolling_rank(_group_rank(open_, labels), labels, 10)
        * _group_rank(np.abs((close - shift(close, labels, 3))), labels)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_033", aliases=["alpha033", "Alpha033"])

@FactorRegistry.register("alpha101_033", aliases=["alpha033", "Alpha033"])
class Alpha101_033(Factor):
    name = "alpha101_033"
    category = "alpha101"
    description = "Alpha101 #033: ((((1.5*Scale(Scale(Close, 2)))+(Rank(Abs(Delta(Close, 16))))+(0.5*Scale(Open, ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        open_ = ctx["open"]

        result = (
        (1.5 * scale(scale(close, 2), 1))
        + (_group_rank(np.abs((close - shift(close, labels, 16))), labels))
        + (0.5 * scale(scale(open_, 2), 1))
        - (3 * rolling_min(close, labels, 4))
        ) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_034", aliases=["alpha034", "Alpha034"])

@FactorRegistry.register("alpha101_034", aliases=["alpha034", "Alpha034"])
class Alpha101_034(Factor):
    name = "alpha101_034"
    category = "alpha101"
    description = "Alpha101 #034: Mean(Returns, 20) / StdDev(Returns, 20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)

        result = group_safe_div(rolling_mean(ret, labels, 20), rolling_std(ret, labels, 20))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_035", aliases=["alpha035", "Alpha035"])

@FactorRegistry.register("alpha101_035", aliases=["alpha035", "Alpha035"])
class Alpha101_035(Factor):
    name = "alpha101_035"
    category = "alpha101"
    description = "Alpha101 #035: (((-1*Rank(Ts_Rank(Abs(Delta(Close, 12)/Open), 20)))*Sign(Delta(Close, 12)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        open_ = ctx["open"]

        result = (
        -1
        * rolling_rank(_group_rank(np.abs(group_safe_div((close - shift(close, labels, 12)), open_)), labels), labels, 20)
        * np.sign((close - shift(close, labels, 12)))
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_036", aliases=["alpha036", "Alpha036"])

@FactorRegistry.register("alpha101_036", aliases=["alpha036", "Alpha036"])
class Alpha101_036(Factor):
    name = "alpha101_036"
    category = "alpha101"
    description = "Alpha101 #036: (((-1*Ts_Rank(Close, 13))*Abs(Delta(Close, 3)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_rank(close, labels, 13) * np.abs((close - shift(close, labels, 3))) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_037", aliases=["alpha037", "Alpha037"])

@FactorRegistry.register("alpha101_037", aliases=["alpha037", "Alpha037"])
class Alpha101_037(Factor):
    name = "alpha101_037"
    category = "alpha101"
    description = "Alpha101 #037: ((((1-(Rank((Close-Ts_Max(Close,9))/(Ts_Max(Close,9)-Ts_Min(Close,9)))))-Rank(De ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]

        range_ratio = group_safe_div(
        close - rolling_max(close, labels, 9), rolling_max(close, labels, 9) - rolling_min(close, labels, 9)
        )
        result = (
        1
        - _group_rank(range_ratio, labels)
        - _group_rank((close - shift(close, labels, 3)), labels)
        + np.sign(scale(high, 6))
        ) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_038", aliases=["alpha038", "Alpha038"])

@FactorRegistry.register("alpha101_038", aliases=["alpha038", "Alpha038"])
class Alpha101_038(Factor):
    name = "alpha101_038"
    category = "alpha101"
    description = "Alpha101 #038: (((-1*Ts_Rank(Open, 15))*(Close-Open))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * rolling_rank(open_, labels, 15) * (close - open_) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_039", aliases=["alpha039", "Alpha039"])

@FactorRegistry.register("alpha101_039", aliases=["alpha039", "Alpha039"])
class Alpha101_039(Factor):
    name = "alpha101_039"
    category = "alpha101"
    description = (
        "Alpha101 #039: ((-1*(Ts_Rank(Volume, 19)*(1-Ts_Rank(Close, 19))))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = -1 * (rolling_rank(volume, labels, 19) * (1 - rolling_rank(close, labels, 19))) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_040", aliases=["alpha040", "Alpha040"])

@FactorRegistry.register("alpha101_040", aliases=["alpha040", "Alpha040"])
class Alpha101_040(Factor):
    name = "alpha101_040"
    category = "alpha101"
    description = "Alpha101 #040: (-1*Correlation(Open, Close, 5)*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * rolling_corr(open_, close, labels, 5) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_041", aliases=["alpha041", "Alpha041"])

@FactorRegistry.register("alpha101_041", aliases=["alpha041", "Alpha041"])
class Alpha101_041(Factor):
    name = "alpha101_041"
    category = "alpha101"
    description = "Alpha101 #041: (Scale(((Ts_Sum(Open, 5)*Ts_Sum(Close, 5))-Delay((Ts_Sum(Open, 5)*Ts_Sum(Close, ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        product = rolling_sum(open_, labels, 5) * rolling_sum(close, labels, 5)
        result = scale(product - shift(product, labels, 10), 10) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_042", aliases=["alpha042", "Alpha042"])

@FactorRegistry.register("alpha101_042", aliases=["alpha042", "Alpha042"])
class Alpha101_042(Factor):
    name = "alpha101_042"
    category = "alpha101"
    description = (
        "Alpha101 #042: (((-1*Rank(Max(Open-Close, 3)))*Rank(Max(Open-Close, 3)))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        max_oc = rolling_max(open_ - close, labels, 3)
        result = -1 * _group_rank(max_oc, labels) * _group_rank(max_oc, labels) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_043", aliases=["alpha043", "Alpha043"])

@FactorRegistry.register("alpha101_043", aliases=["alpha043", "Alpha043"])
class Alpha101_043(Factor):
    name = "alpha101_043"
    category = "alpha101"
    description = "Alpha101 #043: ((-1*Sign(Rank(((Close-Ts_Max(Close,6))/(Ts_Max(Close,6)-Ts_Min(Close,6)))))*(Cl ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        range_ratio = group_safe_div(
        close - rolling_max(close, labels, 6), rolling_max(close, labels, 6) - rolling_min(close, labels, 6)
        )
        result = -1 * np.sign(_group_rank(range_ratio, labels)) * (close - open_) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_044", aliases=["alpha044", "Alpha044"])

@FactorRegistry.register("alpha101_044", aliases=["alpha044", "Alpha044"])
class Alpha101_044(Factor):
    name = "alpha101_044"
    category = "alpha101"
    description = "Alpha101 #044: -1 * Rank(Ts_Rank(Decay_Linear(Corr(Ts_Rank(Volume, 10), Ts_Rank(Close, 10), ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        vol_rank = rolling_rank(volume, labels, 10)
        close_rank = rolling_rank(close, labels, 10)
        corr_val = rolling_corr(vol_rank, close_rank, labels, 10)
        decayed = rolling_decay_linear(corr_val, labels, 10)
        result = -1 * _group_rank(rolling_rank(decayed, labels, 10), labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_045", aliases=["alpha045", "Alpha045"])

@FactorRegistry.register("alpha101_045", aliases=["alpha045", "Alpha045"])
class Alpha101_045(Factor):
    name = "alpha101_045"
    category = "alpha101"
    description = "Alpha101 #045: (((-1*Rank(Abs(Delta(Close, 4))))*(Close-Open))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * _group_rank(np.abs((close - shift(close, labels, 4))), labels) * (close - open_) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_046", aliases=["alpha046", "Alpha046"])

@FactorRegistry.register("alpha101_046", aliases=["alpha046", "Alpha046"])
class Alpha101_046(Factor):
    name = "alpha101_046"
    category = "alpha101"
    description = "Alpha101 #046: ((-1*Sign(Delta(Close, 4))*Ts_Max(Rank(Abs(Delta(Close, 4))), 5))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * np.sign((close - shift(close, labels, 4)))
        * rolling_max(_group_rank(np.abs((close - shift(close, labels, 4))), labels), labels, 5)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_047", aliases=["alpha047", "Alpha047"])

@FactorRegistry.register("alpha101_047", aliases=["alpha047", "Alpha047"])
class Alpha101_047(Factor):
    name = "alpha101_047"
    category = "alpha101"
    description = "Alpha101 #047: ((-1*(Rank((1/Close))*(Close-Open)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * (_group_rank(group_safe_div(1, close), labels) * (close - open_)) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_048", aliases=["alpha048", "Alpha048"])

@FactorRegistry.register("alpha101_048", aliases=["alpha048", "Alpha048"])
class Alpha101_048(Factor):
    name = "alpha101_048"
    category = "alpha101"
    description = "Alpha101 #048: (-1*Ts_Max(Rank(Abs(Delta(Close, 3))), 4))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_max(_group_rank(np.abs((close - shift(close, labels, 3))), labels), labels, 4) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_049", aliases=["alpha049", "Alpha049"])

@FactorRegistry.register("alpha101_049", aliases=["alpha049", "Alpha049"])
class Alpha101_049(Factor):
    name = "alpha101_049"
    category = "alpha101"
    description = "Alpha101 #049: (-1*(Ts_Rank(Abs(Volume)/Avg_Volume, 20))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]

        result = (
        -1 * rolling_rank(group_safe_div(np.abs(volume), rolling_mean(volume, 20)), labels, 20) * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_050", aliases=["alpha050", "Alpha050"])

@FactorRegistry.register("alpha101_050", aliases=["alpha050", "Alpha050"])
class Alpha101_050(Factor):
    name = "alpha101_050"
    category = "alpha101"
    description = "Alpha101 #050: ((-1*Ts_Rank(Abs(Delta(Close, 4)/Close), 18))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_rank(np.abs(group_safe_div((close - shift(close, labels, 4)), close)), labels, 18) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_051", aliases=["alpha051", "Alpha051"])

@FactorRegistry.register("alpha101_051", aliases=["alpha051", "Alpha051"])
class Alpha101_051(Factor):
    name = "alpha101_051"
    category = "alpha101"
    description = "Alpha101 #051: (-1*(Ts_Rank(Close-Open, 12))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * rolling_rank(close - open_, labels, 12) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_052", aliases=["alpha052", "Alpha052"])

@FactorRegistry.register("alpha101_052", aliases=["alpha052", "Alpha052"])
class Alpha101_052(Factor):
    name = "alpha101_052"
    category = "alpha101"
    description = "Alpha101 #052: Sum(((High + Low) / 2 - Delay((High + Low) / 2, 1)) * 20 / (High + Low), 20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]

        hl_mid = (high + low) / 2
        delta_hl = hl_mid - shift(hl_mid, labels, 1)
        x = group_safe_div(delta_hl * 20, high + low)
        result = rolling_sum(x, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_053", aliases=["alpha053", "Alpha053"])

@FactorRegistry.register("alpha101_053", aliases=["alpha053", "Alpha053"])
class Alpha101_053(Factor):
    name = "alpha101_053"
    category = "alpha101"
    description = "Alpha101 #053: -1 * Delta(((1 - (Open / Close)) ^ 2), 3)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        x = (1 - group_safe_div(open_, close)) ** 2
        result = -1 * (x - shift(x, labels, 3))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_054", aliases=["alpha054", "Alpha054"])

@FactorRegistry.register("alpha101_054", aliases=["alpha054", "Alpha054"])
class Alpha101_054(Factor):
    name = "alpha101_054"
    category = "alpha101"
    description = "Alpha101 #054: (-1*(Sign(Delta(Close, 7))*Ts_Min(Rank(Abs(Delta(Close, 7))), 3))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * np.sign((close - shift(close, labels, 7)))
        * rolling_min(_group_rank(np.abs((close - shift(close, labels, 7))), labels), labels, 3)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_055", aliases=["alpha055", "Alpha055"])

@FactorRegistry.register("alpha101_055", aliases=["alpha055", "Alpha055"])
class Alpha101_055(Factor):
    name = "alpha101_055"
    category = "alpha101"
    description = "Alpha101 #055: ((-1*Ts_Rank(Abs(Delta(Close, 12)/Close)), 12))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_rank(np.abs(group_safe_div((close - shift(close, labels, 12)), close)), labels, 12) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_056", aliases=["alpha056", "Alpha056"])

@FactorRegistry.register("alpha101_056", aliases=["alpha056", "Alpha056"])
class Alpha101_056(Factor):
    name = "alpha101_056"
    category = "alpha101"
    description = "Alpha101 #056: (Scale((Ts_Sum(Close, 19)-Ts_Sum(Close, 20))/20)*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = scale(group_safe_div(rolling_sum(close, labels, 19) - rolling_sum(close, labels, 20), 20), 1) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_057", aliases=["alpha057", "Alpha057"])

@FactorRegistry.register("alpha101_057", aliases=["alpha057", "Alpha057"])
class Alpha101_057(Factor):
    name = "alpha101_057"
    category = "alpha101"
    description = "Alpha101 #057: (-1*(Ts_Max(Rank(Abs(Delta(Close, 5))), 3)+Rank(Abs(Delta(Close, 7)))))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -(
        rolling_max(_group_rank(np.abs((close - shift(close, labels, 5))), labels), labels, 3)
        + _group_rank(np.abs((close - shift(close, labels, 7))), labels)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_058", aliases=["alpha058", "Alpha058"])

@FactorRegistry.register("alpha101_058", aliases=["alpha058", "Alpha058"])
class Alpha101_058(Factor):
    name = "alpha101_058"
    category = "alpha101"
    description = "Alpha101 #058: ((-1*Ts_Rank(Abs(Delta(Close, 5)), 7))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_rank(np.abs((close - shift(close, labels, 5))), labels, 7) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_059", aliases=["alpha059", "Alpha059"])

@FactorRegistry.register("alpha101_059", aliases=["alpha059", "Alpha059"])
class Alpha101_059(Factor):
    name = "alpha101_059"
    category = "alpha101"
    description = "Alpha101 #059: (-1*(Ts_Rank(Abs(Volume))*(1-Rank(Close/Open))))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(np.abs(volume), labels, 20)
        * (1 - _group_rank(group_safe_div(close, open_), labels))
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_060", aliases=["alpha060", "Alpha060"])

@FactorRegistry.register("alpha101_060", aliases=["alpha060", "Alpha060"])
class Alpha101_060(Factor):
    name = "alpha101_060"
    category = "alpha101"
    description = (
        "Alpha101 #060: (-1*Correlation(Ts_Rank(Close, 7), Ts_Rank(Volume, 7), 7))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = -1 * rolling_corr(rolling_rank(close, 7), rolling_rank(volume, 7), labels, 7)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_061", aliases=["alpha061", "Alpha061"])

@FactorRegistry.register("alpha101_061", aliases=["alpha061", "Alpha061"])
class Alpha101_061(Factor):
    name = "alpha101_061"
    category = "alpha101"
    description = (
        "Alpha101 #061: ((-1*Ts_Rank(Open, 10))*Ts_Rank(Abs(Delta(Close, 5)), 5))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * rolling_rank(open_, labels, 10) * rolling_rank(np.abs((close - shift(close, labels, 5))), labels, 5) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_062", aliases=["alpha062", "Alpha062"])

@FactorRegistry.register("alpha101_062", aliases=["alpha062", "Alpha062"])
class Alpha101_062(Factor):
    name = "alpha101_062"
    category = "alpha101"
    description = "Alpha101 #062: ((-1*(Rank(Abs(Ts_Sum(Close, 7)/Close))*(1-Rank(Ts_Rank(Volume, 9))))))* -1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * (
        _group_rank(group_safe_div(rolling_sum(close, labels, 7), close), labels)
        * (1 - _group_rank(rolling_rank(volume, labels, 9), labels))
        )
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_063", aliases=["alpha063", "Alpha063"])

@FactorRegistry.register("alpha101_063", aliases=["alpha063", "Alpha063"])
class Alpha101_063(Factor):
    name = "alpha101_063"
    category = "alpha101"
    description = "Alpha101 #063: ((-1*Sign(Delta(Close, 3))*Ts_Rank(Abs(Delta(Close, 10)/Close), 10))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * np.sign((close - shift(close, labels, 3)))
        * rolling_rank(np.abs(group_safe_div((close - shift(close, labels, 10)), close)), labels, 10)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_064", aliases=["alpha064", "Alpha064"])

@FactorRegistry.register("alpha101_064", aliases=["alpha064", "Alpha064"])
class Alpha101_064(Factor):
    name = "alpha101_064"
    category = "alpha101"
    description = "Alpha101 #064: ((-1*Sign(Delta(Close, 7))*Ts_Rank(Abs(Delta(Close, 7)), 10))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * np.sign((close - shift(close, labels, 7))) * rolling_rank(np.abs((close - shift(close, labels, 7))), labels, 10) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_065", aliases=["alpha065", "Alpha065"])

@FactorRegistry.register("alpha101_065", aliases=["alpha065", "Alpha065"])
class Alpha101_065(Factor):
    name = "alpha101_065"
    category = "alpha101"
    description = "Alpha101 #065: ((-1*Sign(Delta(Close, 7))*Ts_Rank(Min(Rank(Abs(Delta(Close, 7))), 3), 3))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * np.sign((close - shift(close, labels, 7)))
        * rolling_rank(rolling_min(_group_rank(np.abs((close - shift(close, labels, 7))), labels), 3), labels, 3)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_066", aliases=["alpha066", "Alpha066"])

@FactorRegistry.register("alpha101_066", aliases=["alpha066", "Alpha066"])
class Alpha101_066(Factor):
    name = "alpha101_066"
    category = "alpha101"
    description = (
        "Alpha101 #066: ((-1*Rank(Ts_Rank(Close, 5)))*Ts_Rank(Volume/Avg_Volume, 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * _group_rank(rolling_rank(close, labels, 5), labels)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 5)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_067", aliases=["alpha067", "Alpha067"])

@FactorRegistry.register("alpha101_067", aliases=["alpha067", "Alpha067"])
class Alpha101_067(Factor):
    name = "alpha101_067"
    category = "alpha101"
    description = (
        "Alpha101 #067: ((-1*Rank(Ts_Rank(Volume, 5)))*Ts_Rank(Close/Open, 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * _group_rank(rolling_rank(volume, labels, 5), labels)
        * rolling_rank(group_safe_div(close, open_), labels, 5)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_068", aliases=["alpha068", "Alpha068"])

@FactorRegistry.register("alpha101_068", aliases=["alpha068", "Alpha068"])
class Alpha101_068(Factor):
    name = "alpha101_068"
    category = "alpha101"
    description = (
        "Alpha101 #068: ((-1*Ts_Rank(Close/Open, 20))*Ts_Rank(Volume/Avg_Volume, 20))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 20)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 20)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_069", aliases=["alpha069", "Alpha069"])

@FactorRegistry.register("alpha101_069", aliases=["alpha069", "Alpha069"])
class Alpha101_069(Factor):
    name = "alpha101_069"
    category = "alpha101"
    description = "Alpha101 #069: ((-1*Ts_Rank(Volume/Avg_Volume, 20))*-1*Ts_Rank(Close/Open, 20))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 20)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 20)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_070", aliases=["alpha070", "Alpha070"])

@FactorRegistry.register("alpha101_070", aliases=["alpha070", "Alpha070"])
class Alpha101_070(Factor):
    name = "alpha101_070"
    category = "alpha101"
    description = (
        "Alpha101 #070: ((-1*Ts_Rank(Volume/Avg_Volume, 5))*-1*Ts_Rank(Close/Open, 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 5)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 5)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_071", aliases=["alpha071", "Alpha071"])

@FactorRegistry.register("alpha101_071", aliases=["alpha071", "Alpha071"])
class Alpha101_071(Factor):
    name = "alpha101_071"
    category = "alpha101"
    description = (
        "Alpha101 #071: ((-1*Ts_Rank(Close/Open, 20))*(Ts_Rank(Volume/Avg_Volume, 20)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 20)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 20)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_072", aliases=["alpha072", "Alpha072"])

@FactorRegistry.register("alpha101_072", aliases=["alpha072", "Alpha072"])
class Alpha101_072(Factor):
    name = "alpha101_072"
    category = "alpha101"
    description = (
        "Alpha101 #072: ((-1*Ts_Rank(Close/Open, 10))*(Ts_Rank(Volume/Avg_Volume, 10)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 10)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 10)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_073", aliases=["alpha073", "Alpha073"])

@FactorRegistry.register("alpha101_073", aliases=["alpha073", "Alpha073"])
class Alpha101_073(Factor):
    name = "alpha101_073"
    category = "alpha101"
    description = (
        "Alpha101 #073: ((-1*Ts_Rank(Close/Open, 5))*-1*Ts_Rank(Volume/Avg_Volume, 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 5)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 5)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_074", aliases=["alpha074", "Alpha074"])

@FactorRegistry.register("alpha101_074", aliases=["alpha074", "Alpha074"])
class Alpha101_074(Factor):
    name = "alpha101_074"
    category = "alpha101"
    description = (
        "Alpha101 #074: ((-1*Ts_Rank(Close/Open, 15))*(Ts_Rank(Volume/Avg_Volume, 15)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 15)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 15)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_075", aliases=["alpha075", "Alpha075"])

@FactorRegistry.register("alpha101_075", aliases=["alpha075", "Alpha075"])
class Alpha101_075(Factor):
    name = "alpha101_075"
    category = "alpha101"
    description = (
        "Alpha101 #075: ((-1*Ts_Rank(Volume/Avg_Volume, 20))*(Ts_Rank(Close/Open, 20)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 20)
        * rolling_rank(group_safe_div(close, open_), labels, 20)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_076", aliases=["alpha076", "Alpha076"])

@FactorRegistry.register("alpha101_076", aliases=["alpha076", "Alpha076"])
class Alpha101_076(Factor):
    name = "alpha101_076"
    category = "alpha101"
    description = (
        "Alpha101 #076: ((-1*Ts_Rank(Volume/Avg_Volume, 15))*(Ts_Rank(Close/Open, 15)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 15)
        * rolling_rank(group_safe_div(close, open_), labels, 15)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_077", aliases=["alpha077", "Alpha077"])

@FactorRegistry.register("alpha101_077", aliases=["alpha077", "Alpha077"])
class Alpha101_077(Factor):
    name = "alpha101_077"
    category = "alpha101"
    description = (
        "Alpha101 #077: ((-1*Ts_Rank(Volume/Avg_Volume, 10))*(Ts_Rank(Close/Open, 10)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 10)
        * rolling_rank(group_safe_div(close, open_), labels, 10)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_078", aliases=["alpha078", "Alpha078"])

@FactorRegistry.register("alpha101_078", aliases=["alpha078", "Alpha078"])
class Alpha101_078(Factor):
    name = "alpha101_078"
    category = "alpha101"
    description = (
        "Alpha101 #078: ((-1*Ts_Rank(Close/Open, 8))*-1*Ts_Rank(Volume/Avg_Volume, 8))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 8)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 8)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_079", aliases=["alpha079", "Alpha079"])

@FactorRegistry.register("alpha101_079", aliases=["alpha079", "Alpha079"])
class Alpha101_079(Factor):
    name = "alpha101_079"
    category = "alpha101"
    description = "Alpha101 #079: ((-1*Ts_Rank(Close/Open, 16))*-1*Ts_Rank(Volume/Avg_Volume, 16))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 16)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 16)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_080", aliases=["alpha080", "Alpha080"])

@FactorRegistry.register("alpha101_080", aliases=["alpha080", "Alpha080"])
class Alpha101_080(Factor):
    name = "alpha101_080"
    category = "alpha101"
    description = "Alpha101 #080: ((-1*Ts_Rank(Close/Open, 25))*-1*Ts_Rank(Volume/Avg_Volume, 25))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 25)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 25)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_081", aliases=["alpha081", "Alpha081"])

@FactorRegistry.register("alpha101_081", aliases=["alpha081", "Alpha081"])
class Alpha101_081(Factor):
    name = "alpha101_081"
    category = "alpha101"
    description = "Alpha101 #081: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_082", aliases=["alpha082", "Alpha082"])

@FactorRegistry.register("alpha101_082", aliases=["alpha082", "Alpha082"])
class Alpha101_082(Factor):
    name = "alpha101_082"
    category = "alpha101"
    description = "Alpha101 #082: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_083", aliases=["alpha083", "Alpha083"])

@FactorRegistry.register("alpha101_083", aliases=["alpha083", "Alpha083"])
class Alpha101_083(Factor):
    name = "alpha101_083"
    category = "alpha101"
    description = "Alpha101 #083: -1 * Rank(Covariance(Rank(High), Rank(Volume), 5))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        volume = ctx["volume"]

        result = -1 * rolling_cov(_group_rank(high, labels), _group_rank(volume, labels), labels, 5).rank(
        pct=True
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_084", aliases=["alpha084", "Alpha084"])

@FactorRegistry.register("alpha101_084", aliases=["alpha084", "Alpha084"])
class Alpha101_084(Factor):
    name = "alpha101_084"
    category = "alpha101"
    description = (
        "Alpha101 #084: ((-1*Ts_Rank(Volume/Avg_Volume, 8))*(Ts_Rank(Close/Open, 8)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 8)
        * rolling_rank(group_safe_div(close, open_), labels, 8)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_085", aliases=["alpha085", "Alpha085"])

@FactorRegistry.register("alpha101_085", aliases=["alpha085", "Alpha085"])
class Alpha101_085(Factor):
    name = "alpha101_085"
    category = "alpha101"
    description = (
        "Alpha101 #085: ((-1*Ts_Rank(Volume/Avg_Volume, 16))*(Ts_Rank(Close/Open, 16)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 16)
        * rolling_rank(group_safe_div(close, open_), labels, 16)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_086", aliases=["alpha086", "Alpha086"])

@FactorRegistry.register("alpha101_086", aliases=["alpha086", "Alpha086"])
class Alpha101_086(Factor):
    name = "alpha101_086"
    category = "alpha101"
    description = (
        "Alpha101 #086: ((-1*Ts_Rank(Volume/Avg_Volume, 25))*(Ts_Rank(Close/Open, 25)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 25)
        * rolling_rank(group_safe_div(close, open_), labels, 25)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_087", aliases=["alpha087", "Alpha087"])

@FactorRegistry.register("alpha101_087", aliases=["alpha087", "Alpha087"])
class Alpha101_087(Factor):
    name = "alpha101_087"
    category = "alpha101"
    description = (
        "Alpha101 #087: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*(Ts_Rank(Close/Open, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_088", aliases=["alpha088", "Alpha088"])

@FactorRegistry.register("alpha101_088", aliases=["alpha088", "Alpha088"])
class Alpha101_088(Factor):
    name = "alpha101_088"
    category = "alpha101"
    description = (
        "Alpha101 #088: ((-1*Ts_Rank(Close/Open, 16))*(Ts_Rank(Volume/Avg_Volume, 16)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 16)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 16)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_089", aliases=["alpha089", "Alpha089"])

@FactorRegistry.register("alpha101_089", aliases=["alpha089", "Alpha089"])
class Alpha101_089(Factor):
    name = "alpha101_089"
    category = "alpha101"
    description = (
        "Alpha101 #089: ((-1*Ts_Rank(Close/Open, 25))*(Ts_Rank(Volume/Avg_Volume, 25)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 25)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 25)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_090", aliases=["alpha090", "Alpha090"])

@FactorRegistry.register("alpha101_090", aliases=["alpha090", "Alpha090"])
class Alpha101_090(Factor):
    name = "alpha101_090"
    category = "alpha101"
    description = (
        "Alpha101 #090: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_091", aliases=["alpha091", "Alpha091"])

@FactorRegistry.register("alpha101_091", aliases=["alpha091", "Alpha091"])
class Alpha101_091(Factor):
    name = "alpha101_091"
    category = "alpha101"
    description = "Alpha101 #091: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_092", aliases=["alpha092", "Alpha092"])

@FactorRegistry.register("alpha101_092", aliases=["alpha092", "Alpha092"])
class Alpha101_092(Factor):
    name = "alpha101_092"
    category = "alpha101"
    description = (
        "Alpha101 #092: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*(Ts_Rank(Close/Open, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_093", aliases=["alpha093", "Alpha093"])

@FactorRegistry.register("alpha101_093", aliases=["alpha093", "Alpha093"])
class Alpha101_093(Factor):
    name = "alpha101_093"
    category = "alpha101"
    description = (
        "Alpha101 #093: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_094", aliases=["alpha094", "Alpha094"])

@FactorRegistry.register("alpha101_094", aliases=["alpha094", "Alpha094"])
class Alpha101_094(Factor):
    name = "alpha101_094"
    category = "alpha101"
    description = "Alpha101 #094: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_095", aliases=["alpha095", "Alpha095"])

@FactorRegistry.register("alpha101_095", aliases=["alpha095", "Alpha095"])
class Alpha101_095(Factor):
    name = "alpha101_095"
    category = "alpha101"
    description = "Alpha101 #095: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_096", aliases=["alpha096", "Alpha096"])

@FactorRegistry.register("alpha101_096", aliases=["alpha096", "Alpha096"])
class Alpha101_096(Factor):
    name = "alpha101_096"
    category = "alpha101"
    description = (
        "Alpha101 #096: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_097", aliases=["alpha097", "Alpha097"])

@FactorRegistry.register("alpha101_097", aliases=["alpha097", "Alpha097"])
class Alpha101_097(Factor):
    name = "alpha101_097"
    category = "alpha101"
    description = "Alpha101 #097: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_098", aliases=["alpha098", "Alpha098"])

@FactorRegistry.register("alpha101_098", aliases=["alpha098", "Alpha098"])
class Alpha101_098(Factor):
    name = "alpha101_098"
    category = "alpha101"
    description = (
        "Alpha101 #098: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_099", aliases=["alpha099", "Alpha099"])

@FactorRegistry.register("alpha101_099", aliases=["alpha099", "Alpha099"])
class Alpha101_099(Factor):
    name = "alpha101_099"
    category = "alpha101"
    description = "Alpha101 #099: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_100", aliases=["alpha100", "Alpha100"])

@FactorRegistry.register("alpha101_100", aliases=["alpha100", "Alpha100"])
class Alpha101_100(Factor):
    name = "alpha101_100"
    category = "alpha101"
    description = "Alpha101 #100: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_101", aliases=["alpha101", "Alpha101"])

@FactorRegistry.register("alpha101_101", aliases=["alpha101", "Alpha101"])
class Alpha101_101(Factor):
    name = "alpha101_101"
    category = "alpha101"
    description = (
        "Alpha101 #101: ((Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
ALPHA191_EXPR = {
    "alpha001": "Sum(($close=Ref($close,1)?0:$close-($close>Ref($close,1)?Min($low,Ref($close,1)):Max($high,Ref($close,1)))),6)",
    "alpha002": "-1 * Delta((($close - $low) - ($high - $close)) / ($high - $low), 1)",
    "alpha003": "Sum(If($close == Ref($close, 1), 0, $close - If($close > Ref($close, 1), Min($low, Ref($close, 1)), Max($high, Ref($close, 1)))), 6)",
    "alpha004": "((((Sum($close,8)/8)+Std($close,8))<(Sum($close,2)/2))?(-1* 1):(((Sum($close,2)/2)<((Sum($close,8)/8)-Std($close,8)))?1:(((1<($volume/Mean($volume,20)))||(($volume/Mean($volume,20))==1))?1:(-1* 1))))",
    "alpha005": "(-1*Max(Corr(Ts_Rank($volume,5),Ts_Rank($high,5),5),3))",
    "alpha006": "(Rank(Sign(Delta(((($open * 0.85)+($high * 0.15))),4)))*-1)",
    "alpha007": "((Rank(Max(($vwap-$close),3))+Rank(Min(($vwap-$close),3)))* Rank(Delta($volume,3)))",
    "alpha008": "Rank(Delta((((($high + $low) / 2) * 0.2) + ($vwap * 0.8)), 4) * -1)",
    "alpha009": "SMA((($high+$low)/2-(Ref($high,1)+Ref($low,1))/2)*($high-$low)/$volume,7,2)",
    "alpha010": "(Rank(Max(((RET < 0) ? Std(RET, 20) : $close)^2),5))",
    "alpha011": "(Rank((Open - (Sum(VWAP, 10) / 10)))) * (-1 * (Rank(Abs((Close - VWAP)))))",
    "alpha012": "(((High * Low)^0.5)-VWAP)",
    "alpha013": "Close-Delay(Close,5)",
    "alpha014": "Open/Delay(Close,1)-1",
    "alpha015": "(-1 * TSMax(Rank(Corr(Rank(Volume), Rank(VWAP), 5)), 5))",
    "alpha016": "Rank((VWAP-TSMax(VWAP,15)))^Delta(Close,5)",
    "alpha017": "Close/Delay(Close,5)",
    "alpha018": "(Close<Delay(Close,5)?(Close-Delay(Close,5))/Delay(Close,5):(Close=Delay(Close,5)?0:(Close-Delay(Close,5))/Close))",
    "alpha019": "(Close-Delay(Close,6))/Delay(Close,6)*100",
    "alpha020": "REGBETA(MEAN(Close,6),SEQUENCE(6))",
    "alpha021": "SMA((Close>Delay(Close,1)?Std(Close,20),0),20,1)/(SMA((Close>Delay(Close,1)?Std(Close,20):0),20,1)+SMA((Close<=Delay(Close,1)?Std(Close,20):0),20,1))*100",
    "alpha022": "SMA(Close-Delay(Close,5),5,1)",
    "alpha023": "((-1*Rank((Delta(Close,7)*(1-Rank(DecayLinear((Volume/MEAN(Volume,20)),9))))))*(1+Rank(Sum(RET,250))))",
    "alpha024": "((((Sum(Close,7)/7)-Close))+((Corr(VWAP,Delay(Close,5),230))))",
    "alpha025": "WMA((Close-Delay(Close,3))/Delay(Close,3)*100+(Close-Delay(Close,6))/Delay(Close,6)*100,12)",
    "alpha026": "3*SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1)-2*SMA(SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1),3,1)",
    "alpha027": "(Close-Delay(Close,6))/Delay(Close,6)*Volume",
    "alpha028": "WMA((Regresi(Close/Delay(Close)-1,MKT,SMB,HML,60))^2,20)",
    "alpha029": "(Close-MEAN(Close,12))/MEAN(Close,12)*100",
    "alpha030": "Not implemented",
    "alpha031": "(-1*SUM(RANK(CORR(RANK(HIGH),RANK(VOLUME),3)),3))",
    "alpha032": "((((-1*TSMIN(LOW,5))+DELAY(TSMIN(LOW,5),5))*RANK(((SUM(RET,240)-SUM(RET,20))/220)))*TSRANK(VOLUME,5))",
    "alpha033": "MEAN(Close,12)/Close",
    "alpha034": "(MIN(RANK(DECAYLINEAR(DELTA(OPEN,1),15)),RANK(DECAYLINEAR(CORR((VOLUME),((OPEN*0.65)+(OPEN*0.35)),17),7)))*-1)",
    "alpha035": "RANK(SUM(CORR(RANK(VOLUME),RANK(VWAP)),6),2)",
    "alpha036": "((-1*RANK(((SUM(OPEN,5)*SUM(RET,5))-DELAY((SUM(OPEN,5)*SUM(RET,5)),10)))))",
    "alpha037": "(((Sum(High,20)/20)<High)?(-1*Delta(High,2)):0)",
    "alpha038": "((RANK(DECAYLINEAR(DELTA((Close),2),8))-RANK(DECAYLINEAR(CORR(((VWAP*0.3)+(OPEN*0.7)),SUM(MEAN(VOLUME,180),37),14),12)))*-1)",
    "alpha039": "SUM((Close>Delay(Close,1)?Volume:0),26)/SUM((Close<=Delay(Close,1)?Volume:0),26)*100",
    "alpha040": "(Rank(TSMax(Delta((VWAP),3),5))*-1)",
    "alpha041": "(-1*Rank(STD(HIGH,10))*Corr(High,Volume,10))",
    "alpha042": "SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),6)",
    "alpha043": "(TSRANK(DECAYLINEAR(CORR(((LOW)),MEAN(Volume,10),7),6),4)+TSRANK(DECAYLINEAR(Delta((VWAP),3),10),15))",
    "alpha044": "(Rank(Delta((((Close*0.6)+(OPEN*0.4))),1))*Rank(Corr(VWAP,MEAN(Volume,150),15)))",
    "alpha045": "(MEAN(Close,3)+MEAN(Close,6)+MEAN(Close,12)+MEAN(Close,24))/(4*Close)",
    "alpha046": "SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,9,1)",
    "alpha047": "(-1*((RANK(((SIGN((Close-Delay(Close,1)))+SIGN((Delay(Close,1)-Delay(Close,2))))+SIGN((Delay(Close,2)-Delay(Close,3))))))*SUM(Volume,5))/SUM(Volume,20)))",
    "alpha048": "SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)/(SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)+SUM(((High+Low)<=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12))",
    "alpha049": "SUM(((High+Low)<=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)/(SUM(((High+Low)<=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)+SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12))-SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)/(SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)+SUM(((High+Low)<=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12))",
    "alpha050": "SUM(MAX(0,High-Delay((High+Low+Close)/3,1)),26)/SUM(MAX(0,Delay((High+Low+Close)/3,1)-Low),26)*100",
    "alpha051": "COUNT(Close>Delay(Close,1),12)/12*100",
    "alpha052": "(-1*Rank((STD(ABS(Close-Open))+(Close-Open))+Corr(Close,Open,10)))",
    "alpha053": "SUM(16*(Close-Delay(Close,1)+(Close-Open)/2+Delay(Close,1)-Delay(Open,1))/((ABS(High-Delay(Close,1))>ABS(Low-Delay(Close,1))&ABS(High-Delay(Close,1))>ABS(High-Delay(Low,1))?ABS(High-Delay(Close,1))+ABS(Low-Delay(Close,1))/2+ABS(Delay(Close,1)-Delay(Open,1))/4:(ABS(Low-Delay(Close,1))>ABS(High-Delay(Low,1))&ABS(Low-Delay(Close,1))>ABS(High-Delay(Close,1))?ABS(Low-Delay(Close,1))+ABS(High-Delay(Close,1))/2+ABS(Delay(Close,1)-Delay(Open,1))/4:ABS(High-Delay(Low,1))+ABS(Delay(Close,1)-Delay(Open,1))/4)))*MAX(ABS(High-Delay(Close,1)),ABS(Low-Delay(Close,1))),20)",
    "alpha054": "(Rank((Open-TSMin(Open,12)))<Rank((Rank(Corr(SUM(((High+Low)/2),19),SUM(MEAN(Volume,40),19),13))^5)))",
    "alpha055": "SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1)",
    "alpha056": "COUNT(Close>Delay(Close,1),20)/20*100",
    "alpha057": "SUM(((Close-Low)-(High-Close))/(High-Low)*Volume,20)",
    "alpha058": "(MAX(RANK(DECAYLINEAR(Delta(VWAP,1),12)),RANK(DECAYLINEAR(RANK(Corr((LOW),MEAN(Volume,80),8)),17)))*-1)",
    "alpha059": "(-1*Corr(High,RANK(Volume),5))",
    "alpha060": "SMA(MAX(Close-Delay(Close,1),0),6,1)/SMA(ABS(Close-Delay(Close,1)),6,1)*100",
    "alpha061": "(MAX(RANK(DECAYLINEAR(Corr(RANK(VWAP),RANK(Volume),4),4)),RANK(DECAYLINEAR(MAX(Corr(RANK(Close),RANK(MEAN(Volume,60)),4),13),14)))*-1)",
    "alpha062": "MEAN(Close,6)/Close",
    "alpha063": "(Close-MEAN(Close,6))/MEAN(Close,6)*100",
    "alpha064": "SMA(MAX(Close-Delay(Close,1),0),24,1)/SMA(ABS(Close-Delay(Close,1)),24,1)*100",
    "alpha065": "SMA(((High+Low)/2-(Delay(High,1)+Delay(Low,1))/2)*(High-Low)/Volume,15,2)",
    "alpha066": "(Sum(DTM,20)>Sum(DBM,20)?(Sum(DTM,20)-Sum(DBM,20))/Sum(DTM,20):(Sum(DTM,20)=Sum(DBM,20)?0:(Sum(DTM,20)-Sum(DBM,20))/Sum(DBM,20)))",
    "alpha067": "STD(Amount,6)",
    "alpha068": "(Close-MEAN(Close,24))/MEAN(Close,24)*100",
    "alpha069": "SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,15,1)",
    "alpha070": "((TSRANK(DECAYLINEAR(DECAYLINEAR(Corr((Close),Volume,10),16),4),5)-RANK(DECAYLINEAR(Corr(VWAP,MEAN(Volume,30),4),3)))*-1)",
    "alpha071": "(Rank(Corr(SUM(((LOW*0.35)+(VWAP*0.65)),20),SUM(MEAN(Volume,40),20),7))+Rank(Corr(RANK(VWAP),RANK(Volume),6)))",
    "alpha072": "(BanchmarkIndexClose<BanchmarkIndexOpen,50)/Count(BanchmarkIndexClose<BanchmarkIndexOpen,50)",
    "alpha073": "STD(ABS((Close/Delay(Close,1)-1))/Volume,20)/MEAN(ABS((Close/Delay(Close,1)-1))/Volume,20)",
    "alpha074": "MIN(RANK(DECAYLINEAR(((((High+Low)/2)+High)-VWAP+High)),20)),RANK(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),3),6)))",
    "alpha075": "((High+Low+Close)/3-MA((High+Low+Close)/3,12))/(0.015*MEAN(ABS(Close-MEAN((High+Low+Close)/3,12)),12))",
    "alpha076": "SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100",
    "alpha077": "(Volume-Delay(Volume,5))/Delay(Volume,5)*100",
    "alpha078": "SMA(Volume,21,2)",
    "alpha079": "SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,20,1)",
    "alpha080": "(-1*Rank(Coviance(Rank(High),RANK(Volume),5)))",
    "alpha081": "SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),20)",
    "alpha082": "(TSRANK((Volume/MEAN(Volume,20)),20)*TSRANK((-1*Delta(Close,7)),8))",
    "alpha083": "((0.25<(((Delay(Close,20)-Delay(Close,10))/10)-((Delay(Close,10)-Close)/10)))?(-1*1):(((((Delay(Close,20)-Delay(Close,10))/10)-((Delay(Close,10)-Close)/10))<0)?1:((-1*1)*(Close-Delay(Close,1)))))",
    "alpha084": "((RANK(DECAYLINEAR(Delta(VWAP,4),7))+TSRANK(DECAYLINEAR(((((LOW*0.9)+(LOW*0.1))-VWAP)/(Open-((High+Low)/2))),11),7))*-1)",
    "alpha085": "(Close-Delay(Close,20))/Delay(Close,20)*100",
    "alpha086": "2*(SMA(Close,13,2)-SMA(Close,27,2)-SMA(SMA(Close,13,2)-SMA(Close,27,2),10,2))",
    "alpha087": "(Rank(Corr(RANK(VWAP),RANK(Volume),5))*-1)",
    "alpha088": "((Rank((Close-MAX(Close,5)))*Rank(Corr((MEAN(Volume,40)),LOW,5)))*-1)",
    "alpha089": "(MAX(RANK(DECAYLINEAR(Delta(((Close*0.35)+(VWAP*0.65)),2),3)),TSRANK(DECAYLINEAR(ABS(Corr((MEAN(Volume,180)),Close,13)),5),15))*-1)",
    "alpha090": "SUM((Open>=Delay(Open,1)?0:MAX((Open-Low),(Open-Delay(Open,1)))),20)",
    "alpha091": "SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),30)",
    "alpha092": "STD(Amount,20)",
    "alpha093": "SMA(SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1),3,1)",
    "alpha094": "STD(Volume,10)",
    "alpha095": "((((Delta((Sum(Close,100)/100),100)/Delay(Close,100))<0.05)||((Delta((Sum(Close,100)/100),100)/Delay(Close,100))==0.05))?(-1*(Close-TSMin(Close,100))):(-1*Delta(Close,3)))",
    "alpha096": "(-1*Rank(Coviance(Rank(Close),Rank(Volume),5)))",
    "alpha097": "STD(Volume,20)",
    "alpha098": "((Rank(Corr(Close, SUM(MEAN(Volume,30), 37), 15)) < Rank(Corr(Rank(((High * 0.1) + (VWAP * 0.9))), Rank(Volume), 11))) * -1)",
    "alpha099": "SMA(MAX(Volume-Delay(Volume,1),0),6,1)/SMA(ABS(Volume-Delay(Volume,1)),6,1)*100",
    "alpha100": "((20-LOWDAY(Low,20))/20)*100",
    "alpha101": "(-1 * (Delta(Corr(High,Volume,5),5) * Rank(STD(Close,20))))",
    "alpha102": "(-1*Corr(RANK(Open),RANK(Volume),10))",
    "alpha103": "Close-Delay(Close,20)",
    "alpha104": "(((-1*Rank((Open-Delay(High,1))))*Rank((Open-Delay(Close,1))))*Rank((Open-Delay(Low,1))))",
    "alpha105": "((Rank((High-MIN(High,2)))^Rank(Corr((VWAP),(MEAN(Volume,120)),6)))*-1)",
    "alpha106": "SMA(High-Low,10,2)/SMA(SMA(High-Low,10,2),10,2)",
    "alpha107": "SUM(MAX(0,High-Delay(Close,1)),20)/SUM(MAX(0,Delay(Close,1)-Low),20)*100",
    "alpha108": "SMA((Close-Low)-(High-Close))/(High-Low)*Volume,11,2)-SMA((Close-Low)-(High-Close))/(High-Low)*Volume,4,2)",
    "alpha109": "(SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)-SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12))/(SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)+SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12))*100",
    "alpha110": "(-1*((Rank((SUM(Delay(Close,5),20)/20))*Corr(Close,Volume,2))*Rank(Corr(Sum(Close,5),Sum(Close,20),2))))",
    "alpha111": "((Rank(Delta(((High-Low)/(Sum(Close,5)/5)),2))*Rank(RANK(Volume)))/(((High-Low)/(Sum(Close,5)/5))/(VWAP-Close)))",
    "alpha112": "(Rank(Corr(((High*0.9)+(Close*0.1)),MEAN(Volume,30),10))^Rank(Corr(TSRANK(((High+Low)/2),4),TSRANK(Volume,10),7)))",
    "alpha113": "REGBETA(Close,SEQUENCE,20)",
    "alpha114": "((TSRANK(Volume,32)*(1-TSRANK(((Close+High)-Low),16)))*(1-TSRANK(RET,32)))",
    "alpha115": "SUM(High-Open,20)/SUM(Open-Low,20)*100",
    "alpha116": "(Rank(DECAYLINEAR(Corr(VWAP,SUM(MEAN(Volume,5),26),5),7))-Rank(DECAYLINEAR(TSRANK(MIN(Corr(RANK(Open),RANK(MEAN(Volume,15)),21),9),7),8)))",
    "alpha117": "(Rank((VWAP-Close))/Rank((VWAP+Close)))",
    "alpha118": "((Rank((VWAP-MIN(VWAP,12)))^TSRANK(Corr(TSRANK(VWAP,20),TSRANK(MEAN(Volume,60),2),18),3))*-1)",
    "alpha119": "(SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2)-Delay(SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2),1))/Delay(SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2),1)",
    "alpha120": "((Rank(Corr(SUM(((High+Low)/2),20),SUM(MEAN(Volume,60),20),9))<Rank((Open-MIN(Open,14))))*-1)",
    "alpha121": "(Close-VWAP)/DECAYLINEAR(Rank(TSMax(Close,30)),2)",
    "alpha122": "(Rank(DECAYLINEAR(Corr((VWAP),MEAN(Volume,80),17),20))/Rank(DECAYLINEAR(Delta(((Close*0.5)+(VWAP*0.5)),3),16)))",
    "alpha123": "(Close+High+Low)/3",
    "alpha124": "(MEAN((100*(Close-MAX(Close,12))/(MAX(Close,12)))^2))^(1/2)",
    "alpha125": "100-(100/(1+SUM(((High+Low+Close)/3>Delay((High+Low+Close)/3,1)?(High+Low+Close)/3*Volume:0),14)/SUM(((High+Low+Close)/3<Delay((High+Low+Close)/3,1)?(High+Low+Close)/3*Volume:0),14)))",
    "alpha126": "SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12)",
    "alpha127": "(Rank(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),9),10))/Rank(DECAYLINEAR(Corr(RANK(VWAP),RANK(Volume),7),3)))",
    "alpha128": "(Rank(Delta(VWAP,1))^TSRANK(Corr(Close,MEAN(Volume,50),18),18))",
    "alpha129": "MEAN(Amount,20)",
    "alpha130": "((20-HIGHDAY(High,20))/20)*100-((20-LOWDAY(Low,20))/20)*100",
    "alpha131": "(Close-Delay(Close,12))/Delay(Close,12)*Volume",
    "alpha132": "-SMA(Delay(Close/Delay(Close,20),1),20,1)",
    "alpha133": "((-1*Rank(Delta(RET,3)))*Corr(Open,Volume,10))",
    "alpha134": "16*(Close-Delay(Close,1)+(Close-Open)/2+Delay(Close,1)-Delay(Open,1))/((ABS(High-Delay(Close,1))>ABS(Low-Delay(Close,1))&ABS(High-Delay(Close,1))>ABS(High-Delay(Low,1))?ABS(High-Delay(Close,1))+ABS(Low-Delay(Close,1))/2+ABS(Delay(Close,1)-Delay(Open,1))/4:(ABS(Low-Delay(Close,1))>ABS(High-Delay(Low,1))&ABS(Low-Delay(Close,1))>ABS(High-Delay(Close,1))?ABS(Low-Delay(Close,1))+ABS(High-Delay(Close,1))/2+ABS(Delay(Close,1)-Delay(Open,1))/4:ABS(High-Delay(Low,1))+ABS(Delay(Close,1)-Delay(Open,1))/4)))*MAX(ABS(High-Delay(Close,1)),ABS(Low-Delay(Close,1)))",
    "alpha135": "((Rank(DECAYLINEAR(Delta((((LOW*0.7)+(VWAP*0.3))),3),20))-TSRANK(DECAYLINEAR(TSRANK(Corr(TSRANK(Low,8),TSRANK(MEAN(Volume,60),17),5),19),16),7))*-1)",
    "alpha136": "(-1*Corr(Open,Volume,10))",
    "alpha137": "MIN(RANK(DECAYLINEAR(((RANK(Open)+RANK(Low))-(RANK(High)+RANK(Close))),8)),TSRANK(DECAYLINEAR(Corr(TSRANK(Close,8),TSRANK(MEAN(Volume,60),20),8),7),3))",
    "alpha138": "(Rank(Corr(RANK(High),RANK(MEAN(Volume,15)),9))*-1)",
    "alpha139": "(((-1*Rank(TSRANK(Close,10)))*Rank(Delta(Delta(Close,1),1)))*Rank(TSRANK((Volume/MEAN(Volume,20)),5)))",
    "alpha140": "Close>Delay(Close,1)?(Close-Delay(Close,1))/Delay(Close,1)*SELF:SELF",
    "alpha141": "SUMIF(ABS(Close/Delay(Close,1)-1)/Amount,20,Close<Delay(Close,1))/Count(Close<Delay(Close,1),20)",
    "alpha142": "(MEAN(Volume,9)-MEAN(Volume,26))/MEAN(Volume,12)*100",
    "alpha143": "MEAN((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2),20)*((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2))/SMA(((Close-Delay(Close,1))/Delay(Close,1)-((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2)))^2,60)",
    "alpha144": "REGBETA(MEAN(Close,12),SEQUENCE(12))",
    "alpha145": "((Rank(Corr((Open),SUM(MEAN(Volume,60),9),6))<Rank((Open-TSMin(Open,14))))*-1)",
    "alpha146": "REGBETA(FILTER(Close/Delay(Close,1)-1,BanchmarkIndexClose<Delay(BanchmarkIndexClose,1)),FILTER(BanchmarkIndexClose/Delay(BanchmarkIndexClose,1)-1,BanchmarkIndexClose<Delay(BanchmarkIndexClose,1)),252)",
    "alpha147": "(Close+High+Low)/3*Volume",
    "alpha148": "SMA(Close-Delay(Close,20),20,1)",
    "alpha149": "SMA(MEAN(Delay(SMA(Delay(Close/Delay(Close,9),1),9,1),1),12)-MEAN(Delay(SMA(Delay(Close/Delay(Close,9),1),9,1),1),26),9,1)",
    "alpha150": "(MEAN(Close,3)+MEAN(Close,6)+MEAN(Close,12)+MEAN(Close,24))/4",
    "alpha151": "(((VWAP-MIN(VWAP,16)))<(Corr(VWAP,MEAN(Volume,180),18)))",
    "alpha152": "SMA(Volume,13,2)-SMA(Volume,27,2)-SMA(SMA(Volume,13,2)-SMA(Volume,27,2),10,2)",
    "alpha153": "(MAX(RANK(DECAYLINEAR(Delta(VWAP,5),3)),RANK(DECAYLINEAR(((Delta(((Open*0.15)+(LOW*0.85)),2)/((Open*0.15)+(LOW*0.85)))-1),3)))-1)",
    "alpha154": "(MIN(PROD(RANK(RANK(LOG(SUM(TSMin(RANK(RANK((-1*Rank(Delta((Close-1),5))))),2),1)))),1),5)+TSRANK(Delay((-1*RET),6),5))",
    "alpha155": "((High-SMA(Close,15,2))-(Low-SMA(Close,15,2)))/Close",
    "alpha156": "((Close-SUM(MIN(Low,Delay(Close,1)),6))/SUM(MAX(High,Delay(Close,1))-MIN(Low,Delay(Close,1)),6)*1224+(Close-SUM(MIN(Low,Delay(Close,1)),12))/SUM(MAX(High,Delay(Close,1))-MIN(Low,Delay(Close,1)),12)*624+(Close-SUM(MIN(Low,Delay(Close,1)),24))/SUM(MAX(High,Delay(Close,1))-MIN(Low,Delay(Close,1)),24)*624)/100",
    "alpha157": "SMA((Close<=Delay(Close,1)?STD(Close,20):0),20,1)",
    "alpha158": "MEAN(MAX(MAX((High-Low),ABS(Delay(Close,1)-High)),ABS(Delay(Close,1)-Low)),12)",
    "alpha159": "(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100-MIN(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100,12))/(MAX(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100,12)-MIN(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100,12))",
    "alpha160": "Rank(((((-1*RET)*MEAN(Volume,20))*VWAP)*(High-Close)))",
    "alpha161": "SMA((((Close>Delay(Close,1))?1/(Close-Delay(Close,1)):1)-MIN(((Close>Delay(Close,1))?1/(Close-Delay(Close,1)):1),12))/(High-Low)*100,13,2)",
    "alpha162": "MAX(SUMAC(Close-MEAN(Close,48)))-MIN(SUMAC(Close-MEAN(Close,48)))/STD(Close,48)",
    "alpha163": "-20*(20-1)**1.5*SUM(Close/Delay(Close,1)-1-MEAN(Close/Delay(Close,1)-1,20),20)/((20-1)*(20-2)*(SUM((Close/Delay(Close,1),20)^2,20))**1.5)",
    "alpha164": "SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)",
    "alpha165": "MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),20)",
    "alpha166": "(-1*Volume/MEAN(Volume,20))",
    "alpha167": "SMA(MEAN(Delay(SMA(Close-Delay(Close,1),9,1),1),12)-MEAN(Delay(SMA(Close-Delay(Close,1),9,1),1),26),10,1)",
    "alpha168": "((((Rank((1/Close))*Volume)/MEAN(Volume,20))*((High*Rank((High-Close)))/(SUM(High,5)/5)))-Rank((VWAP-Delay(VWAP,5))))",
    "alpha169": "((-1*((Low-Close)*(Open**5)))/((Close-High)*(Close**5)))",
    "alpha170": "MEAN(ABS(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6)",
    "alpha171": "3*SMA(Close,13,2)-2*SMA(SMA(Close,13,2),13,2)+SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2)",
    "alpha172": "SMA((Close>Delay(Close,1)?STD(Close,20):0),20,1)",
    "alpha173": "MEAN(MAX(MAX((High-Low),ABS(Delay(Close,1)-High)),ABS(Delay(Close,1)-Low)),6)",
    "alpha174": "Corr(Rank(((Close-TSMin(Low,12))/(TSMax(High,12)-TSMin(Low,12)))),RANK(Volume),6)",
    "alpha175": "((20-HIGHDAY(High,20))/20)*100",
    "alpha176": "(Close-Delay(Close,1))/Delay(Close,1)*Volume",
    "alpha177": "(Rank(Corr(VWAP,Volume,4))*Rank(Corr(RANK(Low),RANK(MEAN(Volume,50)),12)))",
    "alpha178": "((MEAN(Volume,20)<Volume)?((-1*TSRANK(ABS(Delta(Close,7)),60))*SIGN(Delta(Close,7))):(-1*Volume))",
    "alpha179": "SUM(((Close/Delay(Close,1)-1)-MEAN((Close/Delay(Close,1)-1),20))-(BanchmarkIndexClose-MEAN(BanchmarkIndexClose,20))^2,20)/SUM((BanchmarkIndexClose-MEAN(BanchmarkIndexClose,20))^3)",
    "alpha180": "Count((Close>Open&BanchmarkIndexClose>BanchmarkIndexOpen)OR(Close<Open&BanchmarkIndexClose<BanchmarkIndexOpen),20)/20",
    "alpha181": "MAX(SUMAC(Close-MEAN(Close,24)))-MIN(SUMAC(Close-MEAN(Close,24)))/STD(Close,24)",
    "alpha182": "(Rank(Corr(Delay((Open-Close),1),Close,200))+Rank((Open-Close)))",
    "alpha183": "COUNT((CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0)/SUM(CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0,20)>0.5,20)/20",
    "alpha184": "Rank((-1*((1-(Open/Close))^2)))",
    "alpha185": "MEAN(ABS(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6)+Delay(MEAN(ABS(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6),6))/2",
    "alpha186": "SUM((Open<=Delay(Open,1)?0:MAX((High-Open),(Open-Delay(Open,1)))),20)",
    "alpha187": "((High-Low-SMA(High-Low,11,2))/SMA(High-Low,11,2))*100",
    "alpha188": "MEAN(ABS(Close-MEAN(Close,6)),6)",
    "alpha189": "LOG((Count(Close/Delay(Close,1)-1>((Close/Delay(Close,19))**(1/20)-1),20)-1)*(SUMIF(((Close/Delay(Close,1)-1-(Close/Delay(Close,19))**(1/20)-1)^2,20,Close/Delay(Close,1)-1<(Close/Delay(Close,19))**(1/20)-1))/((Count((Close/Delay(Close,1)-1<(Close/Delay(Close,19))**(1/20)-1),20))*(SUMIF((Close/Delay(Close,1)-1-((Close/Delay(Close,19))**(1/20)-1))^2,20,Close/Delay(Close,1)-1>(Close/Delay(Close,19))**(1/20)-1))))",
    "alpha190": "((Corr(MEAN(Volume,20),Low,5)+((High+Low)/2))-Close)",
    "alpha191": "SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1)-Delay(SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1),1)",
}


def _sma(series: pd.Series, n: int, m: int) -> pd.Series:
    """Exponential moving average in the style of Chinese SMA: SMA(X, N, M) = (M*X + (N-M)*SMA_prev) / N."""
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if len(series) == 0:
        return result
    first_pos = series.first_valid_index()
    if first_pos is None:
        return result
    first_loc = series.index.get_loc(first_pos)
    result.iloc[first_loc] = series.iloc[first_loc]
    for i in range(first_loc + 1, len(series)):
        if pd.isna(series.iloc[i]):
            if not pd.isna(result.iloc[i - 1]):
                result.iloc[i] = result.iloc[i - 1]
        else:
            prev_val = (
                result.iloc[i - 1]
                if not pd.isna(result.iloc[i - 1])
                else series.iloc[i]
            )
            result.iloc[i] = (m * series.iloc[i] + (n - m) * prev_val) / n
    return result


