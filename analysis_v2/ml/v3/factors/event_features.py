"""事件特征：涨停/连板/封板/炸板/一字板/龙头情绪（事件驱动）。

参考自聚宽社区策略汇总报告 §11.1
(`analysis_v2/ml/strategy_patterns_summary.md`)。

所有因子按 instrument 分组,只用历史数据(无未来信息)。

涨跌停价规则:
- 主板普通: +10% (含 ST: +5%)
- 科创板/创业板 (代码前缀 30/68): +20%
- 若输入 df 有 'high_limit' 列,优先用;否则按 prev_close × (1 + 板块比率) 估算。

注:
- ST 状态无法靠代码前缀识别。若调用方有 is_st 列,应在 df 中直接覆盖 high_limit。
- 三套连板算法 (§11.1.2: 逐天累加 / run-length / 累积重置) 本文件只实现最常用的
  run-length,即"截至当日的当前连击数"。其余两套留作 TODO。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from analysis_v2.ml.v3.factors.factor_registry import FACTOR_REGISTRY, FactorMeta

logger = logging.getLogger(__name__)


# ── 涨跌停价推断 ──────────────────────────────────────────────────────────────


_LIMIT_UP_RATIO_DEFAULT = 0.10  # 主板普通股
_LIMIT_UP_RATIO_STAR = 0.20  # 科创板/创业板 (前缀 30 / 68)


def _infer_limit_price(
    prev_close: pd.Series, instrument: pd.Series | None = None
) -> pd.Series:
    """从前收盘价估算涨停价。

    按代码前缀判定板块: 30/68xx 用 20%,其余默认 10%。
    """
    ratio = pd.Series(_LIMIT_UP_RATIO_DEFAULT, index=prev_close.index)
    if instrument is not None:
        code_str = instrument.astype(str)
        is_star = code_str.str.startswith(("30", "68"))
        ratio = ratio.where(~is_star, _LIMIT_UP_RATIO_STAR)
    return prev_close * (1 + ratio)


def _limit_prices(df: pd.DataFrame) -> pd.Series | None:
    """返回 high_limit 列;若缺失,从前收盘价 + 板块规则推断。

    基础列都缺失时返回 None,因子应当返回 NaN 占位。
    """
    if "high_limit" in df.columns:
        return df["high_limit"]
    if "prev_close" in df.columns:
        return _infer_limit_price(df["prev_close"], df.get("instrument"))
    return None


# ── 个股级因子 ────────────────────────────────────────────────────────────────


def compute_limit_up_flag(df: pd.DataFrame) -> pd.Series:
    """封板标志。今日 close 触及涨停 (1/0)。

    报告 §11.1.1 "封板识别": close == high_limit。
    容差 1e-6 处理浮点误差。
    """
    out = pd.Series(np.nan, index=df.index)
    limits = _limit_prices(df)
    if limits is not None and "close" in df.columns:
        out = (df["close"] >= limits - 1e-6).astype(float)
    return out


def compute_break_limit_up(df: pd.DataFrame) -> pd.Series:
    """炸板标志。盘中触及涨停但收盘未封住。

    报告 §11.1.1: high >= high_limit AND close < high_limit。
    higher_is_better=False —— 炸板通常意味弱势。
    """
    out = pd.Series(np.nan, index=df.index)
    limits = _limit_prices(df)
    if limits is not None and {"high", "close"}.issubset(df.columns):
        hit = df["high"] >= limits - 1e-6
        not_sealed = df["close"] < limits - 1e-6
        out = (hit & not_sealed).astype(float)
    return out


def compute_one_word_board(df: pd.DataFrame) -> pd.Series:
    """一字板标志。开盘即封死至收盘 (low == high_limit)。

    报告 §11.1.1 "一字板识别"。
    """
    out = pd.Series(np.nan, index=df.index)
    limits = _limit_prices(df)
    if limits is not None and "low" in df.columns:
        out = (df["low"] >= limits - 1e-6).astype(float)
    return out


def _consecutive_one(s: pd.Series) -> pd.Series:
    """对单只股票的 0/1 序列计算"截至当日的连击数"。

    Run-length 算法: 1 开始累计,遇到 0 重置。
    """
    result: list[int] = []
    run = 0
    for v in s.fillna(0).values:
        if v >= 1:
            run += 1
        else:
            run = 0
        result.append(run)
    return pd.Series(result, index=s.index)


def compute_consecutive_limit_up(df: pd.DataFrame) -> pd.Series:
    """连板计数。截至当日向前最大连续涨停次数 (run-length)。

    报告 §11.1.2 三套算法中实现最常用的 run-length。
    返回"截至当日"的连击数;在排序与最大连击数等价 (跨连板段比较)。

    依赖列: close (内部推断涨跌停价)。
    """
    flag = compute_limit_up_flag(df)
    if flag.isna().all():
        return pd.Series(np.nan, index=df.index)
    sorted_df = df.assign(_flag=flag).sort_values(["instrument", "trade_date"])
    return sorted_df.groupby("instrument")["_flag"].transform(_consecutive_one)


# ── 反包分歧 (截面) ───────────────────────────────────────────────────────────
# 报告 §11.3 共性条件链: 反包确认需要 current > prev_close*1.05 + 现价 > 开盘 + 未封板。
# 注: 分歧识别里的 count_limit_num(stock, context) 是跨截面函数,这里只取价量条件。
# 分歧类型:
#   首阴分歧 (龙头首阴战法) : close < high * 0.976 且 close >= prev_close
#                              且 open == high
#   缩量分歧               : latest_vol < prev_vol * 0.75
#   反包确认 (分歧转一致)   : current > prev_close * 1.05 且 > day_open
#                              且 < high_limit


def compute_first_negative_divergence(df: pd.DataFrame) -> pd.Series:
    """龙头首阴分歧 (报告 §11.3.1 "首阴分歧" 行的简化版)。

    价量条件:
      close < high * 0.976  (回撤 2.4% 以上)
      close >= prev_close   (未跌破前收)
      open == high          (开盘即当日最高 - 光头阴线)

    依赖列: open / high / close / prev_close。
    """
    out = pd.Series(np.nan, index=df.index)
    if {"open", "high", "close", "prev_close"}.issubset(df.columns):
        cond = (
            (df["close"] < df["high"] * 0.976)
            & (df["close"] >= df["prev_close"])
            & (df["open"] == df["high"])
        )
        out = cond.astype(float)
    return out


def compute_shrink_divergence(df: pd.DataFrame) -> pd.Series:
    """缩量分歧 (报告 §11.3.1 "缩量分歧")。

    量缩条件: 今日成交量 < 昨日成交量 * 0.75。
    用于识别"涨停次日量萎缩"的弱势股票。
    注: 这里默认 df 中 `volume` 是当日量, `prev_volume` (或 volume.shift(1))
        已在外层流水线算好。

    依赖列: volume / prev_volume。
    """
    out = pd.Series(np.nan, index=df.index)
    if {"volume", "prev_volume"}.issubset(df.columns):
        out = (df["volume"] < df["prev_volume"] * 0.75).astype(float)
    return out


def compute_reverse_bullish_confirm(df: pd.DataFrame) -> pd.Series:
    """反包确认 (分歧转一致, 报告 §11.3.2 共性条件链)。

    五个 5+ 策略共享的模板:
      current > prev_close * 1.05   (涨幅>5%, 突破确认)
      current > day_open            (日内转强)
      current < high_limit          (未封板)

    参数变体 (报告 §11.3.2 表):
      > 5% 涨幅阈值 + 09:40-11:20  时间窗口 + 涨停次数 > 10
      > 5% 涨幅阈值 + 盘中 全天
      > 6% 涨幅阈值 + 09:55 前
      > 3% 涨幅阈值 + 09:40-11:20
      > 0% 涨幅阈值 + 竞价涨幅 1-6%
    本函数只取日频价量条件部分,时间窗口与策略参数由调用方控制。

    依赖列: open / close / prev_close (close ≈ current)。
    """
    out = pd.Series(np.nan, index=df.index)
    if {"open", "close", "prev_close"}.issubset(df.columns):
        limits = _limit_prices(df)
        if limits is not None:
            cond = (
                (df["close"] > df["prev_close"] * 1.05)
                & (df["close"] > df["open"])
                & (df["close"] < limits - 1e-6)
            )
            out = cond.astype(float)
    return out


# ── 集合竞价 (截面, 等数据接通) ───────────────────────────────────────────────
# 报告 §11.2 三层:
#   L1 竞价量比 (5+策略共用阈值 0.03)
#   L2 竞价涨幅区间 (高开型 0-6% / 低开型 -4.5~-3% / 弱转强 -2%~+9%)
#   L3 a1_p 趋势 (秒级 tick)
#
# 当前 BaoStock / THSQuant 适配器 get_call_auction 返回空,EastMoney/Tushare 有实现。
# 此处先实现 L1/L2 函数,等数据通路接通后即可获取数值;目前对缺列的 df 返回 NaN。


def compute_auction_volume_ratio(df: pd.DataFrame) -> pd.Series:
    """竞价量比 = 当日集合竞价成交量 / 昨日总成交量 (报告 §11.2.1)。

    报告里 5+ 策略共享阈值 0.03 (3%),无例外。
    缺失列时返回 NaN,等 data adapter 接通。
    """
    out = pd.Series(np.nan, index=df.index)
    if {"auction_volume", "prev_volume"}.issubset(df.columns):
        out = df["auction_volume"] / df["prev_volume"].replace(0, np.nan)
    return out


def compute_auction_open_change(df: pd.DataFrame) -> pd.Series:
    """竞价涨幅 = (auction_open - prev_close) / prev_close (报告 §11.2.2)。

    用法说明: 报告给的"高开型 0%~6%"指 open_pct 在 [0, 0.06] 之间。
    此因子返回小数,如 0.045 代表 +4.5%;调用方用 between(0, 0.06) 即可。
    缺失列时返回 NaN,等 data adapter 接通。
    """
    out = pd.Series(np.nan, index=df.index)
    if {"auction_open", "prev_close"}.issubset(df.columns):
        out = (df["auction_open"] - df["prev_close"]) / df["prev_close"].replace(
            0, np.nan
        )
    return out


# ── 市场级因子 (截面) ─────────────────────────────────────────────────────────


def compute_market_limit_up_size(df: pd.DataFrame) -> pd.Series:
    """每日涨停股票总数。市场级,同日所有 instrument 同值。

    报告 §11.1.3 "情绪高度" 的输入之一: len(hl_list)。
    """
    flag = compute_limit_up_flag(df)
    if flag.isna().all():
        return pd.Series(np.nan, index=df.index)
    return (
        df.assign(_flag=flag.fillna(0)).groupby("trade_date")["_flag"].transform("sum")
    )


def compute_market_max_consecutive(df: pd.DataFrame) -> pd.Series:
    """每日市场最高连板数 ("情绪高度" = emo = M)。

    报告 §11.1.3: ccd['count'].max()。
    越大情绪越高;0 表示无涨停。
    """
    cons = compute_consecutive_limit_up(df)
    if cons.isna().all():
        return pd.Series(np.nan, index=df.index)
    return (
        df.assign(_cons=cons.fillna(0)).groupby("trade_date")["_cons"].transform("max")
    )


def compute_market_promotion_rate(df: pd.DataFrame) -> pd.Series:
    """市场晋级率 = 最高板数 / 涨停总数。

    报告 §11.1.3: r = 100 * len(CCD) / len(hl_list)。
    衡量"齐涨 vs 独食":晋级率 100% 表示全部涨停股都是最高板龙头。

    返回 0~1 之间的小数 (报告用的是百分数,此处省略 % 转化)。
    """
    mx = compute_market_max_consecutive(df)
    sz = compute_market_limit_up_size(df)
    rate = (mx / sz.replace(0, np.nan)).fillna(0.0)
    return rate.reindex(df.index)


# ── 形态识别 (报告 §11.3.3 / §11.3.4 / §11.6.3) ──────────────────────────────
# 报告 §11.9.1 缠论也提到 顶底分型 (3 K线比较), 本模块只实现最常被因子化的
# 三类: 底分型突破 / 锤型低开探底涨停 / 北向布林带 (含多周期共振)。


def _per_instrument_rolling(
    s: pd.Series, instrument: pd.Series, window: int, agg: str = "mean"
) -> pd.Series:
    """对每只 instrument 独立做 rolling(window).mean / .std。

    返回与原索引对齐的 Series (groupby rolling 默认会把 instrument 升级到
    MultiIndex, 这里 reset 回原索引)。
    """
    grp = s.groupby(instrument).rolling(window, min_periods=1)
    out = getattr(grp, agg)().reset_index(level=0, drop=True)
    return out.reindex(s.index)


def _per_instrument_shift(s: pd.Series, instrument: pd.Series, k: int) -> pd.Series:
    """按 instrument 独立 shift(k), 避免跨股票 leak。"""
    return s.groupby(instrument).shift(k)


def compute_bottom_reversal_pattern(df: pd.DataFrame) -> pd.Series:
    """底分型突破形态 (报告 §11.3.3)。

    三日条件链 (T-3 / T-2 / T-1, 信号在 T-1 当日 close 后发出):
        T-3: close == high_limit              (涨停)
        T-2: |实体|/close < 2.5%              (十字星)
             (high-low)/close < 8%             (窄振幅)
             close > MA60                      (在 MA60 上方)
        T-1: open > close.shift(1) × 1.02      (高开 >2%)
             close > close.shift(2) × 1.07     (突破 T-3 收盘 7%+)

    注: 报告原文最后一行公式写的是 `df_close_three > df_close_two * 1.07`
        (T-3 > T-2), 与注释 "T-1 收盘 > T-3 收盘 × 1.07" 不一致。本实现
        以注释为准 (T-1 close > T-3 close × 1.07), 因为这才符合
        "T-1 突破 T-3 高点" 的语义。

    依赖列: open / high / low / close / prev_close / instrument。
    """
    out = pd.Series(np.nan, index=df.index)
    needed = {"open", "high", "low", "close", "prev_close"}
    if not needed.issubset(df.columns) or "instrument" not in df.columns:
        return out
    limits = _limit_prices(df)
    if limits is None:
        return out

    inst = df["instrument"]
    close_t3 = _per_instrument_shift(df["close"], inst, 3)
    limits_t3 = _per_instrument_shift(limits, inst, 3)

    open_t2 = _per_instrument_shift(df["open"], inst, 2)
    close_t2 = _per_instrument_shift(df["close"], inst, 2)
    high_t2 = _per_instrument_shift(df["high"], inst, 2)
    low_t2 = _per_instrument_shift(df["low"], inst, 2)
    ma60_t2 = _per_instrument_rolling(df["close"], inst, 60, "mean").shift(2)

    cond_t3 = close_t3 >= limits_t3 - 1e-6
    body_t2 = (close_t2 - open_t2).abs()
    rate_body_t2 = body_t2 / close_t2.replace(0, np.nan)
    rate_range_t2 = (high_t2 - low_t2) / close_t2.replace(0, np.nan)
    cond_t2 = (rate_body_t2 < 0.025) & (rate_range_t2 < 0.08) & (close_t2 > ma60_t2)
    cond_t1 = (df["open"] > close_t2 * 1.02) & (df["close"] > close_t3 * 1.07)
    return (cond_t3 & cond_t2 & cond_t1).astype(float)


def compute_hammer_pattern(df: pd.DataFrame) -> pd.Series:
    """锤型结构 (低开探底涨停, 报告 §11.3.4)。

    当日条件:
        open  < high × 0.95                  (低开, open 未达日高)
        close == high_limit                   (收盘涨停)
        open  > prev_close × 0.986            (开盘未大幅低开)
        low   < prev_close × 0.92             (盘中深跌 >8%)
        8 日内 涨停 计数 ≤ 5                  (过滤短线已爆炒过的票)
        30 日内涨停 计数 ≤ 4                  (同上)

    涨停计数 (limit_up_flag) 由本模块内联计算, 不依赖其他因子。

    依赖列: open / high / low / close / prev_close / instrument。
    """
    out = pd.Series(np.nan, index=df.index)
    needed = {"open", "high", "low", "close", "prev_close"}
    if not needed.issubset(df.columns) or "instrument" not in df.columns:
        return out
    limits = _limit_prices(df)
    if limits is None:
        return out

    inst = df["instrument"]
    is_limit = (df["close"] >= limits - 1e-6).astype(float)
    limit_8d = _per_instrument_rolling(is_limit, inst, 8, "sum")
    limit_30d = _per_instrument_rolling(is_limit, inst, 30, "sum")

    cond = (
        (df["open"] < df["high"] * 0.95)
        & (df["close"] >= limits - 1e-6)
        & (df["open"] > df["prev_close"] * 0.986)
        & (df["low"] < df["prev_close"] * 0.92)
        & (limit_8d <= 5)
        & (limit_30d <= 4)
    )
    return cond.astype(float)


def compute_northbound_bollinger_signal(
    df: pd.DataFrame, *, window: int = 20, stdev_n: float = 2.0
) -> pd.Series:
    """北向资金布林带 (报告 §11.6.3)。

    对每只 instrument, 用最近 `window` 日的 net_amount 计算布林带:
        mid   = rolling mean
        upper = mid + stdev_n × stdev
        lower = mid - stdev_n × stdev

    信号:
        +1 当日  net_amount > upper  (上轨突破, BUY)
        -1 当日  net_amount < lower  (下轨跌破, SELL)
         0 其它                     (中性)

    参数变体 (报告 §11.6.3): window=20~252, stdev_n=1.5~2.0。

    依赖列: net_amount / instrument。
    """
    out = pd.Series(np.nan, index=df.index)
    if "net_amount" not in df.columns or "instrument" not in df.columns:
        return out

    inst = df["instrument"]
    mid = _per_instrument_rolling(df["net_amount"], inst, window, "mean")
    sd = _per_instrument_rolling(df["net_amount"], inst, window, "std")
    upper = mid + stdev_n * sd
    lower = mid - stdev_n * sd

    sig = pd.Series(0, index=df.index, dtype=float)
    sig[df["net_amount"] > upper] = 1.0
    sig[df["net_amount"] < lower] = -1.0
    return sig


def compute_northbound_bollinger_composite(
    df: pd.DataFrame,
    *,
    windows: tuple[int, ...] = (252, 150, 80, 20),
    stdev_n: float = 2.0,
) -> pd.Series:
    """多周期北向布林带共振 (报告 §11.6.4)。

    同时算 252/150/80/20 四种周期的布林带, 统计:
        buy_count  = sum(window 上轨突破)
        sell_count = sum(window 下轨跌破)

    复合信号:
        +1 当日 buy_count  ≥ 3        (≥3 条上轨突破, BUY)
        -1 当日 sell_count ≥ 2        (≥2 条下轨跌破, SELL)
         0 其它                      (中性)

    注: BUY/SELL 阈值不对称 (3 vs 2) — 沿用报告原文, 不要轻易调成对称。

    依赖列: net_amount / instrument。
    """
    out = pd.Series(np.nan, index=df.index)
    if "net_amount" not in df.columns or "instrument" not in df.columns:
        return out

    inst = df["instrument"]
    buy_count = pd.Series(0, index=df.index, dtype=float)
    sell_count = pd.Series(0, index=df.index, dtype=float)
    for w in windows:
        mid = _per_instrument_rolling(df["net_amount"], inst, w, "mean")
        sd = _per_instrument_rolling(df["net_amount"], inst, w, "std")
        upper = mid + stdev_n * sd
        lower = mid - stdev_n * sd
        buy_count = buy_count + (df["net_amount"] > upper).astype(float)
        sell_count = sell_count + (df["net_amount"] < lower).astype(float)

    sig = pd.Series(0, index=df.index, dtype=float)
    sig[buy_count >= 3] = 1.0
    sig[sell_count >= 2] = -1.0
    return sig


# ── 注册到 FACTOR_REGISTRY ────────────────────────────────────────────────────


_EVENT_FACTORS: list[FactorMeta] = [
    FactorMeta(
        name="limit_up_flag",
        family="event",
        description="封板标志（close 触及涨停）",
        compute_fn=compute_limit_up_flag,
        higher_is_better=True,
        requires_cols=["close"],
    ),
    FactorMeta(
        name="break_limit_up",
        family="event",
        description="炸板标志（盘中涨停但收盘未封住）",
        compute_fn=compute_break_limit_up,
        higher_is_better=False,
        requires_cols=["close", "high"],
    ),
    FactorMeta(
        name="one_word_board",
        family="event",
        description="一字板标志（开盘即封死至收盘）",
        compute_fn=compute_one_word_board,
        higher_is_better=True,
        requires_cols=["close", "low"],
    ),
    FactorMeta(
        name="consecutive_limit_up",
        family="event",
        description="连板计数（截至当日向前最大连续涨停）",
        compute_fn=compute_consecutive_limit_up,
        higher_is_better=True,
        requires_cols=["close"],
    ),
    FactorMeta(
        name="market_limit_up_size",
        family="event",
        description="每日市场涨停股票总数",
        compute_fn=compute_market_limit_up_size,
        higher_is_better=True,
        requires_cols=["close"],
    ),
    FactorMeta(
        name="market_max_consecutive",
        family="event",
        description="每日市场最高连板数（情绪高度 emo）",
        compute_fn=compute_market_max_consecutive,
        higher_is_better=True,
        requires_cols=["close"],
    ),
    FactorMeta(
        name="market_promotion_rate",
        family="event",
        description="市场晋级率 = 最高板数 / 涨停总数",
        compute_fn=compute_market_promotion_rate,
        higher_is_better=False,
        requires_cols=["close"],
    ),
    FactorMeta(
        name="first_negative_divergence",
        family="event",
        description="龙头首阴分歧（光头阴线, 跌破前高但守住前收）",
        compute_fn=compute_first_negative_divergence,
        higher_is_better=False,
        requires_cols=["open", "high", "close", "prev_close"],
    ),
    FactorMeta(
        name="shrink_divergence",
        family="event",
        description="缩量分歧（今日量 < 昨日量 × 0.75）",
        compute_fn=compute_shrink_divergence,
        higher_is_better=False,
        requires_cols=["volume", "prev_volume"],
    ),
    FactorMeta(
        name="reverse_bullish_confirm",
        family="event",
        description="反包确认（>5% 涨幅 + 突破开盘 + 未封板, 共性条件链）",
        compute_fn=compute_reverse_bullish_confirm,
        higher_is_better=True,
        requires_cols=["open", "close", "prev_close"],
    ),
    FactorMeta(
        name="auction_volume_ratio",
        family="event",
        description="竞价量比 = auction_volume / prev_volume（缺失列时 NaN）",
        compute_fn=compute_auction_volume_ratio,
        higher_is_better=True,
        requires_cols=["auction_volume", "prev_volume"],
    ),
    FactorMeta(
        name="auction_open_change",
        family="event",
        description=(
            "竞价涨幅 = (auction_open - prev_close) / prev_close（缺失列时 NaN）"
        ),
        compute_fn=compute_auction_open_change,
        higher_is_better=True,
        requires_cols=["auction_open", "prev_close"],
    ),
    FactorMeta(
        name="bottom_reversal_pattern",
        family="event",
        description=(
            "底分型突破 (T-3 涨停 + T-2 十字星 + T-1 高开突破 7%, 报告 §11.3.3)"
        ),
        compute_fn=compute_bottom_reversal_pattern,
        higher_is_better=True,
        requires_cols=["open", "high", "low", "close", "prev_close", "instrument"],
    ),
    FactorMeta(
        name="hammer_pattern",
        family="event",
        description="锤型低开探底涨停 (报告 §11.3.4, 含 8d/30d 涨停数过滤)",
        compute_fn=compute_hammer_pattern,
        higher_is_better=True,
        requires_cols=["open", "high", "low", "close", "prev_close", "instrument"],
    ),
    FactorMeta(
        name="northbound_bollinger_signal",
        family="event",
        description=(
            "北向布林带单周期信号 +1/-1/0 (报告 §11.6.3, 默认 window=20, stdev=2)"
        ),
        compute_fn=compute_northbound_bollinger_signal,
        higher_is_better=True,
        requires_cols=["net_amount", "instrument"],
    ),
    FactorMeta(
        name="northbound_bollinger_composite",
        family="event",
        description=(
            "北向布林带多周期共振 (252/150/80/20, BUY≥3 / SELL≥2, 报告 §11.6.4)"
        ),
        compute_fn=compute_northbound_bollinger_composite,
        higher_is_better=True,
        requires_cols=["net_amount", "instrument"],
    ),
]


for _meta in _EVENT_FACTORS:
    FACTOR_REGISTRY.register(_meta)


__all__ = [
    "compute_auction_open_change",
    "compute_auction_volume_ratio",
    "compute_bottom_reversal_pattern",
    "compute_break_limit_up",
    "compute_consecutive_limit_up",
    "compute_first_negative_divergence",
    "compute_hammer_pattern",
    "compute_limit_up_flag",
    "compute_market_limit_up_size",
    "compute_market_max_consecutive",
    "compute_market_promotion_rate",
    "compute_northbound_bollinger_composite",
    "compute_northbound_bollinger_signal",
    "compute_one_word_board",
    "compute_reverse_bullish_confirm",
    "compute_shrink_divergence",
]
