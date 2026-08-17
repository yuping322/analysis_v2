"""
因子时序增强 — 多因子选股回测
聚宽平台可运行版本

逻辑：
  每月调仓，从沪深300+中证500+中证1000中选因子复合得分最高的 top_n 只
  因子权重基于时序增强分析结论（动量复苏 + 低波反转 + 资金流改善）

因子权重配比：
  ROC120     20%  长线动量复苏（Strong Buy, 位置9%）
  ROC60      15%  中线动量跟随（Strong Buy, 位置12%）
  Price1M    10%  短线动量
  antiVol20  15%  低波异象（所有波动因子超卖复苏）
  Beta       10%  Beta反转信号
  MFI14      10%  资金流向改善
  CCI20      10%  超买超卖
  turn_std   10%  换手率稳定性

调仓频率：每月（20交易日）
基准：沪深300（000300.XSHG）
"""

import numpy as np
import pandas as pd


def initialize(context):
    g.top_n = 30
    g.min_listing_days = 365
    g.rebalance_interval = 20  # 交易日
    g.last_rebalance_day = None

    g.factor_weights = {
        "ROC120": 0.20,
        "ROC60": 0.15,
        "Price1M": 0.10,
        "antiVol20": 0.15,
        "beta": 0.10,
        "MFI14": 0.10,
        "CCI20": 0.10,
        "turn_std": 0.10,
    }

    g.base_universe = sorted(
        set(
            get_index_stocks("000300.XSHG")
            + get_index_stocks("000905.XSHG")
            + get_index_stocks("000852.XSHG")
        )
    )

    set_benchmark("000300.XSHG")
    set_option("use_real_price", True)
    log.info(
        "初始化 | top_n=%s 因子数=%s 池=%s",
        g.top_n,
        len(g.factor_weights),
        len(g.base_universe),
    )


# ─── 定时任务 ──────────────────────────────────────────────────


def handle_data(context, data):
    """每日运行，到调仓间隔后执行。"""
    today = context.current_dt.date()
    if g.last_rebalance_day is None:
        do_rebalance(context)
        return

    trade_days = get_trade_days(g.last_rebalance_day, today)
    elapsed = len(trade_days) - 1
    if elapsed >= g.rebalance_interval:
        do_rebalance(context)


# ─── 核心调仓 ──────────────────────────────────────────────────


def do_rebalance(context):
    today = context.current_dt
    log.info("=" * 50)
    log.info("调仓：%s", today.date())

    candidates = get_candidates(context)
    if len(candidates) < g.top_n * 3:
        log.warning("候选不足 %s", len(candidates))
        return

    price_data = fetch_price_data(candidates, context)
    if price_data is None:
        return

    factor_values = {}
    all_failed = True
    for name in g.factor_weights:
        try:
            s = compute_factor(name, candidates, price_data, today)
            if s is not None and s.notna().sum() > 50:
                factor_values[name] = s
                all_failed = False
        except Exception as e:
            log.error("因子失败 [%s]: %s", name, e)

    if all_failed:
        log.error("全部因子计算失败")
        return

    scores = compute_scores(factor_values)
    if scores is None or len(scores) < g.top_n:
        log.warning("有效股票不足 %s", len(scores) if scores is not None else 0)
        return

    selected = scores.head(g.top_n).index.tolist()
    execute_trades(context, selected)
    g.last_rebalance_day = today.date()
    log.info("完成 | 持仓 %s 只", len(selected))


# ─── 股票过滤 ──────────────────────────────────────────────────


def get_candidates(context):
    today = context.current_dt
    stocks = g.base_universe[:]

    st_df = get_extras("is_st", stocks, start_date=today, end_date=today)
    if st_df is not None and not st_df.empty:
        st_set = set(st_df.iloc[0][st_df.iloc[0] == True].index.tolist())
        stocks = [s for s in stocks if s not in st_set]

    cd = get_current_data()
    stocks = [s for s in stocks if not cd[s].paused]

    stocks = [s for s in stocks if not is_new_stock(s, today)]
    return [s for s in stocks if not is_locked(s, cd)]



def is_new_stock(sec, today):
    info = get_security_info(sec)
    if info is None:
        return True
    return (today.date() - info.start_date).days < g.min_listing_days


def is_locked(sec, cd):
    d = cd[sec]
    if d is None:
        return True
    if d.high_limit == d.low_limit:
        return True
    return d.last_price >= d.high_limit or d.last_price <= d.low_limit


# ─── 行情 ──────────────────────────────────────────────────────


def fetch_price_data(candidates, context):
    """返回 MultiIndex DataFrame: (date, field) × stock。"""
    try:
        return get_price(
            candidates,
            end_date=context.current_dt,
            count=250,
            fields=["close", "high", "low", "volume", "money"],
            frequency="daily",
            skip_paused=True,
            fq="pre",
            panel=False,
        )
    except Exception as e:
        log.error("行情获取失败: %s", e)
        return None


# ─── 因子计算 ──────────────────────────────────────────────────


def compute_factor(name, candidates, pdict, today):
    mapping = {
        "ROC120": lambda: calc_roc(pdict, 120),
        "ROC60": lambda: calc_roc(pdict, 60),
        "Price1M": lambda: calc_roc(pdict, 20),
        "antiVol20": lambda: calc_anti_vol(pdict, 20),
        "beta": lambda: calc_beta(pdict, candidates, today),
        "MFI14": lambda: calc_mfi(pdict, 14),
        "CCI20": lambda: calc_cci(pdict, 20),
        "turn_std": lambda: calc_turn_std(pdict, 20),
    }
    fn = mapping.get(name)
    if fn is None:
        raise ValueError(f"未知因子: {name}")
    return fn()


def calc_roc(pdict, n):
    close = pdict["close"]
    if len(close) < n + 1:
        return pd.Series(np.nan, index=close.columns)
    return (close.iloc[-1] / close.iloc[-n - 1] - 1) * 100


def calc_anti_vol(pdict, n):
    close = pdict["close"]
    if len(close) < n + 1:
        return pd.Series(np.nan, index=close.columns)
    return close.pct_change().tail(n).std() * (-1.0)


def calc_beta(pdict, candidates, today):
    close = pdict["close"]
    if len(close) < 121:
        return pd.Series(np.nan, index=close.columns)
    ret = close.pct_change().tail(120).iloc[1:]

    try:
        hs300 = get_price(
            ["000300.XSHG"],
            end_date=today,
            count=121,
            fields=["close"],
            frequency="daily",
            fq="pre",
            panel=False,
        )
        mkt_ret = hs300["close"].iloc[-120:].pct_change().iloc[1:].squeeze()
    except Exception:
        mkt_ret = ret.mean(axis=1)

    market_var = mkt_ret.var()
    if market_var < 1e-10:
        return pd.Series(0.0, index=close.columns)

    covs = ret.apply(lambda col: col.cov(mkt_ret) if col.notna().sum() > 60 else np.nan)
    return covs / market_var


def calc_mfi(pdict, n):
    close = pdict["close"]
    high = pdict["high"]
    low = pdict["low"]
    vol = pdict["volume"]
    if len(close) < n + 2:
        return pd.Series(np.nan, index=close.columns)

    tp = (high + low + close) / 3.0
    mf = tp * vol
    tp_chg = tp.diff().iloc[1:]

    mf_n = mf.tail(n)
    tp_chg_n = tp_chg.tail(n)

    up_sum = (mf_n * (tp_chg_n > 0)).sum()
    dn_sum = (mf_n * (tp_chg_n < 0)).sum()

    mfr = up_sum / dn_sum.replace(0, np.nan)
    return 100.0 - 100.0 / (1.0 + mfr)


def calc_cci(pdict, n):
    close = pdict["close"]
    high = pdict["high"]
    low = pdict["low"]
    if len(close) < n + 1:
        return pd.Series(np.nan, index=close.columns)
    tp = (high + low + close) / 3.0
    sma = tp.rolling(n, min_periods=n).mean()
    mad = tp.rolling(n, min_periods=n).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    cci = (tp - sma) / (0.015 * mad + 1e-10)
    return cci.iloc[-1]


def calc_turn_std(pdict, n):
    money = pdict.get("money")
    if money is not None and len(money) > n:
        return money.pct_change().tail(n).std() * (-1.0)
    vol = pdict["volume"]
    if len(vol) > n:
        return vol.pct_change().tail(n).std() * (-1.0)
    return pd.Series(np.nan, index=vol.columns)


# ─── 评分 ──────────────────────────────────────────────────────


def compute_scores(factor_values):
    """截面 rank 归一化 → 加权求和。"""
    names = list(factor_values.keys())
    weights = g.factor_weights

    total = pd.Series(0.0, index=factor_values[names[0]].index)
    for name in names:
        w = weights.get(name, 0)
        if w == 0:
            continue
        rank = factor_values[name].rank(method="average", pct=True)
        total += rank * w
    return total.sort_values(ascending=False)


# ─── 交易 ──────────────────────────────────────────────────────


def execute_trades(context, selected):
    target = 1.0 / g.top_n
    for stock in list(context.portfolio.positions.keys()):
        if stock not in selected:
            order_target_percent(stock, 0)
    for stock in selected:
        order_target_percent(stock, target)
    log.info("调仓 | %s 只 | 每只 %.1f%%", len(selected), target * 100)
