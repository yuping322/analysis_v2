"""
行业动量轮动策略 — 基于申万一级行业
聚宽（JoinQuant）平台可运行版本

核心逻辑：
  1. 每周调仓，以申万一级行业（~31个）为轮动标的
  2. 计算每个行业成分股的等权平均收益（回看 N 日）作为行业动量
  3. 选取动量最强的 top_n_industries 个行业
  4. 在每个选中行业中，选取动量最强的 top_n_per_ind 只股票
  5. 等权持仓

参数：
  - lookback: 动量回看天数（默认 20 个交易日 ≈ 1 个月）
  - top_n_industries: 选中行业数（默认 5）
  - top_n_per_ind: 每行业选股数（默认 5）
  - min_industry_stocks: 行业最小成分股数（过滤小行业）

基准：沪深 300（000300.XSHG）
回测区间建议：2018-01-01 ~ 2026-06-01
"""

import pandas as pd
from jqdata import *


def initialize(context):
    g.lookback = 20
    g.top_n_industries = 5
    g.top_n_per_ind = 5
    g.min_industry_stocks = 10

    set_benchmark("000300.XSHG")
    set_option("use_real_price", True)
    log.info(
        "策略初始化完成 | lookback=%s top_ind=%s top_per_ind=%s",
        g.lookback,
        g.top_n_industries,
        g.top_n_per_ind,
    )


def handle_data(context, data):
    today = context.current_dt.date()
    if should_rebalance(context, today):
        rebalance(context)


def should_rebalance(context, today):
    if g.last_rebalance is None:
        return True
    trade_days = get_trade_days(g.last_rebalance, today)
    return len(trade_days) - 1 >= 5


def rebalance(context):
    today = context.current_dt
    log.info("=" * 50)
    log.info("开始调仓：%s", today.date())

    # 1. 获取申万一级行业列表
    industries = get_industries(name="sw_l1", date=today)
    if industries is None or industries.empty:
        log.warning("无法获取行业列表")
        return
    log.info("申万一级行业数：%s", len(industries))

    # 2. 逐行业计算动量
    ind_scores = {}
    ind_stock_scores = {}
    current_data = get_current_data()

    for ind_code in industries.index:
        stocks = get_industry_stocks(ind_code, date=today)
        if stocks is None or len(stocks) == 0:
            continue

        stocks = filter_stocks(stocks, today, current_data)
        if len(stocks) < g.min_industry_stocks:
            continue

        try:
            price_df = get_price(
                stocks,
                end_date=today,
                count=g.lookback + 1,
                fields=["close"],
                frequency="daily",
                skip_paused=True,
                fq="pre",
                panel=False,
            )
        except Exception as e:
            log.warning("获取 %s 行情失败: %s", ind_code, e)
            continue

        if price_df is None or price_df.empty:
            continue

        closes = price_df.pivot_table(
            index="time", columns="code", values="close", aggfunc="last"
        )
        closes = closes.dropna(axis=1, how="all")
        if closes.shape[1] < g.min_industry_stocks:
            continue

        returns = closes.pct_change()
        stock_mom = ((1 + returns.tail(g.lookback)).prod() - 1).dropna()

        if stock_mom.empty:
            continue

        ind_momentum = stock_mom.mean()
        ind_scores[ind_code] = ind_momentum
        ind_stock_scores[ind_code] = stock_mom

    if len(ind_scores) == 0:
        log.warning("所有行业数据均不可用")
        return

    # 3. 选择 top N 行业
    ind_series = pd.Series(ind_scores).sort_values(ascending=False)
    top_inds = ind_series.head(g.top_n_industries)
    log.info("选中行业：")
    for ind_code, mom in top_inds.items():
        ind_name = industries.loc[ind_code, "name"]
        log.info("  %s(%s) 动量=%.2f%%", ind_name, ind_code, mom * 100)

    # 4. 在选中行业中选股
    selected_stocks = []
    for ind_code in top_inds.index:
        stock_scores = ind_stock_scores[ind_code].sort_values(ascending=False)
        top_stocks = stock_scores.head(g.top_n_per_ind).index.tolist()
        selected_stocks.extend(top_stocks)

    if len(selected_stocks) == 0:
        log.warning("未选中任何股票")
        return

    # 5. 执行调仓
    target_weight = 1.0 / len(selected_stocks)
    for stock in list(context.portfolio.positions.keys()):
        if stock not in selected_stocks:
            order_target_percent(stock, 0)

    for stock in selected_stocks:
        order_target_percent(stock, target_weight)

    g.last_rebalance = today.date()
    log.info(
        "调仓完成 | 行业=%s 股票=%s 每只=%.1f%%",
        len(top_inds),
        len(selected_stocks),
        target_weight * 100,
    )


def filter_stocks(stocks, today, current_data):
    today_date = today.date()

    st_map = {}
    try:
        st_df = get_extras("is_st", stocks, start_date=today_date, end_date=today_date)
        if st_df is not None and not st_df.empty and today_date in st_df.index:
            st_map = st_df.loc[today_date].to_dict()
    except Exception:
        pass

    result = []
    for s in stocks:
        cd = current_data.get(s)
        if cd is None:
            continue
        if cd.paused:
            continue
        if st_map.get(s, False):
            continue
        if cd.high_limit == cd.low_limit:
            continue
        info = get_security_info(s)
        if info is None:
            continue
        delta = (today_date - info.start_date).days
        if delta < 365:
            continue
        result.append(s)
    return result
