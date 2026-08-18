"""
防御(Defense) + 进攻(Alpha) + 题材(Theme) 因子补充与评估

在 fast_batch_evaluator 的基础上：
1. 补充防御基本面因子（质量、估值、分红）
2. 补充 PIN/VPIN 因子（知情交易概率）
3. 补充 Baker-Wurgler 风格情绪复合指数
4. 统一评估 IC/IR/分组收益
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics.fast_batch_evaluator import (
    _load_cached_factors,
    fast_ic_eval,
    load_raw_data,
    make_factors,
)

logger = logging.getLogger("factor_pool_ext")
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.factors.portfolio_dividend import build_dividend_ttm_panel


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a.div(b.replace(0, np.nan))


KNOWN_BAD_DATES = [
    # 2026-06-23~2026-06-26: tushare data has only ~5192 symbols (vs 5527+ normal).
    # Missing ~300 stocks (delisted/suspended names). Insufficient for
    # full cross-sectional factor computation.
    # NOTE: 2026-07-01 was previously excluded for volume/amount scaling issues;
    # those have been fixed (volume x100, amount x1000).
    "2026-06-23",
    "2026-06-24",
    "2026-06-25",
    "2026-06-26",
]


def drop_bad_dates(
    bad_dates: list[str],
    *panels: pd.DataFrame | pd.Series | None,
) -> list[pd.DataFrame | pd.Series | None]:
    """Remove bad/known-corrupted dates from all provided panels."""
    if not bad_dates:
        return list(panels)
    out = []
    for p in panels:
        if p is None:
            out.append(None)
        elif isinstance(p, pd.DataFrame):
            out.append(p.drop(bad_dates, errors="ignore"))
        elif isinstance(p, pd.Series):
            out.append(p.drop(bad_dates, errors="ignore"))
        else:
            out.append(p)
    return out


def _load_event_panel(
    cache_dir: str,
    subdir: str,
    start_date: str,
    end_date: str,
    target_col: str,
    aggfunc: str = "sum",
    index_cols: tuple = ("symbol",),
    extra_cols: list[str] | None = None,
) -> pd.DataFrame | None:
    """从 FactorCache.load_meta_panel 加载事件数据并聚合为 date×symbol panel"""
    cache = FactorCache()
    panels = cache.load_meta_panel(
        subdir, start=start_date, end=end_date, ignore_partition=True
    )
    if not panels:
        return None
    rows = []
    for date_str, df in panels.items():
        if df is None or df.empty:
            continue
        cols = ["symbol"] + (extra_cols or [target_col])
        avail = [c for c in cols if c in df.columns and c != "date"]
        if not avail:
            continue
        sub = df[avail].copy()
        sub["date"] = date_str
        rows.append(sub)
    if not rows:
        return None
    all_df = pd.concat(rows, ignore_index=True)
    all_df["symbol"] = all_df["symbol"].str.lower().str.strip()
    if extra_cols:
        pivot = all_df.groupby(["date", "symbol"])[extra_cols].mean().reset_index()
        result = pivot.pivot_table(
            index="date", columns="symbol", values=target_col, aggfunc=aggfunc
        ).sort_index()
    else:
        pivot = (
            all_df.groupby(["date", "symbol"])[target_col].agg(aggfunc).reset_index()
        )
        result = pivot.pivot_table(
            index="date", columns="symbol", values=target_col
        ).sort_index()
    result = result.astype(float)
    if not isinstance(result.index, pd.DatetimeIndex):
        result.index = pd.to_datetime(result.index)
    return result


def add_defense_quality(
    panels: dict,
    c: pd.DataFrame,
    o: pd.DataFrame,
    h: pd.DataFrame,
    l: pd.DataFrame,
    v: pd.DataFrame,
    a: pd.DataFrame,
    pe: pd.DataFrame | None,
    mc: pd.DataFrame | None,
    pb: pd.DataFrame | None,
    ps: pd.DataFrame | None,
    pcf: pd.DataFrame | None,
    dv_ratio: pd.DataFrame | None,
    dv_ttm: pd.DataFrame | None,
    turnover_ratio: pd.DataFrame | None,
    total_shares: pd.DataFrame | None,
    rets: pd.DataFrame,
) -> dict:
    """补充防御底仓 — 质量 + 估值 + 分红因子"""
    _N = "defense"
    _rets_clean = (
        c.pct_change()
    )  # concurrent returns (no look-ahead) for factor construction
    log_ret = np.log(c / c.shift(1))

    # ── 1. 盈利质量因子 ──
    # ROA proxy: profit margin × turnover = (return_vol) / (price_level)
    # 用 volatility-adjusted return 作为质量代理
    vol_60 = _rets_clean.rolling(60, min_periods=20).std()
    panels[f"{_N}_quality_raw"] = log_ret.rolling(
        60, min_periods=20
    ).mean() / vol_60.replace(0, np.nan)

    # Accruals proxy: 价格趋势 vs 成交量趋势的背离
    mom_20 = c.pct_change(20, fill_method=None)
    vol_ma20 = v.rolling(20).mean()
    panels[f"{_N}_accrual_proxy"] = mom_20.rank(axis=1, pct=True) - (v / vol_ma20).rank(
        axis=1, pct=True
    )

    # Profitability: 过去20天正收益占比
    pos_ratio = _rets_clean.rolling(20).apply(
        lambda x: (x > 0).mean() if len(x) == 20 else np.nan, raw=True
    )
    panels[f"{_N}_profitability"] = pos_ratio - 0.5  # centered

    # 价格稳定性（CV稳定度）
    cv_60 = vol_60 / c.rolling(60).mean().replace(0, np.nan)
    panels[f"{_N}_price_stability"] = -cv_60

    # ── 2. 估值因子（来自 valuation 数据）──
    if pe is not None and not pe.empty:
        panels["value_earnings_yield"] = 1.0 / pe.clip(lower=1e-10).replace(
            [np.inf, -np.inf, 0], np.nan
        )
    if pb is not None and not pb.empty:
        panels["value_book_to_price"] = 1.0 / pb.replace(0, np.nan)
        panels["value_pb_raw"] = np.log(pb.replace(0, np.nan).clip(lower=1))
    if ps is not None and not ps.empty:
        panels["value_ps_inv"] = 1.0 / ps.replace(0, np.nan)
    if pcf is not None and not pcf.empty:
        panels["value_pcf_inv"] = 1.0 / pcf.replace(0, np.nan)

    # 综合估值得分
    val_cols = [
        k
        for k in [
            "value_earnings_yield",
            "value_book_to_price",
            "value_ps_inv",
            "value_pcf_inv",
        ]
        if k in panels
    ]
    if len(val_cols) >= 2:
        val_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in val_cols], axis=1, keys=val_cols
        )
        # group by date (level=0 in multiindex columns), average
        panels["value_composite"] = val_ranked.T.groupby(level=0).mean().T

    # ── 3. 分红因子（来自 valuation dv_ratio / dv_ttm）──
    if dv_ttm is not None and not dv_ttm.empty:
        panels["dividend_yield_ttm"] = dv_ttm
    if dv_ratio is not None and not dv_ratio.empty:
        panels["dividend_yield_trailing"] = dv_ratio

    # 分红稳定性（用 dv_ttm 的 rolling CV 衡量）
    if dv_ttm is not None and not dv_ttm.empty:
        # Quarterly dividend data is sparse — short window with low min_periods
        dv_mean = dv_ttm.rolling(20, min_periods=3).mean()
        dv_std = dv_ttm.rolling(20, min_periods=3).std()
        panels["dividend_stability"] = -safe_div(dv_std, dv_mean)

    # 分红得分 = 股息率排名 + 稳定性排名
    div_cols = [k for k in ["dividend_yield_ttm", "dividend_stability"] if k in panels]
    if len(div_cols) >= 2:
        div_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in div_cols], axis=1, keys=div_cols
        )
        panels["dividend_score"] = div_ranked.T.groupby(level=0).mean().T

    # ── 4. 综合防御得分 ──
    def_cols = [
        k
        for k in panels.keys()
        if k.startswith(f"{_N}_") or k.startswith("value_") or k.startswith("dividend_")
    ]
    logger.info(
        f"[Defense] Added {len([k for k in panels.keys() if k.startswith(f'{_N}_') or k.startswith('value_') or k.startswith('dividend_')])} quality-value-dividend panels"
    )

    return panels


def add_vpin_factors(
    panels: dict,
    c: pd.DataFrame,
    o: pd.DataFrame,
    h: pd.DataFrame,
    l: pd.DataFrame,
    v: pd.DataFrame,
    a: pd.DataFrame,
    rets: pd.DataFrame,
) -> dict:
    """补充 PIN/VPIN 知情交易概率因子"""
    _N = "vpin"
    log_ret = np.log(c / c.shift(1))

    # ── VPIN: Volume-synchronized PIN ──
    # 在固定volume桶内计算买卖压力
    # proxy: daily order imbalance from return × volume
    signed_vol = v * np.sign(log_ret.fillna(0))

    for bucket_days in [5, 10, 20]:
        # 累计 signed volume 和 total volume
        cum_signed = signed_vol.rolling(bucket_days, min_periods=5).sum()
        cum_vol = v.rolling(bucket_days, min_periods=5).sum()
        # VPIN = |cum_signed| / cum_vol (越高越可能知情交易)
        panels[f"{_N}_vpin_{bucket_days}"] = safe_div(cum_signed.abs(), cum_vol)

    # ── Order Imbalance（日内订单不平衡 proxy）──
    for w in [5, 10, 20]:
        panels[f"{_N}_order_imbalance_{w}"] = signed_vol.rolling(
            w, min_periods=3
        ).sum() / v.rolling(w).sum().replace(0, np.nan)

    # ── Amihud Illiquidity（非流动性因子）──
    ret_pct = c.pct_change(fill_method=None)
    for w in [20, 60]:
        amihud = ret_pct.abs() / a.replace(0, np.nan)
        panels[f"{_N}_amihud_illiq_{w}"] = -amihud.rolling(
            w, min_periods=10
        ).mean()  # 负号：流动性越好值越高

    # ── Dollar Volume（成交量/成交额——流动性直接度量）──
    for w in [20, 60]:
        panels[f"{_N}_dvol_{w}"] = a.rolling(w, min_periods=10).mean()

    # ── Price Impact（价格冲击 proxy）──
    for w in [20, 60]:
        impact = (ret_pct.abs() / v).replace([np.inf, -np.inf], np.nan)
        panels[f"{_N}_price_impact_{w}"] = -impact.rolling(w, min_periods=10).mean()

    logger.info(
        f"[PIN/VPIN] Added {len([k for k in panels.keys() if k.startswith(_N)])} panels"
    )
    return panels


def add_sentiment_composite(
    panels: dict,
    c: pd.DataFrame,
    o: pd.DataFrame,
    h: pd.DataFrame,
    l: pd.DataFrame,
    v: pd.DataFrame,
    a: pd.DataFrame,
    rets: pd.DataFrame,
    turnover_ratio: pd.DataFrame | None = None,
    mc: pd.DataFrame | None = None,
) -> dict:
    """
    补充 Baker-Wurgler 风格情绪复合指数

    使用可获得的代理变量（市场数据层面）：
    - 换手率变化：成交量偏离度
    - 波动率溢价：高波动 vs 低波动股票的表现差
    - 交易活跃度：成交额变动
    - 小盘-大盘溢价：小盘 vs 大盘表现差
    - IPO数量/首日回报：无法从日线数据获得，跳过
    """
    _N = "sent"
    log_ret = np.log(c / c.shift(1))
    # IMPORTANT: Caller passes `rets` = forward returns (t->t+1).  We must NOT
    # use it for factor construction -- vol_20 / adv_ratio are PIT signals and
    # any forward-return input here would create a look-ahead leak.
    # Use concurrent returns (c.pct_change) for ALL factor bodies below.
    _conc_rets = c.pct_change()

    # ── 1. 换手率变化（Turnover Change）──
    if turnover_ratio is not None and not turnover_ratio.empty:
        turn_change = (
            turnover_ratio - turnover_ratio.rolling(20, min_periods=10).mean()
        ) / turnover_ratio.rolling(20, min_periods=10).std().replace(0, np.nan)
        panels[f"{_N}_turnover_change"] = turn_change

    # 成交量偏离度（作为换手率代理）
    vol_ma20 = v.rolling(20, min_periods=10).mean()
    vol_std20 = v.rolling(20, min_periods=10).std()
    panels[f"{_N}_vol_abnormality"] = safe_div(v - vol_ma20, vol_std20)

    # ── 2. 波动率溢价（Volatility Premium）──
    # vol_20 must be computed on concurrent returns, NOT on forward `rets`,
    # otherwise the vol signals encode tomorrow's return (look-ahead).
    vol_20 = _conc_rets.rolling(20, min_periods=10).std()
    # 全市场平均波动率
    mkt_vol = vol_20.mean(axis=1)
    # 减去市场平均波动率的差值
    vol_deviation = vol_20.sub(mkt_vol, axis=0)
    panels[f"{_N}_vol_deviation"] = vol_deviation

    # 个股 vol 与市场 vol 的比值
    panels[f"{_N}_vol_ratio"] = vol_20.div(mkt_vol, axis=0)

    # ── 3. 交易活跃度（Activity Level）──
    amount_ma20 = a.rolling(20, min_periods=10).mean()
    panels[f"{_N}_amount_abnormality"] = safe_div(a, amount_ma20)

    # 成交额变动趋势
    panels[f"{_N}_amount_trend"] = a.rolling(20, min_periods=10).mean() / a.rolling(
        60, min_periods=20
    ).mean().replace(0, np.nan)

    # ── 4. Advance-Decline Ratio（涨跌比，市场情绪广度）──
    # Use CONCURRENT returns (today's actual move), not forward `rets`
    # (which would be tomorrow's move and a textbook look-ahead leak).
    # For each date, fraction of stocks that rose today (close-vs-yesterday).
    # This is causal at the close of date t.
    adv_ratio = _conc_rets.apply(lambda x: (x > 0).mean(), axis=1)
    panels[f"{_N}_adv_ratio"] = pd.DataFrame(
        np.broadcast_to(
            adv_ratio.values[:, None], (len(adv_ratio), len(_conc_rets.columns))
        ),
        index=adv_ratio.index,
        columns=_conc_rets.columns,
    )

    # 5日涨跌比移动平均
    adv_ma5 = adv_ratio.rolling(5).mean()
    panels[f"{_N}_adv_ma5"] = pd.DataFrame(
        np.broadcast_to(
            adv_ma5.values[:, None], (len(adv_ma5), len(_conc_rets.columns))
        ),
        index=adv_ma5.index,
        columns=_conc_rets.columns,
    )

    # ── 5. 综合情绪指数（Equal-weighted Composite）──
    sent_cols = [k for k in panels.keys() if k.startswith(f"{_N}_")]
    logger.info(f"[Sentiment] Added {len(sent_cols)} individual sentiment panels")

    if len(sent_cols) >= 3:
        # 将各情绪代理标准化为 z-score 再等权平均
        sent_panels = {k: panels[k] for k in sent_cols}
        z_scores = []
        for _sk, sp in sent_panels.items():
            # 截面标准化
            z = sp.sub(sp.mean(axis=1), axis=0).div(
                sp.std(axis=1).replace(0, np.nan), axis=0
            )
            z_scores.append(z)

        # 平均得到综合指数
        composite = (
            pd.concat(
                [z.rank(axis=1, pct=True) for z in z_scores],
                axis=0,
                keys=list(sent_panels.keys()),
            )
            .groupby(level=1)
            .mean()
        )

        panels[f"{_N}_composite"] = composite

    # ── 6. 题材动量（Theme Momentum）——连板/题材持续性 proxy──
    # 连续上涨/下跌强度 (uses the same concurrent returns as above)
    for w in [3, 5, 10]:
        streak_up = _conc_rets.rolling(w).apply(
            lambda x: (x > 0).all() * x.sum() if len(x) == w else np.nan, raw=True
        )
        streak_down = _conc_rets.rolling(w).apply(
            lambda x: (x < 0).all() * x.sum() if len(x) == w else np.nan, raw=True
        )
        panels[f"{_N}_streak_up_{w}"] = streak_up
        panels[f"{_N}_streak_down_{w}"] = streak_down

    # 涨停接近度（连板 proxy）
    limit_up_dist = 0.1 - c.pct_change(fill_method=None).abs()  # 越接近涨停越小
    panels[f"{_N}_limit_proximity"] = limit_up_dist

    return panels


def add_dividend_factors(
    panels: dict,
    dv_ttm: pd.DataFrame | None,
    dv_ratio: pd.DataFrame | None,
    rets: pd.DataFrame,
) -> dict:
    """分红因子: 稳定性 + 增长 + 综合得分"""
    if dv_ttm is not None and not dv_ttm.empty:
        # Compute on the sparse quarterly series, then reindex to daily
        # 稳定性 (-CV 20d after forward-fill within the snapshot series)
        dv_ff = dv_ttm.ffill()
        dv_mean = dv_ff.rolling(20, min_periods=3).mean()
        dv_std = dv_ff.rolling(20, min_periods=3).std()
        panels["dividend_stability"] = -safe_div(dv_std, dv_mean)
        # 增长: between consecutive dividend snapshots, then ffill to daily
        dv_growth = dv_ttm.pct_change(fill_method=None)
        panels["dividend_growth_ttm"] = dv_growth.reindex(
            index=rets.index, columns=rets.columns
        ).ffill()
        # 分红质量: 股息率排名 + 稳定性排名 + 增长排名 (per-stock rank average)
        div_cols = [
            k
            for k in ["dividend_yield_ttm", "dividend_stability", "dividend_growth_ttm"]
            if k in panels
        ]
        if len(div_cols) >= 2:
            div_ranks = []
            for k in div_cols:
                src = panels[k]
                if isinstance(src, pd.Series):
                    src = src.to_frame()
                rk = src.rank(axis=1, pct=True)
                if k == "dividend_growth_ttm":
                    rk = -rk
                div_ranks.append(rk)
            # Average per (date, stock) using np.nanmean — mean(axis=1) on a
            # concat would average all stocks together, not per stock.
            arr = np.stack([df.values for df in div_ranks], axis=-1)
            quality = np.nanmean(arr, axis=-1)
            panels["dividend_quality"] = pd.DataFrame(
                quality,
                index=div_ranks[0].index,
                columns=div_ranks[0].columns,
            )
    return panels


def add_defense_composite(panels: dict) -> dict:
    """综合防御得分: 质量 + 估值 + 低波 + 分红 (per-stock average)"""
    sub_means = []

    def _avg_rank(keys, invert=False):
        """Average per-stock percentile rank across multiple panels, ignoring NaN."""
        parts = []
        for k in keys:
            src = panels[k]
            if isinstance(src, pd.Series):
                src = src.to_frame()
            rk = src.rank(axis=1, pct=True)
            if invert:
                rk = -rk
            parts.append(rk)
        if not parts:
            return None
        # Find the panel with the largest (date, stock) shape and align all
        # parts to it. Some sparse-data panels have fewer dates/stocks.
        ref = max(parts, key=lambda p: p.shape[0] * p.shape[1])
        aligned = [p.reindex(index=ref.index, columns=ref.columns) for p in parts]
        arr = np.stack([df.values for df in aligned], axis=-1)
        avg = np.nanmean(arr, axis=-1)
        return pd.DataFrame(avg, index=ref.index, columns=ref.columns)

    # 质量子得分: 平均质量因子 rank (per-stock)
    q_cols = [
        k
        for k in [
            "defense_profitability",
            "defense_price_stability",
            "defense_quality_raw",
            "defense_accrual_proxy",
        ]
        if k in panels
    ]
    if len(q_cols) >= 2:
        q_avg = _avg_rank(q_cols)
        if q_avg is not None:
            sub_means.append(q_avg)

    # 估值子得分
    v_cols = [
        k
        for k in [
            "value_earnings_yield",
            "value_book_to_price",
            "value_ps_inv",
            "value_pcf_inv",
        ]
        if k in panels
    ]
    if len(v_cols) >= 2:
        v_avg = _avg_rank(v_cols)
        if v_avg is not None:
            sub_means.append(v_avg)

    # 低波子得分 (负volatility = 低波越好)
    lv_cols = [k for k in ["volatility_60", "volatility_20"] if k in panels]
    if len(lv_cols) >= 1:
        lv_avg = _avg_rank(lv_cols, invert=True)
        if lv_avg is not None:
            sub_means.append(lv_avg)

    # 分红子得分
    d_cols = [
        k
        for k in ["dividend_quality", "dividend_yield_ttm", "dividend_stability"]
        if k in panels
    ]
    if len(d_cols) >= 1:
        d_avg = _avg_rank(d_cols)
        if d_avg is not None:
            sub_means.append(d_avg)

    if len(sub_means) >= 2:
        # All sub-scores should be (date, stock) DataFrames with the same shape
        # Average them per-stock to get the composite score.
        template = None
        for s in sub_means:
            if isinstance(s, pd.DataFrame):
                template = s
                break
        if template is None:
            return panels
        aligned = []
        for s in sub_means:
            if isinstance(s, pd.Series):
                # broadcast single Series (per-date) to all stocks as a constant
                df = pd.DataFrame(
                    np.tile(s.values.reshape(-1, 1), (1, template.shape[1])),
                    index=template.index,
                    columns=template.columns,
                )
                aligned.append(df)
            else:
                aligned.append(
                    s.reindex(index=template.index, columns=template.columns)
                )
        # Use np.nanmean so that any sub-dimension with all-NaN on a given
        # date doesn't collapse the entire composite to NaN.
        arr = np.stack([df.values for df in aligned], axis=-1)
        composite = pd.DataFrame(
            np.nanmean(arr, axis=-1), index=template.index, columns=template.columns
        )
        panels["defense_composite"] = composite
        # Per-date z-score across stocks
        c_mean = composite.mean(axis=1)
        c_std = composite.std(axis=1).replace(0, np.nan)
        panels["defense_composite_z"] = composite.sub(c_mean, axis=0).div(c_std, axis=0)
        logger.info(
            f"[Defense] Composite built from {len(sub_means)} dimensions: "
            f"quality={len(q_cols)}, value={len(v_cols)}, lowvol={len(lv_cols)}, dividend={len(d_cols)}"
        )
    return panels


def add_blocktrade_factors(
    panels: dict,
    cache_dir: str,
    start_date: str,
    end_date: str,
    c: pd.DataFrame,
    v: pd.DataFrame,
) -> dict:
    """大宗交易因子"""
    bt = _load_event_panel(
        cache_dir,
        "block_trade",
        start_date,
        end_date,
        target_col="premium_rate",
        aggfunc="mean",
        extra_cols=["premium_rate", "amount_to_float_ratio", "amount", "volume"],
    )
    if bt is None or bt.empty:
        logger.warning("[BlockTrade] No data loaded")
        return panels

    # 多列聚合：通过 FactorCache.load_meta_panel 拿 long-format
    panels_raw = FactorCache().load_meta_panel(
        "block_trade",
        start=start_date,
        end=end_date,
        ignore_partition=True,
    )
    rows = []
    for d_str, df in (panels_raw or {}).items():
        if df is None or df.empty:
            continue
        keep = [
            c
            for c in [
                "symbol",
                "premium_rate",
                "amount_to_float_ratio",
                "amount",
                "volume",
            ]
            if c in df.columns
        ]
        if len(keep) <= 1:
            continue
        sub = df[keep].copy()
        sub["date"] = d_str
        rows.append(sub)
    if not rows:
        return panels
    bt_all = pd.concat(rows, ignore_index=True)
    bt_all["symbol"] = bt_all["symbol"].str.lower().str.strip()

    for col, agg in [
        ("premium_rate", "mean"),
        ("amount_to_float_ratio", "sum"),
        ("amount", "sum"),
        ("volume", "sum"),
    ]:
        if col in bt_all.columns:
            pivot = bt_all.groupby(["date", "symbol"])[col].agg(agg).reset_index()
            pivoted = pivot.pivot_table(
                index="date", columns="symbol", values=col
            ).sort_index()
            pivoted = pivoted.reindex(index=c.index, columns=c.columns)
            # Guard: if reindex produced all-NaN, the pivot had string index vs c.index DatetimeIndex
            if pivoted.notna().sum().sum() == 0 and len(pivoted) > 0:
                pivoted.index = pd.to_datetime(pivoted.index)
                pivoted = pivoted.reindex(index=c.index, columns=c.columns)
            panels[f"block_{col}"] = pivoted.fillna(0)

    # 大宗交易计数
    count_pivot = bt_all.groupby(["date", "symbol"]).size().reset_index(name="count")
    count_pivoted = count_pivot.pivot_table(
        index="date", columns="symbol", values="count"
    ).sort_index()
    block_c = count_pivoted.reindex(index=c.index, columns=c.columns)
    if block_c.notna().sum().sum() == 0 and len(block_c) > 0:
        count_pivoted.index = pd.to_datetime(count_pivoted.index)
        block_c = count_pivoted.reindex(index=c.index, columns=c.columns)
    panels["block_count"] = block_c.fillna(0)

    # 大宗交易综合信号: 折价买入为正信号
    if "block_premium_rate" in panels:
        # 折价(负)为买入信号 → 负相关，取负号
        panels["block_signal"] = (
            -panels["block_premium_rate"].where(panels["block_count"] > 0)
        ).fillna(0)

    # 大宗交易量占日成交量比
    if "block_volume" in panels and v is not None:
        vol_ratio = panels["block_volume"].fillna(0) / v.replace(0, np.nan)
        panels["block_volume_ratio"] = vol_ratio

    logger.info(
        f"[BlockTrade] Added {len([k for k in panels if k.startswith('block_')])} panels"
    )
    return panels


def add_dragontiger_factors(
    panels: dict, cache_dir: str, start_date: str, end_date: str, c: pd.DataFrame
) -> dict:
    """龙虎榜因子（走 FactorCache.load_meta_panel）"""
    raw = FactorCache().load_meta_panel(
        "dragon_tiger",
        start=start_date,
        end=end_date,
        ignore_partition=True,
    )
    if not raw:
        logger.warning("[DragonTiger] No data loaded")
        return panels
    rows = []
    for d_str, df in raw.items():
        if df is None or df.empty:
            continue
        keep = [
            c
            for c in ["symbol", "buy_amount", "sell_amount", "net_amount"]
            if c in df.columns
        ]
        if len(keep) <= 1:
            continue
        sub = df[keep].copy()
        sub["date"] = d_str
        rows.append(sub)
    if not rows:
        logger.warning("[DragonTiger] No data loaded")
        return panels
    dfs = rows
    dt_all = pd.concat(dfs, ignore_index=True)
    dt_all["symbol"] = dt_all["symbol"].str.lower().str.strip()

    # 按 date-symbol 聚合
    for col in ["buy_amount", "sell_amount", "net_amount"]:
        if col in dt_all.columns:
            pivot = dt_all.groupby(["date", "symbol"])[col].sum().reset_index()
            pivoted = pivot.pivot_table(
                index="date", columns="symbol", values=col
            ).sort_index()
            dt_p = pivoted.reindex(index=c.index, columns=c.columns)
            if dt_p.notna().sum().sum() == 0 and len(dt_p) > 0:
                pivoted.index = pd.to_datetime(pivoted.index)
                dt_p = pivoted.reindex(index=c.index, columns=c.columns)
            panels[f"dt_{col}"] = dt_p.fillna(0)

    # 买卖比
    buy = panels.get("dt_buy_amount")
    sell = panels.get("dt_sell_amount")
    if buy is not None and sell is not None:
        panels["dt_buy_sell_ratio"] = safe_div(buy, sell.replace(0, np.nan))

    # 龙虎榜综合强度 (净额 / 买入额)
    net = panels.get("dt_net_amount")
    if net is not None and buy is not None:
        panels["dt_strength"] = safe_div(net, buy.replace(0, np.nan))

    # 龙虎榜出现次数 (过去20天)
    dt_all["date_dt"] = pd.to_datetime(dt_all["date"])
    dt_all["symbol"] = dt_all["symbol"].str.lower().str.strip()
    count_series = (
        dt_all.groupby(["date_dt", "symbol"]).size().reset_index(name="count")
    )
    count_pivot = count_series.pivot_table(
        index="date_dt", columns="symbol", values="count"
    ).sort_index()
    dt_app = count_pivot.reindex(index=c.index, columns=c.columns)
    if dt_app.notna().sum().sum() == 0 and len(dt_app) > 0:
        count_pivot.index = pd.to_datetime(count_pivot.index)
        dt_app = count_pivot.reindex(index=c.index, columns=c.columns)
    panels["dt_appearances"] = dt_app.fillna(0)
    panels["dt_appearances_20d"] = (
        panels["dt_appearances"].rolling(20, min_periods=5).sum()
    )

    logger.info(
        f"[DragonTiger] Added {len([k for k in panels if k.startswith('dt_')])} panels"
    )
    return panels


def add_limitup_factors(
    panels: dict,
    cache_dir: str,
    start_date: str,
    end_date: str,
    c: pd.DataFrame,
    rets: pd.DataFrame,
) -> dict:
    """涨停/连板因子"""
    for pool_type, prefix in [
        ("limit_up_pool", "limit_up"),
        ("limit_down_pool", "limit_down"),
    ]:
        raw = FactorCache().load_meta_panel(
            pool_type,
            start=start_date,
            end=end_date,
            ignore_partition=True,
        )
        if not raw:
            continue
        dfs = []
        want = [
            "symbol",
            "limit_times",
            "first_limit_time",
            "turnover_rate",
            "float_mkt_cap",
        ]
        for d_str, df in raw.items():
            if df is None or df.empty:
                continue
            avail = [c for c in want if c in df.columns]
            if not avail or "symbol" not in avail:
                continue
            sub = df[avail].copy()
            sub["date"] = d_str
            dfs.append(sub)
        if not dfs:
            continue

        lu_all = pd.concat(dfs, ignore_index=True)
        lu_all["symbol"] = lu_all["symbol"].str.lower().str.strip()

        if "limit_times" in lu_all.columns:
            lt = lu_all.groupby(["date", "symbol"])["limit_times"].max().reset_index()
            lt_pivot = lt.pivot_table(
                index="date", columns="symbol", values="limit_times"
            ).sort_index()
            lt_p = lt_pivot.reindex(index=c.index, columns=c.columns)
        if lt_p.notna().sum().sum() == 0 and len(lt_p) > 0:
            lt_pivot.index = pd.to_datetime(lt_pivot.index)
            lt_p = lt_pivot.reindex(index=c.index, columns=c.columns)
        panels[f"{prefix}_times"] = lt_p.fillna(0)

        # 涨停标记 (出现即1)
        appear = lu_all.groupby(["date", "symbol"]).size().reset_index(name="present")
        appear_pivot = appear.pivot_table(
            index="date", columns="symbol", values="present"
        ).sort_index()
        appear_pv = appear_pivot.reindex(index=c.index, columns=c.columns)
        if appear_pv.notna().sum().sum() == 0 and len(appear_pv) > 0:
            appear_pivot.index = pd.to_datetime(appear_pivot.index)
            appear_pv = appear_pivot.reindex(index=c.index, columns=c.columns)
        panels[f"{prefix}_flag"] = appear_pv.fillna(0)

        # 20天涨停累积次数
        panels[f"{prefix}_20d_count"] = (
            panels[f"{prefix}_flag"].rolling(20, min_periods=5).sum()
        )

    logger.info(
        f"[LimitUp] Added {len([k for k in panels if k.startswith('limit_')])} panels"
    )
    return panels


def add_liquidity_factors(
    panels: dict,
    c: pd.DataFrame,
    v: pd.DataFrame,
    a: pd.DataFrame,
    rets: pd.DataFrame,
    turnover_ratio: pd.DataFrame | None = None,
    total_shares: pd.DataFrame | None = None,
) -> dict:
    """流动性因子 — 换手率 + Amihud 非流动性 + 成交额波动"""
    _rets_clean = c.pct_change()  # concurrent (no look-ahead) for factor construction
    _N = "liquidity"
    n_added = 0

    # A. 换手率（直接来自 valuation 数据）
    if turnover_ratio is not None and not turnover_ratio.empty:
        panels[f"{_N}_turnover"] = turnover_ratio
        n_added += 1
        # 换手率动量：5d, 20d
        panels[f"{_N}_turnover_ma5"] = turnover_ratio.rolling(5, min_periods=2).mean()
        panels[f"{_N}_turnover_ma20"] = turnover_ratio.rolling(20, min_periods=5).mean()
        n_added += 2
        # 换手率残差 alpha（demean + 行业中性 proxy：用 percentile rank）
        panels[f"{_N}_turnover_rank"] = turnover_ratio.rank(axis=1, pct=True)
        n_added += 1
        # 换手率与价格变化的相关性（量价背离 proxy）
        ret_5 = c.pct_change(5, fill_method=None)
        turnover_lag5 = turnover_ratio.shift(5)
        corr = ret_5.rolling(20, min_periods=8).corr(turnover_lag5)
        panels[f"{_N}_turnover_price_corr"] = corr
        n_added += 1

    # B. Amihud 非流动性（|ret| / amount）— 越小越容易成交（使用 concurrent rets）
    if a is not None and not a.empty and rets is not None and not rets.empty:
        amihud = _rets_clean.abs() / a.replace(0, np.nan)
        panels[f"{_N}_amihud"] = amihud
        n_added += 1
        # Amihud 滚动均值（更稳健）
        amihud_ma = amihud.rolling(20, min_periods=5).mean()
        panels[f"{_N}_amihud_ma20"] = amihud_ma
        n_added += 1
        # Amihud 残差 alpha proxy：rank 偏离
        panels[f"{_N}_amihud_rank"] = amihud_ma.rank(axis=1, pct=True)
        n_added += 1

    # C. 流通股本调整后的换手率（free-float turnover）
    if (
        turnover_ratio is not None
        and not turnover_ratio.empty
        and total_shares is not None
        and not total_shares.empty
    ):
        ts = total_shares.reindex(
            index=turnover_ratio.index, columns=turnover_ratio.columns
        )
        # free-float turnover = turnover / total_shares (越大越活跃)
        # 这里 total_shares 本身就是换手率的分母（流通股本），所以这个 ratio 是 1.0
        # 改用 amount / shares 作为流动性代理
        if a is not None and not a.empty:
            amt_per_share = a.reindex(index=ts.index, columns=ts.columns) / ts.replace(
                0, np.nan
            )
            panels[f"{_N}_amt_per_share"] = amt_per_share
            panels[f"{_N}_amt_per_share_ma20"] = amt_per_share.rolling(
                20, min_periods=5
            ).mean()
            n_added += 2

    # D. 流动性 beta（市场流动性 vs 个股流动性的敏感度）
    if v is not None and not v.empty:
        market_vol = v.sum(axis=1)
        market_vol_pct = market_vol.pct_change(fill_method=None)
        # Cross-sectional mean 换手率
        if turnover_ratio is not None and not turnover_ratio.empty:
            tr = turnover_ratio.replace(0, np.nan)
            liq_change = tr.pct_change(fill_method=None)
            for w in [60, 120]:
                # cov(stock_liq_change, market_liq_change) / var(market_liq_change)
                cov = liq_change.rolling(w, min_periods=30).cov(market_vol_pct)
                var_m = market_vol_pct.rolling(w, min_periods=30).var()
                beta = cov.div(var_m, axis=0).replace([np.inf, -np.inf], np.nan)
                panels[f"{_N}_liq_beta_{w}"] = beta
                n_added += 1

    logger.info(f"[Liquidity] Added {n_added} liquidity panels")
    return panels


# ═══════════════════════════════════════════════════════════════
#  5. 宏观因子 (Macro Sensitivity) — 利率/汇率/通胀敏感beta
# ═══════════════════════════════════════════════════════════════


def _load_macro_ts(cache_dir, subdir, date_col, cols, start_date, end_date):
    """加载宏观时间序列（单行/日）并统一索引（走 FactorCache.load_meta_panel）"""
    cache = FactorCache()
    panels = cache.load_meta_panel(
        subdir, start=start_date, end=end_date, ignore_partition=True
    )
    if not panels:
        return None
    rows = []
    # shibor schema 在 2026 切换：旧 parquet 用 shibor_3m，新 parquet 用 3m。
    # load_meta_panel 拿到原列后做别名归一。
    alias_map = {}
    for c in cols:
        alias_map[c] = c
        alias_map[f"shibor_{c}"] = c
    for date_str, df in panels.items():
        if df is None or df.empty:
            continue
        df = df.rename(columns={k: v for k, v in alias_map.items() if k in df.columns})
        avail = [c for c in cols if c in df.columns]
        if not avail:
            continue
        df = df[avail].copy()
        df["date"] = date_str
        rows.append(df)
    if not rows:
        return None
    ts = pd.concat(rows, ignore_index=True).set_index("date").sort_index()
    ts = ts[~ts.index.duplicated(keep="first")]
    if not isinstance(ts.index, pd.DatetimeIndex):
        ts.index = pd.to_datetime(ts.index)
    return ts


def _load_money_flow_panel(cache_dir, start_date, end_date, min_stocks=500):
    """加载资金流并返回 long-format DataFrame（走 FactorCache.load_meta_panel）"""
    panels = FactorCache().load_meta_panel(
        "money_flow",
        start=start_date,
        end=end_date,
        ignore_partition=True,
    )
    if not panels:
        return None
    want = [
        "net_inflow",
        "net_inflow_pct",
        "super_large_net_inflow",
        "large_net_inflow",
        "medium_net_inflow",
        "small_net_inflow",
    ]
    rows = []
    for d_str, df in panels.items():
        if df is None or df.empty:
            continue
        avail = [c for c in ["symbol", *want] if c in df.columns]
        if len(avail) <= 1:
            continue
        sub = df[avail].copy()
        sub["date"] = d_str
        if len(sub) >= min_stocks:
            rows.append(sub)
    if not rows:
        return None
    all_flow = pd.concat(rows, ignore_index=True)
    # Match rets.columns casing (lowercase .sz/.sh suffix) so pivot joins work.
    all_flow["symbol"] = all_flow["symbol"].str.lower().str.strip()
    return all_flow


def _load_industry_close(cache_dir, start_date, end_date):
    """加载行业指数日线 → date×industry_code close panel（走 FactorCache.load_meta_panel）"""
    cache = FactorCache()
    panels = cache.load_meta_panel(
        "industry_daily", start=start_date, end=end_date, ignore_partition=True
    )
    if not panels:
        return None
    rows = []
    for date_str, df in panels.items():
        if df is None or df.empty:
            continue
        avail = [c for c in ["industry_code", "close", "change_pct"] if c in df.columns]
        if "industry_code" not in avail:
            continue
        sub = df[avail].copy()
        sub["date"] = date_str
        rows.append(sub)
    if not rows:
        return None
    all_ind = pd.concat(rows, ignore_index=True)
    pivot = all_ind.pivot_table(
        index="date", columns="industry_code", values="close", aggfunc="first"
    )
    pivot = pivot.sort_index().astype(float)
    # Convert string index to DatetimeIndex for consistent intersection
    if not isinstance(pivot.index, pd.DatetimeIndex):
        pivot.index = pd.to_datetime(pivot.index)
    return pivot


def add_macro_factors(panels, cache_dir, start_date, end_date, rets):
    """5. 宏观因子 — 利率敏感beta + SHIBOR敏感度 + 综合"""
    logger.info("[5/7] Adding Macro Sensitivity factors...")

    bond = _load_macro_ts(
        cache_dir,
        "bond_yield",
        "date",
        ["yield_cn_10y", "yield_cn_spread_10_2"],
        start_date,
        end_date,
    )
    shibor = _load_macro_ts(
        cache_dir, "shibor_rate", "date", ["3m"], start_date, end_date
    )

    if bond is None or len(bond) < 20:
        logger.warning("[Macro] Insufficient bond_yield data")
        return panels

    common_dates = rets.index.intersection(bond.index)
    if len(common_dates) < 5:
        # Index type mismatch — ensure bond has DatetimeIndex
        if not isinstance(bond.index, pd.DatetimeIndex):
            bond.index = pd.to_datetime(bond.index)
        common_dates = rets.index.intersection(bond.index)
    # shibor data is sparse (often only a few recent days, off-window).
    # Treat it as optional: prefer shibor-overlapped window if it has enough
    # overlap with rets; otherwise fall back to bond-only window.
    if shibor is not None and len(shibor) >= 5:
        shibor_overlap = shibor.index.intersection(common_dates)
        if len(shibor_overlap) >= 5:
            common_dates = shibor_overlap
        else:
            logger.info(
                f"[Macro] shibor overlap too small ({len(shibor_overlap)}d); "
                "running with bond only"
            )
    if len(common_dates) < 20:
        logger.warning(f"[Macro] Only {len(common_dates)} common dates, skip")
        return panels

    rets_a = rets.loc[common_dates]
    bond_a = bond.loc[common_dates]
    shibor_a = shibor.reindex(common_dates) if shibor is not None else None

    d_rate = bond_a["yield_cn_10y"].diff()
    d_spread = bond_a["yield_cn_spread_10_2"].diff()
    d_shibor = shibor_a["3m"].diff() if shibor_a is not None else pd.Series(dtype=float)

    for w in [60, 120]:
        var_rate = d_rate.rolling(w, min_periods=30).var()
        # Pass Series directly — wrapping in a 1-col DataFrame causes
        # pandas to lose the broadcast across rets_a's many columns.
        cov = rets_a.rolling(w, min_periods=30).cov(d_rate)
        beta_rate = cov.div(var_rate.values[:, None], axis=0).replace(
            [np.inf, -np.inf], np.nan
        )
        panels[f"macro_rate_beta_{w}"] = beta_rate.reindex(
            index=rets.index, columns=rets.columns
        )

        var_sp = d_spread.rolling(w, min_periods=30).var()
        cov_sp = rets_a.rolling(w, min_periods=30).cov(d_spread)
        beta_sp = cov_sp.div(var_sp.values[:, None], axis=0).replace(
            [np.inf, -np.inf], np.nan
        )
        panels[f"macro_spread_beta_{w}"] = beta_sp.reindex(
            index=rets.index, columns=rets.columns
        )

        if shibor_a is not None:
            var_sh = d_shibor.rolling(w, min_periods=30).var()
            cov_sh = rets_a.rolling(w, min_periods=30).cov(d_shibor)
            beta_sh = cov_sh.div(var_sh.values[:, None], axis=0).replace(
                [np.inf, -np.inf], np.nan
            )
            panels[f"macro_shibor_beta_{w}"] = beta_sh.reindex(
                index=rets.index, columns=rets.columns
            )

    rate_beta_keys = [k for k in panels if k.startswith("macro_rate_beta_")]
    if len(rate_beta_keys) >= 1:
        for k in rate_beta_keys:
            panels[f"{k}_defensive"] = -panels[k].rank(axis=1, pct=True)
        def_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in rate_beta_keys],
            axis=1,
            keys=rate_beta_keys,
        )
        panels["macro_defensive_composite"] = def_ranked.T.groupby(level=0).mean().T

    n_added = len([k for k in panels if k.startswith("macro_")])
    logger.info(f"[Macro] Added {n_added} macro sensitivity panels")
    return panels


# ═══════════════════════════════════════════════════════════════
#  5b. GROWTH Composite — fundamental growth score
# ═══════════════════════════════════════════════════════════════


def add_growth_composite(panels: dict, start_date, end_date) -> dict:
    """Build Growth Composite from yoy_* factors (from cached financial parquet)."""
    # Try loading yoy data directly from financial parquet (cached concat loses them)
    cache_dir = "data_cache"
    _c_key = "__growth_rebuilt"
    if panels.get(_c_key):
        yoy_cols = [k for k in panels if k.startswith("yoy_")]
    else:
        # 财务因子 yoy_* 走 FactorCache.list_available + get_many（替代原 glob 直读）
        cache = FactorCache()
        avail = cache.list_available_with_dates(
            start_date=start_date, end_date=end_date
        )
        yoy_factors = [n for n in avail if n.startswith("yoy_")]
        if not yoy_factors:
            logger.info("  [Growth] No yoy_* factors available in FactorCache")
            return panels
        fdict = cache.get_many(yoy_factors, start=start_date, end=end_date)
        fdfs = [
            df.assign(date=pd.to_datetime(df.index.get_level_values(0)))
            for df in fdict.values()
            if df is not None and not df.empty
        ]
        if not fdfs:
            logger.info("  [Growth] No financial parquet data found")
            return panels
        fdf = pd.concat(fdfs, ignore_index=True)
        # Keep only rows with actual yoy data
        yoy_check = [c for c in fdf.columns if c.startswith("yoy_")]
        if not yoy_check:
            logger.info("  [Growth] No yoy columns in financial parquet")
            return panels
        fdf = fdf.dropna(subset=yoy_check, how="all")
        if fdf.empty:
            logger.info("  [Growth] All yoy data is NaN in financial parquet")
            return panels
        # Get reference panel for shape alignment
        ref = None
        for k in panels:
            if (
                isinstance(panels.get(k), pd.DataFrame)
                and not k.startswith("__")
                and k != "size"
                and panels[k].shape[1] > 100
            ):
                ref = panels[k]
                break
        if ref is None:
            logger.info("  [Growth] No reference panel found")
            return panels
        fdf["symbol"] = fdf["symbol"].str.lower()
        for col in yoy_check:
            if col in panels and panels[col].notna().sum().sum() > 0:
                continue
            try:
                sub = fdf[["date", "symbol", col]].dropna(subset=[col])
                if sub.empty:
                    continue
                pivot = sub.pivot_table(
                    index="date", columns="symbol", values=col, aggfunc="first"
                )
                pivot.index = pd.to_datetime(pivot.index)
                pivot = pivot.sort_index().astype(float)
                if pivot.empty or pivot.notna().sum().sum() == 0:
                    continue
                # Forward-fill from snapshot date to end, backward-fill to start
                all_dates = ref.index.union(pivot.index).sort_values()
                pivot = pivot.reindex(index=all_dates)
                pivot = pivot.ffill().bfill()
                pivot = pivot.reindex(index=ref.index, columns=ref.columns)
                panels[col] = pivot
            except Exception as e:
                logger.warning(f"  [Growth] Failed to load {col}: {e}")
                continue
        panels[_c_key] = True
        yoy_cols = [k for k in panels if k.startswith("yoy_")]
        logger.info(
            f"  [Growth] Rebuilt {len(yoy_cols)} yoy panels from financial parquet"
        )

    if len(yoy_cols) < 2:
        logger.info(
            f"  [Growth] Insufficient yoy factors ({len(yoy_cols)}), skip composite"
        )
        return panels

    yoy_ranked = pd.concat(
        [panels[k].rank(axis=1, pct=True) for k in yoy_cols], axis=1, keys=yoy_cols
    )
    panels["growth_composite"] = yoy_ranked.T.groupby(level=0).mean().T

    # z-score version
    gc = panels["growth_composite"]
    g_mean = gc.mean(axis=1)
    g_std = gc.std(axis=1).replace(0, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        panels["growth_composite_z"] = gc.sub(g_mean, axis=0).div(g_std, axis=0)

    logger.info(f"  [Growth] Added growth_composite from {len(yoy_cols)} yoy factors")
    return panels


# ═══════════════════════════════════════════════════════════════
#  5c. MACRO Composite — macro sensitivity score
# ═══════════════════════════════════════════════════════════════


def add_macro_composite(panels: dict) -> dict:
    """Build Macro Composite from macro sensitivity factors."""
    # Positive: macro_defensive_composite (low rate sensitivity = defensive)
    # Negative: rate/spread/shibor beta (high sensitivity = undesirable)
    macro_long = [k for k in panels if k.endswith("_defensive_composite")]
    macro_short = [
        k
        for k in panels
        if k.startswith("macro_rate_beta_")
        or k.startswith("macro_spread_beta_")
        or k.startswith("macro_shibor_beta_")
    ]

    ranked_parts = []

    for k in macro_long:
        ranked_parts.append(panels[k].rank(axis=1, pct=True))

    for k in macro_short:
        ranked_parts.append(-panels[k].rank(axis=1, pct=True))

    if len(ranked_parts) == 0:
        logger.info("  [Macro] No macro factors available, skip composite")
        return panels

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        arr = np.stack([df.values for df in ranked_parts], axis=-1)
        avg = np.nanmean(arr, axis=-1)

    ref = ranked_parts[0]
    panels["macro_composite"] = pd.DataFrame(avg, index=ref.index, columns=ref.columns)

    # z-score version
    mc = panels["macro_composite"]
    m_mean = mc.mean(axis=1)
    m_std = mc.std(axis=1).replace(0, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        panels["macro_composite_z"] = mc.sub(m_mean, axis=0).div(m_std, axis=0)

    logger.info(
        f"  [Macro] Added macro_composite from {len(macro_long)} long + {len(macro_short)} short factors"
    )
    return panels


# ═══════════════════════════════════════════════════════════════
#  6. 行业轮动因子 (Sector Rotation)
# ═══════════════════════════════════════════════════════════════


def add_sector_rotation_factors(panels, cache_dir, start_date, end_date, rets):
    """6. 行业轮动因子 — 行业动量离散度/板块资金流转导"""
    logger.info("[6/7] Adding Sector Rotation factors...")

    ind_close = _load_industry_close(cache_dir, start_date, end_date)
    if ind_close is None or len(ind_close) < 20:
        logger.warning("[Sector] Insufficient industry_daily data")
        return panels

    # Ensure index types match for intersection
    if not isinstance(ind_close.index, pd.DatetimeIndex):
        ind_close.index = pd.to_datetime(ind_close.index)
    common = rets.index.intersection(ind_close.index)
    if len(common) < 20:
        return panels
    ind_c = ind_close.loc[common]
    ind_rets = ind_c.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    # A. 行业动量离散度（轮动强度）
    rot_strength = ind_rets.std(axis=1)
    rot_strength_20 = rot_strength.rolling(20).mean()

    for name, series in [
        ("sector_rotation_strength", rot_strength),
        ("sector_rotation_ma20", rot_strength_20),
    ]:
        panels[name] = pd.DataFrame(
            np.broadcast_to(series.values[:, None], (len(series), len(rets.columns))),
            index=series.index,
            columns=rets.columns,
        )

    # B. 行业动量幅度（top - bottom decile）
    for w in [5, 20, 60]:
        ind_mom = ind_c.pct_change(w, fill_method=None)
        top = ind_mom.quantile(0.9, axis=1)
        bot = ind_mom.quantile(0.1, axis=1)
        spread = top - bot
        panels[f"sector_mom_spread_{w}"] = pd.DataFrame(
            np.broadcast_to(spread.values[:, None], (len(spread), len(rets.columns))),
            index=spread.index,
            columns=rets.columns,
        )

    # C. 行业动量广度（%正收益行业）
    for w in [20, 60]:
        ind_mom = ind_c.pct_change(w, fill_method=None)
        breadth = (ind_mom > 0).sum(axis=1) / ind_mom.shape[1]
        panels[f"sector_breadth_{w}"] = pd.DataFrame(
            np.broadcast_to(breadth.values[:, None], (len(breadth), len(rets.columns))),
            index=breadth.index,
            columns=rets.columns,
        )

    # D. 行业集中度（HHI）
    for w in [20, 60]:
        ind_mom = ind_c.pct_change(w, fill_method=None)
        weights = ind_mom.abs().div(ind_mom.abs().sum(axis=1), axis=0)
        hhi = (weights**2).sum(axis=1)
        panels[f"sector_hhi_{w}"] = pd.DataFrame(
            np.broadcast_to(hhi.values[:, None], (len(hhi), len(rets.columns))),
            index=hhi.index,
            columns=rets.columns,
        )

    n_added = len([k for k in panels if k.startswith("sector_")])
    logger.info(f"[Sector] Added {n_added} sector rotation panels")
    return panels


# ═══════════════════════════════════════════════════════════════
#  7. 资金流因子 (Fund Flow) — 主力/散户资金流
# ═══════════════════════════════════════════════════════════════


def add_fund_flow_factors(panels, cache_dir, start_date, end_date, rets, v, c):
    """7. 资金流因子 — 净流入动量 + 大小单背离 + 综合"""
    logger.info("[7/7] Adding Fund Flow factors...")

    flow_long = _load_money_flow_panel(cache_dir, start_date, end_date, min_stocks=500)
    if flow_long is None or len(flow_long) == 0:
        logger.warning("[FundFlow] No money_flow data")
        return panels

    # Keep date as YYYY-MM-DD string to match rets.index
    flow_long["date"] = flow_long["date"].astype(str)

    for col, label in [
        ("net_inflow", "net"),
        ("net_inflow_pct", "net_pct"),
        ("super_large_net_inflow", "super"),
        ("large_net_inflow", "large"),
        ("small_net_inflow", "small"),
    ]:
        pivot = flow_long.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="sum"
        )
        pivot = pivot.sort_index().astype(float)
        # Normalize pivot index before reindex (string vs DatetimeIndex)
        if not isinstance(pivot.index, pd.DatetimeIndex):
            pivot.index = pd.to_datetime(pivot.index)
        flow_p = pivot.reindex(index=rets.index, columns=rets.columns)
        if flow_p.notna().sum().sum() == 0 and len(flow_p) > 0:
            pivot.index = pd.to_datetime(pivot.index)
            flow_p = pivot.reindex(index=rets.index, columns=rets.columns)
        panels[f"flow_{label}"] = flow_p

    # A. 净流入动量
    for w in [5, 20]:
        net = panels.get("flow_net")
        if net is not None:
            panels[f"flow_net_mom_{w}"] = net.rolling(w, min_periods=3).mean()

    # B. 大小单背离（散户买入 - 主力买入）
    small = panels.get("flow_small")
    large = panels.get("flow_large")
    super_l = panels.get("flow_super")
    if small is not None and large is not None:
        div = small - large
        panels["flow_retail_dominance"] = div
    if super_l is not None and large is not None:
        total = super_l.abs() + large.abs()
        panels["flow_super_ratio"] = safe_div(super_l.abs(), total.replace(0, np.nan))

    # C. 资金流方向得分
    net_20 = panels.get("flow_net_mom_20")
    div_ = panels.get("flow_retail_dominance")
    if net_20 is not None and div_ is not None:
        n_rank = net_20.rank(axis=1, pct=True)
        d_rank = (-div_).rank(axis=1, pct=True)
        panels["flow_composite"] = (n_rank + d_rank) / 2

    n_added = len([k for k in panels if k.startswith("flow_")])
    logger.info(f"[FundFlow] Added {n_added} fund flow panels")
    return panels


def add_sector_industry_factors(
    panels, cache_dir, c, rets, start_date="2026-01-01", warmup_days=120
):
    """基于 industry_meta 的板块行业因子（替代过期的 industry_daily）

    Factors computed:
    - ind_momentum_5/20/60 : Industry equal-weighted median momentum
    - ind_adjusted_mom_5/20/60 : Stock return minus industry median return
    - ind_breadth_20/60 : %% of stocks in industry with positive momentum
    - ind_rotation_5/20 : Change in industry rank
    """
    import time

    t0 = time.time()

    logger.info("[Industry] Adding industry factors from industry_meta...")

    meta_path = Path(cache_dir) / "market_data" / "meta" / "industry"
    if not meta_path.exists():
        logger.warning("[Industry] industry_meta directory not found")
        return panels

    meta = FactorCache().load_meta_panel("industry")  # snapshot 表
    if meta is None or meta.empty:
        logger.warning("[Industry] No industry_meta snapshot found")
        return panels

    ind_map = meta.set_index("symbol")["industry_l1"].to_dict()

    sym_inds = pd.Series({sym: ind_map.get(sym) for sym in c.columns}).dropna()
    if len(sym_inds) < 50:
        logger.warning(f"[Industry] Only {len(sym_inds)} symbols mapped, skipping")
        return panels

    logger.info(
        f"[Industry] Mapped {len(sym_inds)}/{len(c.columns)} symbols to {sym_inds.nunique()} industries"
    )

    # Save industry-median data for proper industry-level rotation computation
    ind_mom_data = {}

    for w in [5, 20, 60]:
        stock_mom = c.pct_change(w, fill_method=None)
        long_mom = stock_mom.stack().reset_index()
        long_mom.columns = ["date", "symbol", "momentum"]
        long_mom["industry"] = long_mom["symbol"].map(ind_map)
        long_mom = long_mom.dropna(subset=["industry"])

        ind_mom = long_mom.groupby(["date", "industry"])["momentum"].median()
        ind_mom = ind_mom.reset_index(name=f"ind_momentum_{w}")
        if w in [5, 20]:
            ind_mom_data[w] = ind_mom.copy()

        merged = long_mom[["date", "symbol", "industry", "momentum"]].merge(
            ind_mom, on=["date", "industry"], how="left"
        )
        merged[f"ind_adjusted_mom_{w}"] = (
            merged["momentum"] - merged[f"ind_momentum_{w}"]
        )

        for col in [f"ind_momentum_{w}", f"ind_adjusted_mom_{w}"]:
            panel = merged.pivot(index="date", columns="symbol", values=col)
            if not panel.empty:
                panel.index = pd.to_datetime(panel.index)
                panel = panel.reindex(index=c.index, columns=c.columns)
                panels[col] = panel

        if w in [20, 60]:
            breadth = (
                long_mom.groupby(["date", "industry"])["momentum"]
                .apply(lambda x: (x > 0).mean())
                .reset_index(name=f"ind_breadth_{w}")
            )
            merged_b = long_mom[["date", "symbol", "industry", "momentum"]].merge(
                breadth, on=["date", "industry"], how="left"
            )
            panel_b = merged_b.pivot(
                index="date", columns="symbol", values=f"ind_breadth_{w}"
            )
            if not panel_b.empty:
                panel_b.index = pd.to_datetime(panel_b.index)
                panel_b = panel_b.reindex(index=c.index, columns=c.columns)
                panels[f"ind_breadth_{w}"] = panel_b

    # Fix: compute industry-level rank change (NOT stock-level rank change)
    for w in [5, 20]:
        if w not in ind_mom_data:
            continue
        df = ind_mom_data[w].copy()
        df["date"] = df["date"].astype(str)
        df = df.sort_values(["industry", "date"])
        df["ind_rank"] = df.groupby("date")[f"ind_momentum_{w}"].rank(ascending=False)
        df["rank_change"] = df.groupby("industry")["ind_rank"].diff()

        # Map back to stock-level panel (each stock gets its industry"s rank change)
        long_syms = c.stack().reset_index()[["date", "symbol"]]
        long_syms.columns = ["date", "symbol"]
        long_syms["date"] = long_syms["date"].astype(str)
        long_syms["industry"] = long_syms["symbol"].map(ind_map)
        merged = long_syms[["date", "symbol", "industry"]].merge(
            df[["date", "industry", "rank_change"]], on=["date", "industry"], how="left"
        )
        rotation = merged.pivot(index="date", columns="symbol", values="rank_change")
        if not rotation.empty:
            rotation.index = pd.to_datetime(rotation.index)
            rotation = rotation.reindex(index=c.index, columns=c.columns)
            panels[f"ind_rotation_{w}"] = rotation

    n_added = len([k for k in panels if k.startswith("ind_")])
    elapsed = time.time() - t0
    logger.info(f"[Industry] Added {n_added} industry factors ({elapsed:.1f}s)")
    return panels


def build_sector_report(
    c: pd.DataFrame,
    rets: pd.DataFrame,
    panels: dict,
    cache_dir: str,
    start_date: str,
    end_date: str,
    output_path: str | None = None,
    rets_conc: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Build per-industry report with momentum, breadth, and factor composite scores.

    Returns DataFrame with columns:
        date, industry, n_stocks, return_*d, momentum_*d, breadth_*d,
        defense_score, value_score, alpha_score
    """
    from pathlib import Path

    meta_path = Path(cache_dir) / "market_data" / "meta" / "industry"
    if not meta_path.exists():
        logger.warning("[SectorReport] industry_meta directory not found")
        return None

    meta = FactorCache().load_meta_panel("industry")
    if meta is None or meta.empty:
        logger.warning("[SectorReport] No industry_meta snapshot found")
        return None

    ind_map = meta.set_index("symbol")["industry_l1"].to_dict()
    symbols = list(c.columns)
    sym_inds = {sym: ind_map.get(sym) for sym in symbols}
    valid_syms = {k: v for k, v in sym_inds.items() if v is not None}

    if len(valid_syms) < 30:
        logger.warning(
            f"[SectorReport] Only {len(valid_syms)} symbols mapped, skipping"
        )
        return None

    ind_to_syms: dict[str, list[str]] = {}
    for sym, ind in valid_syms.items():
        ind_to_syms.setdefault(ind, []).append(sym)

    # Ensure index is datetime
    if not isinstance(rets.index, pd.DatetimeIndex):
        rets.index = pd.to_datetime(rets.index)
    # Ensure rets_conc index matches rets index type
    if rets_conc is not None and not isinstance(rets_conc.index, type(rets.index)):
        rets_conc.index = pd.to_datetime(rets_conc.index)

    window_end = pd.to_datetime(rets.index[-1])
    window_start = window_end - pd.Timedelta(days=30)
    dates_mask = pd.to_datetime(rets.index) >= window_start
    dates = rets.index[dates_mask]

    rows = []
    for _d_idx, d in enumerate(dates):
        d_str = str(d)[:10]
        for ind, syms_in_ind in ind_to_syms.items():
            n_stocks = len(syms_in_ind)
            if n_stocks < 3:
                continue

            # Check syms present in rets (forward returns) and rets_conc (concurrent)
            syms_in_rets = [s for s in syms_in_ind if s in rets.columns]
            syms_in_conc = [
                s
                for s in syms_in_ind
                if rets_conc is not None and s in rets_conc.columns
            ]
            # Use whichever has more symbols available, preferring rets
            syms_present = syms_in_rets if len(syms_in_rets) >= 3 else syms_in_conc
            if len(syms_present) < 3:
                continue

            r = rets.loc[d, syms_present] if d in rets.index else pd.Series(dtype=float)
            # Use concurrent returns for daily avg (not forward returns)
            if rets_conc is not None and d in rets_conc.index:
                r_conc = rets_conc.loc[
                    d, [s for s in syms_present if s in rets_conc.columns]
                ]
                avg_ret = r_conc.mean() if len(r_conc) > 0 else None
            else:
                r = (
                    rets.loc[d, [s for s in syms_present if s in rets.columns]]
                    if d in rets.index
                    else pd.Series(dtype=float)
                )
                avg_ret = r.mean()

            # Return over windows
            ret_wins = {}
            for w in [1, 5, 20, 60]:
                if len(rets.loc[:d]) >= w:
                    # Concurrent return for 1d (forward returns NaN on latest day)
                    if rets_conc is not None and w == 1:
                        window_data = rets_conc.loc[:d].iloc[-w:]
                    else:
                        window_data = rets.loc[:d].iloc[-w:]
                    cum_ret = (
                        1
                        + window_data[
                            [s for s in syms_present if s in window_data.columns]
                        ]
                    ).prod() - 1
                    ret_wins[w] = cum_ret.mean() if len(cum_ret.dropna()) > 0 else None
                else:
                    ret_wins[w] = None

            row = {
                "date": d_str,
                "industry": ind,
                "n_stocks": n_stocks,
                "avg_return": avg_ret,
            }
            for w_ret, val in ret_wins.items():
                row[f"return_{w_ret}d"] = val

            # Momentum from panels
            for w_mom in [5, 20, 60]:
                col = f"ind_momentum_{w_mom}"
                if col in panels and d in panels[col].index:
                    # Only select symbols that exist in this panel's columns
                    panel_syms = [s for s in syms_present if s in panels[col].columns]
                    if len(panel_syms) >= 3:
                        vals = panels[col].loc[d, panel_syms].dropna()
                    else:
                        vals = pd.Series(dtype=float)
                    row[f"momentum_{w_mom}d"] = vals.median() if len(vals) > 0 else None
                col_a = f"ind_adjusted_mom_{w_mom}"
                if col_a in panels and d in panels[col_a].index:
                    panel_syms = [s for s in syms_present if s in panels[col_a].columns]
                    vals = (
                        panels[col_a].loc[d, panel_syms].dropna()
                        if panel_syms
                        else pd.Series(dtype=float)
                    )
                    row[f"adjusted_mom_{w_mom}d"] = (
                        vals.median() if len(vals) > 0 else None
                    )

            # Breadth
            for w_b in [20, 60]:
                col = f"ind_breadth_{w_b}"
                if col in panels and d in panels[col].index:
                    panel_syms = [s for s in syms_present if s in panels[col].columns]
                    vals = (
                        panels[col].loc[d, panel_syms].dropna()
                        if panel_syms
                        else pd.Series(dtype=float)
                    )
                    row[f"breadth_{w_b}d"] = vals.median() if len(vals) > 0 else None

            # Rotation
            for w_r in [5, 20]:
                col = f"ind_rotation_{w_r}"
                if col in panels and d in panels[col].index:
                    panel_syms = [s for s in syms_present if s in panels[col].columns]
                    vals = (
                        panels[col].loc[d, panel_syms].dropna()
                        if panel_syms
                        else pd.Series(dtype=float)
                    )
                    row[f"rotation_{w_r}d"] = vals.median() if len(vals) > 0 else None

            # Defense composite (if available)
            for comp_name in [
                "defense_composite",
                "value_composite",
                "quality_composite",
                "stable_composite",
                "div_yield",
                "dividend_composite",
            ]:
                if comp_name in panels and d in panels[comp_name].index:
                    comp_syms = [
                        s for s in syms_present if s in panels[comp_name].columns
                    ]
                    vals = (
                        panels[comp_name].loc[d, comp_syms].dropna()
                        if comp_syms
                        else pd.Series(dtype=float)
                    )
                    row[comp_name] = vals.median() if len(vals) > 0 else None

            rows.append(row)

    if not rows:
        logger.warning("[SectorReport] No rows generated")
        return None

    report = pd.DataFrame(rows)
    report = report.sort_values(["date", "industry"])

    if output_path:
        report.to_csv(output_path, index=False)
        logger.info(f"[SectorReport] Saved to {output_path}")

    return report


def evaluate_new_factors(
    cache_dir: str = "data_cache",
    start_date: str = "2026-01-01",
    end_date: str = "2026-06-30",
    warmup_days: int = 120,
    min_dates: int = 15,
    min_stocks: int = 30,
    output_dir: str | None = None,
) -> pd.DataFrame:
    """主入口：加载数据 → 构建因子 → 11维分类 → IC评估"""
    if output_dir:
        out_dir = Path(output_dir)
    else:
        from ...core.config import TEMP_DIR

        out_dir = TEMP_DIR / "evaluation" / "defense_alpha_theme"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # Compute warmup start for rolling window initialization
    from pandas import Timestamp

    eval_start_ts = Timestamp(start_date)
    load_start_ts = eval_start_ts - pd.Timedelta(days=int(warmup_days * 1.5))
    load_start = load_start_ts.strftime("%Y-%m-%d")
    logger.info(
        f"  Warmup: loading data from {load_start} (eval starts at {start_date})"
    )
    logger.info("=" * 60)
    logger.info(
        "18D Factor System Evaluation (Defense+Alpha+Theme+SMB+VolPrice+VolRisk+Pattern+Trend+Volume+Technical+Style+Dividend+Macro+Sector+Flow+Liquidity)"
    )
    logger.info("=" * 60)

    # ── Step 1: Load raw data ──
    logger.info("[1/4] Loading raw market + valuation data...")
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data(
        cache_dir, load_start, end_date
    )

    # Drop known bad/corrupted dates from raw data
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = drop_bad_dates(
        KNOWN_BAD_DATES, c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc
    )

    # Also load valuation data
    base = Path(cache_dir) / "market_data" / "daily" / "stock_valuation"
    vdirs = (
        sorted(
            [
                d
                for d in base.glob("date=*")
                if load_start <= d.name.split("=")[1] <= end_date
            ]
        )
        if base.exists()
        else []
    )

    val_panels = FactorCache().load_meta_panel(
        "stock_valuation",
        start=load_start,
        end=end_date,
        ignore_partition=True,
    )
    val_dfs = []
    if val_panels:
        for d_str, df in val_panels.items():
            if df is None or df.empty:
                continue
            sub = df.copy()
            sub["date"] = d_str
            val_dfs.append(sub)

    pb = ps = pcf = dv_ratio = dv_ttm = turnover_ratio = total_shares = None
    if val_dfs:
        val_all = pd.concat(val_dfs, ignore_index=True)
        val_all["symbol"] = val_all["symbol"].str.lower()
        logger.info(
            f"  Loaded {len(val_all):,} valuation rows, "
            f"{val_all['date'].nunique()} dates"
        )

        # Helper: pivot valuation col and fix datetime index
        def _val_pivot(col: str) -> pd.DataFrame:
            return (
                val_all.pivot_table(
                    index="date", columns="symbol", values=col, aggfunc="first"
                )
                .sort_index()
                .astype(float)
                .pipe(lambda x: x.set_index(pd.to_datetime(x.index)))
            )

        val_pivot = _val_pivot("pe_ratio")
        val_pivot = val_pivot.reindex(index=rets.index, columns=rets.columns)

        # pe already loaded; load other columns
        pb = _val_pivot("pb_ratio")
        pb = pb.reindex(index=rets.index, columns=rets.columns)

        ps = _val_pivot("ps_ratio")
        ps = ps.reindex(index=rets.index, columns=rets.columns)

        pcf = _val_pivot("pcf_ratio")
        pcf = pcf.reindex(index=rets.index, columns=rets.columns)
        if pcf is not None and pcf.notna().sum().sum() == 0:
            logger.warning("  PCF ratio is 100% NaN — setting to None")
            pcf = None

        dv_ratio = _val_pivot("dv_ratio")
        dv_ratio = dv_ratio.reindex(index=rets.index, columns=rets.columns)

        dv_ttm = _val_pivot("dv_ttm")
        dv_ttm = dv_ttm.reindex(index=rets.index, columns=rets.columns)

        turnover_ratio = _val_pivot("turnover_ratio")
        turnover_ratio = turnover_ratio.reindex(index=rets.index, columns=rets.columns)

        total_shares = _val_pivot("total_shares")
        total_shares = total_shares.reindex(index=rets.index, columns=rets.columns)

    # Drop bad dates from valuation panels too
    pb, ps, pcf, dv_ratio, dv_ttm, turnover_ratio, total_shares = drop_bad_dates(
        KNOWN_BAD_DATES, pb, ps, pcf, dv_ratio, dv_ttm, turnover_ratio, total_shares
    )

    logger.info(f"  Data shapes: c={c.shape}, rets={rets.shape}")
    logger.info(
        f"  Valuation: PE={pe is not None}, PB={pb is not None}, "
        f"dv_ttm={dv_ttm is not None}"
    )

    # ── turnover_rate from stock_daily (走 FactorCache.load_market_panel) ──
    turnover_rate_stock_daily = None
    try:
        market_panel = FactorCache().load_market_panel(
            start=load_start,
            end=end_date,
            columns=["turnover_rate"],
        )
        if market_panel and "turnover_rate" in market_panel:
            tr_pivot = market_panel["turnover_rate"].astype(float)
            tr_pivot = tr_pivot.reindex(index=rets.index, columns=rets.columns)
            turnover_rate_stock_daily = tr_pivot
            logger.info(
                f"  stock_daily turnover_rate loaded: {turnover_rate_stock_daily.shape}"
            )
    except Exception as _exc:
        logger.info(f"  stock_daily turnover_rate load skipped: {_exc}")

    if turnover_rate_stock_daily is not None and not turnover_rate_stock_daily.empty:
        # Override the NaN-filled valuation version
        turnover_ratio = turnover_rate_stock_daily
        logger.info(
            f"  Using stock_daily turnover_rate for liquidity ({turnover_rate_stock_daily.notna().sum().sum() / turnover_rate_stock_daily.size * 100:.1f}% non-NaN)"
        )

    # ── Replace dv_ttm/dv_ratio with reconstructed panel from dividend events ──
    logger.info(
        "[DividendTTM] Reconstructing dv_ttm from meta/dividend event stream..."
    )
    new_dv_ttm = build_dividend_ttm_panel(
        cache_dir, close=c, start_date=load_start, end_date=end_date
    )
    if new_dv_ttm is not None and not new_dv_ttm.empty:
        dv_ratio_new = new_dv_ttm.reindex(index=rets.index, columns=rets.columns)
        logger.info(
            f"[DividendTTM] dv_ttm dates: old={dv_ttm.shape[0] if dv_ttm is not None else 0}, new={dv_ratio_new.shape[0]}"
        )
        dv_ttm = dv_ratio_new
        dv_ratio = dv_ratio_new
    else:
        logger.warning(
            "[DividendTTM] Build failed, keeping original dv_ttm from stock_valuation"
        )
    # ── Forward-fill valuation data to extend coverage to latest stock_daily dates ──
    # PE/PB/MC are reasonably stable day-to-day; forward-fill bridges weekend/holiday gaps
    val_panels = {
        "pe": pe,
        "pb": pb,
        "ps": ps,
        "pcf": pcf,
        "dv_ratio": dv_ratio,
        "dv_ttm": dv_ttm,
        "turnover_ratio": turnover_ratio,
        "total_shares": total_shares,
    }
    for val_name, val_panel in val_panels.items():
        if (
            val_panel is not None
            and isinstance(val_panel, pd.DataFrame)
            and not val_panel.empty
        ):
            n_before = val_panel.notna().sum().sum()
            val_panel = val_panel.reindex(index=rets.index, columns=rets.columns)
            val_panel = val_panel.ffill()
            n_after = val_panel.notna().sum().sum()
            logger.info(
                f"  [FFill] {val_name}: {n_before:,} → {n_after:,} non-NaN (+{(n_after - n_before) / max(n_before, 1) * 100:.1f}%)"
            )
            # Update panel variable in current scope
            if val_name == "pe":
                pe = val_panel
            elif val_name == "pb":
                pb = val_panel
            elif val_name == "ps":
                ps = val_panel
            elif val_name == "pcf":
                pcf = val_panel
            elif val_name == "dv_ratio":
                dv_ratio = val_panel
            elif val_name == "dv_ttm":
                dv_ttm = val_panel
            elif val_name == "turnover_ratio":
                turnover_ratio = val_panel
            elif val_name == "total_shares":
                total_shares = val_panel

    # ── Step 2: Build base factors ──
    logger.info("[2/4] Building base factor panels...")
    panels = make_factors(c, o, h, l, v, a_amt, pe, mc)

    # ── Step 2b: Load cached factors from factors.parquet ──
    # (1398 pre-computed columns: raw_*, gs_*, ai_*, talib_*, yoy_*, etc.)
    # NOTE: _load_cached_factors was imported but NOT called — this was the
    #       root cause of Growth dimension (yoy_*) being absent from eval.
    n_before = len(panels)
    panels = _load_cached_factors(cache_dir, c, panels, load_start, end_date)
    n_added = len(panels) - n_before
    logger.info(f"  Loaded {n_added} cached factor panels (total {len(panels)})")

    # ── Step 3: Add extension factor categories ──
    logger.info("[3/4] Adding extension factors...")

    # 3a: Defense quality + value + dividend
    panels = add_defense_quality(
        panels,
        c,
        o,
        h,
        l,
        v,
        a_amt,
        pe,
        mc,
        pb,
        ps,
        pcf,
        dv_ratio,
        dv_ttm,
        turnover_ratio,
        total_shares,
        concurrent_rets,
    )

    # 3aa: Dividend stability + growth + quality
    panels = add_dividend_factors(panels, dv_ttm, dv_ratio, concurrent_rets)

    # 3ab: Defense composite score
    panels = add_defense_composite(panels)

    # 3b: PIN/VPIN factors
    panels = add_vpin_factors(panels, c, o, h, l, v, a_amt, concurrent_rets)

    # 3c: Baker-Wurgler sentiment composite
    panels = add_sentiment_composite(
        panels, c, o, h, l, v, a_amt, concurrent_rets, turnover_ratio, mc
    )

    # 3d: BlockTrade factors (zero additional download)
    panels = add_blocktrade_factors(panels, cache_dir, load_start, end_date, c, v)

    # 3e: DragonTiger factors (zero additional download)
    panels = add_dragontiger_factors(panels, cache_dir, load_start, end_date, c)

    # 3f: LimitUp factors (zero additional download)
    panels = add_limitup_factors(
        panels, cache_dir, load_start, end_date, c, concurrent_rets
    )

    # 3f-L: Liquidity factors (turnover + Amihud + share-adjusted)
    panels = add_liquidity_factors(
        panels, c, v, a_amt, concurrent_rets, turnover_ratio, total_shares
    )

    # 3g: Macro Sensitivity factors (P0)
    panels = add_macro_factors(panels, cache_dir, load_start, end_date, concurrent_rets)

    # 3h: Sector Rotation factors (P0)
    panels = add_sector_rotation_factors(
        panels, cache_dir, load_start, end_date, concurrent_rets
    )
    panels = add_sector_industry_factors(
        panels, cache_dir, c, concurrent_rets, start_date
    )

    # 3i: Fund Flow factors (P0)
    panels = add_fund_flow_factors(
        panels, cache_dir, load_start, end_date, concurrent_rets, v, c
    )

    # 3i-G: Growth composite from yoy_* cached factors
    panels = add_growth_composite(panels, load_start, end_date)

    # -- 3j: 8-Dimension composites --
    from .eight_dimensions import add_eight_dim_composites, evaluate_eight_dimensions

    panels = add_eight_dim_composites(panels)
    _8d_result = evaluate_eight_dimensions(panels, rets, min_stocks=min_stocks)
    if _8d_result["report"]:
        print(_8d_result["report"])

    logger.info(f"  Total panels to evaluate: {len(panels)}")

    # Drop known bad dates from all factor panels
    if not panels:
        logger.warning("  No panels to evaluate!")
        return pd.DataFrame()
    bad_in_index = [
        d for d in KNOWN_BAD_DATES if d in panels[list(panels.keys())[0]].index
    ]
    if bad_in_index:
        logger.info(
            f"  Dropping {len(bad_in_index)} bad dates from all factor panels: {bad_in_index}"
        )
        panels = {
            k: v.drop(bad_in_index, errors="ignore")
            if isinstance(v, (pd.DataFrame, pd.Series))
            else v
            for k, v in panels.items()
        }
        rets = rets.drop(bad_in_index, errors="ignore")

    # Compute concurrent returns for sector report (not shifted forward)
    rets_conc = c.pct_change()
    if bad_in_index:
        rets_conc = rets_conc.drop(bad_in_index, errors="ignore")

    # Build sector report before slicing
    try:
        sector_report = build_sector_report(
            c,
            rets,
            panels,
            cache_dir,
            start_date,
            end_date,
            output_path=str(out_dir / "sector_report.csv"),
            rets_conc=rets_conc,
        )
        if sector_report is not None:
            latest_date = sector_report["date"].max()
            latest = sector_report[sector_report["date"] == latest_date].sort_values(
                "return_20d", ascending=False
            )
            print(f"\n{'=' * 70}")
            print(f"  SECTOR REPORT — Latest ({latest_date})")
            print(f"{'=' * 70}")
            for col in [
                "return_5d",
                "return_20d",
                "momentum_5d",
                "momentum_20d",
                "breadth_20d",
                "defense_composite",
                "value_composite",
            ]:
                if col in latest.columns:
                    safe_col = pd.to_numeric(latest[col], errors="coerce")
                    top5 = (
                        latest.assign(**{col: safe_col})
                        .dropna(subset=[col])
                        .nlargest(5, col)
                    )
                    bot5 = (
                        latest.assign(**{col: safe_col})
                        .dropna(subset=[col])
                        .nsmallest(5, col)
                    )
                    if len(top5) > 0:
                        print(f"\n  [Top] {col}:")
                        for _, r in top5.iterrows():
                            print(
                                f"    {r['industry']:<25} {r[col]:>8.4f}  (n={r['n_stocks']:.0f})"
                            )
                    if len(bot5) > 0:
                        print(f"  [Bot] {col}:")
                        for _, r in bot5.iterrows():
                            print(
                                f"    {r['industry']:<25} {r[col]:>8.4f}  (n={r['n_stocks']:.0f})"
                            )

    except Exception as e:
        logger.warning(f"  Sector report failed (non-fatal): {e}")
        sector_report = None

    # ── Step 4: Evaluate ──
    logger.info("[4/4] Running IC evaluation...")
    # Slice to evaluation period only (skip warmup dates)
    rets_eval = rets.loc[rets.index >= start_date].copy()
    panels_eval = {}
    for k, v in panels.items():
        if isinstance(v, pd.DataFrame) and len(v) > 0:
            try:
                panels_eval[k] = v.loc[v.index >= start_date].copy()
            except Exception:
                panels_eval[k] = v
        else:
            panels_eval[k] = v
    logger.info(
        f"  Sliced to eval period: rets {rets_eval.shape}, {len(panels_eval)} panels"
    )
    result = fast_ic_eval(panels_eval, rets_eval, min_dates, min_stocks)

    # Guard: if no factors were evaluated, skip categorization
    if result.empty:
        logger.warning("  No factors evaluated — returning empty result")
        return result

    # Add category labels
    def categorize(name: str) -> str:
        """15-Dimension Factor Categorization System

        1  Defense       -- Quality + Value (low-vol + dividend SPLIT out, see below)
        2  Alpha         -- Price Momentum + VPIN + BlockTrade + DragonTiger
        3  Theme          -- Retail Sentiment + LimitUp/LimitDown
        4  SMB            -- Size Exposure (small minus big)
        5  VolumePrice    -- Price-Volume relationship (vwap, corr_cv, cmf, obv, mf)
        6  VolatilityRisk -- Return volatility, Sharpe, Kurtosis, Skew, ATR
        7  Pattern        -- K-line candlestick patterns (body, shadow, location)
        8  Trend          -- Trend strength (efficiency ratio, distance, bias)
        9  Volume         -- Volume/Amount quantity (MA, dvol, ratio)
        10 Technical      -- Basic technical indicators (MA, MACD, KDJ, RSI, Bollinger)
        11 Dividend       -- Dividend yield / stability / growth (split from Defense
                             because dividend_* is currently a NEGATIVE IR signal in
                             the 2026-06 low-rate, growth-stock market; bundling it
                             with Quality+Value was diluting the defense composite)
        12 Growth         -- Fundamental growth: YoY EPS/ROE/NP/OpsRev/OCFPS (yoy_*)
        13 Macro          -- Interest-rate / liquidity / inflation sensitivity beta
        14 Sector         -- Industry rotation strength / dispersion / breadth / HHI
        15 Flow           -- Money-flow net inflow, retail vs institutional dominance
        16 Liquidity      -- Turnover ratio (separated from Volume for clarity)
        """
        # 1  Defense: Quality + Value (D dividend SPLIT out to 11)
        if name.startswith(("defense_", "value_")):
            return "Defense"

        # 16 Growth: fundamental growth (yoy_*)
        if name.startswith(("yoy_", "growth_", "grossprofit_")):
            return "Growth"

        # 2  Alpha: Momentum + VPIN + BlockTrade + DragonTiger + Returns/ROC
        if (
            name.startswith(
                (
                    "momentum_",
                    "mom_",
                    "vpin_",
                    "block_",
                    "dt_",
                    "return_",
                    "log_return_",
                    "roc_",
                )
            )
            or name == "trix"
        ):
            return "Alpha"

        # 3  Theme: Retail Sentiment + LimitUp/LimitDown
        if name.startswith(("sent_", "limit_")):
            return "Theme"

        # 4  SMB: Size Exposure
        if name == "size":
            return "SMB"

        # 5  VolumePrice: Price-volume relationship
        if name.startswith(("vwap", "corr_cv", "cmf_", "obv", "mf_net", "mfi_")):
            return "VolumePrice"

        # 6  VolatilityRisk: Return vol, Sharpe, Kurtosis, Skew, ATR
        #    IMPORTANT: Check volatility_ BEFORE vol_ to avoid mis-classification
        if (
            name.startswith(("volatility_", "sharpe_", "kurt_", "skew_", "atr_"))
            or name == "vol_20"
        ):
            return "VolatilityRisk"

        # 7  Pattern: K-line body/shadow/position
        if name in (
            "body",
            "body_ratio",
            "upper_shadow",
            "lower_shadow",
            "close_location",
        ):
            return "Pattern"

        # 8  Trend: Trend strength (efficiency, distance to high/low, bias)
        if name.startswith(
            ("efficiency_ratio_", "dist_high_", "dist_low_", "ma20_bias", "bias_")
        ):
            return "Trend"

        # 9  Volume: Volume / Amount quantity
        if name.startswith(
            (
                "vol_ma_",
                "vma_",
                "dvol_",
                "amount_ma_",
                "volume_ratio",
                "amount_ratio",
                "vol_ratio_",
            )
        ):
            return "Volume"

        # 10  Technical: Basic technical indicators (catch-all)
        if name.startswith(
            (
                "ma_",
                "ema_",
                "boll_",
                "macd_",
                "kdj_",
                "rsi_",
                "williams_",
                "cci_",
                "aroon_",
            )
        ):
            return "Technical"

        # Style: PE / EP (valuation-based)
        if name.startswith(("pe_", "ep")):
            return "Style"

        # 11 Dividend: split out of Defense (see header comment)
        if name.startswith("dividend_"):
            return "Dividend"

        # dim_*: 8-Dimension composites → map to their categories
        if name.startswith("dim_"):
            if "quality" in name:
                return "Defense"
            if "value" in name:
                return "Defense"
            if "lowvol" in name:
                return "Defense"
            if "dividend" in name:
                return "Dividend"
            if "momentum" in name:
                return "Alpha"
            if "sentiment" in name:
                return "Theme"
            if "sector" in name:
                return "Sector"
            if "growth" in name:
                return "Growth"
            if "size" in name:
                return "SMB"
            return "Alpha"  # fallback

        # 12 Macro / 13 Sector / 14 Flow: market-level dimensions
        if name.startswith("ind_"):
            return "Sector"
        if name.startswith("macro_"):
            return "Macro"
        if name.startswith("sector_"):
            return "Sector"
        if name.startswith("flow_"):
            return "Flow"

        # 15 Liquidity: turnover ratio (separated from Volume dimension)
        if name.startswith(("liquidity_", "turnover_", "amihud_", "illiq_")):
            return "Liquidity"

    # Early return if no factors survived the evaluator
    if len(result) == 0:
        logger.warning("  No factors survived IC evaluation — returning empty")
        return result

        return "Other"

    result["category"] = result["factor"].apply(categorize)

    # Save
    out_path = out_dir / "factor_18d_evaluation.csv"
    result.to_csv(out_path, index=False)
    logger.info(f"  Saved to {out_path}")

    # Print summary
    elapsed = time.time() - t0
    logger.info(f"Total time: {elapsed:.1f}s")

    print(f"\n{'=' * 70}")
    print("  18D FACTOR SYSTEM EVALUATION SUMMARY")
    print(f"  Period: {start_date} → {end_date}")
    print(f"  Total factors evaluated: {len(result)}")
    print(f"  Categories: {result['category'].value_counts().to_dict()}")
    print(f"{'=' * 70}\n")

    # Top factors by category
    for cat in [
        "Defense",
        "Alpha",
        "Theme",
        "SMB",
        "VolumePrice",
        "VolatilityRisk",
        "Pattern",
        "Trend",
        "Volume",
        "Technical",
        "Style",
        "Dividend",
        "Macro",
        "Sector",
        "Flow",
        "Liquidity",
    ]:
        cat_df = result[result["category"] == cat].head(10)
        if len(cat_df) == 0:
            continue
        print(f"\n  ▸ {cat} (Top {len(cat_df)}):")
        print(f"    {'Factor':<25} {'IC':>7} {'IR':>7} {'Spread':>8} {'Score':>6}")
        print(f"    {'-' * 25} {'-' * 7} {'-' * 7} {'-' * 8} {'-' * 6}")
        for _, row in cat_df.iterrows():
            print(
                f"    {row['factor']:<25} {row['ic_mean']:>7.4f} "
                f"{row['ic_ir']:>7.4f} {row['annualized_spread']:>8.4f} "
                f"{row['score']:>6.1f}"
            )

    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    result = evaluate_new_factors()
    print("\nDone. Top 20 factors by score:")
    print(
        result.head(20)[["factor", "category", "ic_mean", "ic_ir", "score"]].to_string()
    )

    # Per-category summary
    print("\n--- Per-Category Summary ---")
    cat_summary = (
        result.groupby("category")
        .agg(
            n_factors=("factor", "count"),
            mean_ic=("ic_mean", "mean"),
            mean_ir=("ic_ir", "mean"),
            n_sig=("ic_ir", lambda x: (abs(x) > 0.3).sum()),
        )
        .sort_values("mean_ic", ascending=False)
    )
    print(cat_summary.to_string())
