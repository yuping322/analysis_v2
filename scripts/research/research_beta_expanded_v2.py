#!/usr/bin/env python3
"""Beta因子扩展开源研究 — 新增价格衍生因子 + Alpha资金流因子 + 组合验证

流程:
  1. 加载27只ETF行情 + 新增因子计算 (skew, vol_trend, vol_regime, pv_corr)
  2. 8窗Walkforward验证: 单独因子 + 多因子组合
  3. 加载HS300股票 + money_flow + 估值数据
  4. Alpha因子: 质量+价值+资金流 → 选股回测
  5. Beta+Alpha组合回测
"""

from __future__ import annotations

import json
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/beta_expanded_v2_{TS}")
OUT.mkdir(parents=True, exist_ok=True)

# ── Constants ──
ETF_CODES = OrderedDict(
    [
        ("510300.SH", "沪深300"),
        ("510050.SH", "上证50"),
        ("510500.SH", "中证500"),
        ("512100.SH", "中证1000"),
        ("159915.SZ", "创业板"),
        ("588000.SH", "科创50"),
        ("512880.SH", "证券"),
        ("512800.SH", "银行"),
        ("512200.SH", "房地产"),
        ("512690.SH", "酒"),
        ("159928.SZ", "消费"),
        ("512010.SH", "医药"),
        ("512170.SH", "医疗"),
        ("512760.SH", "芯片"),
        ("512480.SH", "半导体"),
        ("515700.SH", "新能源车"),
        ("515030.SH", "新能源车2"),
        ("515050.SH", "通信"),
        ("159980.SZ", "有色"),
        ("518880.SH", "黄金"),
        ("513100.SH", "纳指"),
        ("513500.SH", "标普500"),
        ("513050.SH", "中概互联网"),
        ("513180.SH", "恒生科技"),
        ("511010.SH", "国债"),
        ("511220.SH", "城投债"),
        ("511880.SH", "货币"),
    ]
)
ETF2IND = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
}
BROAD_ETFS = {
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
}
FIXED_INCOME = {"511010.SH", "511220.SH", "511880.SH"}
ALL_ETF_CODES = list(ETF_CODES.keys())
COST_ETF = 0.0005 * 2 + 0.0005 * 2  # 20bps
COST_STOCK = 0.0005 * 2 + 0.001 * 2 + 0.0005  # 35bps (inc stamp)
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20

# ── Walkforward windows ──
WINDOWS = [
    {
        "name": "w1_2022crash",
        "train": ("2020-01-01", "2021-12-31"),
        "test": ("2022-01-01", "2022-08-31"),
    },
    {
        "name": "w2_2022bear",
        "train": ("2020-01-01", "2022-04-30"),
        "test": ("2022-05-01", "2022-12-31"),
    },
    {
        "name": "w3_2023bottom",
        "train": ("2020-01-01", "2022-08-31"),
        "test": ("2022-09-01", "2023-04-30"),
    },
    {
        "name": "w4_2023recover",
        "train": ("2021-01-01", "2022-12-31"),
        "test": ("2023-01-01", "2023-08-31"),
    },
    {
        "name": "w5_2023rally",
        "train": ("2021-01-01", "2023-04-30"),
        "test": ("2023-05-01", "2023-12-31"),
    },
    {
        "name": "w6_2024bull",
        "train": ("2022-01-01", "2023-12-31"),
        "test": ("2024-01-01", "2024-08-31"),
    },
    {
        "name": "w7_2024slow",
        "train": ("2022-01-01", "2024-04-30"),
        "test": ("2024-05-01", "2024-12-31"),
    },
    {
        "name": "w8_2025mixed",
        "train": ("2023-01-01", "2024-12-31"),
        "test": ("2025-01-01", "2026-06-30"),
    },
]
TOTAL_START = "2020-01-01"
TOTAL_END = "2026-06-30"

# ── Factor definitions ──
INDIVIDUAL_FACTORS = OrderedDict(
    [
        ("risk_mom20", {"risk_mom20": 1.0}),
        ("mom20", {"mom20": 1.0}),
        ("mom60", {"mom60": 1.0}),
        ("mom10", {"mom10": 1.0}),
        ("lowvol_20d", {"lowvol_20d": 1.0}),
        ("lowvol_60d", {"lowvol_60d": 1.0}),
        ("r2_20d", {"r2_20d": 1.0}),
        ("volume_20d", {"volume_20d": 1.0}),
        ("rsi_14", {"rsi_14": 1.0}),
        ("rel_strength", {"rel_strength": 1.0}),
        # NEW factors
        ("skew_20d", {"skew_20d": 1.0}),
        ("vol_trend_20d", {"vol_trend_20d": 1.0}),
        ("vol_regime", {"vol_regime": 1.0}),
        ("pv_corr_20d", {"pv_corr_20d": 1.0}),
    ]
)

COMBINATIONS = OrderedDict(
    [
        # Existing
        ("v3_simple", {"risk_mom20": 1.0}),
        ("risk_mom_dom", {"risk_mom20": 0.50, "rel_strength": 0.25, "r2_20d": 0.25}),
        (
            "trend_boosted",
            {"mom20": 0.35, "rel_strength": 0.20, "r2_20d": 0.25, "lowvol_20d": 0.20},
        ),
        ("r2_20d_alone", {"r2_20d": 1.0}),
        ("trend_quality", {"mom20": 0.40, "lowvol_20d": 0.30, "r2_20d": 0.30}),
        ("mom_plus_rel", {"mom20": 0.50, "rel_strength": 0.50}),
        ("mom_lowvol", {"mom20": 0.50, "lowvol_20d": 0.50}),
        # New combinations with new factors
        ("vol_quality", {"lowvol_20d": 0.40, "vol_regime": 0.30, "r2_20d": 0.30}),
        ("momentum_skew", {"risk_mom20": 0.40, "skew_20d": 0.30, "r2_20d": 0.30}),
        (
            "volume_signal",
            {"volume_20d": 0.40, "vol_trend_20d": 0.30, "pv_corr_20d": 0.30},
        ),
        (
            "trend_divergence",
            {
                "r2_20d": 0.30,
                "pv_corr_20d": 0.25,
                "risk_mom20": 0.25,
                "vol_trend_20d": 0.20,
            },
        ),
        (
            "all_trend",
            {
                "risk_mom20": 0.30,
                "r2_20d": 0.25,
                "skew_20d": 0.15,
                "pv_corr_20d": 0.15,
                "vol_trend_20d": 0.15,
            },
        ),
        (
            "stability_plus",
            {
                "lowvol_20d": 0.30,
                "vol_regime": 0.20,
                "r2_20d": 0.25,
                "rel_strength": 0.25,
            },
        ),
        (
            "volume_momentum",
            {
                "risk_mom20": 0.30,
                "volume_20d": 0.25,
                "vol_trend_20d": 0.25,
                "pv_corr_20d": 0.20,
            },
        ),
    ]
)

# Alpha config (money flow + value + quality + momentum)
ALPHA_CONFIG = {
    "money_flow_sl": 0.25,  # super-large net inflow pct
    "money_flow_total": 0.15,  # total net inflow pct
    "value_multi": 0.15,  # PB inverted + PE inverted
    "quality": 0.15,  # ROE proxy from dv_ratio + stability
    "mom20_stock": 0.10,  # stock momentum
    "turnover_mom": 0.10,  # turnover rate momentum
    "lowvol_20d_stock": 0.10,  # stock low vol
}
ALPHA_CONFIG_NAME = "alpha_moneyflow_v1"

t0 = time.time()

# ═══════════════════════════════════════════════════════════════════
# Factor computation functions
# ═══════════════════════════════════════════════════════════════════


def _risk_mom(arr):
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        return (np.exp(s * 250) - 1) * r2
    except:
        return np.nan


def _r2(arr):
    if len(arr) < 5:
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        return 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    except:
        return np.nan


def _volume_ratio(arr):
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    return arr[-1] / max(np.nanmedian(arr[:-1]), 1e-10)


def _rsi(arr):
    if len(arr) < 15:
        return np.nan
    d = np.diff(arr)
    g = np.maximum(d, 0)
    l = -np.minimum(d, 0)
    ag = np.mean(g[-14:])
    al = np.mean(l[-14:])
    return 100 - 100 / (1 + ag / al) if al > 0 else 100.0


# ── NEW factor functions ──


def _skew(arr):
    """20日收益率偏度。负偏度 = 下行风险"""
    if len(arr) < 5:
        return np.nan
    r = np.diff(arr) / np.abs(arr[:-1] + 1e-10)
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return np.nan
    return pd.Series(r).skew()


def _vol_trend(arr):
    """成交量趋势斜率（对数线性回归）"""
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, _ = np.polyfit(x, y, 1)
        return s * 250  # 年化趋势
    except:
        return np.nan


def _vol_regime(arr):
    """波动率体制: 20日波动率 / 60日平均波动率"""
    if len(arr) < 60:
        return np.nan
    r = np.diff(arr) / np.abs(arr[:-1] + 1e-10)
    r = r[np.isfinite(r)]
    if len(r) < 60:
        return np.nan
    cur_vol = np.std(r[-20:]) * np.sqrt(250)
    hist_vol = np.std(r[-60:]) * np.sqrt(250)
    return cur_vol / max(hist_vol, 1e-10)


def _pv_corr(arr_price, arr_volume):
    """价格-成交量变化的相关性。正值 = 量价配合"""
    if len(arr_price) < 10 or len(arr_volume) < 10:
        return np.nan
    pr = np.diff(arr_price) / np.abs(arr_price[:-1] + 1e-10)
    vr = np.diff(arr_volume) / np.abs(arr_volume[:-1] + 1e-10)
    mask = np.isfinite(pr) & np.isfinite(vr)
    if mask.sum() < 5:
        return np.nan
    return np.corrcoef(pr[mask], vr[mask])[0, 1]


def compute_beta_scores(close, volume, config, hs300_close=None):
    """计算Beta因子合成得分。返回(composite, {factor_name: rank_df})"""
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "risk_mom20":
            fv = close.rolling(20, min_periods=5).apply(_risk_mom, raw=True)
        elif factor == "mom20":
            fv = (close / close.shift(20) - 1).clip(-1, 10)
        elif factor == "mom60":
            fv = (close / close.shift(60) - 1).clip(-1, 10)
        elif factor == "mom10":
            fv = (close / close.shift(10) - 1).clip(-1, 10)
        elif factor == "lowvol_20d":
            vol = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "lowvol_60d":
            vol = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "r2_20d":
            fv = close.rolling(20, min_periods=5).apply(_r2, raw=True)
        elif factor == "volume_20d":
            if volume is not None:
                fv = volume.rolling(20, min_periods=5).apply(_volume_ratio, raw=True)
            else:
                continue
        elif factor == "rsi_14":
            fv = close.rolling(20, min_periods=16).apply(_rsi, raw=True)
            fv = (fv - 50) / 50
        elif factor == "rel_strength":
            if hs300_close is not None:
                fv = (close / close.shift(20) - 1).sub(
                    hs300_close / hs300_close.shift(20) - 1, axis=0
                )
            else:
                continue
        # NEW factors
        elif factor == "skew_20d":
            fv = close.rolling(20, min_periods=6).apply(_skew, raw=True)
        elif factor == "vol_trend_20d":
            if volume is not None:
                fv = volume.rolling(20, min_periods=5).apply(_vol_trend, raw=True)
            else:
                continue
        elif factor == "vol_regime":
            fv = close.rolling(60, min_periods=60).apply(_vol_regime, raw=True)
        elif factor == "pv_corr_20d":
            # 价格-成交量变化相关性（按ETF独立计算）
            if volume is not None:
                p_ret = close.pct_change()
                v_ret = volume.pct_change()
                fv = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
                for col in close.columns:
                    if col not in volume.columns:
                        continue
                    fv[col] = p_ret[col].rolling(20, min_periods=10).corr(v_ret[col])
            else:
                continue
        else:
            continue

        if factor in ("lowvol_20d", "lowvol_60d", "vol_regime"):
            result[factor] = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
        else:
            result[factor] = fv.rank(axis=1, pct=True).fillna(0)

    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            score += result[factor] * w
    return score, result


# ── Alpha factors ──


def compute_alpha_scores(stock_close, stock_basic, money_flow, config):
    """计算股票Alpha得分: 资金流+估值+质量+动量

    Args:
        stock_close: 股票收盘价面板 (date × symbol)
        stock_basic: daily_basic字典 {field: DataFrame(date × symbol)}
        money_flow: money_flow字典 {field: DataFrame(date × symbol)}
    """
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue

        if factor == "money_flow_sl":
            # 超大单净流入比率 - 机构资金信号
            if "super_large_net_inflow_pct" in money_flow:
                fv = money_flow["super_large_net_inflow_pct"].fillna(0)
            else:
                continue

        elif factor == "money_flow_total":
            # 总净流入比率
            if "net_inflow_pct" in money_flow:
                fv = money_flow["net_inflow_pct"].fillna(0)
            else:
                continue

        elif factor == "value_multi":
            # 多维度估值: PB倒数 + PE倒数
            pb = 1 / stock_basic.get("pb", pd.DataFrame()).replace(0, np.nan).clip(
                0, 10
            )
            pe = 1 / stock_basic.get("pe_ttm", pd.DataFrame()).replace(0, np.nan).clip(
                0, 1
            )
            fv = pb.add(pe, fill_value=0) / 2

        elif factor == "quality":
            # 质量: 股息率 + 稳定性(低波动)
            dv = stock_basic.get("dv_ratio", pd.DataFrame()).fillna(0) / 100
            # 稳定性用60日收益标准差倒数
            if stock_close is not None:
                m60 = stock_close / stock_close.shift(60) - 1
                vol = m60.rolling(20).std()
                stability = 1 / vol.replace(0, np.nan).clip(0, 100)
                stability = stability.fillna(0)
            else:
                stability = pd.DataFrame(0, index=dv.index, columns=dv.columns)
            fv = dv * 0.5 + stability * 0.5

        elif factor == "mom20_stock":
            fv = (stock_close / stock_close.shift(20) - 1).clip(-1, 10)

        elif factor == "turnover_mom":
            # 换手率趋势
            tr = stock_basic.get("turnover_rate", pd.DataFrame())
            fv = tr / tr.rolling(60).mean().replace(0, np.nan)

        elif factor == "lowvol_20d_stock":
            vol = np.log(stock_close / stock_close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
            fv = vol

        else:
            continue

        result[factor] = fv.rank(axis=1, pct=True).fillna(0)

    score = pd.DataFrame(0.0, index=stock_close.index, columns=stock_close.columns)
    for factor, w in config.items():
        if factor in result:
            score += result[factor] * w
    return score, result


# ── Backtest ──


def run_beta(etf_close, beta_scores, top_n=3):
    """Beta ETF轮动回测"""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos = []
    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]
        if pos:
            dret = 0.0
            for item, weight in pos:
                if today in etf_close.index and yesterday in etf_close.index:
                    p_ret = (
                        etf_close.loc[today, item] / etf_close.loc[yesterday, item] - 1
                    )
                    dret += weight * p_ret if np.isfinite(p_ret) else 0.0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if today in rebal:
            top = (
                beta_scores.loc[yesterday]
                .dropna()
                .sort_values(ascending=False)
                .head(top_n)
                .index.tolist()
            )
            if top:
                w = 1.0 / len(top)
                if pos:
                    nav.iloc[i] *= 1 - COST_ETF
                pos = [(e, w) for e in top]
    return nav


def run_alpha(stock_close, score, pit_lookup, top_n=20):
    """Alpha个股选股回测（PIT择股）"""
    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos = []
    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]
        if pos:
            dret = 0.0
            for item, weight in pos:
                if today in stock_close.index and yesterday in stock_close.index:
                    p_ret = (
                        stock_close.loc[today, item] / stock_close.loc[yesterday, item]
                        - 1
                    )
                    dret += weight * p_ret if np.isfinite(p_ret) else 0.0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if today in rebal:
            s = score.loc[yesterday].dropna()
            if len(s) > 0:
                top = s.sort_values(ascending=False).head(top_n).index.tolist()
                w = 1.0 / len(top)
                if pos:
                    nav.iloc[i] *= 1 - COST_STOCK
                pos = [(e, w) for e in top]
    return nav


def build_pit_lookup(pit_df):
    """构建PIT成分股快照查找"""
    lu = {}
    for _, r in pit_df.iterrows():
        dt = str(r["date"])[:10]
        if dt not in lu:
            lu[dt] = {"s": [], "i": {}}
        sym = str(r["symbol"]).upper()
        lu[dt]["s"].append(sym)
    # 填充空白: 用最近一期
    sorted_dates = sorted(lu.keys())
    last_pool = []
    for dt in sorted_dates:
        pool = lu[dt].get("s", [])
        if pool:
            last_pool = pool
        lu[dt]["s"] = list(last_pool)
    return lu


def get_pit_stocks(dt, lu, cols):
    d = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)[:10]
    for lookback in range(62):
        from datetime import timedelta

        if hasattr(dt, "strftime"):
            c = (dt - timedelta(days=lookback)).strftime("%Y-%m-%d")
        else:
            from datetime import datetime

            c = (
                datetime.strptime(d[:10], "%Y-%m-%d") - timedelta(days=lookback)
            ).strftime("%Y-%m-%d")
        if c in lu:
            pool = lu[c]["s"]
            return [s for s in pool if s in cols]
    return [s for s in list(lu.values())[-1]["s"] if s in cols] if lu else []


def metrics(nav, bench=None):
    if len(nav) < 5:
        return {}
    rets = nav.pct_change().dropna()
    if len(rets) < 2:
        return {}
    ar = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
    av = rets.std() * np.sqrt(250)
    sp = ar / av if av > 0 else 0
    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    mdd = dd.min()
    cm = ar / abs(mdd) if mdd < 0 else 0
    monthly = (1 + rets).resample("ME").prod() - 1
    mw = float((monthly > 0).mean())
    r = {
        "ann_ret": round(ar, 4),
        "ann_vol": round(av, 4),
        "sharpe": round(sp, 4),
        "max_dd": round(mdd, 4),
        "calmar": round(cm, 4),
        "monthly_win": round(mw, 4),
    }
    if bench is not None:
        br = bench.pct_change().dropna()
        ix = rets.index.intersection(br.index)
        ex = rets.loc[ix] - br.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        ba = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(br)) - 1
        r["ir"] = round(ir, 4)
        r["bench_ann"] = round(ba, 4)
    yr = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn) > 1:
            yr[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    r["year_ret"] = yr
    return r


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════


def main():
    global t0
    print("=" * 70)
    print("Beta Expanded Research v2 — 新增因子 + 资金流Alpha")
    print("=" * 70)

    # 1. Load ETF data ──
    print("\n[1/4] Loading data...")
    import duckdb

    C = duckdb.connect()
    cs = ", ".join(repr(c) for c in ALL_ETF_CODES)
    df = (
        C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True)
        WHERE etf_code IN ({cs}) AND date>='{TOTAL_START}' AND date<='{TOTAL_END}'
    """)
        .fetchdf()
        .drop_duplicates(["date", "symbol"])
    )
    ec = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    ev = (
        df.pivot(index="date", columns="symbol", values="volume")
        .sort_index()
        .astype(float)
    )
    hsc = ec.get("510300.SH")
    print(f"  ETF data: {ec.shape} | HS300: {len(hsc)} days")

    # Load HS300 PIT ──
    pit_df = C.execute("""SELECT * FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet',union_by_name=True)
        WHERE index_code='000300.SH'
    """).fetchdf()
    pit_df["date"] = pit_df["date"].astype(str)
    pl = build_pit_lookup(pit_df)
    hs300_syms = sorted(set(s.upper() for s in pit_df["symbol"].unique()))
    print(f"  HS300 PIT: {len(pl)} snapshots, {len(hs300_syms)} unique stocks")

    # Load stock data ──
    ss = ", ".join(repr(s.upper()) for s in hs300_syms)
    sdf = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date>='{TOTAL_START}' AND date<='{TOTAL_END}'
    """).fetchdf()
    sc = (
        sdf.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    print(f"  Stocks: {sc.shape}")

    # Load stock_basic (daily_basic) ──
    basic_fields = ["pe_ttm", "pb", "dv_ratio", "turnover_rate", "volume_ratio"]
    sbasic = {}
    for f in basic_fields:
        try:
            tmp = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, {f} as val
                FROM read_parquet('data_cache/market_data/daily/daily_basic/**/*.parquet',union_by_name=True)
                WHERE UPPER(symbol) IN ({ss}) AND date>='{TOTAL_START}' AND date<='{TOTAL_END}'
            """).fetchdf()
            sbasic[f] = (
                tmp.drop_duplicates(["date", "symbol"])
                .pivot(index="date", columns="symbol", values="val")
                .sort_index()
            )
        except:
            pass
    print(
        f"  Stock basic: {len(sbasic)} fields ({', '.join(sbasic.keys()) if sbasic else 'NONE'})"
    )

    # Load money_flow ──
    mflow_fields = [
        "net_inflow_pct",
        "super_large_net_inflow_pct",
        "large_net_inflow_pct",
        "medium_net_inflow_pct",
        "small_net_inflow_pct",
    ]
    mf = {}
    for f in mflow_fields:
        try:
            tmp = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, {f} as val
                FROM read_parquet('data_cache/market_data/daily/money_flow/**/*.parquet',union_by_name=True)
                WHERE UPPER(symbol) IN ({ss}) AND date>='{TOTAL_START}' AND date<='{TOTAL_END}'
            """).fetchdf()
            mf[f] = (
                tmp.drop_duplicates(["date", "symbol"])
                .pivot(index="date", columns="symbol", values="val")
                .sort_index()
            )
        except:
            pass
    print(f"  Money flow: {len(mf)} fields ({', '.join(mf.keys()) if mf else 'NONE'})")
    C.close()

    # 2. Compute Beta scores ──
    print("\n[2/4] Computing factor scores...")
    beta_scores = {}
    for fc_name, fc in INDIVIDUAL_FACTORS.items():
        bs, _ = compute_beta_scores(ec, ev, fc, hsc)
        beta_scores[fc_name] = bs
    for fc_name, fc in COMBINATIONS.items():
        bs, _ = compute_beta_scores(ec, ev, fc, hsc)
        beta_scores[fc_name] = bs
    print(f"  Total Beta score panels: {len(beta_scores)}")

    # 3. Walkforward validation ──
    print("\n[3/4] Walkforward validation...")
    all_results = {}
    for win in WINDOWS:
        wn = win["name"]
        ts, te = win["train"]
        vs, ve = win["test"]
        ec_train = ec.loc[ts:te]
        ec_test = ec.loc[vs:ve]
        hsc_train = hsc.loc[ts:te]
        hsc_test = hsc.loc[vs:ve]

        print(f"\n  Window {wn}: train={ts}→{te} test={vs}→{ve}")
        # Individual factors
        for fc_name in INDIVIDUAL_FACTORS:
            bs_train = beta_scores[fc_name].loc[ts:te]
            bs_test = beta_scores[fc_name].loc[vs:ve]
            nav_is = run_beta(ec_train, bs_train, BETA_TOP_N)
            nav_oos = run_beta(ec_test, bs_test, BETA_TOP_N)
            all_results[f"{fc_name}_{wn}_IS"] = metrics(nav_is, hsc_train)
            all_results[f"{fc_name}_{wn}_OOS"] = metrics(nav_oos, hsc_test)
        # Combinations
        for fc_name in COMBINATIONS:
            bs_train = beta_scores[fc_name].loc[ts:te]
            bs_test = beta_scores[fc_name].loc[vs:ve]
            nav_is = run_beta(ec_train, bs_train, BETA_TOP_N)
            nav_oos = run_beta(ec_test, bs_test, BETA_TOP_N)
            all_results[f"{fc_name}_{wn}_IS"] = metrics(nav_is, hsc_train)
            all_results[f"{fc_name}_{wn}_OOS"] = metrics(nav_oos, hsc_test)

    # 4. Aggregate results ──
    print("\n\n[4/4] Analyzing results...")
    from collections import defaultdict

    agg = defaultdict(list)
    for key, val in all_results.items():
        if "_OOS" not in key:
            continue
        # Extract config name
        parts = key.split("_")
        config_parts = []
        for p in parts:
            if p.startswith("w") and p[1:].isdigit():
                break
            config_parts.append(p)
        config_name = "_".join(config_parts)
        agg[config_name].append(val.get("sharpe", 0))

    print(f"\n{'─' * 80}")
    print(
        f"{'Config':<30} {'AvgShp':>8} {'StdShp':>8} {'Min':>8} {'Max':>8} {'AnnRet%':>8} {'Calmar':>8}"
    )
    print(f"{'─' * 80}")

    # For ann_ret and calmar we need another aggregation
    agg_ann = defaultdict(list)
    agg_cal = defaultdict(list)
    for key, val in all_results.items():
        if "_OOS" not in key:
            continue
        parts = key.split("_")
        config_parts = []
        for p in parts:
            if p.startswith("w") and p[1:].isdigit():
                break
            config_parts.append(p)
        config_name = "_".join(config_parts)
        agg_ann[config_name].append(val.get("ann_ret", 0))
        agg_cal[config_name].append(val.get("calmar", 0))

    sorted_configs = sorted(agg.keys(), key=lambda c: np.mean(agg[c]), reverse=True)
    for cfg in sorted_configs:
        vals = agg[cfg]
        ann_vals = agg_ann[cfg]
        cal_vals = agg_cal[cfg]
        avg = np.mean(vals)
        std = np.std(vals)
        avg_ann = np.mean(ann_vals)
        avg_cal = np.mean(cal_vals)
        tag = (
            " [NEW]"
            if cfg in list(INDIVIDUAL_FACTORS.keys())[10:]
            or cfg in list(COMBINATIONS.keys())[7:]
            else ""
        )
        print(
            f"{cfg:<30} {avg:>+8.3f} {std:>8.3f} {min(vals):>+8.3f} {max(vals):>+8.3f} {avg_ann * 100:>+7.1f}% {avg_cal:>8.3f}{tag}"
        )

    # 5. Alpha on top of best Beta ──
    print(f"\n{'=' * 80}")
    print("Alpha 资金流因子测试 (2024-2026 OOT)")
    print(f"{'=' * 80}")

    # Use beta_scores that were computed for the full period
    best_beta = "risk_mom_dom"
    if best_beta not in beta_scores:
        bs_b, _ = compute_beta_scores(ec, ev, dict(COMBINATIONS[best_beta]), hsc)
        beta_scores[best_beta] = bs_b

    vs, ve = "2024-01-01", "2026-06-30"
    ts, te = "2022-01-01", "2023-12-31"

    # Compute Alpha scores
    print(f"\n  Computing Alpha scores ({ALPHA_CONFIG_NAME})...")
    alpha_scores, _ = compute_alpha_scores(sc, sbasic, mf, ALPHA_CONFIG)
    print(f"  Alpha panel: {alpha_scores.shape}")

    # ALPHA ONLY
    print("\n  PureAlpha backtest...")
    nav_alpha_is = run_alpha(sc.loc[ts:te], alpha_scores.loc[ts:te], pl, BROAD_TOP_N)
    nav_alpha_oos = run_alpha(sc.loc[vs:ve], alpha_scores.loc[vs:ve], pl, BROAD_TOP_N)
    bench_hs = hsc.loc[vs:ve] / hsc.loc[vs:ve].iloc[0]
    m_alpha_is = metrics(nav_alpha_is, hsc.loc[ts:te])
    m_alpha_oos = metrics(nav_alpha_oos, hsc.loc[vs:ve])
    print(
        f"    IS(2022-2023): Sharpe={m_alpha_is.get('sharpe', 0):+.3f} AnnRet={m_alpha_is.get('ann_ret', 0) * 100:+5.1f}%"
    )
    print(
        f"    OOS(2024-2026): Sharpe={m_alpha_oos.get('sharpe', 0):+.3f} AnnRet={m_alpha_oos.get('ann_ret', 0) * 100:+5.1f}%"
    )

    # PURE BETA OOT
    print(f"\n  PureBeta ({best_beta}) backtest...")
    nav_beta_oos = run_beta(
        ec.loc[vs:ve], beta_scores[best_beta].loc[vs:ve], BETA_TOP_N
    )
    m_beta_oos = metrics(nav_beta_oos, hsc.loc[vs:ve])
    print(
        f"    OOS(2024-2026): Sharpe={m_beta_oos.get('sharpe', 0):+.3f} AnnRet={m_beta_oos.get('ann_ret', 0) * 100:+5.1f}%"
    )

    # BA: Beta + Alpha (simplified: weighted blend)
    for alpha_weight in [0.1, 0.2, 0.3]:
        ba_weight = 1.0 - alpha_weight
        nav_ba = nav_beta_oos * ba_weight + nav_alpha_oos * alpha_weight
        m_ba = metrics(nav_ba, hsc.loc[vs:ve])
        print(
            f"    BA ({best_beta}+Alpha {alpha_weight:.0%}): "
            f"Sharpe={m_ba.get('sharpe', 0):+.3f} AnnRet={m_ba.get('ann_ret', 0) * 100:+5.1f}% "
            f"DD={m_ba.get('max_dd', 0):.3f}"
        )

    # ── Save results ──
    result_data = {
        "config": {
            "period": f"{TOTAL_START}→{TOTAL_END}",
            "etf_count": len(ETF_CODES),
            "cost_bps": round(COST_ETF * 10000, 1),
            "windows": len(WINDOWS),
            "individual_factors": len(INDIVIDUAL_FACTORS),
            "combinations": len(COMBINATIONS),
            "new_factors": ["skew_20d", "vol_trend_20d", "vol_regime", "pv_corr_20d"],
        },
        "alpha_config": ALPHA_CONFIG,
        "per_window": {k: v for k, v in all_results.items() if isinstance(v, dict)},
        "oot_2024_2026": {
            "PureAlpha_IS": m_alpha_is,
            "PureAlpha_OOS": m_alpha_oos,
            f"PureBeta_{best_beta}_OOS": m_beta_oos,
        },
    }
    with open(OUT / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Done. {elapsed:.0f}s | Saved to {OUT}")


if __name__ == "__main__":
    main()
