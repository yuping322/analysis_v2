#!/usr/bin/env python3
"""ML策略 MDD 归因分析 + 风控对照实验.

回答:
  Q1. 为什么 ML/production 策略 MDD 都很大?
  Q2. 是某些个股拖累的吗? 哪些股票?
  Q3. 去掉 ST / 北交所 / 涨停 一字板能改善多少?
  Q4. 换到 HS300 / ZZ500 / ZZ1000 池子后 MDD 会变小吗?
  Q5. 加 stop_loss / breadth filter / portfolio_dd_stop 之后 MDD 会变小吗?

策略选取:
  - P1_ConcentratedV1: 6 短波因子等权 (CSI1000, top-20)
  - P6_SecondSalaryV1: 4 稳定因子 (CSI1000, top-30)
  - P7_SizePremium: 规模因子 (全A ex-ST ex-688, top-20)
  - 默认选 P1 + P6 作为代表 (production 主要短波 + 稳定因子)

每个策略在 5 个场景下回测:
  S0 baseline  : 当前 eval_production_strategies.py 的实际行为 (无过滤)
  S1 no_st     : 剔除 ST 股票
  S2 no_bse    : 剔除北交所 (8 开头 / .BJ)
  S3 no_limitup: 调仓日剔除当日涨停一字板 (open == limit_up)
  S4 combine   : S1 + S2 + S3 三过滤合并
  S5 pool_hs300: 限制到 HS300 成分
  S6 pool_zz500: 限制到 ZZ500 成分
  S7 pool_zz1000: 限制到 ZZ1000 成分
  S8 risk_ctrl : S4 + portfolio_dd_stop(-15%) + breadth_filter(0.35)

对每个场景输出: ann_ret, sharpe, mdd, max_dd_period, 单股贡献 Top-20.

输出: data_cache/temp/research/ml_mdd_attribution/report.md + result.json
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

from analysis_v2.core import FactorCache
from analysis_v2.core.config import MARKET_DATA_DIR

# Inline definition of production strategies to bypass the pre-existing import bug
# in analysis_v2.ml.platform.components.strategy.__init__ (BT_PERIODS missing).
# Re-implements just the parts we need (weights + display name). Source:
# analysis_v2/ml/platform/components/strategy/production_strategies.py


@dataclass
class _StrategyMeta:
    name: str
    display: str
    group: str
    weights: dict
    description: str = ""
    factors_needed: list = field(default_factory=list)
    holding_periods: list = field(default_factory=list)


PRODUCTION_STRATEGIES: dict[str, _StrategyMeta] = {
    "P1_ConcentratedV1": _StrategyMeta(
        name="P1_ConcentratedV1",
        display="集中V1 (6短波因子等权)",
        group="production",
        weights={
            "prod_amt_std": 1 / 6,
            "prod_pv_anomaly_std": 1 / 6,
            "prod_vol_mean_decline": 1 / 6,
            "prod_close_rank_std": 1 / 6,
            "prod_amp_vol_std": 1 / 6,
            "prod_indneut_ret_amt_std": 1 / 6,
        },
    ),
    "P6_SecondSalaryV1": _StrategyMeta(
        name="P6_SecondSalaryV1",
        display="第二工资V1 (4稳定因子)",
        group="production",
        weights={
            "prod_market_cap_inv": 0.25,
            "prod_pb_inv": 0.25,
            "prod_low_turnover_20d": 0.25,
            "prod_volume_amplitude": 0.25,
        },
    ),
}

START = "2023-01-01"
END = "2026-07-01"
TOP_K = 20
REBALANCE_DAYS = 20
MIN_STOCKS = 200
COST_BP = 0.0
PORTFOLIO_DD_STOP = -0.15
BREADTH_MIN = 0.35
BREADTH_CASH = 0.40

OUTPUT_DIR = Path("data_cache/temp/research/ml_mdd_attribution")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================
# 数据加载
# =====================================================================


def load_ohlcv() -> dict[str, pd.DataFrame]:
    cache = FactorCache()
    return cache.load_market_panel(START, END)


def load_factor_panels(meta, cache: FactorCache) -> dict[str, pd.DataFrame]:
    panels = {}
    for f in meta.weights.keys():
        try:
            p = cache.get(f, START, END)
            if p is not None and not p.empty:
                p = p.ffill(limit=90)
                panels[f] = p
        except Exception as e:
            print(f"  [warn] {f}: {e}")
    return panels


def load_stk_limit_prices() -> pd.DataFrame:
    """读 stk_limit_price (每日涨跌停价)."""
    base = MARKET_DATA_DIR / "daily" / "stk_limit_price"
    files = sorted(base.glob("date=*/data.parquet"))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        try:
            df = pd.read_parquet(f)
            # date 列从路径提取: date=YYYY-MM-DD
            dstr = f.parent.name.replace("date=", "")
            df["date"] = pd.to_datetime(dstr)
            dfs.append(df)
        except Exception:
            continue
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def load_index_members(index_code: str) -> set[str]:
    """读 index_weight 中最新日期的成分股."""
    base = MARKET_DATA_DIR / "daily" / "index_weight"
    files = sorted(base.glob("date=*/data.parquet"), reverse=True)
    for f in files:
        try:
            df = pd.read_parquet(f)
            if "index_code" not in df.columns:
                continue
            members = df.loc[df["index_code"] == index_code, "symbol"].dropna().tolist()
            if members:
                return set(members)
        except Exception:
            continue
    return set()


def detect_st_stocks() -> set[str]:
    """通过 StorageDataSource 拿当前 ST 名单 (静态快照, 全期回测用)."""
    try:
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        st = ds.get_st_stocks()
        return set(st) if st else set()
    except Exception as e:
        print(f"  [warn] get_st_stocks failed: {e}")
        return set()


def detect_star_stocks(symbols: list[str]) -> set[str]:
    """科创板股票: 688 开头."""
    return {s for s in symbols if s.split(".")[0].startswith("688")}


def detect_bse_stocks(symbols: list[str]) -> set[str]:
    """北交所股票: 4/8 开头 6位代码 + .BJ, 或我们的符号格式."""
    bse = set()
    for s in symbols:
        if s.endswith(".BJ"):
            bse.add(s)
        elif "." in s:
            code = s.split(".")[0]
            if len(code) == 6 and code.startswith(("4", "8")):
                bse.add(s)
    return bse


def detect_limit_up(open_px: pd.DataFrame, limit_up_px: pd.DataFrame) -> pd.DataFrame:
    """涨停一字板 mask (open == limit_up)."""
    common = open_px.index.intersection(limit_up_px.index)
    if not len(common):
        return pd.DataFrame(False, index=open_px.index, columns=open_px.columns)
    op = open_px.loc[common]
    lu = limit_up_px.reindex(index=op.index, columns=op.columns)
    return (op == lu) & op.notna() & lu.notna()


# =====================================================================
# Composite + Backtest
# =====================================================================


def build_composite(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    dates: list,
) -> pd.DataFrame:
    """按の日 rank pct + 加权 sum -> composite."""
    daily_scores: dict = {}
    for dt in dates:
        scores = []
        for fname, panel in factor_panels.items():
            if dt not in panel.index:
                continue
            s = panel.loc[dt].dropna()
            if len(s) < MIN_STOCKS:
                continue
            w = abs(weights.get(fname, 1.0))
            sign = -1 if weights.get(fname, 1.0) < 0 else 1
            ranked = s.rank(pct=True)
            scores.append(sign * w * ranked)
        if not scores:
            continue
        comp = sum(scores)
        valid = comp.dropna()
        if len(valid) >= MIN_STOCKS:
            daily_scores[dt] = valid
    if not daily_scores:
        return pd.DataFrame()
    all_syms = sorted(set.union(*[set(s.index) for s in daily_scores.values()]))
    fdf = pd.DataFrame(np.nan, index=sorted(daily_scores.keys()), columns=all_syms)
    for dt, ser in daily_scores.items():
        fdf.loc[dt, ser.index] = ser.values
    return fdf


@dataclass
class BacktestResult:
    daily_ret: pd.Series
    cum_nav: pd.Series
    mdd: float
    mdd_start: Any
    mdd_end: Any
    mdd_trough: Any
    ann_ret: float
    sharpe: float
    n_days: int
    rebalances: int
    holdings_at_trough: dict = field(default_factory=dict)  # date -> set[symbol]
    holdings_history: list = field(default_factory=list)


def backtest(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_k: int = TOP_K,
    rebalance_days: int = REBALANCE_DAYS,
    cost_bp: float = COST_BP,
    eligible_mask: pd.DataFrame | None = None,
    portfolio_dd_stop: float | None = None,
    breadth_panel: pd.Series | None = None,
    breadth_min: float = BREADTH_MIN,
    breadth_cash: float = BREADTH_CASH,
) -> BacktestResult:
    """Top-K 等权回测, 可选 portfolio_dd_stop + breadth filter."""
    dates = sorted(factor.index.intersection(returns.index))
    daily_ret = pd.Series(index=dates, dtype=float)
    holdings_history: list = []
    position: set[str] | None = None
    rebalance_count = 0
    in_cash = False  # portfolio_dd_stop trigger
    cash_mult = 1.0

    for i, dt in enumerate(dates):
        if i % rebalance_days == 0:
            fv = factor.loc[dt].dropna()
            rv = returns.loc[dt] if dt in returns.index else pd.Series(dtype=float)
            common = fv.index.intersection(rv.index)
            if eligible_mask is not None and dt in eligible_mask.index:
                elig = eligible_mask.loc[dt]
                common = (
                    common[common.isin(elig[elig].index)]
                    if elig.notna().any()
                    else common
                )
            if len(common) < top_k:
                daily_ret[dt] = np.nan
                holdings_history.append((dt, set()))
                continue
            new_sorted = fv[common].sort_values(ascending=False).index
            new_pos = set(new_sorted[:top_k])
            position = new_pos
            rebalance_count += 1
            holdings_history.append((dt, set(new_pos)))
        else:
            holdings_history.append((dt, set(position) if position else set()))

        if position is None:
            daily_ret[dt] = np.nan
            continue

        # portfolio_dd_stop check (after position established, before today's return)
        if portfolio_dd_stop is not None and i > 0 and not in_cash:
            past = daily_ret.dropna().iloc[:i]
            if len(past) > 5:
                cum = np.cumprod(1 + past.values)
                peak = np.maximum.accumulate(cum)
                dd = (cum[-1] - peak[-1]) / peak[-1]
                if dd <= portfolio_dd_stop:
                    in_cash = True
                    position = set()

        # breadth filter (cash_mult)
        if breadth_panel is not None and dt in breadth_panel.index:
            bth = breadth_panel.loc[dt]
            if bth < breadth_min:
                cash_mult = 1.0 - breadth_cash
            else:
                cash_mult = 1.0

        if in_cash:
            daily_ret[dt] = 0.0
            continue

        rv = returns.loc[dt] if dt in returns.index else pd.Series(dtype=float)
        holders = [s for s in position if s in rv.index and not np.isnan(rv[s])]
        if not holders:
            daily_ret[dt] = 0.0
        else:
            gross = float(rv[holders].mean())
            if i % rebalance_days == 0 and rebalance_count > 1 and cost_bp > 0:
                gross -= cost_bp / 10000.0
            daily_ret[dt] = gross * cash_mult

    ret = daily_ret.dropna()
    if len(ret) < 20:
        return BacktestResult(
            ret, pd.Series(), np.nan, None, None, None, np.nan, 0, len(ret), 0
        )

    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    dd_arr = (cum - peak) / peak
    mdd_idx = int(np.argmin(dd_arr))
    mdd_end = ret.index[mdd_idx]
    peak_idx = int(np.argmax(cum[: mdd_idx + 1])) if mdd_idx > 0 else 0
    mdd_start = ret.index[peak_idx]
    mdd_trough = ret.index[mdd_idx] if mdd_idx < len(cum) else None
    cum_nav = pd.Series(cum, index=ret.index)

    ann = float(np.exp(np.log(1 + ret).sum() * 252 / len(ret)) - 1)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    return BacktestResult(
        daily_ret=ret,
        cum_nav=cum_nav,
        mdd=float(dd_arr.min()),
        mdd_start=mdd_start,
        mdd_end=mdd_end,
        mdd_trough=mdd_trough,
        ann_ret=ann,
        sharpe=sharpe,
        n_days=len(ret),
        rebalances=rebalance_count,
        holdings_history=holdings_history,
    )


# =====================================================================
# 归因分析: 个股贡献到 MDD
# =====================================================================


def attribute_mdd_to_stocks(
    bt: BacktestResult,
    returns: pd.DataFrame,
) -> pd.DataFrame:
    """在最大回撤窗口内, 计算每只股票对组合日收益贡献的总和.

    contribution_t = w_{i,t} * r_{i,t}  where w = 1/N for held stocks
    """
    if bt.mdd_start is None or bt.mdd_end is None:
        return pd.DataFrame()

    window = returns.loc[bt.mdd_start : bt.mdd_end].dropna(how="all", axis=0)
    holdings = dict(bt.holdings_history)
    contrib_acc = pd.Series(0.0, index=window.columns)

    for dt, row in window.iterrows():
        held = holdings.get(dt)
        if not held:
            continue
        valid_held = [s for s in held if s in row.index and not np.isnan(row[s])]
        if not valid_held:
            continue
        w = 1.0 / len(valid_held)
        for s in valid_held:
            contrib_acc[s] += w * row[s]

    return pd.DataFrame(
        {
            "symbol": contrib_acc.index,
            "contribution": contrib_acc.values,
        }
    ).sort_values("contribution")


def sector_breakdown_at_trough(
    bt: BacktestResult,
    industry_data: pd.DataFrame | None,
) -> pd.DataFrame | None:
    if industry_data is None or bt.mdd_trough is None:
        return None
    holdings = dict(bt.holdings_history)
    held = holdings.get(bt.mdd_trough, set())
    if not held:
        return None
    if bt.mdd_trough not in industry_data.index:
        # pick closest
        idx = industry_data.index.asof(bt.mdd_trough)
        if pd.isna(idx):
            return None
        ind_row = industry_data.loc[idx]
    else:
        ind_row = industry_data.loc[bt.mdd_trough]
    sub = ind_row.reindex(list(held)).dropna()
    return (
        sub.value_counts()
        .reset_index()
        .rename(columns={"index": "industry", 0: "count"})
    )


# =====================================================================
# 主流程
# =====================================================================


def compute_breadth(close: pd.DataFrame, ma_window: int = 20) -> pd.Series:
    """HS300 breadth proxy: 全A中股票价格 > 自身MA20 的比率."""
    ma = close.rolling(ma_window, min_periods=ma_window).mean()
    above = (close > ma).sum(axis=1)
    total = close.notna().sum(axis=1)
    return (above / total).dropna()


def main():
    t0 = time.time()
    print("=" * 70)
    print("  ML 策略 MDD 归因分析")
    print(f"  时间段: {START} → {END}")
    print(f"  Top-{TOP_K}, {REBALANCE_DAYS}d 调仓")
    print("=" * 70)

    print("\n[1/4] 加载行情 + 因子 + 涨跌停价 + 指数成分...")
    cache = FactorCache()
    ohlcv = load_ohlcv()
    close = ohlcv["close"]
    open_px = ohlcv.get("open", close)
    returns = close.pct_change().shift(-1)
    print(f"  OHLCV: {close.shape[0]}d x {close.shape[1]} stocks")

    limit_px = load_stk_limit_prices()
    if not limit_px.empty:
        limit_up_px = limit_px.pivot(
            index="date", columns="symbol", values="limit_up_price"
        )
        limit_dn_px = limit_px.pivot(
            index="date", columns="symbol", values="limit_down_price"
        )
        print(f"  Limit prices: {limit_up_px.shape}")
    else:
        limit_up_px = pd.DataFrame()
        print("  [warn] no limit price data")

    hs300 = load_index_members("000300.SH")
    zz500 = load_index_members("000905.SH")
    zz1000 = load_index_members("000852.SH")
    print(f"  HS300: {len(hs300)}, ZZ500: {len(zz500)}, ZZ1000: {len(zz1000)}")

    st_set = detect_st_stocks()
    bse_set = detect_bse_stocks(close.columns.tolist())
    star_set = detect_star_stocks(close.columns.tolist())
    print(
        f"  ST (含 *ST/退): {len(st_set)}, 北交所: {len(bse_set)}, 科创板(688): {len(star_set)}"
    )

    if not limit_up_px.empty:
        limit_up_mask = detect_limit_up(open_px, limit_up_px)
        n_limitup_per_day = limit_up_mask.sum(axis=1)
        print(f"  涨停一字板: 平均 {n_limitup_per_day.mean():.1f} 只/天")
    else:
        limit_up_mask = pd.DataFrame(
            False, index=open_px.index, columns=open_px.columns
        )

    breadth = compute_breadth(close)
    industry_data = None
    try:
        ind = cache.load_meta_panel("industry")
        if ind is not None and not ind.empty:
            industry_data = ind
            print(f"  industry panel: {ind.shape}")
    except Exception as e:
        print(f"  [warn] industry load failed: {e}")

    selected = ["P1_ConcentratedV1", "P6_SecondSalaryV1"]
    print(f"\n[2/4] 评估策略: {selected}")

    all_results: dict[str, dict] = {}

    for sname in selected:
        meta = PRODUCTION_STRATEGIES.get(sname)
        if meta is None:
            continue
        print(f"\n{'=' * 70}\n  {meta.display} ({sname})\n{'=' * 70}")
        panels = load_factor_panels(meta, cache)
        if len(panels) < 1:
            print("    [skip] no factor panels")
            continue
        comp = build_composite(panels, meta.weights, sorted(close.index.tolist()))
        if comp.empty:
            print("    [skip] composite empty")
            continue
        common_dates = sorted(comp.index.intersection(returns.index))
        common_syms = comp.columns.intersection(returns.columns)
        f_aligned = comp.loc[common_dates, common_syms]
        r_aligned = returns.loc[common_dates, common_syms]
        print(f"  composite aligned: {f_aligned.shape}")

        def run_scene(
            label: str,
            eligible: pd.DataFrame | None = None,
            pool: set[str] | None = None,
            dd_stop: float | None = None,
            use_breadth: bool = False,
        ) -> dict:
            elig = eligible
            if eligible is None and pool is not None:
                pool_in = [s for s in pool if s in f_aligned.columns]
                elig = pd.DataFrame(True, index=f_aligned.index, columns=pool_in)
            bt = backtest(
                f_aligned,
                r_aligned,
                top_k=TOP_K,
                rebalance_days=REBALANCE_DAYS,
                cost_bp=COST_BP,
                eligible_mask=elig,
                portfolio_dd_stop=dd_stop,
                breadth_panel=breadth if use_breadth else None,
            )
            print(
                f"  {label:25s}: ann={bt.ann_ret:+.2%}  sharpe={bt.sharpe:.3f}  "
                f"mdd={bt.mdd:+.2%}  n={bt.n_days}d  peak={bt.mdd_start}  trough={bt.mdd_trough}"
            )
            return {
                "label": label,
                "ann_ret": bt.ann_ret,
                "sharpe": bt.sharpe,
                "mdd": bt.mdd,
                "mdd_start": str(bt.mdd_start) if bt.mdd_start is not None else None,
                "mdd_trough": str(bt.mdd_trough) if bt.mdd_trough is not None else None,
                "n_days": bt.n_days,
                "rebalances": bt.rebalances,
                "_bt": bt,
            }

        scenes: dict[str, dict] = {}
        scenes["S0_baseline"] = run_scene("S0_baseline")
        # S1: 剔除 ST
        elig_st = pd.DataFrame(
            True,
            index=f_aligned.index,
            columns=[s for s in f_aligned.columns if s not in st_set],
        )
        scenes["S1_no_st"] = run_scene("S1_no_st", eligible=elig_st)
        # S2: 剔除北交所
        elig_bse = pd.DataFrame(
            True,
            index=f_aligned.index,
            columns=[s for s in f_aligned.columns if s not in bse_set],
        )
        scenes["S2_no_bse"] = run_scene("S2_no_bse", eligible=elig_bse)
        # S3: 剔除涨停一字板 (动态 mask)
        if not limit_up_mask.empty:
            elig_lu = ~limit_up_mask.reindex(
                index=f_aligned.index, columns=f_aligned.columns
            ).fillna(False)
            # eligible = True where not limit up today
            elig_lu = elig_lu.astype(bool)
            scenes["S3_no_limitup"] = run_scene("S3_no_limitup", eligible=elig_lu)
        else:
            scenes["S3_no_limitup"] = {"label": "S3_no_limitup", "skipped": True}
        # S4: 三过滤合并
        elig_comb = elig_st.copy()
        for col in elig_comb.columns:
            if col in bse_set:
                elig_comb[col] = False
        if not limit_up_mask.empty:
            lu_aligned = limit_up_mask.reindex(
                index=f_aligned.index, columns=f_aligned.columns
            ).fillna(False)
            elig_comb = elig_comb & (~lu_aligned)
        scenes["S4_combine"] = run_scene("S4_combine", eligible=elig_comb)
        # S5/S6/S7: 池
        if hs300:
            scenes["S5_pool_hs300"] = run_scene("S5_pool_hs300", pool=hs300)
        if zz500:
            scenes["S6_pool_zz500"] = run_scene("S6_pool_zz500", pool=zz500)
        if zz1000:
            scenes["S7_pool_zz1000"] = run_scene("S7_pool_zz1000", pool=zz1000)
        # S8: 风控
        scenes["S8_risk_ctrl"] = run_scene(
            "S8_risk_ctrl",
            eligible=elig_comb,
            dd_stop=PORTFOLIO_DD_STOP,
            use_breadth=True,
        )

        # === 对 baseline 做归因 ===
        bt0 = scenes["S0_baseline"]["_bt"]
        contrib = attribute_mdd_to_stocks(bt0, r_aligned)
        top_drag = contrib.head(20).copy()
        top_drag["contribution"] = top_drag["contribution"].astype(float)
        print(f"\n  Top-20 拖累股 (MDD 窗口 {bt0.mdd_start} → {bt0.mdd_trough}):")
        for _, row in top_drag.iterrows():
            print(f"    {row['symbol']:12s}  贡献 {row['contribution']:+.4f}")

        # 行业分布
        sector_df = sector_breakdown_at_trough(bt0, industry_data)
        if sector_df is not None and not sector_df.empty:
            print("\n  MDD trough 时持仓行业分布 (Top-10):")
            for _, row in sector_df.head(10).iterrows():
                print(f"    {row.iloc[0]}: {row.iloc[1]}")

        scenes["attribution"] = {
            "top_draggers": top_drag.to_dict(orient="records"),
            "sector_breakdown": sector_df.to_dict(orient="records")
            if sector_df is not None
            else [],
        }
        # cleanup _bt for JSON
        for v in scenes.values():
            v.pop("_bt", None)
        all_results[sname] = scenes

    # === 生成 Markdown ===
    print("\n[3/4] 生成报告...")
    report: list[str] = []
    report.append("# ML 策略 MDD 归因分析\n\n")
    report.append(f"**生成时间**: {datetime.now().isoformat(timespec='seconds')}\n")
    report.append(f"**时间段**: {START} → {END}\n")
    report.append(f"**回测参数**: Top-{TOP_K}, {REBALANCE_DAYS}d 调仓, 无交易成本\n")
    report.append("**场景**:\n")
    report.append("- S0 baseline: 当前实际行为 (无过滤 + 无风控)\n")
    report.append("- S1 no_st: 剔除 ST 股票\n")
    report.append("- S2 no_bse: 剔除北交所股票\n")
    report.append("- S3 no_limitup: 调仓日剔除当日涨停一字板\n")
    report.append("- S4 combine: S1 + S2 + S3 三过滤合并\n")
    report.append("- S5/S6/S7: 限制到 HS300 / ZZ500 / ZZ1000 成分\n")
    report.append(
        f"- S8 risk_ctrl: S4 + 组合级 DD_stop({PORTFOLIO_DD_STOP:.0%}) + breadth_min({BREADTH_MIN})\n"
    )
    report.append("\n---\n\n")

    for sname, scenes in all_results.items():
        meta = PRODUCTION_STRATEGIES.get(sname)
        report.append(f"## {meta.display if meta else sname} ({sname})\n\n")
        report.append("| 场景 | 年化 | 夏普 | MDD | 回撤起点 | 回撤谷底 | 调仓次数 |\n")
        report.append("|:---|---:|---:|---:|:---:|:---:|---:|\n")
        for k, v in scenes.items():
            if k == "attribution":
                continue
            if v.get("skipped"):
                report.append(f"| {v['label']} | — | — | — | — | — | — |\n")
                continue
            report.append(
                f"| {v['label']} | {v['ann_ret']:+.2%} | {v['sharpe']:.3f} | "
                f"**{v['mdd']:+.2%}** | {v['mdd_start']} | {v['mdd_trough']} | "
                f"{v['rebalances']} |\n"
            )
        report.append("\n")

        attr = scenes.get("attribution", {})
        draggers = attr.get("top_draggers", [])
        if draggers:
            report.append("### Top-20 拖累股 (MDD 窗口内单股加权贡献)\n\n")
            report.append("| 股票 | 贡献 (累计日收益贡献) |\n|:---|---:|\n")
            for d in draggers:
                report.append(f"| {d['symbol']} | {float(d['contribution']):+.4f} |\n")
            report.append("\n")
        sec = attr.get("sector_breakdown", [])
        if sec:
            report.append("### MDD 谷底行业分布\n\n")
            report.append("| 行业 | 持仓数 |\n|:---|---:|\n")
            for row in sec:
                report.append(
                    f"| {list(row.values())[0]} | {list(row.values())[1]} |\n"
                )
            report.append("\n")
        report.append("---\n\n")

    # 系统性诊断
    report.append("## 系统性诊断与改进方案\n\n")
    report.append("### 1. 三种过滤的边际效益\n\n")
    report.append(
        "看 S0 → S4 的 MDD 改善幅度, 判断 ST/北交所/涨停一字板哪个最关键:\n\n"
    )
    for sname, scenes in all_results.items():
        s0 = scenes.get("S0_baseline", {}).get("mdd")
        s1 = scenes.get("S1_no_st", {}).get("mdd")
        s2 = scenes.get("S2_no_bse", {}).get("mdd")
        s3 = scenes.get("S3_no_limitup", {}).get("mdd")
        s4 = scenes.get("S4_combine", {}).get("mdd")
        if s0 is None:
            continue
        report.append(f"**{sname}**:\n")
        report.append(f"- baseline MDD = {s0:+.2%}\n")
        if s1 is not None:
            report.append(f"- 去 ST: {s1:+.2%}  (改善 {(s1 - s0) * 100:+.2f} pp)\n")
        if s2 is not None:
            report.append(f"- 去北交所: {s2:+.2%}  (改善 {(s2 - s0) * 100:+.2f} pp)\n")
        if s3 is not None:
            report.append(
                f"- 去涨停一字板: {s3:+.2%}  (改善 {(s3 - s0) * 100:+.2f} pp)\n"
            )
        if s4 is not None:
            report.append(
                f"- 三者合并: {s4:+.2%}  (改善 {(s4 - s0) * 100:+.2f} pp)\n\n"
            )

    report.append("### 2. 池子选择对 MDD 的影响\n\n")
    report.append(
        "| 策略 | 全A(baseline) | HS300 | ZZ500 | ZZ1000 |\n|:---|---:|---:|---:|---:|\n"
    )
    for sname, scenes in all_results.items():
        s0 = scenes.get("S0_baseline", {}).get("mdd", float("nan"))
        s5 = scenes.get("S5_pool_hs300", {}).get("mdd", float("nan"))
        s6 = scenes.get("S6_pool_zz500", {}).get("mdd", float("nan"))
        s7 = scenes.get("S7_pool_zz1000", {}).get("mdd", float("nan"))
        report.append(f"| {sname} | {s0:+.2%} | {s5:+.2%} | {s6:+.2%} | {s7:+.2%} |\n")
    report.append("\n")

    report.append("### 3. 风控对 MDD 的约束效果\n\n")
    report.append(
        "| 策略 | S4 (合并过滤) | S8 (S4 + DD_stop + breadth) |\n|:---|---:|---:|\n"
    )
    for sname, scenes in all_results.items():
        s4 = scenes.get("S4_combine", {}).get("mdd", float("nan"))
        s8 = scenes.get("S8_risk_ctrl", {}).get("mdd", float("nan"))
        report.append(f"| {sname} | {s4:+.2%} | {s8:+.2%} |\n")
    report.append("\n")

    report.append("### 4. 根因总览\n\n")
    report.append("从以上 3 张表可以判断哪种因素对 MDD 影响最大:\n")
    report.append("- 若 S1 改善 > 5pp: ST 是主因 (微盘低估/退市候选最易拖累)\n")
    report.append("- 若 S2 改善 > 2pp: 北交所流动性差 + 单日暴涨暴跌\n")
    report.append("- 若 S3 改善 > 3pp: 一字板买入不可达, 价格被高估后回落\n")
    report.append(
        "- 若 S5 (HS300) MDD < -20%: 池子集中度高是主因, 换大盘股池大幅改善\n"
    )
    report.append("- 若 S8 vs S4 改善 > 5pp: 主动风控(止损/择时)是必要的兜底\n\n")

    report_path = OUTPUT_DIR / "report.md"
    report_path.write_text("".join(report), encoding="utf-8")
    print(f"\n  报告已写入: {report_path}")

    # JSON
    json_out = {
        "params": {
            "start": START,
            "end": END,
            "top_k": TOP_K,
            "rebalance_days": REBALANCE_DAYS,
            "min_stocks": MIN_STOCKS,
            "cost_bp": COST_BP,
            "portfolio_dd_stop": PORTFOLIO_DD_STOP,
            "breadth_min": BREADTH_MIN,
            "breadth_cash": BREADTH_CASH,
        },
        "strategies": all_results,
        "elapsed_sec": time.time() - t0,
    }
    json_path = OUTPUT_DIR / "result.json"
    json_path.write_text(
        json.dumps(json_out, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"  JSON 已写入: {json_path}")
    print(f"  用时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
