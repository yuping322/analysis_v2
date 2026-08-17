#!/usr/bin/env python3
"""P4 滚窗优化叠加 — 过去60天IC做权重, 每月调仓.

5个因子 + STR(w=5, δ=1):
  corr_c10_amt20, bias_20, rsi_14, money_flow_20, amt_1m_3m, STR_w5_d1.0

逻辑:
  1. 每个因子独立算日频截面IC (各自有不同的起始日期)
  2. 每月调仓日, 对每个因子取过去60个交易日的IC均值:
     - 只取正IC因子 (负IC = 0权重, 缺数据的因子 = 0权重)
     - 权重 = IC_i / ΣIC_j (仅正IC归一化)
  3. 下月组合 = Σ(w_i × LS_i), LS_i 由该因子 top/bottom 10% rank 多空对冲
  4. 对比: 等权(baseline) vs 滚窗优化

数据: 2024-01-01 → 2026-06-01

用法:
  uv run python3 scripts/research/strategy_fusion/fuse_04_p4_roll_opt.py
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import (
    done,
    header,
    kv,
    print_table,
    subheader,
    summary,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

START, END = "2024-01-01", "2026-06-01"
TRAIN_WIN = 60

CACHED_FACTORS = ["corr_c10_amt20", "bias_20", "rsi_14", "money_flow_20", "amt_1m_3m"]
ALL_FACTORS = [*CACHED_FACTORS, "STR_w5_d1.0"]

MIN_TRAIN_DAYS = 20  # 至少 20d IC 数据才算有效


def compute_str_ranked(close: pd.DataFrame) -> pd.DataFrame:
    ret = close.pct_change().iloc[1:]
    abs_r = ret.abs() ** 1.0
    num = (abs_r * np.sign(ret)).rolling(5, min_periods=5).sum()
    den = abs_r.rolling(5, min_periods=5).sum()
    val = num / den.replace(0, np.nan)
    val = val.replace([np.inf, -np.inf], np.nan)
    return val.rank(axis=1, pct=True)


def monthly_rebal_dates(dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
    seen = set()
    out = []
    for dt in dates:
        key = (dt.year, dt.month)
        if key not in seen:
            seen.add(key)
            out.append(pd.Timestamp(dt))
    return out


def long_short_ret(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    common = factor.index.intersection(returns.index)
    f = factor.loc[common]
    r = returns.loc[common]
    top = f.rank(axis=1, pct=True) > 0.9
    bot = f.rank(axis=1, pct=True) < 0.1
    long = (r * top).sum(axis=1) / top.sum(axis=1).replace(0, np.nan)
    short = (r * bot).sum(axis=1) / bot.sum(axis=1).replace(0, np.nan)
    return (long - short) / 2


def metrics(series: pd.Series) -> dict[str, str]:
    s = series.dropna()
    if len(s) < 5:
        return {"ann_ret": "N/A", "ann_vol": "N/A", "sharpe": "N/A", "mdd": "N/A"}
    ann_ret = float(s.mean() * 252)
    ann_vol = float(s.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0
    cum = (1 + s).cumprod()
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    mdd = float(dd.min())
    return {
        "ann_ret": f"{ann_ret * 100:.2f}%",
        "ann_vol": f"{ann_vol * 100:.2f}%",
        "sharpe": f"{sharpe:.3f}",
        "mdd": f"{mdd * 100:.2f}%",
    }


def main() -> None:
    header("P4 滚窗优化叠加 — 60d IC 滚动权重")
    kv("区间", f"{START} → {END}")
    kv("因子", f"{len(ALL_FACTORS)} 个: {', '.join(ALL_FACTORS)}")
    kv("训练窗口", f"{TRAIN_WIN}d (每月调仓, 只取正IC)")
    kv("加权方式", "IC_i / ΣIC_j (正IC归一化)")
    kv("最低训练天数", f"{MIN_TRAIN_DAYS}d")

    cache = FactorCache()
    eval_ = FactorEval()

    subheader("数据加载")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close", pd.DataFrame())
    returns = cache.daily_returns(START, END)
    kv("close", f"{len(close)}d × {len(close.columns)}sym")
    kv("returns", f"{len(returns)}d × {len(returns.columns)}sym")

    subheader("因子面板")
    panels: dict[str, pd.DataFrame] = {}
    for name in CACHED_FACTORS:
        p = cache.get(name, START, END)
        if p is not None and not p.empty:
            panels[name] = p
            print(f"    {name:20s}: {p.shape}")
        else:
            print(f"    {name:20s}: NOT FOUND")
    panels["STR_w5_d1.0"] = compute_str_ranked(close)
    print(f"    {'STR_w5_d1.0':20s}: {panels['STR_w5_d1.0'].shape}")

    # ── 1. 各因子 IC + LS ──────────────────────────────────
    subheader("全区间日频IC + 多空收益")
    ic_sers: dict[str, pd.Series] = {}
    ls_sers: dict[str, pd.Series] = {}
    for name in ALL_FACTORS:
        f = panels[name]
        ic = eval_.ic(f, returns)
        ic_sers[name] = ic
        ls = long_short_ret(f, returns)
        ls_sers[name] = ls
        ic_d = ic.dropna()
        ls_d = ls.dropna()
        if len(ic_d) > 0 and len(ls_d) > 0:
            ir = ic_d.mean() / ic_d.std() * np.sqrt(252) if ic_d.std() > 0 else 0
            print(
                f"    {name:20s}: IC dates={len(ic_d):3d}  mean_ic={ic_d.mean():+.6f}  "
                f"IR={ir:.3f}  LS_ann={ls_d.mean() * 252 * 100:.2f}%  "
                f"[{ic_d.index[0].date()} ~ {ic_d.index[-1].date()}]"
            )

    # ── 2. 调仓日 ──────────────────────────────────────────
    # 用所有IC日期的并集, 各因子独立训练
    all_dates = sorted(set().union(*[set(s.dropna().index) for s in ic_sers.values()]))
    all_dates = pd.DatetimeIndex(all_dates)
    rebal_dates = monthly_rebal_dates(all_dates)
    kv("调仓月数", str(len(rebal_dates)))

    # ── 3. 每月权重 ──────────────────────────────────────────
    subheader("每月滚窗权重 (按过去60d IC均值)")
    weight_table: dict[str, list[float]] = {n: [] for n in ALL_FACTORS}
    train_ic_means: dict[str, list[float]] = {n: [] for n in ALL_FACTORS}
    active_counts = []

    for i, dt in enumerate(rebal_dates):
        if i == 0:
            # 首月: 等权 (没有训练数据)
            wts = np.ones(len(ALL_FACTORS)) / len(ALL_FACTORS)
            for j, n in enumerate(ALL_FACTORS):
                weight_table[n].append(wts[j])
                train_ic_means[n].append(np.nan)
            active_counts.append(len(ALL_FACTORS))
            continue

        cutoff = rebal_dates[i - 1]
        ics = []
        for n in ALL_FACTORS:
            train = ic_sers[n].loc[:cutoff].tail(TRAIN_WIN).dropna()
            if len(train) >= MIN_TRAIN_DAYS:
                m = train.mean()
                ics.append(m)
                train_ic_means[n].append(m)
            else:
                ics.append(np.nan)
                train_ic_means[n].append(np.nan)

        ics_arr = np.array(ics, dtype=float)
        pos = np.where(np.isnan(ics_arr), 0.0, np.maximum(ics_arr, 0.0))
        total = pos.sum()
        if total > 1e-12:
            wts = pos / total
        else:
            # 全部非正/缺数据 → 该月空仓
            wts = np.zeros(len(ALL_FACTORS))

        active = sum(1 for w in wts if w > 0.01)
        active_counts.append(active)
        for j, n in enumerate(ALL_FACTORS):
            weight_table[n].append(float(wts[j]))

    wt_df = pd.DataFrame(
        weight_table,
        index=[d.strftime("%Y-%m") for d in rebal_dates],
    )
    ic_mean_df = pd.DataFrame(
        train_ic_means,
        index=[d.strftime("%Y-%m") for d in rebal_dates],
    )

    print_table(wt_df.round(4), title="每月权重")
    print()
    print_table(ic_mean_df.round(6), title="过去60d IC均值 (训练信号)")

    # ── 4. 权重统计 ──────────────────────────────────────────
    subheader("权重变化分析")
    n_factors = len(ALL_FACTORS)
    n_months = len(wt_df)
    stab = pd.DataFrame(
        {
            "因子": ALL_FACTORS,
            "被选月数": [f"{(wt_df[c] > 0.01).sum()}/{n_months}" for c in ALL_FACTORS],
            "平均权重": [f"{wt_df[c].mean() * 100:.1f}%" for c in ALL_FACTORS],
            "权重Std": [f"{wt_df[c].std():.3f}" for c in ALL_FACTORS],
            "首月权重": [f"{wt_df.iloc[0][c] * 100:.1f}%" for c in ALL_FACTORS],
            "末月权重": [f"{wt_df.iloc[-1][c] * 100:.1f}%" for c in ALL_FACTORS],
            "权重变化": [
                f"{(wt_df.iloc[-1][c] - wt_df.iloc[0][c]) * 100:+.1f}%"
                for c in ALL_FACTORS
            ],
        }
    )
    print_table(stab, title="因子被选/弃用情况")

    # ── 5. 样本外组合 ────────────────────────────────────────
    subheader("样本外组合收益")
    # 第 i 个月权重 → 应用于 [rebal[i-1]+1d, rebal[i]+1d) 区间的 LS 收益
    # 第 0 月用等权 (作为 baseline 等同)
    # 样本外从第 1 月起 (第 0 月无训练数据, 跳过)
    out_start = rebal_dates[1] if len(rebal_dates) > 1 else rebal_dates[0]

    all_ls_dates = sorted(
        set().union(*[set(s.dropna().index) for s in ls_sers.values()])
    )
    all_ls_dates_dt = pd.DatetimeIndex(all_ls_dates)

    ew_daily: list[tuple[pd.Timestamp, float]] = []
    opt_daily: list[tuple[pd.Timestamp, float]] = []

    for i in range(1, len(rebal_dates)):
        w_start = rebal_dates[i - 1]
        w_end = rebal_dates[i]
        mask = (all_ls_dates_dt > w_start) & (all_ls_dates_dt <= w_end)
        period_dates = all_ls_dates_dt[mask]
        if len(period_dates) == 0:
            continue
        w_opt = np.array([weight_table[n][i] for n in ALL_FACTORS])
        w_ew = np.ones(n_factors) / n_factors

        for dt in period_dates:
            ls_vals = []
            for n in ALL_FACTORS:
                v = ls_sers[n].get(pd.Timestamp(dt), np.nan)
                ls_vals.append(0.0 if pd.isna(v) else float(v))
            ls_arr = np.array(ls_vals)
            ew_port = float(np.dot(w_ew, ls_arr))
            opt_port = float(np.dot(w_opt, ls_arr))
            ew_daily.append((pd.Timestamp(dt), ew_port))
            opt_daily.append((pd.Timestamp(dt), opt_port))

    if len(ew_daily) == 0:
        print("  无样本外数据, 数据不足")
        summary({"错误": "无样本外数据"})
        done()
        return

    ew_ret = pd.Series(dict(ew_daily)).sort_index()
    opt_ret = pd.Series(dict(opt_daily)).sort_index()
    kv("样本外天数", str(len(ew_ret)))

    comp = pd.DataFrame(
        {
            "指标": ["年化收益", "年化波动", "Sharpe", "最大回撤"],
            "等权": [
                metrics(ew_ret)[k] for k in ["ann_ret", "ann_vol", "sharpe", "mdd"]
            ],
            "滚窗优化": [
                metrics(opt_ret)[k] for k in ["ann_ret", "ann_vol", "sharpe", "mdd"]
            ],
        }
    )
    print_table(comp, title="绩效对比")

    # ── 6. 结论 ────────────────────────────────────────────
    subheader("结论")
    ew_s = metrics(ew_ret)["sharpe"]
    opt_s = metrics(opt_ret)["sharpe"]
    if ew_s == "N/A" or opt_s == "N/A":
        verdict = "数据不足"
    else:
        diff = float(opt_s) - float(ew_s)
        if diff > 0:
            verdict = f"滚窗优化胜出 (Sharpe差={diff:+.3f})"
        else:
            verdict = f"等权胜出 (Sharpe差={diff:+.3f})"
    kv("绩效判定", verdict)

    # 选中/丢弃分析
    always_picked = [n for n in ALL_FACTORS if (wt_df[n] > 0.01).all()]
    ever_dropped = [n for n in ALL_FACTORS if not (wt_df[n] > 0.01).all()]
    kv("全程被选", ", ".join(always_picked) if always_picked else "(无)")
    kv("曾被丢弃", ", ".join(ever_dropped) if ever_dropped else "(无)")

    summary(
        {
            "因子数": str(n_factors),
            "调仓月数": str(len(rebal_dates)),
            "样本外天数": str(len(ew_ret)),
            "平均活跃因子": f"{np.mean(active_counts):.1f}/{n_factors}",
            "等权 Sharpe": ew_s,
            "滚窗 Sharpe": opt_s,
        },
        "P4 总结",
    )

    done()


if __name__ == "__main__":
    main()
