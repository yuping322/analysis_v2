#!/usr/bin/env python3
"""
f01_ic_weight.py — IC 加权融合

对比 baseline(等权9因子) vs IC 加权(滚动60d IC均值作为权重)。

策略:
  1. 9 因子: corr_c10_amt20, bias_20, rsi_14, money_flow_20,
     amt_1m_3m, mom_1y, ma_20, corr_c10_only, STR(自算)
  2. 每月调仓, 窗口60d 训练 + 21d 持有
  3. IC 加权: 负IC因子权重=0, 正按 IC_i / sum(IC_j) 分配
  4. 对比 baseline(等权)

输出: data_cache/temp/research/fusion_agents/f01_ic_weight_<ts>/
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header, print_table, subheader

logger = logging.getLogger(__name__)

START, END = "2024-01-01", "2026-06-01"
TRAIN_WIN, HOLD_WIN = 60, 21

FACTOR_NAMES = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "corr_c10_only",
]


def compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    """短周期反转 (STR): -close_ret(window) / delta。"""
    return -close.pct_change(window) / delta


def _metrics(ret: pd.Series) -> dict[str, float]:
    if len(ret) < 5:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "calmar": 0.0,
            "win_rate": 0.0,
        }
    ann_ret = float(ret.mean() * 252)
    ann_std = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / ann_std if ann_std > 1e-8 else 0.0
    cum = (1 + ret).cumprod()
    mdd = float(((cum - cum.cummax()) / cum.cummax()).min())
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-8 else 0.0
    win_rate = float((ret > 0).mean())
    return {
        "ann_ret": round(ann_ret, 4),
        "sharpe": round(sharpe, 4),
        "mdd": round(mdd, 4),
        "calmar": round(calmar, 4),
        "win_rate": round(win_rate, 4),
    }


def daily_cross_sectional_ic(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    min_stocks: int = 30,
) -> pd.Series:
    """逐日计算截面 Spearman IC。"""
    common_dates = factor.index.intersection(returns.index)
    common_syms = factor.columns.intersection(returns.columns)
    vals = []
    for dt in common_dates:
        f = factor.loc[dt, common_syms].dropna()
        r = returns.loc[dt, common_syms]
        both = f.index.intersection(r.index)
        if len(both) < min_stocks:
            vals.append(np.nan)
        else:
            vals.append(float(f[both].corr(r[both], method="spearman")))
    return pd.Series(index=common_dates, data=vals)


def rolling_portfolio(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    train_win: int = 60,
    hold_win: int = 21,
    method: str = "equal",
) -> pd.Series:
    """滚动窗口组合回测。

    Args:
        factor_panels: {因子名: date×symbol 面板}
        returns: date×symbol 日收益率面板
        train_win: 训练窗口(天)
        hold_win: 持有窗口(天)
        method: "equal" | "ic_weight"

    Returns:
        日收益序列 Series(index=date)
    """
    common_idx = returns.index
    for p in factor_panels.values():
        common_idx = common_idx.intersection(p.index)
    common_syms = returns.columns
    for p in factor_panels.values():
        common_syms = common_syms.intersection(p.columns)
    if len(common_idx) < train_win + hold_win or len(common_syms) < 30:
        return pd.Series(dtype=float)

    all_dates = sorted(common_idx)
    pos_series = pd.Series(index=all_dates, dtype=float)

    ds = pd.Series(index=all_dates, data=all_dates)
    rebalance_dates = [g.iloc[0] for _, g in ds.groupby(ds.dt.to_period("M"))]

    for rb_date in rebalance_dates:
        rb_idx = all_dates.index(rb_date)
        if rb_idx < train_win:
            continue
        hold_end = min(rb_idx + hold_win, len(all_dates))
        if rb_idx >= hold_end:
            continue

        train_s = all_dates[rb_idx - train_win]
        train_e = all_dates[rb_idx - 1]

        if method == "ic_weight":
            ic_vals = {}
            for name, panel in factor_panels.items():
                f_train = panel.loc[train_s:train_e, common_syms]
                r_train = returns.loc[train_s:train_e, common_syms]
                ic_series = daily_cross_sectional_ic(f_train, r_train, min_stocks=30)
                ic_clean = ic_series.dropna()
                ic_vals[name] = float(ic_clean.mean()) if len(ic_clean) > 0 else 0.0
            pos_w = {k: max(v, 0.0) for k, v in ic_vals.items()}
            total = sum(pos_w.values())
            weights = (
                {k: v / total for k, v in pos_w.items()}
                if total > 1e-10
                else ({n: 1.0 / len(factor_panels) for n in factor_panels})
            )
        else:
            n = len(factor_panels)
            weights = dict.fromkeys(factor_panels, 1.0 / n)

        for i in range(rb_idx, hold_end):
            dt = all_dates[i]
            daily_ret = 0.0
            n_contrib = 0
            for name, panel in factor_panels.items():
                w = weights[name]
                if w <= 0:
                    continue
                f_row = panel.loc[dt, common_syms].dropna()
                r_row = returns.loc[dt, common_syms]
                both = f_row.index.intersection(r_row.index)
                if len(both) < 30:
                    continue
                n_long = max(len(both) // 5, 1)
                top = f_row[both].sort_values(ascending=False).index[:n_long]
                daily_ret += w * float(r_row[top].mean())
                n_contrib += 1
            if n_contrib > 0:
                pos_series.loc[dt] = daily_ret

    return pos_series.dropna()


def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    header("IC 加权融合 - f01_ic_weight")

    # 1. Load 8 factors
    subheader("加载因子数据")
    cache = FactorCache()
    panels = {}
    for name in FACTOR_NAMES:
        p = cache.get(name, START, END)
        if p is None or p.empty:
            logger.warning("因子 %s 为空, 跳过", name)
            continue
        panels[name] = p
        print(f"  {name}: {p.shape}")

    # 2. Load close, compute STR + returns
    subheader("加载行情 + 算 STR + 日收益")
    mkt = cache.load_market_panel(START, END, columns=["close"])
    close = mkt.get("close")
    if close is None or close.empty:
        print("  ERROR: 无行情数据")
        return

    str_panel = compute_str(close, window=5, delta=1.0)
    panels["STR(5d)"] = str_panel
    print(f"  STR(5d): {str_panel.shape}")

    returns = close.pct_change().shift(-1)
    print(f"  returns: {returns.shape}")

    # 3. Align all panels via DatetimeIndex / Index intersection
    subheader("对齐面板")
    common_syms = returns.columns
    for p in panels.values():
        common_syms = common_syms.intersection(p.columns)
    for name in list(panels.keys()):
        panels[name] = panels[name][common_syms]

    common_idx = returns.index
    for p in panels.values():
        common_idx = common_idx.intersection(p.index)
    for name in list(panels.keys()):
        panels[name] = panels[name].loc[common_idx]
    returns = returns.loc[common_idx]

    print(f"  交易日: {len(common_idx)}, 股票数: {len(common_syms)}")

    # 4. Rolling backtest
    subheader("滚动回测 (Train=60d, Hold=21d)")

    eq_ret = rolling_portfolio(panels, returns, TRAIN_WIN, HOLD_WIN, method="equal")
    print(f"  Equal-weight: {len(eq_ret)} 个交易日")

    ic_ret = rolling_portfolio(panels, returns, TRAIN_WIN, HOLD_WIN, method="ic_weight")
    print(f"  IC-weight:    {len(ic_ret)} 个交易日")

    if eq_ret.empty and ic_ret.empty:
        print("  ERROR: 回测结果均为空")
        return

    # 5. Metrics
    eq_m = _metrics(eq_ret)
    ic_m = _metrics(ic_ret)

    results_df = pd.DataFrame(
        {
            "指标": ["年化收益", "夏普比", "最大回撤", "卡玛比", "胜率"],
            "Baseline(等权)": [
                f"{eq_m['ann_ret'] * 100:.2f}%",
                f"{eq_m['sharpe']:.3f}",
                f"{eq_m['mdd'] * 100:.2f}%",
                f"{eq_m['calmar']:.3f}",
                f"{eq_m['win_rate'] * 100:.1f}%",
            ],
            "IC加权": [
                f"{ic_m['ann_ret'] * 100:.2f}%",
                f"{ic_m['sharpe']:.3f}",
                f"{ic_m['mdd'] * 100:.2f}%",
                f"{ic_m['calmar']:.3f}",
                f"{ic_m['win_rate'] * 100:.1f}%",
            ],
        }
    )

    print_table(results_df, "策略绩效对比")

    # 6. Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"data_cache/temp/research/fusion_agents/f01_ic_weight_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "method": "IC加权融合",
        "start": START,
        "end": END,
        "factors": [*FACTOR_NAMES, "STR(5d)"],
        "train_window": TRAIN_WIN,
        "hold_window": HOLD_WIN,
        "baseline": eq_m,
        "ic_weighted": ic_m,
        "improvement": {
            "sharpe": round(ic_m["sharpe"] - eq_m["sharpe"], 4),
            "ann_ret": round(ic_m["ann_ret"] - eq_m["ann_ret"], 4),
            "calmar": round(ic_m["calmar"] - eq_m["calmar"], 4),
        },
    }

    result_path = out_dir / "result.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存: {result_path}")

    shp_imp = result["improvement"]["sharpe"]
    if shp_imp > 0.05:
        print(f"结论: IC加权显著提升夏普比 (+{shp_imp:.3f})")
    elif shp_imp > 0:
        print(f"结论: IC加权小幅提升夏普比 (+{shp_imp:.3f})")
    else:
        print(f"结论: IC加权未提升夏普比 ({shp_imp:.3f})")


if __name__ == "__main__":
    main()
