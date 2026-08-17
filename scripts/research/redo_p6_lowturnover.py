#!/usr/bin/env python3
"""P6 低换手化改造 — 实测千三交易成本下仍可用的版本。

因子: p1~p4, rank-pct 版本, 从 close/volume 面板直接算。
调仓周期: 20d / 40d / 60d, 记录真实换手率。
交易成本: 0 / 0.001 / 0.002 / 0.003 per side × n_shifts × turnover_ratio。
低换手变体: (a) 去掉p3, 剩下[0.40,0.35,0.25], 20d; (b) p1降到0.15, 60d。

输出: data_cache/temp/research/redo_p6_lowturnover/
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from analysis_v2.core import FactorCache

START = "2018-01-01"
END = "2025-12-31"
OUT_DIR = Path("data_cache") / "temp" / "research" / "redo_p6_lowturnover"

COSTS = [0.0, 0.001, 0.002, 0.003]


def load_data():
    cache = FactorCache()
    print("Loading market panel 2018-2025 ...")
    mp = cache.load_market_panel(START, END)
    close = mp["close"]
    volume = mp["volume"]
    print(f"  close: {close.shape}, volume: {volume.shape}")
    returns = close.pct_change(fill_method=None)
    print(f"  returns: {returns.shape}")
    return close, volume, returns


def compute_raw_factors(
    close: pd.DataFrame, volume: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """rank-pct 版本 P6 四因子。"""
    print("Computing P6 raw factors (rank-pct) ...")

    # p1 = -close.rolling(20).var().rank(pct=True)
    p1 = -close.rolling(20, min_periods=5).var()
    p1 = p1.rank(axis=1, pct=True)

    # p2 = -volume.rolling(20).var().rank(pct=True)
    p2 = -volume.rolling(20, min_periods=5).var()
    p2 = p2.rank(axis=1, pct=True)

    # p3 = -(volume / volume.rolling(20).mean()).rolling(20).mean().rank(pct=True)
    adv20 = volume.rolling(20, min_periods=5).mean()
    turnover_ratio = volume / adv20.replace(0, np.nan)
    p3 = -turnover_ratio.rolling(20, min_periods=5).mean()
    p3 = p3.rank(axis=1, pct=True)

    # p4 = -close.rank(pct=True).mul(100).rolling(15).std().rank(pct=True)
    close_rank_pct = close.rank(axis=1, pct=True)
    p4 = -close_rank_pct.mul(100).rolling(15, min_periods=5).std()
    p4 = p4.rank(axis=1, pct=True)

    result = {
        "p1_low_close_var": p1,
        "p2_low_vol_var": p2,
        "p3_low_turnover": p3,
        "p4_close_rank_std": p4,
    }

    for name, p in result.items():
        print(f"  {name}: {p.shape}, NaN%={p.isna().mean().mean():.1%}")

    return result


def build_composite(
    factors: dict[str, pd.DataFrame], weights: list[float]
) -> pd.DataFrame:
    names = list(factors.keys())
    composite = pd.DataFrame(
        0.0, index=factors[names[0]].index, columns=factors[names[0]].columns
    )
    for name, w in zip(names, weights, strict=False):
        composite += factors[name].fillna(0) * w
    return composite


def backtest(
    signal: pd.DataFrame, returns: pd.DataFrame, rebal_period: int, cost: float = 0.0
) -> pd.Series:
    common_symbols = signal.columns.intersection(returns.columns)
    signal = signal[common_symbols]
    ret = returns[common_symbols]
    common_dates = signal.index.intersection(ret.index)
    signal = signal.loc[common_dates]
    ret = ret.loc[common_dates]

    rebal_dates = signal.index[::rebal_period]
    pos = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    for rd in rebal_dates:
        if rd not in signal.index:
            continue
        row = signal.loc[rd]
        valid = row.dropna()
        if len(valid) < 30:
            continue
        w = valid / valid.abs().sum()
        idx = signal.index.get_loc(rd)
        nxt = min(idx + rebal_period, len(signal))
        pos.iloc[idx:nxt] = w.values

    pos = pos.div(pos.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    port_ret = (pos.shift(1) * ret).sum(axis=1)

    if cost > 0:
        turnover = pos.diff().abs().sum(axis=1)
        port_ret -= turnover * cost

    return port_ret


def compute_turnover(signal: pd.DataFrame, rebal_period: int) -> float:
    common_symbols = signal.columns
    rebal_dates = signal.index[::rebal_period]
    pos = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    for rd in rebal_dates:
        if rd not in signal.index:
            continue
        row = signal.loc[rd]
        valid = row.dropna()
        if len(valid) < 30:
            continue
        w = valid / valid.abs().sum()
        idx = signal.index.get_loc(rd)
        nxt = min(idx + rebal_period, len(signal))
        pos.iloc[idx:nxt] = w.values

    pos = pos.div(pos.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    turnover = pos.diff().abs().sum(axis=1)
    return float(turnover.mean())


def metrics(returns: pd.Series) -> dict:
    cum = (1 + returns).cumprod()
    n_years = len(returns) / 252
    ann_ret = (
        float(cum.iloc[-1] ** (1 / n_years) - 1)
        if n_years > 0 and cum.iloc[-1] > 0
        else 0.0
    )
    ann_vol = float(returns.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    dd = cum / cum.cummax() - 1
    mdd = float(dd.min())
    return {"ann_ret": ann_ret, "sharpe": sharpe, "mdd": mdd, "ann_vol": ann_vol}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    close, volume, returns = load_data()
    factors = compute_raw_factors(close, volume)

    # Align
    common_symbols = sorted(
        set.intersection(*(set(f.columns) for f in factors.values()))
    )
    common_dates = pd.to_datetime(
        sorted(set.intersection(*(set(f.index) for f in factors.values())))
    )
    print(
        f"\nCommon alignment: {len(common_dates)} dates x {len(common_symbols)} stocks"
    )

    factors_aligned = {
        k: v.loc[common_dates, common_symbols] for k, v in factors.items()
    }
    ret_a = returns.loc[common_dates, common_symbols]

    # ====== 配置 ======
    configs = [
        # (label, period, weights, cost)
        # P6 原始权重: [0.30, 0.25, 0.25, 0.20]
        # P6 variants
        {"label": "P6_20d", "period": 20, "weights": [0.30, 0.25, 0.25, 0.20]},
        {"label": "P6_40d", "period": 40, "weights": [0.30, 0.25, 0.25, 0.20]},
        {"label": "P6_60d", "period": 60, "weights": [0.30, 0.25, 0.25, 0.20]},
        # 去掉 p3 (换手因子自身), 剩下 [0.40, 0.35, 0.25], 20d
        {"label": "NoP3_20d", "period": 20, "weights": [0.40, 0.35, 0.00, 0.25]},
        # p1 降到 0.15, 其余拉升, 60d
        {"label": "LowP1_60d", "period": 60, "weights": [0.15, 0.35, 0.25, 0.25]},
    ]

    # ====== 因子命名列表 ======
    factor_names = [
        "p1_low_close_var",
        "p2_low_vol_var",
        "p3_low_turnover",
        "p4_close_rank_std",
    ]

    # ====== 构建 composite signals ======
    composites = {}
    for cfg in configs:
        c = build_composite(factors_aligned, cfg["weights"])
        composites[cfg["label"]] = c

    # ====== 跑回测 ======
    rows = []
    all_results = {}

    for cfg in configs:
        label = cfg["label"]
        period = cfg["period"]
        sig = composites[label]

        print(f"\n[{label}] rebal_period={period}d")
        turnover = compute_turnover(sig, period)
        print(f"  turnover={turnover:.4f}")

        for cost in COSTS:
            r = backtest(sig, ret_a, period, cost=cost)
            m = metrics(r)
            cost_label = f"{label}_cost{cost:.0%}" if cost > 0 else f"{label}_nocost"

            all_results[cost_label] = {
                **m,
                "turnover": turnover,
                "cost": cost,
                "period": period,
            }
            print(
                f"  cost={cost:.1%}: sharpe={m['sharpe']:.4f}, ann_ret={m['ann_ret']:.2%}"
            )

            if cost == 0.003:
                rows.append(
                    {
                        "版本": label,
                        "调仓周期": f"{period}d",
                        "换手率": f"{turnover:.4f}",
                        "无成本Sharpe": f"{m['sharpe']:.4f}" if cost == 0.0 else "",
                        "千三Sharpe": f"{m['sharpe']:.4f}",
                        "年化收益": f"{m['ann_ret']:.2%}",
                    }
                )
            elif cost == 0.0:
                rows.append(
                    {
                        "版本": label,
                        "调仓周期": f"{period}d",
                        "换手率": f"{turnover:.4f}",
                        "无成本Sharpe": f"{m['sharpe']:.4f}",
                        "千三Sharpe": "",
                        "年化收益": f"{m['ann_ret']:.2%}",
                    }
                )

    # ====== 汇总表 ======
    lines = []
    lines.append("# P6 低换手化改造 — 2018→2025")
    lines.append("")
    lines.append("## 因子定义 (rank-pct 版本)")
    lines.append("")
    lines.append("| 因子 | 公式 | 原始权重 |")
    lines.append("|------|------|---------|")
    lines.append("| p1 | `-close.rolling(20).var().rank(pct=True)` | 0.30 |")
    lines.append("| p2 | `-volume.rolling(20).var().rank(pct=True)` | 0.25 |")
    lines.append("| p3 | `-(volume/adv20).rolling(20).mean().rank(pct=True)` | 0.25 |")
    lines.append(
        "| p4 | `-close.rank(pct=True)*100 → rolling(15).std().rank(pct=True)` | 0.20 |"
    )
    lines.append("")
    lines.append("## 变体说明")
    lines.append("")
    lines.append("| 版本 | 权重 | 调仓周期 | 说明 |")
    lines.append("|------|------|---------|------|")
    lines.append("| P6_20d | [0.30,0.25,0.25,0.20] | 20d | 原始 P6 |")
    lines.append("| P6_40d | [0.30,0.25,0.25,0.20] | 40d | 低频版 |")
    lines.append("| P6_60d | [0.30,0.25,0.25,0.20] | 60d | 极低频版 |")
    lines.append("| NoP3_20d | [0.40,0.35,0.00,0.25] | 20d | 去掉换手因子自身 |")
    lines.append("| LowP1_60d | [0.15,0.35,0.25,0.25] | 60d | p1降低p2/p3/p4拉升 |")
    lines.append("")
    lines.append("## 汇总表")
    lines.append("")
    lines.append("| 版本 | 调仓周期 | 换手率 | 无成本Sharpe | 千三Sharpe | 年化收益 |")
    lines.append("|------|---------|-------|------------|-----------|---------|")

    for row in rows:
        lines.append(
            f"| {row['版本']} | {row['调仓周期']} | {row['换手率']} | {row['无成本Sharpe']} | {row['千三Sharpe']} | {row['年化收益']} |"
        )

    lines.append("")
    lines.append("## 全成本对比")
    lines.append("")
    lines.append(
        "| 版本 | 调仓周期 | 换手率 | 无成本Sharpe | 万五Sharpe | 千一Sharpe | 千三Sharpe |"
    )
    lines.append(
        "|------|---------|-------|------------|-----------|-----------|-----------|"
    )

    for cfg in configs:
        label = cfg["label"]
        period = cfg["period"]
        sig = composites[label]
        turnover = compute_turnover(sig, period)
        sharpe_list = []
        for cost in COSTS:
            r = backtest(sig, ret_a, period, cost=cost)
            m = metrics(r)
            sharpe_list.append(f"{m['sharpe']:.4f}")
        lines.append(
            f"| {label} | {period}d | {turnover:.4f} | {' | '.join(sharpe_list)} |"
        )

    lines.append("")
    lines.append("## 年化收益明细（千三成本）")
    lines.append("")
    lines.append("| 版本 | 年化收益 | Sharpe | MaxDD |")
    lines.append("|------|---------|-------|-------|")

    for cfg in configs:
        label = cfg["label"]
        period = cfg["period"]
        sig = composites[label]
        r = backtest(sig, ret_a, period, cost=0.003)
        m = metrics(r)
        lines.append(
            f"| {label} | {m['ann_ret']:.2%} | {m['sharpe']:.4f} | {m['mdd']:.2%} |"
        )

    report = "\n".join(lines) + "\n"
    (OUT_DIR / "report.md").write_text(report)
    print(f"\nReport: {OUT_DIR / 'report.md'}")

    result_json = {
        "configs": [
            {
                "label": c["label"],
                "period": c["period"],
                "weights": c["weights"],
            }
            for c in configs
        ],
        "results": {
            k: {kk: vv for kk, vv in v.items()} for k, v in all_results.items()
        },
    }
    (OUT_DIR / "result.json").write_text(
        json.dumps(result_json, indent=2, default=str) + "\n"
    )
    print(f"JSON:   {OUT_DIR / 'result.json'}")


if __name__ == "__main__":
    main()
