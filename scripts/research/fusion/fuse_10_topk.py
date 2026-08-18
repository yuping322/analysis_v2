#!/usr/bin/env python3
"""fuse_10_topk — Top-K 动量轮动融合.

目标:
    每月（约 21 个交易日）根据过去 60 个交易日的 IC 表现，保留前 K 个正 IC
    因子做等权组合。再实现一个 "动量" 版本，要求最近 20 天 IC 斜率为正才保留。

策略:
    1. 等权 (全部 8+1 因子) — Baseline
    2. Top-K (K=3, 5, 7) — 训练 60d, 持有 21d, 等权
    3. 动量 Top-K (K=5) — 训练 60d 平均 IC > 0 且最近 20d IC 斜率 > 0

输出:
    - 对比表: AnnRet / Sharpe / IC / IR / MDD
    - 各期保留的因子列表
    - result.json (机器读) + report.md (人读)

数据: 2024-01-01 → 2026-06-01
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core.cli_output import header, print_table, summary
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── 参数 ──────────────────────────────────────────────────────────────────────

FACTOR_NAMES: list[str] = [
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "pb_ratio",
]

START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60
HOLD_DAYS = 21
MOMENTUM_WINDOW = 20  # 动量版本: 最近 20 天 IC 斜率
MIN_STOCKS = 30
TOP_PCT = 0.3
TOPK_VALUES = [3, 5, 7]
MOMENTUM_K = 5


# ── 辅助函数 ──────────────────────────────────────────────────────────────────


def compute_str_salience_from_close(
    close: pd.DataFrame,
    window: int = 5,
    delta: float = 1.0,
) -> pd.DataFrame:
    """从 close 面板计算 str_salience 因子。

    STR = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ), i = latest `window` days.
    """
    ret = close.pct_change().dropna(how="all")
    dates = ret.index
    symbols = ret.columns
    result = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    for i in range(window, len(dates)):
        chunk = ret.iloc[i - window : i]
        abs_delta = chunk.abs() ** delta
        numer = (abs_delta * chunk.apply(np.sign)).sum(skipna=True)
        denom = abs_delta.sum(skipna=True)
        result.iloc[i] = numer / denom.replace(0, np.nan)
    return result


def compute_portfolio_return(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = TOP_PCT,
) -> pd.Series:
    """用 top/bottom 百分位做多空组合, 返回日收益序列。"""
    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]

    ls_ret = []
    for dt in common_dates:
        f_t = f.loc[dt].dropna().sort_values()
        r_t = r.loc[dt]
        common = f_t.index.intersection(r_t.index)
        if len(common) < MIN_STOCKS:
            ls_ret.append(np.nan)
            continue
        f_t = f_t[common]
        r_t = r_t[common]
        n_top = max(1, int(len(f_t) * top_pct))
        long_idx = f_t.index[-n_top:]
        short_idx = f_t.index[:n_top]
        ls_ret.append(float(r_t[long_idx].mean() - r_t[short_idx].mean()))

    return pd.Series(index=common_dates, data=ls_ret, name="ls_return")


def compute_metrics(ret: pd.Series) -> dict[str, float]:
    """计算年化收益、Sharpe、MDD 等。"""
    ret = ret.dropna()
    if len(ret) < 5:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "ic": float("nan"),
            "ir": float("nan"),
        }
    ann_ret = float(ret.mean() * 252)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = float(dd.min())
    # 平均 IC 与 IR (ret 本身已是 long-short 收益, 这里 IC 用 ret mean/std 近似)
    mean_ret = float(ret.mean())
    std_ret = float(ret.std())
    ir_val = float(mean_ret / std_ret * np.sqrt(252)) if std_ret > 0 else 0.0
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 6),
        "ic": round(mean_ret, 6),
        "ir": round(ir_val, 4),
    }


def compute_ic_slope(ic_series: pd.Series, window: int = MOMENTUM_WINDOW) -> float:
    """计算 IC 序列最近 `window` 天的线性回归斜率。"""
    s = ic_series.dropna().tail(window)
    if len(s) < 5:
        return float("nan")
    x = np.arange(len(s))
    y = s.values
    slope = np.polyfit(x, y, 1)[0]
    return float(slope)


# ── Top-K 轮动核心 ────────────────────────────────────────────────────────────


def run_topk_rotation(
    factors: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    k: int,
    use_momentum: bool = False,
) -> tuple[pd.Series, list[list[str]]]:
    """运行 Top-K 轮动.

    Args:
        factors: {name: DataFrame(date × symbol)}
        returns: DataFrame(date × symbol) 日收益率
        k: 保留的因子数量
        use_momentum: True 则要求最近 20d IC 斜率 > 0

    Returns:
        (portfolio_return, history_of_picked_factors)
    """
    eval_ = FactorEval()

    # 对齐日期
    date_sets = [set(f.index) for f in factors.values()] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    n = len(common_dates)
    if n < TRAIN_DAYS + HOLD_DAYS:
        return pd.Series(dtype=float, name="topk"), []

    portfolio = pd.Series(0.0, index=common_dates, name=f"topk_{k}")
    history: list[list[str]] = []

    i = TRAIN_DAYS
    while i + HOLD_DAYS <= n:
        hold_dates = common_dates[i : min(i + HOLD_DAYS, n)]

        # 训练期 IC
        ic_means = {}
        ic_slopes = {}
        for name, panel in factors.items():
            train_f = panel.iloc[:i]
            train_r = returns.iloc[:i]
            ic_s = eval_.ic(train_f, train_r, min_stocks=MIN_STOCKS)
            ic_clean = ic_s.dropna()
            ic_means[name] = float(ic_clean.mean()) if len(ic_clean) > 5 else 0.0
            if use_momentum:
                ic_slopes[name] = compute_ic_slope(ic_s)

        # 筛选: 正 IC, (动量版本额外要求斜率 > 0)
        candidates = []
        for name, ic_m in ic_means.items():
            if ic_m <= 0:
                continue
            if use_momentum:
                slope = ic_slopes.get(name, float("nan"))
                if not (slope > 0):
                    continue
            candidates.append((name, ic_m))

        # Top-K (按 IC 降序)
        candidates.sort(key=lambda x: x[1], reverse=True)
        picked = [c[0] for c in candidates[:k]]

        # 没有候选则该持有期收益置零
        if not picked:
            history.append([])
            i += HOLD_DAYS
            continue

        # 等权组合持有期收益
        weight = 1.0 / len(picked)
        for name in picked:
            hold_f = factors[name].loc[hold_dates]
            hold_r = returns.loc[hold_dates]
            ls = compute_portfolio_return(hold_f, hold_r)
            portfolio.loc[hold_dates] = (
                portfolio.loc[hold_dates].values + ls.values * weight
            )

        history.append(picked)
        i += HOLD_DAYS

    return portfolio, history


def run_equal_weight(
    factors: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
) -> pd.Series:
    """全部因子等权 baseline."""
    portfolio = pd.Series(0.0, index=returns.index, name="equal_weight")
    n = len(factors)
    for _name, panel in factors.items():
        ls = compute_portfolio_return(panel, returns)
        portfolio = portfolio.add(ls / n, fill_value=0.0)
    return portfolio


# ── 主流程 ────────────────────────────────────────────────────────────────────


def run() -> dict:
    t0 = time.time()
    header("Top-K 动量轮动融合 (fuse_10_topk)")

    # 1. 加载 8 因子
    cache = FactorCache()
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    avail = list(factors.keys())
    print(f"  可用因子 ({len(avail)}): {avail}")

    # 2. 自己计算 STR (str_salience)
    print("  从 close 计算 str_salience (STR)...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv and not ohlcv["close"].empty:
            close_panel = ohlcv["close"]
            common_symbols = returns.columns.intersection(close_panel.columns)
            close_panel = close_panel[common_symbols]
            str_sal = compute_str_salience_from_close(close_panel)
            if not str_sal.empty and str_sal.notna().sum().sum() > 1000:
                # 对齐日期
                common_dates = sorted(
                    set(str_sal.index).intersection(set(returns.index))
                )
                factors["str_salience"] = str_sal.loc[common_dates]
                returns = returns.loc[common_dates]
                print(f"  STR 已加入 (覆盖 {len(common_dates)} 天)")
            else:
                print("  STR 数据不足, 跳过")
        else:
            print("  close 面板为空, 跳过 STR")
    except Exception as e:
        print(f"  STR 计算失败: {e}")

    final_factors = list(factors.keys())
    print(f"  最终因子 ({len(final_factors)}): {final_factors}")

    # 3. 对齐所有因子日期
    date_sets = [set(f.index) for f in factors.values()] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        print(f"  数据不足: {len(common_dates)} 天 (需要 >={TRAIN_DAYS + HOLD_DAYS})")
        return {}

    returns = returns.loc[common_dates]
    for name in factors:
        factors[name] = factors[name].loc[common_dates]
    n_days = len(common_dates)
    print(f"  对齐后交易日: {n_days}")

    # 4. 等权 baseline
    print("\n  [1/5] 等权 baseline (全部因子)...")
    ew_portfolio = run_equal_weight(factors, returns)
    ew_metrics = compute_metrics(ew_portfolio)

    # 5. Top-K 各 K 值
    results: dict[str, dict] = {"equal_weight": {"metrics": ew_metrics, "history": []}}
    for k in TOPK_VALUES:
        print(f"  [2/5] Top-K (K={k})...")
        port, hist = run_topk_rotation(factors, returns, k=k, use_momentum=False)
        results[f"topk_{k}"] = {
            "metrics": compute_metrics(port),
            "history": hist,
        }

    # 6. 动量 Top-K (K=5)
    print(f"  [3/5] 动量 Top-K (K={MOMENTUM_K}, 斜率窗口={MOMENTUM_WINDOW}d)...")
    port_m, hist_m = run_topk_rotation(
        factors, returns, k=MOMENTUM_K, use_momentum=True
    )
    results[f"momentum_topk_{MOMENTUM_K}"] = {
        "metrics": compute_metrics(port_m),
        "history": hist_m,
    }

    # 7. 对比表
    rows = []
    for name, res in results.items():
        m = res["metrics"]
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{m['ann_ret'] * 100:.2f}%",
                "Sharpe": f"{m['sharpe']:.2f}",
                "IC": f"{m['ic'] * 100:.4f}%",
                "IR": f"{m['ir']:.2f}",
                "MDD": f"{m['max_dd'] * 100:.2f}%",
            }
        )
    df = pd.DataFrame(rows)
    print_table(df.set_index("Strategy"), title="Top-K 动量轮动 对比")

    # 8. 各期保留因子统计
    print("\n  ── Top-K 各期保留因子统计 ──")
    for name, res in results.items():
        if not res["history"]:
            continue
        flat = [f for period in res["history"] for f in period]
        if not flat:
            print(f"  {name}: 0 期有候选")
            continue
        from collections import Counter

        cnt = Counter(flat)
        top3 = cnt.most_common(5)
        n_periods = len(res["history"])
        n_valid = sum(1 for p in res["history"] if p)
        print(f"  {name}: {n_valid}/{n_periods} 期选中, Top-5 频次: {top3}")

    # 9. 保存
    run_id = f"fuse_10_topk_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(CACHE_DIR) / "temp" / "research" / "fusion" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "params": {
            "factors": final_factors,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_pct": TOP_PCT,
            "topk_values": TOPK_VALUES,
            "momentum_k": MOMENTUM_K,
            "momentum_window": MOMENTUM_WINDOW,
        },
        "strategies": {k: v["metrics"] for k, v in results.items()},
        "history": {k: v["history"] for k, v in results.items()},
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )

    # report.md
    lines = [
        "# Top-K 动量轮动融合 报告",
        "",
        f"- 数据区: {START} → {END}",
        f"- 因子: {final_factors}",
        f"- 训练 {TRAIN_DAYS}d, 持有 {HOLD_DAYS}d",
        f"- Top-K: {TOPK_VALUES}, 动量 K={MOMENTUM_K} (window={MOMENTUM_WINDOW})",
        "",
        "## 对比",
        "",
        "| Strategy | AnnRet | Sharpe | IC | IR | MDD |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['Strategy']} | {r['AnnRet']} | {r['Sharpe']} | {r['IC']} | {r['IR']} | {r['MDD']} |"
        )
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines))

    summary(
        {
            "最佳 Sharpe": max(rows, key=lambda r: float(r["Sharpe"]))["Strategy"],
            "最佳 AnnRet": max(rows, key=lambda r: float(r["AnnRet"].rstrip("%")))[
                "Strategy"
            ],
            "最小 MDD": min(rows, key=lambda r: float(r["MDD"].rstrip("%")))[
                "Strategy"
            ],
        },
        title="各维度最优",
    )

    print(f"\n  结果已保存: {out_dir}/result.json")
    print(f"  报告已保存: {out_dir}/report.md")

    header("Done")
    print(f"  耗时: {time.time() - t0:.1f}s")
    return result


if __name__ == "__main__":
    run()
