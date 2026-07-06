#!/usr/bin/env python3
"""f10_topk_momentum — Top-K 动量轮动融合.

目标:
    每月（约 21 个交易日）根据过去 60 个交易日的 IC 表现，动态筛选 Top-K 因子
    做等权或 IC 加权组合。动量版本额外要求最近 20 天 IC 线性回归斜率为正。

策略对比:
    1. 等权 9 因子 (8 因子 + STR) — Baseline
    2. Top-K (K=3, 5, 7) 等权，每月按 60d 平均 IC 选 Top-K 正 IC 因子
    3. 动量 Top-K (K=5) — 60d 平均 IC > 0 且最近 20d IC 斜率 > 0

输出:
    - 对比表: AnnRet / Sharpe / IC / IR / MDD
    - 因子选中频率统计
    - result.json (机器读) + report.md (人读)

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/f10_topk_momentum.py
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.cli_output import header, print_table, summary
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.evaluation.unified import FactorEval

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── 参数 ──────────────────────────────────────────────────────────────────────

# 8 个缓存因子（与 fuse_10_topk.py 保持一致），后续追加 STR → 共 9 个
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
MOMENTUM_WINDOW = 20  # 动量版: 最近 20 天 IC 斜率
MIN_STOCKS = 30
TOP_PCT = 0.3
TOPK_VALUES = [3, 5, 7]
MOMENTUM_K = 5
STR_WINDOW = 5
STR_DELTA = 1.0


# ── 辅助函数 ──────────────────────────────────────────────────────────────────


def compute_str_salience_from_close(
    close: pd.DataFrame,
    window: int = STR_WINDOW,
    delta: float = STR_DELTA,
) -> pd.DataFrame:
    """从 close 面板自算 str_salience (STR) 因子。

    STR = sum(|r_i|^d * sign(r_i)) / sum(|r_i|^d), i = latest `window` days.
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


def compute_ls_return(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = TOP_PCT,
) -> pd.Series:
    """Top-Bottom 百分位做多空组合, 返回日收益序列（%）."""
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
    """计算年化收益、Sharpe、MDD、平均IC、IR。

    ret: long-short 日收益序列（单位：%）
    """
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
    sharpe = (
        float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    )
    cum = (1 + ret / 100).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = float(dd.min() * 100)  # %
    mean_ret = float(ret.mean())
    std_ret = float(ret.std())
    ir_val = (
        float(mean_ret / std_ret * np.sqrt(252)) if std_ret > 0 else 0.0
    )
    return {
        "ann_ret": round(ann_ret, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "ic": round(mean_ret, 6),
        "ir": round(ir_val, 4),
    }


def compute_ic_slope(ic_series: pd.Series, window: int = MOMENTUM_WINDOW) -> float:
    """IC 序列最近 `window` 天的线性回归斜率."""
    s = ic_series.dropna().tail(window)
    if len(s) < 5:
        return float("nan")
    x = np.arange(len(s))
    y = s.values
    return float(np.polyfit(x, y, 1)[0])


# ── Top-K 轮动核心 ────────────────────────────────────────────────────────────


def run_topk_rotation(
    factors: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    k: int,
    weighted: str = "equal",
    use_momentum: bool = False,
) -> tuple[pd.Series, list[list[str]]]:
    """运行 Top-K 轮动（预计算 IC，训练窗口直接切片）. """
    eval_ = FactorEval()

    date_sets = [set(f.index) for f in factors.values()] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    n = len(common_dates)
    if n < TRAIN_DAYS + HOLD_DAYS:
        return pd.Series(dtype=float, name="topk"), []

    # 预计算：每因子全周期 IC 序列（一次性计算，避免每次重算）
    ic_precomputed: dict[str, pd.Series] = {}
    for name, panel in factors.items():
        ic_s = eval_.ic(panel, returns, min_stocks=MIN_STOCKS)
        ic_precomputed[name] = ic_s  # index = common_dates

    portfolio = pd.Series(0.0, index=common_dates, name=f"topk_{k}")
    history: list[list[str]] = []

    i = TRAIN_DAYS
    while i + HOLD_DAYS <= n:
        hold_dates = common_dates[i : min(i + HOLD_DAYS, n)]

        # 从预计算 IC 中切片训练窗口
        train_ic_dates = common_dates[:i]
        ic_means: dict[str, float] = {}
        ic_slopes: dict[str, float] = {}
        for name in factors:
            ic_s = ic_precomputed[name]
            train_ic = ic_s.reindex(train_ic_dates).dropna()
            ic_means[name] = float(train_ic.mean()) if len(train_ic) > 5 else 0.0
            if use_momentum:
                ic_slopes[name] = compute_ic_slope(ic_s)

        candidates: list[tuple[str, float]] = []
        for name, ic_m in ic_means.items():
            if ic_m <= 0:
                continue
            if use_momentum:
                slope = ic_slopes.get(name, float("nan"))
                if not (slope > 0):
                    continue
            candidates.append((name, ic_m))

        candidates.sort(key=lambda x: x[1], reverse=True)
        picked = [c[0] for c in candidates[:k]]
        picked_ic = [c[1] for c in candidates[:k]]

        if not picked:
            history.append([])
            i += HOLD_DAYS
            continue

        if weighted == "ic":
            w_arr = np.array(picked_ic, dtype=float)
            w_arr = np.clip(w_arr, 0, None)
            total = w_arr.sum()
            weights = (
                w_arr / total if total > 0 else np.ones(len(picked)) / len(picked)
            )
        else:
            weights = np.ones(len(picked)) / len(picked)

        for name, w in zip(picked, weights):
            hold_f = factors[name].loc[hold_dates]
            hold_r = returns.loc[hold_dates]
            ls = compute_ls_return(hold_f, hold_r)
            portfolio.loc[hold_dates] = (
                portfolio.loc[hold_dates].values + ls.values * w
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
    for panel in factors.values():
        ls = compute_ls_return(panel, returns)
        portfolio = portfolio.add(ls / n, fill_value=0.0)
    return portfolio


# ── 主流程 ────────────────────────────────────────────────────────────────────


def run() -> dict:
    t0 = time.time()
    header("Top-K 动量轮动融合 (f10_topk_momentum)")

    # 1. 加载 8 个缓存因子 + 收益
    cache = FactorCache()
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    avail = list(factors.keys())
    print(f"  缓存可用因子 ({len(avail)}): {avail}")

    # 2. 自算 STR → 第 9 个因子
    print("  从 close 自算 str_salience (STR)...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv and not ohlcv["close"].empty:
            close_panel = ohlcv["close"]
            common_syms = returns.columns.intersection(close_panel.columns)
            close_panel = close_panel[common_syms]
            str_sal = compute_str_salience_from_close(close_panel)
            if not str_sal.empty and str_sal.notna().sum().sum() > 1000:
                common_dt = sorted(
                    set(str_sal.index).intersection(set(returns.index))
                )
                factors["str_salience"] = str_sal.loc[common_dt]
                returns = returns.loc[common_dt]
                print(f"  STR 已加入 (覆盖 {len(common_dt)} 天)")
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
        print(f"  数据不足: {len(common_dates)} 天 (需 ≥{TRAIN_DAYS + HOLD_DAYS})")
        return {}
    returns = returns.loc[common_dates]
    for name in factors:
        factors[name] = factors[name].loc[common_dates]
    n_days = len(common_dates)
    print(f"  对齐后交易日: {n_days}")

    # 4. 等权 baseline
    print("\n  [1/6] 等权 baseline (9 因子)...")
    ew_portfolio = run_equal_weight(factors, returns)
    ew_metrics = compute_metrics(ew_portfolio)

    results: dict[str, dict] = {
        "equal_weight_9": {"metrics": ew_metrics, "history": []}
    }

    # 5. Top-K 等权 (K = 3, 5, 7)
    for k in TOPK_VALUES:
        print(f"  [2/6] Top-K 等权 (K={k})...")
        port, hist = run_topk_rotation(
            factors, returns, k=k, weighted="equal", use_momentum=False
        )
        results[f"topk_eq_{k}"] = {
            "metrics": compute_metrics(port),
            "history": hist,
        }

    # 6. Top-K IC 加权 (K = 5)
    print(f"  [3/6] Top-K IC 加权 (K=5)...")
    port, hist = run_topk_rotation(
        factors, returns, k=5, weighted="ic", use_momentum=False
    )
    results["topk_ic_5"] = {
        "metrics": compute_metrics(port),
        "history": hist,
    }

    # 6.1 动量 Top-K 等权 (K=5)
    print(f"  [4/6] 动量 Top-K 等权 (K={MOMENTUM_K}, 斜率窗口={MOMENTUM_WINDOW}d)...")
    port_m, hist_m = run_topk_rotation(
        factors, returns, k=MOMENTUM_K, weighted="equal", use_momentum=True
    )
    results["momentum_topk_5"] = {
        "metrics": compute_metrics(port_m),
        "history": hist_m,
    }

    # 6.2 动量 Top-K IC 加权 (K=5)
    print(f"  [5/6] 动量 Top-K IC 加权 (K={MOMENTUM_K})...")
    port_mw, hist_mw = run_topk_rotation(
        factors, returns, k=MOMENTUM_K, weighted="ic", use_momentum=True
    )
    results["momentum_topk_ic_5"] = {
        "metrics": compute_metrics(port_mw),
        "history": hist_mw,
    }

    # 7. 对比表
    rows = []
    for name, res in results.items():
        m = res["metrics"]
        rows.append(
            {
                "Strategy": name,
                "AnnRet%": f"{m['ann_ret']:.2f}",
                "Sharpe": f"{m['sharpe']:.2f}",
                "IC%": f"{m['ic']:.4f}",
                "IR": f"{m['ir']:.2f}",
                "MDD%": f"{m['max_dd']:.2f}",
            }
        )
    df = pd.DataFrame(rows)
    print_table(df.set_index("Strategy"), title="Top-K 动量轮动 对比")

    # 8. 各策略选中频率统计
    print("\n  ── 因子选中频率统计 ──")
    freq_summary: dict[str, dict] = {}
    for name, res in results.items():
        if not res["history"]:
            continue
        flat = [f for period in res["history"] for f in period]
        n_periods = len(res["history"])
        n_valid = sum(1 for p in res["history"] if p)
        if not flat:
            print(f"  {name}: 0 期有候选")
            continue
        cnt = Counter(flat)
        top5 = cnt.most_common(5)
        print(f"  {name}: {n_valid}/{n_periods} 期有候选, Top-5 频次: {top5}")
        freq_summary[name] = {
            "n_periods_with_pick": n_valid,
            "n_periods_total": n_periods,
            "freq": dict(cnt),
            "top5": top5,
        }

    # 9. 保存
    run_id = f"f10_topk_momentum_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(CACHE_DIR) / "temp" / "research" / "fusion_agents" / run_id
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
        "freq_summary": freq_summary,
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )

    # report.md
    lines = [
        "# Top-K 动量轮动融合 报告",
        "",
        f"- 数据区: {START} → {END}",
        f"- 因子 ({len(final_factors)}): {final_factors}",
        f"- 训练 {TRAIN_DAYS}d, 持有 {HOLD_DAYS}d",
        f"- Top-K: {TOPK_VALUES}, 动量 K={MOMENTUM_K} (window={MOMENTUM_WINDOW})",
        "",
        "## 对比",
        "",
        "| Strategy | AnnRet% | Sharpe | IC% | IR | MDD% |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['Strategy']} | {r['AnnRet%']} | {r['Sharpe']} | "
            f"{r['IC%']} | {r['IR']} | {r['MDD%']} |"
        )
    lines.append("")
    lines.append("## 选中频率")
    lines.append("")
    for name, fs in freq_summary.items():
        lines.append(
            f"### {name} ({fs['n_periods_with_pick']}/{fs['n_periods_total']} 期有候选)"
        )
        lines.append("")
        lines.append("| Factor | Count |")
        lines.append("|---|---|")
        for f, c in sorted(fs["freq"].items(), key=lambda x: -x[1]):
            lines.append(f"| {f} | {c} |")
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines))

    summary(
        {
            "最佳 Sharpe": max(rows, key=lambda r: float(r["Sharpe"]))["Strategy"],
            "最佳 AnnRet": max(
                rows, key=lambda r: float(r["AnnRet%"])
            )["Strategy"],
            "最小 MDD": min(
                rows, key=lambda r: float(r["MDD%"])
            )["Strategy"],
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
