#!/usr/bin/env python3
"""agent09: Top-K 动量轮动 — 滚动 60d 训练 → 21d 持有.

目标:
    每周根据过去 60 天 IC 表现动态筛选 Top-K 因子做组合.
    动量版额外要求最近 60d IC 斜率 > 0.

对比:
    1. 等权 9 因子 (8 缓存 + STR) — Baseline
    2. Top-K 等权 (K=3,5,7)
    3. 动量 Top-K (K=5) — 60d IC > 0 且最近 60d IC 斜率 > 0

输出:
    - 对比表: AnnRet / Sharpe / IC / MDD
    - 因子选中频率统计 (看哪些因子常被选)
    - data_cache/temp/research/fusion_agents/agent09_*/result.json

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/agent09_topk_momentum.py
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.evaluation.unified import FactorEval

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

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
MIN_STOCKS = 30
TOP_PCT = 0.3
TOPK_VALUES = [3, 5, 7]
TOP_K_WGT = 5
STR_WINDOW = 5
STR_DELTA = 1.0


def _str_panel(
    close: pd.DataFrame, window: int = STR_WINDOW, delta: float = STR_DELTA
) -> pd.DataFrame:
    ret = close.pct_change().dropna(how="all")
    dates = ret.index
    syms = ret.columns
    out = pd.DataFrame(index=dates, columns=syms, dtype=float)
    for i in range(window, len(dates)):
        chunk = ret.iloc[i - window : i]
        abs_d = chunk.abs() ** delta
        num = (abs_d * chunk.apply(np.sign)).sum(skipna=True)
        den = abs_d.sum(skipna=True)
        out.iloc[i] = num / den.replace(0, np.nan)
    return out


def _ls_return(
    factor: pd.DataFrame, returns: pd.DataFrame, top_pct: float = TOP_PCT
) -> pd.Series:
    cd = factor.index.intersection(returns.index)
    cs = factor.columns.intersection(returns.columns)
    f, r = factor.loc[cd, cs], returns.loc[cd, cs]
    ls = []
    for dt in cd:
        ft = f.loc[dt].dropna().sort_values()
        rt = r.loc[dt]
        c = ft.index.intersection(rt.index)
        if len(c) < MIN_STOCKS:
            ls.append(np.nan)
            continue
        ft, rt = ft[c], rt[c]
        n = max(1, int(len(ft) * top_pct))
        ls.append(float(rt[ft.index[-n:]].mean() - rt[ft.index[:n]].mean()))
    return pd.Series(index=cd, data=ls, name="ls_return")


def _metrics(ret: pd.Series) -> dict[str, float]:
    ret = ret.dropna()
    if len(ret) < 5:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "ic": float("nan"),
            "ir": float("nan"),
        }
    ann = float(ret.mean() * 252)
    std = float(ret.std() * np.sqrt(252))
    sharpe = ann / std if std > 1e-10 else 0.0
    cum = (1 + ret / 100).cumprod()
    rm = cum.cummax()
    mdd = float(((cum - rm) / rm).min() * 100)
    ir = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    return {
        "ann_ret": round(ann, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(mdd, 4),
        "ic": round(float(ret.mean()), 6),
        "ir": round(ir, 4),
    }


def _ic_slope(ic_series: pd.Series, window: int = TRAIN_DAYS) -> float:
    s = ic_series.dropna().tail(window)
    if len(s) < 5:
        return float("nan")
    return float(np.polyfit(np.arange(len(s)), s.values, 1)[0])


def _run_topk(  # noqa: C901
    factors: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    k: int,
    *,
    use_momentum: bool = False,
    momentum_window: int = TRAIN_DAYS,
) -> tuple[pd.Series, list[list[str]]]:
    eval_ = FactorEval()
    ds = [set(f.index) for f in factors.values()] + [set(returns.index)]
    all_dates = sorted(set.intersection(*ds))
    n = len(all_dates)
    if n < TRAIN_DAYS + HOLD_DAYS:
        return pd.Series(dtype=float, name=f"topk_{k}"), []

    ic_pre: dict[str, pd.Series] = {}
    for name, panel in factors.items():
        ic_pre[name] = eval_.ic(panel, returns, min_stocks=MIN_STOCKS)

    portfolio = pd.Series(0.0, index=all_dates, name=f"topk_{k}")
    history: list[list[str]] = []

    i = TRAIN_DAYS
    while i + HOLD_DAYS <= n:
        hold_dates = all_dates[i : min(i + HOLD_DAYS, n)]
        train_dates = all_dates[:i]

        means: dict[str, float] = {}
        slopes: dict[str, float] = {}
        for name in factors:
            s = ic_pre[name].reindex(train_dates).dropna()
            means[name] = float(s.mean()) if len(s) > 5 else 0.0
            if use_momentum:
                slopes[name] = _ic_slope(ic_pre[name], momentum_window)

        candidates: list[tuple[str, float]] = []
        for name, m in means.items():
            if m <= 0:
                continue
            if use_momentum:
                sl = slopes.get(name, float("nan"))
                if not (sl > 0):
                    continue
            candidates.append((name, m))
        candidates.sort(key=lambda x: x[1], reverse=True)
        picked = [c[0] for c in candidates[:k]]
        picked_ic = [c[1] for c in candidates[:k]]

        if not picked:
            history.append([])
            i += HOLD_DAYS
            continue

        w = np.array(picked_ic, dtype=float)
        w = np.clip(w, 0, None)
        tw = w.sum()
        weights = w / tw if tw > 0 else np.ones(len(picked)) / len(picked)

        for name, wt in zip(picked, weights, strict=True):
            hold_f = factors[name].loc[hold_dates]
            hold_r = returns.loc[hold_dates]
            ls = _ls_return(hold_f, hold_r)
            portfolio.loc[hold_dates] = (
                portfolio.loc[hold_dates].values + ls.values * wt
            )

        history.append(picked)
        i += HOLD_DAYS

    return portfolio, history


def _run_equal(factors: dict[str, pd.DataFrame], returns: pd.DataFrame) -> pd.Series:
    port = pd.Series(0.0, index=returns.index, name="equal_weight")
    n = len(factors)
    for panel in factors.values():
        port = port.add(_ls_return(panel, returns) / n, fill_value=0.0)
    return port


def run() -> dict:  # noqa: C901, PLR0912, PLR0915
    t0 = time.time()
    print("=" * 60)
    print("agent09: Top-K 动量轮动")
    print("=" * 60)

    cache = FactorCache()

    print("\n[1/4] 加载因子 & 收益...")
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    print(f"  缓存因子: {list(factors.keys())}")

    print("  自算 STR...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        close = ohlcv.get("close")
        if close is not None and not close.empty:
            cs = returns.columns.intersection(close.columns)
            sp = _str_panel(close[cs])
            if sp is not None and sp.notna().sum().sum() > 1000:
                cd = sorted(set(sp.index) & set(returns.index))
                factors["str_salience"] = sp.loc[cd]
                returns = returns.loc[cd]
                print(f"  STR 已加入 ({len(cd)} 天)")
            else:
                print("  STR 数据不足, 跳过")
    except Exception as e:
        print(f"  STR 失败: {e}")

    all_factors = list(factors.keys())
    print(f"  最终 {len(all_factors)} 因子: {all_factors}")

    ds = [set(f.index) for f in factors.values()] + [set(returns.index)]
    common_dates = sorted(set.intersection(*ds))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        print(f"  数据不足: {len(common_dates)} 天 (需 ≥{TRAIN_DAYS + HOLD_DAYS})")
        return {}
    returns = returns.loc[common_dates]
    for name in factors:
        factors[name] = factors[name].loc[common_dates]
    print(f"  对齐后: {len(common_dates)} 交易日")

    print("\n[2/4] 等权 Baseline...")
    ew_port = _run_equal(factors, returns)
    ew_m = _metrics(ew_port)
    results: dict[str, dict] = {"等权/全9因子": {"metrics": ew_m, "history": []}}

    print("[3/4] Top-K 轮动...")
    for k in TOPK_VALUES:
        label = f"TopK{k}/等权"
        print(f"  {label}...")
        port, hist = _run_topk(factors, returns, k=k, use_momentum=False)
        results[label] = {"metrics": _metrics(port), "history": hist}

    label_m = f"动量TopK{TOP_K_WGT}/等权"
    print(f"  {label_m}...")
    port_m, hist_m = _run_topk(factors, returns, k=TOP_K_WGT, use_momentum=True)
    results[label_m] = {"metrics": _metrics(port_m), "history": hist_m}

    print("\n[4/4] 结果...")
    rows = []
    for name, res in results.items():
        m = res["metrics"]
        rows.append(
            {
                "策略": name,
                "年化%": f"{m['ann_ret']:.2f}",
                "Sharpe": f"{m['sharpe']:.2f}",
                "IC%": f"{m['ic']:.4f}",
                "IR": f"{m['ir']:.2f}",
                "MDD%": f"{m['max_dd']:.2f}",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n  因子选中频率:")
    freq_all: dict[str, dict] = {}
    for name, res in results.items():
        if not res["history"]:
            continue
        flat = [f for p in res["history"] for f in p]
        n_p = len(res["history"])
        n_v = sum(1 for p in res["history"] if p)
        if not flat:
            print(f"  {name}: 0 期有候选")
            continue
        ct = Counter(flat)
        t5 = ct.most_common(5)
        print(f"  {name}: {n_v}/{n_p} 期有候选, 频率: {t5}")
        freq_all[name] = {
            "有候选期数": n_v,
            "总期数": n_p,
            "频率": dict(ct),
            "Top5": t5,
        }

    run_id = f"agent09_topk_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(CACHE_DIR) / "temp" / "research" / "fusion_agents" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result_data = {
        "params": {
            "factors": all_factors,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_pct": TOP_PCT,
            "topk_values": TOPK_VALUES,
            "momentum_k": TOP_K_WGT,
        },
        "strategies": {k: v["metrics"] for k, v in results.items()},
        "history": {k: v["history"] for k, v in results.items()},
        "freq_summary": freq_all,
    }

    meta = {
        "command": "uv run python3 scripts/research/fusion_agents/agent09_topk_momentum.py",
        "params": {"start": START, "end": END},
        "ts": pd.Timestamp.now().isoformat(),
        "exit_code": 0,
    }

    (out_dir / "result.json").write_text(
        json.dumps(result_data, indent=2, ensure_ascii=False)
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )

    report = [
        "# agent09: Top-K 动量轮动 报告",
        "",
        f"- 数据: {START} → {END}",
        f"- 因子 ({len(all_factors)}): {all_factors}",
        f"- 训练 {TRAIN_DAYS}d → 持有 {HOLD_DAYS}d",
        f"- K 值: {TOPK_VALUES}, 动量K={TOP_K_WGT}",
        "",
        "## 绩效对比 (Long-Short 30%)",
        "",
        "| 策略 | 年化% | Sharpe | IC% | IR | MDD% |",
        "|---|---|---|---|---|---|",
    ]
    report.extend(
        f"| {r['策略']} | {r['年化%']} | {r['Sharpe']} | {r['IC%']} | {r['IR']} | {r['MDD%']} |"
        for r in rows
    )
    report.extend(
        [
            "",
            "## 因子选中频率",
            "",
        ]
    )
    for name, fs in freq_all.items():
        report.append(f"### {name} ({fs['有候选期数']}/{fs['总期数']} 期)")
        report.append("")
        report.append("| 因子 | 次数 |")
        report.append("|---|---|")
        for f, c in sorted(fs["频率"].items(), key=lambda x: -x[1]):
            report.append(f"| {f} | {c} |")
        report.append("")

    (out_dir / "report.md").write_text("\n".join(report))

    print(f"\n结果: {out_dir}/")
    print(f"耗时: {time.time() - t0:.1f}s")
    return result_data


if __name__ == "__main__":
    run()
