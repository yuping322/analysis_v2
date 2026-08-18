#!/usr/bin/env python3
"""f09: STR 多周期共振融合 — STR@5d / STR@10d / STR@20d 信号一致时增强.

目标:
    STR 三周期共振时提升信号强度, 减少单周期噪音.
    对比 A(单STR_5) / B(共振融合) / C(共振融合+5传统因子).

STR = sum(|r_i|^δ × sign(r_i)) / sum(|r_i|^δ), 值域 [-1, 1].
共振: 三周期截面 rank(pct) 方向一致则增强.

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/f09_str_resonance.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

warnings.filterwarnings("ignore")

START = "2024-01-01"
END = "2026-06-01"

TRADITIONAL_FACTORS = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "mom_1y",
    "ma_20",
]
STR_WINDOWS = [5, 10, 20]
STR_DELTA = 1.0
TOP_PCT = 0.30
MIN_STOCKS = 30

RUN_ID = f"f09_str_resonance_{time.strftime('%Y%m%d_%H%M%S')}"
OUT = Path(CACHE_DIR) / "temp" / "research" / "fusion_agents" / RUN_ID

t0 = time.time()


def compute_str_panel(
    close: pd.DataFrame, window: int, delta: float = 1.0
) -> pd.DataFrame:
    ret = close.pct_change().dropna(how="all")
    dates = ret.index
    symbols = ret.columns
    result = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    for i in range(window, len(dates)):
        chunk = ret.iloc[i - window : i]
        abs_d = chunk.abs() ** delta
        numer = (abs_d * chunk.apply(np.sign)).sum(skipna=True)
        denom = abs_d.sum(skipna=True)
        result.iloc[i] = numer / denom.replace(0, np.nan)
    return result


def rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


def build_resonance_signal(
    str_5: pd.DataFrame,
    str_10: pd.DataFrame,
    str_20: pd.DataFrame,
) -> pd.DataFrame:
    r5 = rank_pct(str_5)
    r10 = rank_pct(str_10)
    r20 = rank_pct(str_20)

    common = r5.index.intersection(r10.index).intersection(r20.index)
    r5, r10, r20 = r5.loc[common], r10.loc[common], r20.loc[common]
    symbols = r5.columns.intersection(r10.columns).intersection(r20.columns)
    r5, r10, r20 = r5[symbols], r10[symbols], r20[symbols]

    mean_r = (r5 + r10 + r20) / 3
    all_high = (r5 > 0.5) & (r10 > 0.5) & (r20 > 0.5)
    all_low = (r5 < 0.5) & (r10 < 0.5) & (r20 < 0.5)
    all_agree = all_high | all_low

    two_high = (
        (r5 > 0.5).astype(int) + (r10 > 0.5).astype(int) + (r20 > 0.5).astype(int)
    ) >= 2
    two_low = (
        (r5 < 0.5).astype(int) + (r10 < 0.5).astype(int) + (r20 < 0.5).astype(int)
    ) >= 2
    two_agree = two_high | two_low

    signal = mean_r * 0.3
    signal[two_agree & ~all_agree] = mean_r * 1.0
    signal[all_agree] = mean_r * 1.5
    return signal


def compute_ls_return(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]
    ls = []
    for dt in common_dates:
        f_t = f.loc[dt].dropna().sort_values()
        r_t = r.loc[dt]
        c = f_t.index.intersection(r_t.index)
        if len(c) < MIN_STOCKS:
            ls.append(np.nan)
            continue
        f_t, r_t = f_t[c], r_t[c]
        n = max(1, int(len(f_t) * TOP_PCT))
        long = f_t.index[-n:]
        short = f_t.index[:n]
        ls.append(float(r_t[long].mean() - r_t[short].mean()))
    return pd.Series(index=common_dates, data=ls, name="ls_return")


def summary_stats(ret: pd.Series) -> dict:
    ret = ret.dropna()
    if len(ret) < 5:
        return {
            "ann_ret": 0,
            "sharpe": 0,
            "std": 0,
            "max_dd": 0,
            "win_rate": 0,
            "n_days": 0,
            "total_return": 0,
        }
    ann_ret = float(ret.mean() * 252)
    std = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / std if std > 1e-10 else 0.0
    cum = (1 + ret).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    win_rate = float((ret > 0).mean())
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "std": round(std, 6),
        "max_dd": round(float(dd.min()), 6),
        "win_rate": round(win_rate, 4),
        "n_days": len(ret),
        "total_return": round(float(cum.iloc[-1] - 1), 6),
    }


def main():
    print("=" * 60)
    print("f09: STR 多周期共振融合")
    print("=" * 60)

    cache = FactorCache()

    # ── Load close & returns ──
    print("\n[1/5] 加载数据...")
    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    close = ohlcv["close"]
    returns = cache.daily_returns(START, END)
    common_syms = close.columns.intersection(returns.columns)
    close = close[common_syms]
    returns = returns[common_syms]
    print(f"  close: {close.shape}, returns: {returns.shape}")

    # ── Compute STR panels ──
    print("\n[2/5] 计算 STR 因子...")
    str_panels: dict[str, pd.DataFrame] = {}
    for w in STR_WINDOWS:
        t = time.time()
        sp = compute_str_panel(close, w, STR_DELTA)
        str_panels[f"STR_{w}"] = sp
        print(f"  STR_{w}: {sp.shape} ({time.time() - t:.1f}s)")

    # ── Build signals ──
    print("\n[3/5] 构建信号...")
    signal_a = rank_pct(str_panels["STR_5"])
    signal_b = build_resonance_signal(
        str_panels["STR_5"], str_panels["STR_10"], str_panels["STR_20"]
    )

    # 5 traditional factors
    t = time.time()
    factors_trad = cache.get_many(
        TRADITIONAL_FACTORS, START, END, ffill_days=3, return_format="dict"
    )
    print(f"  传统因子加载 ({time.time() - t:.1f}s): {list(factors_trad.keys())}")

    rank_trad = []
    for name, panel in factors_trad.items():
        if panel.empty:
            continue
        rank_trad.append(rank_pct(panel))
    if rank_trad:
        trad_mean = pd.concat(rank_trad, axis=0).groupby(level=0).mean()
    else:
        trad_mean = pd.DataFrame()
    common_dates = signal_b.index.intersection(trad_mean.index)
    common_symbols = signal_b.columns.intersection(trad_mean.columns)
    signal_c = (
        signal_b.loc[common_dates, common_symbols]
        + trad_mean.loc[common_dates, common_symbols]
    ) / 2

    # Align all signals to common dates/symbols
    all_signals = {
        "A_单STR_5": signal_a,
        "B_共振STR": signal_b,
        "C_共振+传统": signal_c,
    }
    date_sets = [set(s.index) for s in all_signals.values()]
    common_dates = sorted(set.intersection(*date_sets))
    sym_sets = [set(s.columns) for s in all_signals.values()]
    common_syms = sorted(set.intersection(*sym_sets))
    for name in all_signals:
        all_signals[name] = all_signals[name].loc[common_dates, common_syms]
    returns_aligned = returns.loc[common_dates, common_syms]
    print(f"  对齐后交易天数: {len(common_dates)}, 股票: {len(common_syms)}")

    # ── LS returns ──
    print("\n[4/5] 计算 Long-Short 收益...")
    ls_results: dict[str, pd.Series] = {}
    for name, sig in all_signals.items():
        ls_results[name] = compute_ls_return(sig, returns_aligned)

    # ── Results ──
    print("\n[5/5] 结果统计...")
    stats = {name: summary_stats(ls) for name, ls in ls_results.items()}
    df = pd.DataFrame(stats).T
    print(
        "\n"
        + df[
            ["sharpe", "ann_ret", "max_dd", "win_rate", "total_return", "n_days"]
        ].to_string()
    )

    # Resonance verdict
    s_b = stats["B_共振STR"]
    s_a = stats["A_单STR_5"]
    mdd_diff = s_b["max_dd"] - s_a["max_dd"]
    wr_diff = s_b["win_rate"] - s_a["win_rate"]
    sh_diff = s_b["sharpe"] - s_a["sharpe"]

    if mdd_diff > 0 and wr_diff > 0:
        resonance_verdict = "共振版 MDD 更小且 WinRate 更高 — 更稳健"
    elif mdd_diff > 0:
        resonance_verdict = "共振版 MDD 更小但 WinRate 降低 — MDD改善"
    elif wr_diff > 0:
        resonance_verdict = "共振版 WinRate 更高但 MDD 恶化 — 需谨慎"
    else:
        resonance_verdict = "共振版未优于单 STR — 此参数失效"

    verdict_c = ""
    s_c = stats.get("C_共振+传统")
    if s_c:
        md_c = s_c["max_dd"] - s_a["max_dd"]
        wr_c = s_c["win_rate"] - s_a["win_rate"]
        if md_c > 0 and wr_c > 0:
            verdict_c = "C方案双向优于A — 推荐"
        elif md_c > 0:
            verdict_c = "C方案MDD更小"
        elif wr_c > 0:
            verdict_c = "C方案WinRate更高"
        else:
            verdict_c = "C方案未优于A"

    print(f"\n{'=' * 60}")
    print(
        f"共振 vs 单STR_5:  Sharpe Δ={sh_diff:+.4f}, MDD Δ={mdd_diff:+.4f}, WinRate Δ={wr_diff:+.4f}"
    )
    print(f"  结论: {resonance_verdict}")
    if verdict_c:
        print(f"C方案: {verdict_c}")
    print(f"{'=' * 60}")

    # ── Save ──
    OUT.mkdir(parents=True, exist_ok=True)
    result_data = {
        "params": {
            "start": START,
            "end": END,
            "str_windows": STR_WINDOWS,
            "str_delta": STR_DELTA,
            "traditional_factors": TRADITIONAL_FACTORS,
            "top_pct": TOP_PCT,
        },
        "strategies": stats,
        "verdict": {
            "resonance_vs_single": resonance_verdict,
            "c_vs_single": verdict_c,
            "sharpe_delta": round(sh_diff, 4),
            "mdd_delta": round(mdd_diff, 4),
            "winrate_delta": round(wr_diff, 4),
        },
    }
    (OUT / "result.json").write_text(
        json.dumps(result_data, indent=2, ensure_ascii=False)
    )

    report = [
        "# STR 多周期共振融合 (f09)",
        "",
        f"- 数据: {START} → {END}",
        f"- STR 窗口: {STR_WINDOWS}, δ={STR_DELTA}",
        f"- 传统因子: {TRADITIONAL_FACTORS}",
        "",
        "## 绩效对比 (Long-Short 30%)",
        "",
        "| 方案 | Sharpe | AnnRet | MDD | WinRate | TotalRet | N_Days |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ["A_单STR_5", "B_共振STR", "C_共振+传统"]:
        if name in stats:
            s = stats[name]
            report.append(
                f"| {name} | {s['sharpe']} | {s['ann_ret']:.4f} | "
                f"{s['max_dd']:.4f} | {s['win_rate']:.2%} | "
                f"{s['total_return']:.4f} | {s['n_days']} |"
            )
    report.append("")
    report.append("## 结论")
    report.append("")
    report.append(f"**共振 vs 单STR_5**: {resonance_verdict}")
    if verdict_c:
        report.append("")
        report.append(f"**C 方案**: {verdict_c}")
    report.append("")
    report.append("### 共振规则")
    report.append("")
    report.append("| 一致周期数 | 倍率 | 含义 |")
    report.append("|---|---|---|")
    report.append("| 3周期一致 | ×1.5 | 强共振, 双保险 |")
    report.append("| 2周期一致 | ×1.0 | 中等信号, 不增强 |")
    report.append("| 1周期一致 | ×0.3 | 信号打架, 大幅衰减 |")
    report.append("")
    report.append("### 方案说明")
    report.append("")
    report.append("- **A**: 单STR_5截面rank, 对照基线")
    report.append("- **B**: STR_5/10/20三周期rank共振信号")
    report.append("- **C**: 共振信号 + 5传统因子等权融合")

    (OUT / "report.md").write_text("\n".join(report))

    print(f"\n[输出] {OUT}/")
    print(f"  总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
