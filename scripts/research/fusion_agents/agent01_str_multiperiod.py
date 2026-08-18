#!/usr/bin/env python3
"""agent01: STR 因子多周期共振验证 (5d/10d/20d).

STR（短周期反转）= sum(|r_i|^δ × sign(r_i)) / sum(|r_i|^δ), 值域 [-1, 1].

共振规则: 三周期截面 rank(pct) 方向一致 → ×1.5, 打架 → ×0.3.

对比:
  A. baseline: 8 因子等权 (corr_c10_amt20, bias_20, rsi_14, money_flow_20, amt_1m_3m, mom_1y, ma_20)
  B. STR_5 单因子
  C. 三周期共振 STR
  D. baseline + 共振 STR

评估: FactorEval IC + 分档回测 (AnnRet/Sharpe/MDD/IC/IR)

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/agent01_str_multiperiod.py
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header, print_table, subheader
from analysis_v2.core.config import CACHE_DIR

warnings.filterwarnings("ignore")

START, END = "2024-01-01", "2026-06-01"
BASELINE_FACTORS = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]
STR_WINDOWS = [5, 10, 20]
STR_DELTA = 1.0
TOP_N = 50
HOLD_DAYS = 21
FFILL_DAYS = 5

RUN_ID = (
    f"agent01_str_multiperiod_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
)
OUT = CACHE_DIR / "temp" / "research" / "fusion_agents" / RUN_ID


def compute_str(close: pd.DataFrame, window: int, delta: float = 1.0) -> pd.DataFrame:
    """STR = sum(|r_i|^δ × sign(r_i)) / sum(|r_i|^δ)"""
    ret = close.pct_change().dropna(how="all")
    dates, symbols = ret.index, ret.columns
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


def build_resonance(
    str5: pd.DataFrame, str10: pd.DataFrame, str20: pd.DataFrame
) -> pd.DataFrame:
    r5, r10, r20 = [rank_pct(x) for x in (str5, str10, str20)]
    common_dates = r5.index.intersection(r10.index).intersection(r20.index)
    common_syms = r5.columns.intersection(r10.columns).intersection(r20.columns)
    r5, r10, r20 = (
        r5.loc[common_dates, common_syms],
        r10.loc[common_dates, common_syms],
        r20.loc[common_dates, common_syms],
    )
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


def backtest(
    pred: pd.DataFrame, returns: pd.DataFrame, top_n: int = TOP_N, hold: int = HOLD_DAYS
) -> pd.Series:
    dates = list(pred.index)
    pnl: list[tuple[pd.Timestamp, float]] = []
    for i in range(0, len(dates), hold):
        row = pred.loc[dates[i]].dropna()
        if len(row) < top_n:
            continue
        pick = row.nlargest(top_n).index
        end_i = min(i + hold, len(dates) - 1)
        for j in range(i + 1, end_i + 1):
            r = returns.loc[dates[j]]
            pnl.append((dates[j], float(r.reindex(pick).mean())))
    if not pnl:
        return pd.Series(dtype=float)
    return pd.Series(dict(pnl))


def compute_metrics(daily_ret: pd.Series) -> dict:
    ret = daily_ret.dropna()
    if len(ret) < 5:
        return {
            "ann_ret": 0,
            "sharpe": 0,
            "mdd": 0,
            "calmar": 0,
            "win_rate": 0,
            "n_days": 0,
        }
    n = len(ret)
    ann_ret = float(ret.mean() * 252)
    std = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / std if std > 1e-10 else 0.0
    cum = (1 + ret).cumprod()
    dd = cum / cum.cummax() - 1
    mdd = float(dd.min())
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-10 else 0.0
    win_rate = float((ret > 0).mean())
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "mdd": round(mdd, 6),
        "calmar": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "n_days": int(n),
    }


def run() -> dict:
    t0 = time.time()
    header("agent01: STR 多周期共振验证")

    cache = FactorCache()
    eval = FactorEval()

    # ── 1. 加载数据 ──
    subheader("1/5 加载数据")
    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    close = ohlcv["close"]
    returns = cache.daily_returns(START, END)
    common_syms = close.columns.intersection(returns.columns)
    close = close[common_syms]
    returns = returns[common_syms]
    print(f"  close: {close.shape}, returns: {returns.shape}")

    # ── 2. 计算 STR + 共振 ──
    subheader("2/5 计算 STR 因子 + 共振信号")
    str_panels: dict[str, pd.DataFrame] = {}
    for w in STR_WINDOWS:
        t = time.time()
        sp = compute_str(close, w, STR_DELTA)
        str_panels[f"STR_{w}"] = sp
        print(f"  STR_{w}: {sp.shape} ({time.time() - t:.1f}s)")

    resonance = build_resonance(
        str_panels["STR_5"], str_panels["STR_10"], str_panels["STR_20"]
    )
    print(f"  共振信号: {resonance.shape}")

    # ── 3. 加载 baseline 因子 ──
    subheader("3/5 加载 baseline 因子")
    factors, _ = cache.with_returns(BASELINE_FACTORS, START, END, ffill_days=FFILL_DAYS)
    avail = [k for k in BASELINE_FACTORS if k in factors and not factors[k].empty]
    print(f"  baseline 因子 ({len(avail)}): {avail}")

    def _align_ranked_mean(
        panels: list[pd.DataFrame], ref: pd.DataFrame
    ) -> pd.DataFrame:
        aligned = [
            p.reindex(index=ref.index, columns=ref.columns).rank(axis=1, pct=True)
            for p in panels
        ]
        arr = np.nanmean(np.stack([a.values for a in aligned], axis=-1), axis=-1)
        return pd.DataFrame(arr, index=ref.index, columns=ref.columns)

    # ── 对齐日期 ──
    all_date_sets = [set(returns.index)]
    for p in list(str_panels.values()) + [resonance] + [factors[k] for k in avail]:
        all_date_sets.append(set(p.index))
    common_dates = sorted(set.intersection(*all_date_sets))
    print(f"  对齐后交易日: {len(common_dates)}")

    returns_a = returns.loc[common_dates]
    baseline_panels = {k: factors[k].loc[common_dates] for k in avail}
    str5_a = str_panels["STR_5"].loc[common_dates]
    reso_a = resonance.loc[common_dates]

    # 构建 4 个方案
    # A: baseline 等权
    sig_a = _align_ranked_mean(list(baseline_panels.values()), returns_a)
    # B: STR_5
    sig_b = rank_pct(str5_a)
    # C: 共振 STR
    sig_c = rank_pct(reso_a)
    # D: baseline + 共振 STR 等权
    sig_d = _align_ranked_mean([sig_a, sig_c], returns_a)

    signals = {
        "A_baseline": sig_a,
        "B_STR_5": sig_b,
        "C_共振STR": sig_c,
        "D_baseline+共振STR": sig_d,
    }

    # ── 4. IC 评估 ──
    subheader("4/5 IC 评估")
    ic_rows = []
    for name, sig in signals.items():
        ic_s = eval.ic(sig, returns_a, method="rank")
        summary = eval.ic_summary(ic_s)
        ic_rows.append(
            {
                "策略": name,
                "IC_mean": f"{summary['mean_ic']:.4f}",
                "IC_std": f"{summary['std_ic']:.4f}",
                "IR": f"{summary['ir']:.3f}",
                "IC_pos%": f"{summary['pos_pct']:.1%}",
                "n_days": summary["n_days"],
            }
        )
    ic_df = pd.DataFrame(ic_rows)
    print_table(ic_df, "IC/IR 对比")

    # ── 5. 回测对比 ──
    subheader("5/5 回测对比 (top50, 21d 调仓)")
    bt_results: dict[str, pd.Series] = {}
    for name, sig in signals.items():
        bt_results[name] = backtest(sig, returns_a)
        print(f"  {name}: {len(bt_results[name])} 交易日")

    metrics_dict: dict[str, dict] = {}
    for name, pnl in bt_results.items():
        metrics_dict[name] = compute_metrics(pnl)

    perf_df = pd.DataFrame(
        {
            "年化收益": [f"{metrics_dict[n]['ann_ret'] * 100:+6.2f}%" for n in signals],
            "夏普比": [f"{metrics_dict[n]['sharpe']:.3f}" for n in signals],
            "最大回撤": [f"{metrics_dict[n]['mdd'] * 100:.2f}%" for n in signals],
            "卡玛比": [f"{metrics_dict[n]['calmar']:.3f}" for n in signals],
            "胜率": [f"{metrics_dict[n]['win_rate']:.1%}" for n in signals],
            "天数": [metrics_dict[n]["n_days"] for n in signals],
        },
        index=list(signals.keys()),
    )
    print_table(perf_df, "策略绩效对比")

    # ── 保存结果 ──
    OUT.mkdir(parents=True, exist_ok=True)
    result_data = {
        "params": {
            "start": START,
            "end": END,
            "str_windows": STR_WINDOWS,
            "str_delta": STR_DELTA,
            "baseline_factors": avail,
            "top_n": TOP_N,
            "hold_days": HOLD_DAYS,
        },
        "ic": {
            n: {
                "mean_ic": float(
                    FactorEval.ic_summary(eval.ic(signals[n], returns_a))["mean_ic"]
                ),
                "ir": float(
                    FactorEval.ic_summary(eval.ic(signals[n], returns_a))["ir"]
                ),
            }
            for n in signals
        },
        "performance": metrics_dict,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    ic_summaries = {}
    for n in signals:
        s = FactorEval.ic_summary(eval.ic(signals[n], returns_a))
        ic_summaries[n] = {
            "mean_ic": s["mean_ic"],
            "ir": s["ir"],
            "n_days": s["n_days"],
        }
    result_data["ic"] = ic_summaries

    (OUT / "result.json").write_text(
        json.dumps(result_data, ensure_ascii=False, indent=2, default=str)
    )

    # report
    lines = [
        "# agent01: STR 多周期共振验证\n\n",
        f"数据: {START} → {END}",
        f"STR 窗口: {STR_WINDOWS}, δ={STR_DELTA}",
        f"Baseline 因子: {avail}\n\n",
        "## IC 对比\n\n",
        "| 策略 | IC_mean | IR | n_days |\n",
        "|------|--------:|---:|------:|\n",
    ]
    for n in signals:
        s = result_data["ic"][n]
        lines.append(f"| {n} | {s['mean_ic']:.4f} | {s['ir']:.3f} | {s['n_days']} |\n")

    lines.append("\n## 回测绩效\n\n")
    lines.append("| 策略 | 年化收益 | 夏普比 | 最大回撤 | 卡玛比 | 胜率 | 天数 |\n")
    lines.append("|------|--------:|------:|--------:|------:|----:|---:|\n")
    for n in signals:
        m = metrics_dict[n]
        lines.append(
            f"| {n} | {m['ann_ret'] * 100:+6.2f}% | {m['sharpe']:.3f} | "
            f"{m['mdd'] * 100:.2f}% | {m['calmar']:.3f} | "
            f"{m['win_rate']:.1%} | {m['n_days']} |\n"
        )

    lines.append("\n## 结论\n\n")
    base_sharpe = metrics_dict["A_baseline"]["sharpe"]
    c_sharpe = metrics_dict["C_共振STR"]["sharpe"]
    d_sharpe = metrics_dict["D_baseline+共振STR"]["sharpe"]
    lines.append(f"- baseline 夏普: {base_sharpe:.3f}")
    lines.append(f"- STR_5 单因子夏普: {metrics_dict['B_STR_5']['sharpe']:.3f}")
    lines.append(f"- 共振STR 夏普: {c_sharpe:.3f}")
    lines.append(f"- baseline+共振STR 夏普: {d_sharpe:.3f}")
    if d_sharpe > base_sharpe:
        lines.append(f"\n✅ baseline+共振STR 夏普比提升 +{d_sharpe - base_sharpe:.3f}")
    else:
        lines.append(f"\n❌ 共振未提升 baseline 夏普比 ({d_sharpe - base_sharpe:+.3f})")

    (OUT / "report.md").write_text("".join(lines))

    import subprocess as sp

    try:
        sha = sp.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=CACHE_DIR.parent,
            stderr=sp.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        sha = "unknown"
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "command": "agent01_str_multiperiod",
                "params": result_data["params"],
                "git_sha": sha,
                "exit_code": 0,
                "timestamp": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print(f"\n结果: {OUT}")
    print(f"耗时: {time.time() - t0:.1f}s")
    return result_data


if __name__ == "__main__":
    run()
