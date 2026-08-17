#!/usr/bin/env python3
"""agent05: Kalman 双轨融合 — 波动率类因子去噪 + 趋势类因子保留原始 + STR 行为因子.

因子分组:
  - 波动率类(去噪): amt_1m_3m, money_flow_20
  - 趋势类(保留原始): bias_20, ma_20, mom_1y
  - 摆动类(保留原始): rsi_14, corr_c10_amt20
  - 行为类(STR): bias 去趋势版

对比:
  A. baseline: 8 因子等权原始
  B. 全场 EMA 平滑等权
  C. Kalman 双轨 (波动率去噪 + 趋势保留)

评估: FactorEval IC/IR + top50 回测 (AnnRet/Sharpe/MDD)

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/agent05_kalman_dual.py
结果: data_cache/temp/research/fusion_agents/agent05_*/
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
from analysis_v2.ml.platform.ml.preprocessing import kalman_filter_factors

warnings.filterwarnings("ignore")

START, END = "2024-01-01", "2026-06-01"
TOP_N = 50
HOLD_DAYS = 21
FFILL_DAYS = 5
TRAIN_DAYS = 60

VOL_FACTORS = ["amt_1m_3m", "money_flow_20"]
TREND_FACTORS = ["bias_20", "ma_20", "mom_1y"]
SWING_FACTORS = ["rsi_14", "corr_c10_amt20"]
ALL_FACTORS = VOL_FACTORS + TREND_FACTORS + SWING_FACTORS

EMA_SPAN = 20
OBS_VAR = 1.0
TRANS_VAR = 0.01

RUN_ID = f"agent05_kalman_dual_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
OUT = CACHE_DIR / "temp" / "research" / "fusion_agents" / RUN_ID


def compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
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


def str_bias_detrend(
    str_raw: pd.DataFrame, close: pd.DataFrame, span: int = 20
) -> pd.DataFrame:
    str_ema = str_raw.ewm(span=span, adjust=False).mean()
    return str_raw - str_ema


def rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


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
    header("agent05: Kalman 双轨融合 (波动率去噪 + 趋势保留)")

    cache = FactorCache()
    eval = FactorEval()

    # ── 1. 加载行情 + 8 因子 ──
    subheader("1/5 加载数据")
    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    close = ohlcv["close"]
    returns = cache.daily_returns(START, END)
    common_syms = close.columns.intersection(returns.columns)
    close = close[common_syms]
    returns = returns[common_syms]
    print(f"  close: {close.shape}, returns: {returns.shape}")

    subheader("2/5 加载 8 因子")
    factors, _ = cache.with_returns(ALL_FACTORS, START, END, ffill_days=FFILL_DAYS)
    avail = [k for k in ALL_FACTORS if k in factors and not factors[k].empty]
    print(f"  可用因子 ({len(avail)}): {avail}")

    # ── 2. 计算 STR ──
    subheader("3/5 计算 STR (偏多去趋势版)")
    str_name = "str_bias_detrend"
    str_raw = compute_str(close, window=5)
    str_dt = str_bias_detrend(str_raw, close, span=20)
    if str_dt.notna().sum().sum() > 1000:
        factors[str_name] = str_dt
        avail.append(str_name)
        print(f"  + {str_name}: {str_dt.shape}")

    # ── 对齐日期 ──
    date_sets = [set(returns.index)] + [set(factors[k].index) for k in avail]
    common_dates = sorted(set.intersection(*date_sets))
    print(f"  对齐后交易日: {len(common_dates)}")
    returns_a = returns.loc[common_dates]
    for k in avail:
        factors[k] = factors[k].loc[common_dates]

    # ── 3. Kalman 双轨处理 ──
    subheader("4/5 构建 3 种融合方案")

    # 识别各组
    vol_avail = [k for k in avail if k in VOL_FACTORS]  # → Kalman 去噪
    raw_avail = [k for k in avail if k not in VOL_FACTORS]  # → 保留原始

    print(f"  波动率类(Kalman): {vol_avail}")
    print(f"  其他(原始):       {raw_avail}")

    # A: baseline — 全部原始等权
    sig_baseline = rank_pct(
        pd.DataFrame(
            np.nanmean(
                np.stack(
                    [
                        factors[k]
                        .reindex(index=common_dates, columns=returns_a.columns)
                        .rank(axis=1, pct=True)
                        .values
                        for k in avail
                    ],
                    axis=-1,
                ),
                axis=-1,
            ),
            index=common_dates,
            columns=returns_a.columns,
        )
    )

    # B: 全场 EMA 平滑等权
    sig_ema = pd.DataFrame(
        np.nanmean(
            np.stack(
                [
                    factors[k]
                    .reindex(index=common_dates, columns=returns_a.columns)
                    .ewm(span=EMA_SPAN, adjust=False)
                    .mean()
                    .rank(axis=1, pct=True)
                    .values
                    for k in avail
                ],
                axis=-1,
            ),
            axis=-1,
        ),
        index=common_dates,
        columns=returns_a.columns,
    )

    # C: Kalman 双轨 — 波动率类平滑 + 趋势类原始
    kalman_cache = {}
    if vol_avail:
        vol_panels = [
            factors[k].reindex(index=common_dates, columns=returns_a.columns).copy()
            for k in vol_avail
        ]
        long_parts = []
        for k, panel in zip(vol_avail, vol_panels, strict=False):
            df = panel.stack().reset_index()
            df.columns = ["date", "stock_id", k]
            long_parts.append(df)
        if long_parts:
            long_df = long_parts[0]
            for part in long_parts[1:]:
                long_df = long_df.merge(part, on=["date", "stock_id"], how="outer")
            long_df = long_df.sort_values(["stock_id", "date"]).reset_index(drop=True)
            smoothed = kalman_filter_factors(
                long_df,
                vol_avail,
                observation_variance=OBS_VAR,
                transition_variance=TRANS_VAR,
            )
            for k in vol_avail:
                kalman_cache[k] = smoothed.pivot(
                    index="date", columns="stock_id", values=k
                ).reindex(index=common_dates, columns=returns_a.columns)

    sig_kalman_parts = []
    for k in avail:
        panel = factors[k].reindex(index=common_dates, columns=returns_a.columns)
        if k in vol_avail and k in kalman_cache:
            panel = (
                kalman_cache[k]
                .reindex(index=common_dates, columns=returns_a.columns)
                .fillna(panel)
            )
        sig_kalman_parts.append(panel.rank(axis=1, pct=True))
    sig_kalman = pd.DataFrame(
        np.nanmean(np.stack([s.values for s in sig_kalman_parts], axis=-1), axis=-1),
        index=common_dates,
        columns=returns_a.columns,
    )

    signals = {
        "A_baseline": sig_baseline,
        "B_EMA全场": sig_ema,
        "C_Kalman双轨": sig_kalman,
    }

    # ── 4. IC 评估 ──
    subheader("5/5 评估: IC + 回测")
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
    print_table(pd.DataFrame(ic_rows), "IC/IR 对比")

    # ── 5. 回测 ──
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
    print_table(perf_df, "策略绩效对比 (top50, 21d 调仓)")

    c = metrics_dict["C_Kalman双轨"]
    b = metrics_dict["A_baseline"]
    print("\n  Kalman双轨 vs Baseline:")
    print(
        f"  年化收益: {c['ann_ret'] * 100:+6.2f}% vs {b['ann_ret'] * 100:+6.2f}% (Δ{c['ann_ret'] - b['ann_ret'] * 100:+.2f}%)"
    )
    print(
        f"  夏普比:   {c['sharpe']:.3f} vs {b['sharpe']:.3f} (Δ{c['sharpe'] - b['sharpe']:+.4f})"
    )
    print(f"  最大回撤: {c['mdd'] * 100:.2f}% vs {b['mdd'] * 100:.2f}%")
    print(f"  MDD Δ:   {(c['mdd'] - b['mdd']) * 100:+.2f}%")

    # ── 保存 ──
    OUT.mkdir(parents=True, exist_ok=True)
    ic_summaries = {}
    for n in signals:
        s = eval.ic_summary(eval.ic(signals[n], returns_a, method="rank"))
        ic_summaries[n] = {
            "mean_ic": s["mean_ic"],
            "ir": s["ir"],
            "n_days": s["n_days"],
        }

    result_data = {
        "params": {
            "start": START,
            "end": END,
            "vol_factors": vol_avail,
            "trend_factors": TREND_FACTORS,
            "swing_factors": SWING_FACTORS,
            "str_name": str_name,
            "all_factors": avail,
            "top_n": TOP_N,
            "hold_days": HOLD_DAYS,
            "ema_span": EMA_SPAN,
            "kalman_obs_var": OBS_VAR,
            "kalman_trans_var": TRANS_VAR,
        },
        "ic": ic_summaries,
        "performance": metrics_dict,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "result.json").write_text(
        json.dumps(result_data, ensure_ascii=False, indent=2, default=str)
    )

    lines = [
        "# agent05: Kalman 双轨融合\n\n",
        f"数据: {START} → {END} | top-{TOP_N}, {HOLD_DAYS}d 调仓\n\n",
        "## 因子分组\n\n",
        "| 类型 | 因子 | 处理 |\n",
        "|------|------|------|\n",
    ]
    for k in vol_avail:
        lines.append(f"| 波动率 | {k} | Kalman 平滑 |\n")
    for k in avail:
        if k not in vol_avail:
            lines.append(f"| 其他 | {k} | 原始值 |\n")

    lines.append("\n## IC 对比\n\n")
    lines.append("| 方案 | IC_mean | IR | n_days |\n|------|--------:|---:|------:|\n")
    for n in signals:
        s = ic_summaries[n]
        lines.append(f"| {n} | {s['mean_ic']:.4f} | {s['ir']:.3f} | {s['n_days']} |\n")

    lines.append("\n## 回测绩效\n\n")
    lines.append("| 方案 | 年化收益 | 夏普比 | 最大回撤 | 卡玛比 | 胜率 | 天数 |\n")
    lines.append("|------|--------:|------:|--------:|------:|----:|---:|\n")
    for n in signals:
        m = metrics_dict[n]
        lines.append(
            f"| {n} | {m['ann_ret'] * 100:+6.2f}% | {m['sharpe']:.3f} | {m['mdd'] * 100:.2f}% | {m['calmar']:.3f} | {m['win_rate']:.1%} | {m['n_days']} |\n"
        )

    base_sharpe = metrics_dict["A_baseline"]["sharpe"]
    ema_sharpe = metrics_dict["B_EMA全场"]["sharpe"]
    kalman_sharpe = metrics_dict["C_Kalman双轨"]["sharpe"]
    lines.append("\n## 对比结论\n\n")
    lines.append(f"- Baseline 夏普: {base_sharpe:.3f}\n")
    lines.append(
        f"- EMA 全场夏普: {ema_sharpe:.3f} (Δ{ema_sharpe - base_sharpe:+.3f})\n"
    )
    lines.append(
        f"- Kalman 双轨夏普: {kalman_sharpe:.3f} (Δ{kalman_sharpe - base_sharpe:+.3f})\n"
    )
    best = max(
        [("baseline", base_sharpe), ("EMA", ema_sharpe), ("Kalman双轨", kalman_sharpe)],
        key=lambda x: x[1],
    )
    lines.append(f"\n🏆 最佳: {best[0]} (夏普 {best[1]:.3f})\n")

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
                "command": "agent05_kalman_dual",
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
