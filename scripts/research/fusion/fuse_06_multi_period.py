"""多周期共振融合 — STR@5d + STR@10d + STR@20d 三周期共振。

思路:
  1. 用 close 面板算 STR 的三周期信号
  2. 共振规则: 三周期同向×1.5, 两周期同向×1.0, 打架×0.3
  3. 方案 A/B/C 对比 vs 单 STR baseline

数据: 2024-01-01 → 2026-06-01

用法:
  uv run python3 scripts/research/fusion/fuse_06_multi_period.py
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

START = "2024-01-01"
END = "2026-06-01"
TOP_N = 50
HOLD_DAYS = 21
MIN_STOCKS = 30

# 额外因子 (供方案 B/C 使用)
FACTOR_NAMES = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


def compute_str_salience(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    """STR = sum(|r_i|^d * sign(r_i)) / sum(|r_i|^d) over last `window` days."""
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


def compute_resonance(
    str5: pd.DataFrame, str10: pd.DataFrame, str20: pd.DataFrame
) -> pd.DataFrame:
    """三周期共振融合.

    规则:
      - 三周期同向 (+++ / ---): ×1.5
      - 两周期同向: ×1.0
      - 打架: ×0.3
    """
    common_dates = str5.index.intersection(str10.index).intersection(str20.index)
    result = pd.DataFrame(0.0, index=common_dates, columns=str5.columns)
    for dt in common_dates:
        s5 = str5.loc[dt]
        s10 = str10.loc[dt]
        s20 = str20.loc[dt]
        common = (
            s5.dropna()
            .index.intersection(s10.dropna().index)
            .intersection(s20.dropna().index)
        )
        if len(common) == 0:
            continue
        s5_c, s10_c, s20_c = s5[common], s10[common], s20[common]
        sig5 = np.sign(s5_c)
        sig10 = np.sign(s10_c)
        sig20 = np.sign(s20_c)

        sum_sig = sig5 + sig10 + sig20
        avg_str = (s5_c + s10_c + s20_c) / 3.0

        # 三周期同向: sum_sig = ±3, 打架: sum_sig in {-1, 1}
        result.loc[dt, common] = avg_str.where(
            sum_sig.abs() == 3,
            avg_str * 0.3,
        ).where(sum_sig.abs() >= 2, avg_str * 1.0)

        # 三周期同向 → ×1.5
        three_same = sum_sig.abs() == 3
        result.loc[dt, common[three_same.values]] = avg_str[three_same.values] * 1.5

        # 两周期同向 → ×1.0 (sum_sig.abs() == 1)
        two_same = sum_sig.abs() == 1
        result.loc[dt, common[two_same.values]] = avg_str[two_same.values] * 1.0

        # 三周期打架 → ×0.3 (sum_sig == 0, meaning mixed signs)
        fight = (sum_sig.abs() != 3) & (sum_sig.abs() != 1)
        result.loc[dt, common[fight.values]] = avg_str[fight.values] * 0.3

    return result


def ic_series(factor: pd.DataFrame, ret: pd.DataFrame) -> pd.Series:
    common_dates = factor.index.intersection(ret.index)
    ics: list[tuple[pd.Timestamp, float]] = []
    for dt in common_dates:
        f_t = factor.loc[dt].dropna()
        r_t = ret.loc[dt]
        common = f_t.index.intersection(r_t.index)
        if len(common) < MIN_STOCKS:
            continue
        f_c = f_t[common]
        r_c = r_t[common]
        ic_val = f_c.rank().corr(r_c.rank())
        if not np.isnan(ic_val):
            ics.append((dt, ic_val))
    return pd.Series(dict(ics))


def compute_ic_stats(factor: pd.DataFrame, ret: pd.DataFrame) -> dict:
    ic_s = ic_series(factor, ret).dropna()
    if len(ic_s) < 5:
        return {"mean_ic": 0, "ir_nan": float("nan"), "ic_win_rate": 0, "n_days": 0}
    mean_ic = float(ic_s.mean())
    ir = float(mean_ic / ic_s.std()) if ic_s.std() > 1e-10 else 0.0
    win_rate = float((ic_s > 0).mean())
    return {"mean_ic": mean_ic, "ir": ir, "ic_win_rate": win_rate, "n_days": len(ic_s)}


def backtest_pnl(
    combined: pd.DataFrame,
    ret_panel: pd.DataFrame,
    top_n: int = TOP_N,
    hold_days: int = HOLD_DAYS,
) -> pd.Series:
    dates = list(combined.index)
    pnl: list[tuple[pd.Timestamp, float]] = []
    trade_idx = list(range(0, len(dates), hold_days))
    for i in trade_idx:
        d = dates[i]
        row = combined.loc[d].dropna()
        if len(row) < top_n:
            continue
        pick = row.nlargest(top_n).index
        end_i = min(i + hold_days, len(dates) - 1)
        for j in range(i + 1, end_i + 1):
            dj = dates[j]
            r = ret_panel.loc[dj]
            pnl.append((dj, float(r.reindex(pick).mean())))
    if not pnl:
        return pd.Series(dtype=float)
    return pd.Series(dict(pnl))


def metrics(daily_ret: pd.Series) -> dict:
    if daily_ret.empty or daily_ret.dropna().empty:
        return {
            "ann_ret": 0,
            "sharpe": 0,
            "max_dd": 0,
            "calmar": 0,
            "monthly_win": 0,
            "n_days": 0,
        }
    rets = daily_ret.dropna()
    n = len(rets)
    total = float((1 + rets).prod())
    ann_ret = float(total ** (252 / n) - 1) if n > 0 else 0
    sd = float(rets.std())
    sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd > 0 else 0
    cum = (1 + rets).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0
    monthly = (1 + rets).resample("ME").apply(lambda x: x.prod() - 1)
    monthly_win = float((monthly > 0).mean()) if len(monthly) > 0 else 0
    return {
        "ann_ret": ann_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "monthly_win": monthly_win,
        "n_days": int(n),
    }


def run() -> dict:
    t0 = time.time()
    header("fuse_06 — 多周期共振融合 (STR@5d / STR@10d / STR@20d)")

    cache = FactorCache()

    # 1. 加载 close + returns
    print("\n[1] 加载行情数据...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    _, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)

    common_sym = close.columns.intersection(returns.columns)
    close = close[common_sym]
    print(f"  close: {close.shape}, returns: {returns.shape}")

    # 2. 三周期 STR
    print("[2] 计算三周期 STR...")
    str5 = compute_str_salience(close, window=5)
    str10 = compute_str_salience(close, window=10)
    str20 = compute_str_salience(close, window=20)

    # 单 STR baseline (用 STR_10)
    str10_aligned = str10.reindex(index=returns.index, columns=returns.columns)
    str5_aligned = str5.reindex(index=returns.index, columns=returns.columns)
    str20_aligned = str20.reindex(index=returns.index, columns=returns.columns)

    # 3. 共振融合
    print("[3] 共振融合...")
    resonance = compute_resonance(str5_aligned, str10_aligned, str20_aligned)

    # 4. 加载额外因子
    print("[4] 加载额外因子...")
    factors, _ = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    avail_factors = [k for k in FACTOR_NAMES if k in factors]
    print(f"  额外因子 ({len(avail_factors)}): {avail_factors}")

    # 对齐日期
    date_sets = [set(str10_aligned.index), set(resonance.index)]
    for k in avail_factors:
        date_sets.append(set(factors[k].index))
    common_dates = sorted(set.intersection(*date_sets))
    print(f"  共 {len(common_dates)} 个交易日")

    returns_a = returns.loc[common_dates]
    str10_a = str10_aligned.loc[common_dates]
    str5_a = str5_aligned.loc[common_dates]
    str20_a = str20_aligned.loc[common_dates]
    reso_a = resonance.loc[common_dates]

    for k in avail_factors:
        factors[k] = factors[k].loc[common_dates]

    # 5. IC 对比
    print("\n[5] IC 对比...")
    ic_results: dict[str, dict] = {}
    for label, panel in [
        ("STR_5", str5_a),
        ("STR_10", str10_a),
        ("STR_20", str20_a),
        ("共振STR", reso_a),
    ]:
        ic_results[label] = compute_ic_stats(panel, returns_a)
        print(
            f"  {label:>8}: IC={ic_results[label]['mean_ic']:+.4f}  "
            f"IR={ic_results[label]['ir']:.3f}  "
            f"WinRate={ic_results[label]['ic_win_rate']:.1%}"
        )

    # 6. 回测对比
    print("\n[6] 回测 (top50 等权, 21d 调仓)...")

    # Baseline A: 单 STR
    non_reso_factors: dict[str, pd.DataFrame] = {
        "STR_5": str5_a,
        "STR_10": str10_a,
        "STR_20": str20_a,
    }

    # 方案 A: 只用共振 STR
    # 方案 B: 共振 STR + 5 个因子等权
    # 方案 C: 共振 STR + 所有因子等权

    bt_results: dict[str, pd.Series] = {}

    # ── 单 STR baseline (STR_10) ──
    bt_results["STR_10 单因子"] = backtest_pnl(str10_a, returns_a)

    # ── 方案 A: 共振 STR ──
    bt_results["A_共振STR"] = backtest_pnl(reso_a, returns_a)

    def _align_ranked_mean(
        panels: list[pd.DataFrame], ref: pd.DataFrame
    ) -> pd.DataFrame:
        """Align all panels to ref's columns/index, rank pct, then mean with skipna."""
        aligned = []
        for p in panels:
            aligned.append(
                p.reindex(index=ref.index, columns=ref.columns).rank(axis=1, pct=True)
            )
        arr = np.stack([a.values for a in aligned], axis=-1)
        mean_val = np.nanmean(arr, axis=-1)
        return pd.DataFrame(mean_val, index=ref.index, columns=ref.columns)

    # ── 方案 B: 共振 STR + 5 因子等权 ──
    b_parts = [reso_a] + [factors[k] for k in avail_factors]
    b_combined = _align_ranked_mean(b_parts, reso_a)
    bt_results["B_共振+5因子"] = backtest_pnl(b_combined, returns_a)

    # ── 方案 C: 共振 STR + 所有因子 (含 STR 各周期) ──
    all_factor_panels = [reso_a, str5_a, str10_a, str20_a] + [
        factors[k] for k in avail_factors
    ]
    c_combined = _align_ranked_mean(all_factor_panels, reso_a)
    bt_results["C_共振+全因子"] = backtest_pnl(c_combined, returns_a)

    # 汇总
    rows: list[list] = []
    metric_names = ["ann_ret", "sharpe", "max_dd", "calmar", "monthly_win", "n_days"]
    metric_labels = ["年化收益", "Sharpe", "最大回撤", "Calmar", "月胜率", "天数"]
    all_metrics: dict[str, dict] = {}
    print()
    bt_df = pd.DataFrame(
        {
            "年化收益": [],
            "Sharpe": [],
            "最大回撤": [],
            "Calmar": [],
            "月胜率": [],
            "天数": [],
        }
    )
    for label, pnl in bt_results.items():
        m = metrics(pnl)
        all_metrics[label] = m
        bt_df.loc[label] = [
            f"{m['ann_ret'] * 100:+6.2f}%",
            f"{m['sharpe']:.3f}",
            f"{m['max_dd'] * 100:.2f}%",
            f"{m['calmar']:.3f}",
            f"{m['monthly_win']:.1%}",
            str(m["n_days"]),
        ]
    print_table(bt_df)

    # 7. 保存
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"fuse_06_multi_period_{ts}"
    out_dir = CACHE_DIR / "temp" / "research" / "fusion" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "ic_comparison": ic_results,
        "backtest": {k: v for k, v in all_metrics.items()},
        "params": {
            "start": START,
            "end": END,
            "top_n": TOP_N,
            "hold_days": HOLD_DAYS,
            "str_windows": [5, 10, 20],
            "extra_factors": avail_factors,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
    )

    # report
    lines = [
        "# fuse_06 — 多周期共振融合\n\n",
        f"数据: {START} → {END}  |  top-N: {TOP_N}  |  调仓: {HOLD_DAYS}d\n\n",
        "## IC 对比\n\n",
    ]
    lines.append("| 信号 | mean_IC | IR | IC WinRate | 样本天数 |\n")
    lines.append("|------|--------:|---:|----------:|--------:|\n")
    for label, ic_d in ic_results.items():
        lines.append(
            f"| {label} | {ic_d['mean_ic']:+.4f} | {ic_d['ir']:.3f} | "
            f"{ic_d['ic_win_rate']:.1%} | {ic_d['n_days']} |\n"
        )
    lines.append("\n## 回测绩效\n\n")
    lines.append("| 策略 | 年化收益 | Sharpe | 最大回撤 | Calmar | 月胜率 | 天数 |\n")
    lines.append("|------|--------:|------:|--------:|------:|------:|----:|\n")
    for label, m in all_metrics.items():
        lines.append(
            f"| {label} | {m['ann_ret'] * 100:+6.2f}% | {m['sharpe']:.3f} | "
            f"{m['max_dd'] * 100:.2f}% | {m['calmar']:.2f} | "
            f"{m['monthly_win']:.1%} | {m['n_days']} |\n"
        )
    (out_dir / "report.md").write_text("".join(lines))

    import subprocess

    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=CACHE_DIR.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        sha = "unknown"
    manifest = {
        "command": "fuse_06_multi_period",
        "params": result["params"],
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
    )

    print(f"\n结果: {out_dir}")
    print(f"耗时: {time.time() - t0:.1f}s")
    return result


if __name__ == "__main__":
    run()
