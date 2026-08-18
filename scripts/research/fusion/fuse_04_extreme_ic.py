"""极端样本训练 + IC 加权融合 vs 等权 baseline。

思路:
  1. 8 因子 + STR (自算), 月频滚动 60 天训练 → 21 天持有
  2. 极端样本处理:
     - 每日截面 rank, 只保留 top/bottom 10% (极端样本)
     - 在极端样本上计算因子 IC
     - IC 加权: 权重 ∝ |IC_extreme|
  3. 对比:
     - 等权 baseline (全样本)
     - 极端样本 IC 加权

数据范围: 2024-01-01 → 2026-06-01
用法:
   uv run python3 scripts/research/fusion/fuse_04_extreme_ic.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

FACTOR_NAMES = [
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]
START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60
HOLD_DAYS = 21
EXTREME_PCT = 0.10
MIN_STOCKS = 30
TOP_N = 50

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


def extreme_filter(
    factor: pd.DataFrame, ret: pd.DataFrame, pct: float = 0.10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每日截面, 保留因子 top/bottom pct 的样本, 其余 NaN.

    返回 (extreme_factor, extreme_ret), 中间样本均为 NaN.
    """
    f = factor.copy()
    r = ret.copy()
    common_dates = f.index.intersection(r.index)
    for dt in common_dates:
        f_t = f.loc[dt].dropna()
        if len(f_t) < 10:
            continue
        threshold = max(1, int(len(f_t) * pct))
        lower = f_t.nsmallest(threshold).max()
        upper = f_t.nlargest(threshold).min()
        mask = (f_t <= lower) | (f_t >= upper)
        f.loc[dt, :] = np.nan
        f.loc[dt, f_t.index[mask]] = f_t[mask]
        r.loc[dt, :] = np.nan
        r.loc[dt, f_t.index[mask]] = ret.loc[dt, f_t.index[mask]]
    return f, r


def ic_series(factor: pd.DataFrame, ret: pd.DataFrame) -> pd.Series:
    """逐日截面 Spearman rank IC."""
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


def backtest_pnl(
    combined: pd.DataFrame,
    ret_panel: pd.DataFrame,
    top_n: int = TOP_N,
    hold_days: int = HOLD_DAYS,
) -> pd.Series:
    """月度调仓回测: top_n 等权持仓."""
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
    print("=" * 70)
    print("fuse_04 — 极端样本训练 + IC 加权融合 (vs 等权 baseline)")
    print("=" * 70)

    cache = FactorCache()

    # 1. 加载 8 因子
    print("\n[1] 加载因子...")
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    avail = [k for k in FACTOR_NAMES if k in factors]
    print(f"  可用因子: {avail}")

    # 2. 计算 STR
    print("\n[2] 计算 STR...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv:
            close_p = ohlcv["close"]
            common_sym = returns.columns.intersection(close_p.columns)
            close_p = close_p[common_sym]
            str_val = compute_str_salience(close_p)
            if not str_val.empty and str_val.notna().sum().sum() > 1000:
                factors["str_salience"] = str_val
                avail.append("str_salience")
                print("  + str_salience")
    except Exception as e:
        print(f"  STR 失败: {e}")

    print(f"  最终 {len(avail)} 个因子: {avail}")

    # 3. 对齐日期
    date_sets = [set(factors[k].index) for k in avail] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        print(f"  数据不足: {len(common_dates)} 天")
        return {}
    returns = returns.loc[common_dates]
    for k in avail:
        factors[k] = factors[k].loc[common_dates]
    n = len(common_dates)
    print(f"  共 {n} 个交易日")

    # 4. 为每因子计算极端样本版本
    print("\n[3] 构建极端样本 (top/bottom 10%)...")
    extreme_factors: dict[str, pd.DataFrame] = {}
    extreme_rets: dict[str, pd.DataFrame] = {}
    for k in avail:
        ef, er = extreme_filter(factors[k], returns, pct=EXTREME_PCT)
        extreme_factors[k] = ef
        extreme_rets[k] = er
        n_extreme = ef.notna().sum().sum()
        print(f"  {k}: {n_extreme} 个极端样本")

    # 5. Baseline: 等权 (全样本合成 → 回测)
    print("\n[4] Baseline (等权全样本)...")
    ew_dates = common_dates
    ew_combined = pd.DataFrame(
        {k: factors[k].values.ravel() for k in avail},
        index=ew_dates,
    ).mean(axis=1)
    # Need to assign stocks to the combined panel for backtest_pnl.
    # Use rank-based combination: average rank across factors.
    ew_rank = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    for k in avail:
        ew_rank += factors[k].rank(axis=1, pct=True) / len(avail)
    ew_pnl = backtest_pnl(ew_rank, returns)
    ew_m = metrics(ew_pnl)

    # 6. 极端样本 IC 加权 (滚动)
    print("\n[5] 极端样本 IC 加权 (滚动 60d train → 21d hold)...")
    ic_extreme_weighted = pd.DataFrame(
        0.0, index=returns.index, columns=returns.columns
    )
    weights_log: list[dict] = []

    i = TRAIN_DAYS
    while i + HOLD_DAYS <= n:
        train_end = i
        hold_start = i
        hold_end = min(i + HOLD_DAYS, n)
        hold_dates = common_dates[hold_start:hold_end]

        # Train: compute IC on extreme samples over train window
        ic_means: dict[str, float] = {}
        for k in avail:
            tf = extreme_factors[k].iloc[:train_end]
            tr = extreme_rets[k].iloc[:train_end]
            ic_s = ic_series(tf, tr)
            ic_clean = ic_s.dropna()
            ic_means[k] = float(ic_clean.mean()) if len(ic_clean) > 5 else 0.0

        abs_sum = sum(abs(v) for v in ic_means.values())
        if abs_sum > 0:
            w = {k: abs(v) / abs_sum for k, v in ic_means.items()}
        else:
            w = {k: 1.0 / len(avail) for k in avail}

        for hd in hold_dates:
            row = sum(w[k] * factors[k].loc[hd] for k in avail)
            ic_extreme_weighted.loc[hd] = row

        weights_log.append(
            {
                "date": str(common_dates[hold_start]),
                "ic_extreme_mean": {k: round(v, 6) for k, v in ic_means.items()},
                "weight": {k: round(v, 6) for k, v in w.items()},
            }
        )
        i += HOLD_DAYS

    icx_pnl = backtest_pnl(ic_extreme_weighted, returns)
    icx_m = metrics(icx_pnl)

    # 7. 对比
    print("\n" + "=" * 70)
    print("  等权(Baseline)    vs  极端样本IC加权")
    print(
        f"  年化收益:   {ew_m['ann_ret'] * 100:+6.2f}%       {icx_m['ann_ret'] * 100:+6.2f}%"
    )
    print(f"  Sharpe:     {ew_m['sharpe']:>8.3f}       {icx_m['sharpe']:>8.3f}")
    print(
        f"  最大回撤:   {ew_m['max_dd'] * 100:>8.2f}%       {icx_m['max_dd'] * 100:>8.2f}%"
    )
    print(f"  Calmar:     {ew_m['calmar']:>8.2f}       {icx_m['calmar']:>8.2f}")
    print(
        f"  月胜率:     {ew_m['monthly_win'] * 100:>8.1f}%       {icx_m['monthly_win'] * 100:>8.1f}%"
    )
    print("=" * 70)

    # 8. 保存
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"fuse_04_extreme_ic_{ts}"
    out_dir = CACHE_DIR / "temp" / "research" / "fusion" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "strategy": icx_m,
        "baseline": ew_m,
        "params": {
            "factors": avail,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "extreme_pct": EXTREME_PCT,
            "top_n": TOP_N,
        },
        "weights_per_rebalance": weights_log,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
    )

    # report.md
    lines = [
        "# fuse_04 — 极端样本训练 + IC 加权融合\n",
        f"数据范围: {START} → {END}",
        f"训练窗口: {TRAIN_DAYS}d  |  持有: {HOLD_DAYS}d  |  "
        f"极端 pct: {EXTREME_PCT * 100:.0f}%  |  top-N: {TOP_N}\n",
        f"因子 ({len(avail)}): {', '.join(avail)}\n",
        "## 绩效对比\n\n",
        "| 指标 | 等权(Baseline) | 极端样本IC加权 |\n"
        "|------|--------------:|--------------:|\n",
        f"| 年化收益 | {ew_m['ann_ret'] * 100:+6.2f}% | {icx_m['ann_ret'] * 100:+6.2f}% |\n",
        f"| Sharpe | {ew_m['sharpe']:.3f} | {icx_m['sharpe']:.3f} |\n",
        f"| 最大回撤 | {ew_m['max_dd'] * 100:.2f}% | {icx_m['max_dd'] * 100:.2f}% |\n",
        f"| Calmar | {ew_m['calmar']:.2f} | {icx_m['calmar']:.2f} |\n",
        f"| 月胜率 | {ew_m['monthly_win'] * 100:.1f}% | {icx_m['monthly_win'] * 100:.1f}% |\n",
    ]
    (out_dir / "report.md").write_text("".join(lines))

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
        "command": "fuse_04_extreme_ic",
        "params": result["params"],
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
    )

    print(f"\n结果已保存: {out_dir}")
    elapsed = time.time() - t0
    print(f"耗时: {elapsed:.1f}s")
    return result


if __name__ == "__main__":
    run()
