#!/usr/bin/env python3
"""fuse_02 风险平价融合 — 每个因子对组合波动率贡献相同.

使用 Ledoit-Wolf 收缩协方差.
对比: 等权 vs 风险平价.

流程:
  1. 加载 8 因子 (amt_1m_3m, corr_c10_amt20, corr_c10_only, bias_20,
     rsi_14, money_flow_20, mom_1y, ma_20) + 从 close 计算 STR
  2. 每日计算每个因子 Long-Short 收益 (top-50)
  3. 每月滚动 60 天训练 → 21 天持有:
     a. Ledoit-Wolf 收缩协方差 → 风险平价权重
     b. min Σ_i Σ_j (RC_i - RC_j)², RC_k = w_k * (Σw)_k / σ_p
  4. 对比 Sharpe / MDD / Vol

数据: 2024-01-01 → 2026-06-01
命令: uv run python3 scripts/research/fusion/fuse_02_risk_parity.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CACHE_DIR

if TYPE_CHECKING:
    from collections.abc import Sequence

CANDIDATE_FACTORS: list[str] = [
    "amt_1m_3m",
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "mom_1y",
    "ma_20",
]

START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60
HOLD_DAYS = 21
TOP_N = 50

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("fuse_02")


# ── 数据准备 ──


def _select_available(
    cache: FactorCache, candidates: list[str]
) -> tuple[list[str], list[str]]:
    avail = cache.availability(candidates, START, END)
    keep, skip = [], []
    for name in candidates:
        info = avail.get(name)
        if info is None or info.get("matched", 0) == 0:
            print(f"  [skip] {name}: 区间内无数据")
            skip.append(name)
            continue
        keep.append(name)
        cov = info.get("coverage", 0.0)
        print(
            f"  [ok]   {name}: matched={info['matched']}/{info['total']} coverage={cov:.2%}"
        )
    if not keep:
        raise RuntimeError(f"候选因子 {candidates} 在 {START}~{END} 全部不可用")
    return keep, skip


def _compute_str(close: pd.DataFrame) -> pd.DataFrame:
    ret = close.pct_change()
    dates = ret.index
    symbols = ret.columns
    out = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    arr = ret.values
    window = 5
    for i in range(window, len(dates)):
        chunk = arr[i - window : i, :]
        abs_delta = np.abs(chunk)
        numer = np.nansum(abs_delta * np.sign(chunk), axis=0)
        denom = np.nansum(abs_delta, axis=0)
        out.iloc[i] = numer / np.where(denom == 0, np.nan, denom)
    return out


def _ls_return(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]
    out = np.full(len(common_dates), np.nan)
    fv, rv = f.values, r.values
    for i in range(len(common_dates)):
        ft = fv[i]
        rt = rv[i]
        mask = np.isfinite(ft) & np.isfinite(rt)
        if mask.sum() < 2 * TOP_N:
            continue
        order = np.argsort(ft[mask])
        idx_all = np.where(mask)[0]
        long_ = idx_all[order[-TOP_N:]]
        short_ = idx_all[order[:TOP_N]]
        out[i] = float(rt[long_].mean() - rt[short_].mean())
    return pd.Series(out, index=common_dates, name="ls_return")


# ── 风险平价权重 ──


def _risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    """风险平价: 每个因子对组合风险贡献相等.

    RC_k = w_k * (Σw)_k / σ_p,  要求 RC_i = RC_j ∀ i,j
    求解: min Σ_i Σ_j (RC_i - RC_j)²   s.t. Σw=1, w≥0
    """
    n = cov.shape[0]
    if n <= 1:
        return np.ones(n) / n if n == 1 else np.array([])

    cov_reg = cov + np.eye(n) * 1e-10 * (np.trace(cov) / n)
    diag = np.diag(cov_reg)
    if (diag <= 0).any():
        return np.ones(n) / n

    x0 = 1.0 / np.sqrt(diag)
    x0 = x0 / x0.sum()

    def obj(w: np.ndarray) -> float:
        sw = cov_reg @ w
        rc = w * sw
        target = rc.mean()
        return float(((rc - target) ** 2).sum())

    def grad(w: np.ndarray) -> np.ndarray:
        sw = cov_reg @ w
        rc = w * sw
        rbar = rc.mean()
        diff = rc - rbar
        return 2.0 * (diff * sw + cov_reg.T @ (diff * w))

    constraints = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}
    ]
    bounds = [(1e-6, 1.0)] * n
    res = minimize(
        obj,
        x0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not res.success:
        logger.warning("风险平价求解失败 (%s), 使用启发式", res.message)
        return x0
    w = np.clip(res.x, 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.ones(n) / n


# ── 收益组合 ──


def _combine_ls(
    ls_by_factor: dict[str, pd.Series],
    weights_history: Sequence[tuple[pd.Timestamp, dict[str, float]]],
    factors: Sequence[str],
) -> pd.Series:
    sorted_w = sorted(weights_history, key=lambda x: x[0])
    all_dates = sorted(set.intersection(*[set(ls_by_factor[k].index) for k in factors]))
    if not all_dates:
        return pd.Series(dtype=float)
    combo = pd.Series(0.0, index=all_dates, dtype=float)
    last_w: dict[str, float] = {}
    for d in all_dates:
        for rd, wd in sorted_w:
            if rd == d:
                last_w = wd
                break
            if rd > d:
                break
        if not last_w:
            continue
        val = 0.0
        for k in factors:
            if k not in ls_by_factor or d not in ls_by_factor[k].index:
                continue
            lv = ls_by_factor[k].loc[d]
            if np.isfinite(lv):
                val += lv * last_w.get(k, 0.0)
        combo.loc[d] = val
    return combo


# ── 指标 ──


def _metrics(daily_ret: pd.Series) -> dict:
    if daily_ret.empty:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "vol": 0.0,
            "n_days": 0,
        }
    rets = daily_ret.dropna()
    n = len(rets)
    if n == 0:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "vol": 0.0,
            "n_days": 0,
        }
    ann_ret = float((1 + rets).prod() ** (252 / n) - 1)
    sd = float(rets.std())
    vol = float(sd * np.sqrt(252))
    sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    cum = (1 + rets).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    monthly = (1 + rets).resample("ME").apply(lambda x: x.prod() - 1)
    monthly_win = float((monthly > 0).mean()) if len(monthly) > 0 else 0.0
    return {
        "ann_ret": ann_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "vol": vol,
        "monthly_win": monthly_win,
        "n_days": int(n),
    }


# ── 主流程 ──


def main() -> None:
    t0 = time.time()
    cache = FactorCache()

    print("=" * 70)
    print("fuse_02 风险平价融合 (Ledoit-Wolf) vs 等权 Baseline")
    print("=" * 70)

    print("\n[1] 因子可用性检查:")
    factors, skipped = _select_available(cache, CANDIDATE_FACTORS)

    if True:
        print("  [extras] 从 close 面板计算 STR ...")
        try:
            ohlcv = cache.load_market_panel(START, END)
            if "close" in ohlcv and not ohlcv["close"].empty:
                str_panel = _compute_str(ohlcv["close"])
                if not str_panel.empty and str_panel.notna().sum().sum() > 1000:
                    factors.append("str_salience")
                    cache._str_salience_panel = str_panel
                    print("  STR 计算成功, 已加入因子列表")
                else:
                    print("  STR 数据量不足, 跳过")
        except Exception as e:
            print(f"  STR 计算失败: {e}")

    print(f"\n  最终使用 {len(factors)} 个因子: {factors}")

    print("\n[2] 加载数据 ...")
    factor_panels, ret_panel = cache.with_returns(factors, START, END)
    if hasattr(cache, "_str_salience_panel") and "str_salience" in factors:
        factor_panels["str_salience"] = cache._str_salience_panel

    common_dates = sorted(set(factor_panels[factors[0]].index) & set(ret_panel.index))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        raise RuntimeError(
            f"数据不足: {len(common_dates)}d (需要 ≥ {TRAIN_DAYS + HOLD_DAYS}d)"
        )
    print(f"  共 {len(common_dates)} 个交易日")
    ret_panel = ret_panel.loc[common_dates]
    for k in factors:
        factor_panels[k] = factor_panels[k].loc[common_dates]

    print(f"\n[3] 计算逐因子 Long-Short 收益 (top-{TOP_N}) ...")
    ls_by_factor: dict[str, pd.Series] = {}
    for k in factors:
        ls = _ls_return(factor_panels[k], ret_panel)
        ls_by_factor[k] = ls
    ls_df = pd.DataFrame({k: ls_by_factor[k] for k in factors})
    print(f"  ls_df shape = {ls_df.shape}")

    n = len(common_dates)
    reb_idx = list(range(TRAIN_DAYS, n, HOLD_DAYS))
    print(
        f"\n[4] 滚动训练 ({TRAIN_DAYS}d → 持有 {HOLD_DAYS}d, 共 {len(reb_idx)} 次调仓) ..."
    )

    ew_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
    rp_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
    per_rebalance: list[dict] = []

    for i in reb_idx:
        d = common_dates[i]
        train = ls_df.iloc[i - TRAIN_DAYS : i]
        n_factors = len(factors)

        mean_ret = np.array([train[k].mean(skipna=True) for k in factors], dtype=float)
        mean_ret = np.nan_to_num(mean_ret, nan=0.0)
        sign_adj = np.where(mean_ret < 0, -1.0, 1.0)
        if abs(mean_ret).max() < 1e-10:
            sign_adj[:] = 1.0

        train_filled = train.fillna(0.0)
        values = train_filled.values

        lw = LedoitWolf()
        lw.fit(values)
        cov_lw = lw.covariance_

        w_rp = _risk_parity_weights(cov_lw)
        w_rp = w_rp * sign_adj
        s = np.abs(w_rp).sum()
        w_rp = w_rp / s if s > 0 else np.ones(n_factors) / n_factors

        w_ew = np.sign(sign_adj).astype(float) / n_factors
        s_ew = np.abs(w_ew).sum()
        w_ew = w_ew / s_ew if s_ew > 0 else np.ones(n_factors) / n_factors

        # 验证风险贡献偏差
        w_abs = np.abs(w_rp)
        sigma_p = float(np.sqrt(w_abs @ cov_lw @ w_abs)) if w_abs.sum() > 0 else 0.0
        mrc = cov_lw @ w_abs / sigma_p if sigma_p > 0 else np.zeros(n_factors)
        rc = w_abs * mrc
        rc_target = rc.mean()
        rc_dev = float(
            np.abs(rc - rc_target).max() / (rc_target if rc_target > 0 else 1.0)
        )

        ew_w_hist.append((d, {k: float(w_ew[j]) for j, k in enumerate(factors)}))
        rp_w_hist.append((d, {k: float(w_rp[j]) for j, k in enumerate(factors)}))

        per_rebalance.append(
            {
                "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                "w_ew": {k: float(w_ew[j]) for j, k in enumerate(factors)},
                "w_rp": {k: float(w_rp[j]) for j, k in enumerate(factors)},
                "sigma_p_daily": sigma_p,
                "rc_max_dev_pct": rc_dev,
                "factor_mean_ret": {
                    k: float(mean_ret[j]) for j, k in enumerate(factors)
                },
            }
        )

    print("\n[5] 组合每日多空收益 ...")
    ew_pnl = _combine_ls(ls_by_factor, ew_w_hist, factors)
    rp_pnl = _combine_ls(ls_by_factor, rp_w_hist, factors)

    m_ew = _metrics(ew_pnl)
    m_rp = _metrics(rp_pnl)
    metrics = {"equal_weight": m_ew, "risk_parity": m_rp}

    print("\n[6] 策略绩效对比:")
    print(
        f"  {'策略':24s}  {'年化收益':>10s}  {'年化波动':>10s}  {'夏普比':>8s}  {'最大回撤':>10s}  {'Calmar':>8s}  {'月胜率':>8s}"
    )
    print("  " + "-" * 90)
    for name, s in metrics.items():
        print(
            f"  {name:24s}  {s['ann_ret'] * 100:>+9.2f}%  {s['vol'] * 100:>9.2f}%  {s['sharpe']:>8.3f}  {s['max_dd'] * 100:>9.2f}%  {s['calmar']:>8.2f}  {s['monthly_win'] * 100:>7.1f}%"
        )

    print("\n[7] 写入结果 ...")
    ts = datetime.now(tz=timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    run_id = f"fuse_02_risk_parity_{ts}"
    run_dir = CACHE_DIR / "temp" / "research" / "fusion" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    def _fmt(s: dict) -> dict:
        return {
            k: float(v) if isinstance(v, (np.floating, float)) else v
            for k, v in s.items()
        }

    content = {
        "strategy": {k: _fmt(v) for k, v in metrics.items()},
        "params": {
            "factors": factors,
            "skipped": skipped,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_n": TOP_N,
        },
        "per_rebalance": per_rebalance,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (run_dir / "result.json").write_text(
        json.dumps(content, ensure_ascii=False, indent=2, default=str)
    )

    lines = [
        "# fuse_02 风险平价融合 (Ledoit-Wolf 收缩)\n",
        f"数据范围: {START} → {END}\n",
        f"训练窗口: {TRAIN_DAYS}d  |  持有: {HOLD_DAYS}d  |  top-{TOP_N} 等权\n",
        f"使用因子 ({len(factors)}): {', '.join(factors)}\n",
    ]

    if skipped:
        lines.append(f"跳过因子: {', '.join(skipped)}\n")

    lines.append("## 策略绩效\n")
    rows = [
        {
            "策略": "等权 (baseline)",
            "年化收益": f"{m_ew['ann_ret'] * 100:+.2f}%",
            "年化波动": f"{m_ew['vol'] * 100:.2f}%",
            "夏普比": f"{m_ew['sharpe']:.3f}",
            "最大回撤": f"{m_ew['max_dd'] * 100:.2f}%",
            "Calmar": f"{m_ew['calmar']:.2f}",
            "月胜率": f"{m_ew['monthly_win'] * 100:.1f}%",
        },
        {
            "策略": "风险平价 (Ledoit-Wolf)",
            "年化收益": f"{m_rp['ann_ret'] * 100:+.2f}%",
            "年化波动": f"{m_rp['vol'] * 100:.2f}%",
            "夏普比": f"{m_rp['sharpe']:.3f}",
            "最大回撤": f"{m_rp['max_dd'] * 100:.2f}%",
            "Calmar": f"{m_rp['calmar']:.2f}",
            "月胜率": f"{m_rp['monthly_win'] * 100:.1f}%",
        },
    ]
    lines.append("| 策略 | 年化收益 | 年化波动 | 夏普比 | 最大回撤 | Calmar | 月胜率 |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['策略']} | {r['年化收益']} | {r['年化波动']} | {r['夏普比']} | {r['最大回撤']} | {r['Calmar']} | {r['月胜率']} |"
        )
    lines.append("")
    lines.append("## 关键对比\n")
    lines.append(f"- Δ收益:    {(m_rp['ann_ret'] - m_ew['ann_ret']) * 100:+.2f}%")
    lines.append(f"- Δ波动率:  {(m_rp['vol'] - m_ew['vol']) * 100:+.2f}%")
    lines.append(f"- Δ夏普比:  {m_rp['sharpe'] - m_ew['sharpe']:+.4f}")
    lines.append(f"- ΔMDD:     {(m_rp['max_dd'] - m_ew['max_dd']) * 100:+.2f}%")
    lines.append(f"- ΔCalmar:  {m_rp['calmar'] - m_ew['calmar']:+.2f}")
    lines.append("")

    lines.append("## 调仓历史\n")
    lines.append("| 日期 | σ_p(日) | RC最大偏差 | 权重分布 |")
    lines.append("|---|---|---|---|")
    for r in per_rebalance:
        w_str = " ".join(
            f"{k}={v * 100:.0f}%"
            for k, v in sorted(r["w_rp"].items(), key=lambda x: -abs(x[1]))[:3]
        )
        lines.append(
            f"| {r['date']} | {r['sigma_p_daily'] * 100:.4f}% | {r['rc_max_dev_pct'] * 100:.2f}% | {w_str} |"
        )
    lines.append("")
    lines.append(f"耗时: {time.time() - t0:.1f}s\n")

    (run_dir / "report.md").write_text("\n".join(lines))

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
        "command": "fuse_02_risk_parity",
        "params": {"start": START, "end": END, "factors": factors},
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )

    print(f"\n结果已写入: {run_dir}")
    print(f"耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
