#!/usr/bin/env python3
"""agent03 风险平价融合 — 降低 MDD.

对比:
  - baseline: 等权 8 因子 (top30%-bottom30% 多空)
  - 风险平价: 8 因子 + STR, 滚动 60d 协方差 → 风险平价权重

数据: 2024-01-01 → 2026-06-01
用法:
    uv run python3 scripts/research/fusion_agents/agent03_risk_parity.py
输出: data_cache/temp/research/fusion_agents/agent03_<ts>/result.json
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
from analysis_v2.evaluation.unified import FactorEval
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CACHE_DIR

if TYPE_CHECKING:
    from collections.abc import Sequence

CACHE_FACTORS: list[str] = [
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]
STR_FACTOR = "str_salience_self"

START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60
HOLD_DAYS = 21
LS_TOP_PCT = 0.30

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("agent03_risk_parity")


def _select_available_factors(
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
            f"  [ok]   {name}: matched={info['matched']}/{info['total']} "
            f"coverage={cov:.2%}"
        )
    if not keep:
        msg = f"候选因子 {candidates} 在 {START}~{END} 全部不可用"
        raise RuntimeError(msg)
    return keep, skip


def _compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    ret = close.pct_change()
    dates = ret.index
    symbols = ret.columns
    out = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    arr = ret.values
    for i in range(window, len(dates)):
        chunk = arr[i - window : i, :]
        abs_delta = np.abs(chunk) ** delta
        numer = np.nansum(abs_delta * np.sign(chunk), axis=0)
        denom = np.nansum(abs_delta, axis=0)
        out.iloc[i] = numer / np.where(denom == 0, np.nan, denom)
    return out


def _daily_ls_return(
    factor: pd.DataFrame, returns: pd.DataFrame, top_pct: float = LS_TOP_PCT
) -> pd.Series:
    """截面 top_pct - bottom_pct 多空日收益."""
    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]
    out = np.full(len(common_dates), np.nan)
    f_vals = f.values
    r_vals = r.values
    for i in range(len(common_dates)):
        f_t = f_vals[i]
        r_t = r_vals[i]
        mask = np.isfinite(f_t) & np.isfinite(r_t)
        n = mask.sum()
        if n < 20:
            continue
        n_long = max(1, int(n * top_pct))
        order = np.argsort(f_t[mask])
        idx_all = np.where(mask)[0]
        long_idx = idx_all[order[-n_long:]]
        short_idx = idx_all[order[:n_long]]
        out[i] = float(r_t[long_idx].mean() - r_t[short_idx].mean())
    return pd.Series(out, index=common_dates, name="ls_return")


def _shrink_cov(train_ls: pd.DataFrame, factors: list[str]) -> np.ndarray:
    arr = train_ls[factors].fillna(0.0).values
    if arr.shape[0] < 2:
        n = len(factors)
        return np.eye(n)
    try:
        lw = LedoitWolf().fit(arr)
        cov = lw.covariance_
    except Exception as e:
        logger.warning("LedoitWolf 失败 (%s), 退化为样本协方差", e)
        cov = np.cov(arr, rowvar=False)
    cov = (cov + cov.T) / 2
    diag = np.diag(cov)
    if (diag <= 0).any():
        diag_mean = float(np.mean(np.abs(diag))) or 1e-8
        cov = cov + np.eye(len(factors)) * diag_mean * 0.01
    return cov


def _risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])
    cov_reg = cov + np.eye(n) * 1e-10 * (
        np.trace(cov) / n if np.trace(cov) > 0 else 1e-8
    )
    diag = np.diag(cov_reg)
    if (diag <= 0).any():
        return np.ones(n) / n
    x0 = 1.0 / np.sqrt(diag)
    x0 = x0 / x0.sum()

    def obj(w: np.ndarray) -> float:
        sw = cov_reg @ w
        sigma_p = float(np.sqrt(max(w @ sw, 1e-12)))
        rc = w * sw / sigma_p
        target = rc.mean()
        return float(((rc - target) ** 2).sum())

    constraints = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}
    ]
    bounds = [(1e-6, 1.0)] * n
    res = minimize(
        obj,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not res.success:
        logger.warning("风险平价求解失败 (%s), 使用启发式", res.message)
        return x0
    w = res.x
    w = np.clip(w, 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.ones(n) / n


def _metrics(daily_ret: pd.Series) -> dict[str, float]:
    if daily_ret.empty:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "vol": 0.0,
            "monthly_win": 0.0,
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
            "monthly_win": 0.0,
            "n_days": 0,
        }
    total = float((1 + rets).prod())
    ann_ret = float(total ** (252 / n) - 1) if n > 0 else 0.0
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


def _validate_risk_parity(cov: np.ndarray, w: np.ndarray) -> dict[str, float]:
    if len(w) == 0:
        return {}
    sigma_p = float(np.sqrt(w @ cov @ w))
    mrc = cov @ w / sigma_p if sigma_p > 0 else np.zeros_like(w)
    rc = w * mrc
    target = rc.mean()
    rc_dev = float(np.abs(rc - target).max() / (target if target > 0 else 1.0))
    return {"sigma_p_daily": sigma_p, "rc_max_dev_pct": rc_dev}


def _evaluate_factor_quality(
    eval_engine: FactorEval,
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    factors: list[str],
) -> dict[str, dict]:
    out = {}
    print("  FactorEval 评估各因子 IC/质量:")
    for k in factors:
        f = factor_panels[k]
        try:
            ic = eval_engine.ic(f, returns, min_stocks=30)
            summary = eval_engine.ic_summary(ic)
            quality = eval_engine.quality(f)
            out[k] = {
                "mean_ic": float(summary.get("mean_ic", 0.0)),
                "ir": float(summary.get("ir", 0.0)),
                "t_stat": float(summary.get("t_stat", 0.0)),
                "p_value": float(summary.get("p_value", 0.0)),
                "coverage": float(quality.get("coverage", 0.0)),
            }
            print(
                f"    {k:24s}  IC={out[k]['mean_ic']:+.4f}  "
                f"IR={out[k]['ir']:+.3f}  t={out[k]['t_stat']:+.2f}  "
                f"cov={out[k]['coverage']:.2%}"
            )
        except Exception as e:
            print(f"    {k:24s}  评估失败: {e}")
            out[k] = {
                "mean_ic": 0.0,
                "ir": 0.0,
                "t_stat": 0.0,
                "p_value": 0.0,
                "coverage": 0.0,
            }
    return out


def main() -> None:
    t0 = time.time()
    cache = FactorCache()
    eval_engine = FactorEval()

    print("=" * 70)
    print("agent03 风险平价融合 (Risk Parity) — 降低 MDD")
    print("=" * 70)

    print("\n[1] 因子可用性检查:")
    factors_avail, skipped = _select_available_factors(cache, CACHE_FACTORS)

    print("\n[2] 自算 STR ...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        close = ohlcv["close"]
        str_panel = _compute_str(close)
        if str_panel.empty or str_panel.notna().sum().sum() < 1000:
            print("  STR 数据量不足, 跳过")
            str_panel = None
            factors_str = list(factors_avail)
        else:
            print(
                f"  STR shape={str_panel.shape}, 有效值={str_panel.notna().sum().sum()}"
            )
            factors_str = [*list(factors_avail), STR_FACTOR]
    except Exception as e:
        print(f"  STR 计算失败: {e}")
        str_panel = None
        factors_str = list(factors_avail)

    # ── baseline: 等权 8 因子 ──
    print(f"\n  [baseline 因子] ({len(factors_avail)}): {factors_avail}")
    print(f"\n  [risk_parity 因子] ({len(factors_str)}): {factors_str}")

    print("\n[3] 加载数据 ...")
    factor_panels, ret_panel = cache.with_returns(factors_avail, START, END)
    if str_panel is not None and STR_FACTOR in factors_str:
        common_sym = str_panel.columns.intersection(ret_panel.columns)
        common_dates = str_panel.index.intersection(ret_panel.index)
        factor_panels[STR_FACTOR] = str_panel.loc[common_dates, common_sym]

    date_sets = [set(factor_panels[k].index) for k in factors_str]
    date_sets.append(set(ret_panel.index))
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        raise RuntimeError(f"数据不足: {len(common_dates)}d")
    print(f"  共 {len(common_dates)} 个交易日")

    ret_panel = ret_panel.loc[common_dates]
    for k in factors_str:
        factor_panels[k] = factor_panels[k].loc[common_dates]

    print("\n[4] 因子评估 (FactorEval):")
    factor_eval = _evaluate_factor_quality(
        eval_engine, factor_panels, ret_panel, factors_str
    )

    print("\n[5] 计算每日截面多空收益 (top30% - bottom30%) ...")
    ls_by_factor: dict[str, pd.Series] = {}
    for k in factors_str:
        ls = _daily_ls_return(factor_panels[k], ret_panel)
        ls_by_factor[k] = ls
    ls_df = pd.DataFrame({k: ls_by_factor[k] for k in factors_str})
    print(f"  ls_df shape = {ls_df.shape}")

    n = len(common_dates)
    reb_idx = list(range(TRAIN_DAYS, n, HOLD_DAYS))
    print(f"  滚动训练: {TRAIN_DAYS}d → 持有 {HOLD_DAYS}d ({len(reb_idx)} 次调仓)")

    baseline_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
    rp_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
    per_rebalance: list[dict] = []

    for i in reb_idx:
        d = common_dates[i]
        train_ls = ls_df.iloc[i - TRAIN_DAYS : i]

        # --- baseline: 等权 8 因子 ---
        n_base = len(factors_avail)
        w_ew = np.ones(n_base) / n_base
        baseline_w_hist.append(
            (d, {k: float(w_ew[j]) for j, k in enumerate(factors_avail)})
        )

        # --- risk parity: 8+STR ---
        n_rp = len(factors_str)
        cov = _shrink_cov(train_ls, factors_str)
        w_rp = _risk_parity_weights(cov)
        rp_w_hist.append((d, {k: float(w_rp[j]) for j, k in enumerate(factors_str)}))

        rp_check = _validate_risk_parity(cov, w_rp)
        per_rebalance.append(
            {
                "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                "w_baseline": {k: float(w_ew[j]) for j, k in enumerate(factors_avail)},
                "w_risk_parity": {k: float(w_rp[j]) for j, k in enumerate(factors_str)},
                "rp_sigma_p_daily": rp_check.get("sigma_p_daily", 0.0),
                "rp_rc_max_dev_pct": rp_check.get("rc_max_dev_pct", 0.0),
            }
        )

    def _combine_ls(
        ls_dict: dict[str, pd.Series],
        w_hist: Sequence[tuple[pd.Timestamp, dict[str, float]]],
        f_list: Sequence[str],
    ) -> pd.Series:
        sorted_w = sorted(w_hist, key=lambda x: x[0])
        all_dates = sorted(set.intersection(*[set(ls_dict[k].index) for k in f_list]))
        if not all_dates:
            return pd.Series(dtype=float)
        combo = pd.Series(0.0, index=all_dates, dtype=float)
        last_w: dict[str, float] = {}
        for d in all_dates:
            for rd, w_dict in sorted_w:
                if rd <= d:
                    last_w = w_dict
                else:
                    break
            if not last_w:
                continue
            val = 0.0
            for k in f_list:
                if k not in ls_dict or d not in ls_dict[k].index:
                    continue
                ls_val = ls_dict[k].loc[d]
                if np.isfinite(ls_val):
                    val += ls_val * last_w.get(k, 0.0)
            combo.loc[d] = val
        return combo

    print("  组合 baseline 每日多空收益 ...")
    base_pnl = _combine_ls(ls_by_factor, baseline_w_hist, factors_avail)
    print("  组合 risk_parity 每日多空收益 ...")
    rp_pnl = _combine_ls(ls_by_factor, rp_w_hist, factors_str)

    m_base = _metrics(base_pnl)
    m_rp = _metrics(rp_pnl)
    metrics = {"baseline": m_base, "risk_parity": m_rp}

    print("\n[6] 策略绩效:")
    print(
        f"{'策略':20s}  {'AnnRet':>8s}  {'Sharpe':>7s}  {'MDD':>8s}  {'Vol':>8s}  {'Calmar':>7s}"
    )
    print("-" * 65)
    for name, s in [("baseline (等权8因子)", m_base), ("risk_parity (8+STR)", m_rp)]:
        print(
            f"{name:20s}  {s['ann_ret'] * 100:>+7.2f}%  {s['sharpe']:>7.3f}  "
            f"{s['max_dd'] * 100:>7.2f}%  {s['vol'] * 100:>7.2f}%  {s['calmar']:>7.2f}"
        )

    dd_improved = m_rp["max_dd"] > m_base["max_dd"]
    print(
        f"\n  MDD 改善: baseline={m_base['max_dd'] * 100:.2f}% → rp={m_rp['max_dd'] * 100:.2f}%  "
        f"{'✓' if dd_improved else '✗'}"
    )

    content = {
        "strategy": metrics,
        "factor_eval": factor_eval,
        "params": {
            "factors_baseline": factors_avail,
            "factors_risk_parity": factors_str,
            "skipped": skipped,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "ls_top_pct": LS_TOP_PCT,
        },
        "per_rebalance": per_rebalance,
        "mdd_improvement": {
            "baseline_mdd": m_base["max_dd"],
            "risk_parity_mdd": m_rp["max_dd"],
            "delta_mdd": m_rp["max_dd"] - m_base["max_dd"],
            "improved": bool(dd_improved),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    ts = datetime.now(tz=timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    run_id = f"agent03_risk_parity_{ts}"
    run_dir = CACHE_DIR / "temp" / "research" / "fusion_agents" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(
        json.dumps(content, ensure_ascii=False, indent=2, default=str)
    )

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
        "command": "agent03_risk_parity",
        "params": {"start": START, "end": END, "factors": factors_str},
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )

    print(f"\n结果: {run_dir}")
    print(f"  result.json    {run_dir / 'result.json'}")
    print(f"  manifest.json  {run_dir / 'manifest.json'}")
    print(f"耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
