#!/usr/bin/env python3
"""f03 风险平价融合 — 每个因子对组合的风险贡献相等.

思路:
  1. 因子 (9 = 8 cache + STR 自算):
     - corr_c10_amt20, corr_c10_only, bias_20, rsi_14
     - money_flow_20, amt_1m_3m, mom_1y, ma_20
     - str_salience (cache 中虽存在, 这里按用户要求演示从 close 自算 STR)
  2. 用 FactorEval 评估每个因子的 IC/IR
  3. 滚动训练 (60d):
     - 算每个因子 top-N 多空日收益序列
     - sklearn.covariance.LedoitWolf 算收缩协方差矩阵
     - scipy.optimize.minimize SLSQP 求风险平价权重
       约束: Σw=1, w_i≥0
       目标: min Σ_i (RC_i - RC_avg)², RC_i = w_i(Σw)_i / sqrt(w'Σw)
  4. 持有 21 天 (约 1 月), 每月调仓
  5. 对比 baseline 等权 vs 风险平价
  6. 输出表 + result.json + report.md + manifest.json

数据范围: 2024-01-01 → 2026-06-01

用法:
    uv run python3 scripts/research/fusion_agents/f03_risk_parity.py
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

# ── 参数 ──────────────────────────────────────────────────────────────────────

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
# STR 自算 (Short-Term ReversalSalience, 5d 异号加权)
STR_FACTOR = "str_salience_self"

START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60  # 训练窗口 60 个交易日
HOLD_DAYS = 21  # 调仓周期 ~1 个月
TOP_N = 50  # 单因子 top-50 等权持仓

STR_WINDOW = 5
STR_DELTA = 1.0
IC_MIN_STOCKS = 30

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("f03_risk_parity")


# ──────────────────────────────────────────────────────────────────
# 数据准备
# ──────────────────────────────────────────────────────────────────


def _select_available_factors(
    cache: FactorCache, candidates: list[str]
) -> tuple[list[str], list[str]]:
    """从候选因子中筛出 [START, END] 区间内可用的因子."""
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
        msg = (
            f"候选因子 {candidates} 在 {START}~{END} 全部不可用, "
            f"请先 `analysis-v2 factor pool` 算因子后重试."
        )
        raise RuntimeError(msg)
    return keep, skip


def _compute_str(
    close: pd.DataFrame,
    window: int = STR_WINDOW,
    delta: float = STR_DELTA,
) -> pd.DataFrame:
    """STR = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)   (i = latest `window` days)."""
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


def _compute_factor_ls_return(
    factor: pd.DataFrame, returns: pd.DataFrame, top_n: int = TOP_N
) -> pd.Series:
    """单因子 top-N 多空等权组合的日收益序列."""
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
        if mask.sum() < 2 * top_n:
            continue
        order = np.argsort(f_t[mask])
        idx_all = np.where(mask)[0]
        long_idx = idx_all[order[-top_n:]]
        short_idx = idx_all[order[:top_n]]
        out[i] = float(r_t[long_idx].mean() - r_t[short_idx].mean())
    return pd.Series(out, index=common_dates, name="ls_return")


# ──────────────────────────────────────────────────────────────────
# 风险平价权重求解
# ──────────────────────────────────────────────────────────────────


def _risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    """从协方差矩阵求风险平价权重 (SLSQP).

    目标: min Σ_i (RC_i - RC_avg)²
         RC_i = w_i * (Σw)_i / sqrt(w'Σw)
    约束: Σw = 1, w_i ≥ 0
    """
    n = cov.shape[0]
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])

    # 加 jitter 保证正定
    cov_reg = cov + np.eye(n) * 1e-10 * (
        np.trace(cov) / n if np.trace(cov) > 0 else 1e-8
    )
    diag = np.diag(cov_reg)
    if (diag <= 0).any():
        return np.ones(n) / n

    # 初始点: 1/sqrt(diag) 归一 (经典 RC 启发式)
    x0 = 1.0 / np.sqrt(diag)
    x0 = x0 / x0.sum()

    def obj(w: np.ndarray) -> float:
        sw = cov_reg @ w
        sigma_p = float(np.sqrt(max(w @ sw, 1e-12)))
        rc = w * sw / sigma_p
        target = rc.mean()
        return float(((rc - target) ** 2).sum())

    def grad(w: np.ndarray) -> np.ndarray:
        sw = cov_reg @ w
        sigma_p_sq = float(max(w @ sw, 1e-12))
        sigma_p = np.sqrt(sigma_p_sq)
        rc = w * sw / sigma_p
        rbar = rc.mean()
        diff = rc - rbar
        # d RC_i / d w_j = (Σw)_i / σ_p + w_i(Σ_ij)/σ_p - w_i(Σw)_i / σ_p^3 * (Σw)_j
        # 简化数值偏导或用近似梯度
        drc_dw = (sw[:, None] + cov_reg * w[:, None]) / sigma_p - (
            w[:, None] * sw[:, None]
        ) / sigma_p**3 * sw[None, :]
        # Σ_i (diff_i * drc_dw_i,j) 的 2 倍
        return 2.0 * (drc_dw @ diff)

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
    w = res.x
    w = np.clip(w, 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.ones(n) / n


def _shrink_cov(train_ls: pd.DataFrame, factors: list[str]) -> np.ndarray:
    """LedoitWolf 收缩协方差估计."""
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
    # 确保对角正定
    cov = (cov + cov.T) / 2
    diag = np.diag(cov)
    if (diag <= 0).any():
        diag_mean = float(np.mean(np.abs(diag))) or 1e-8
        cov = cov + np.eye(len(factors)) * diag_mean * 0.01
    return cov


# ──────────────────────────────────────────────────────────────────
# 融合因子 + 回测
# ──────────────────────────────────────────────────────────────────


def _combine_ls_daily(
    ls_by_factor: dict[str, pd.Series],
    weights_history: Sequence[tuple[pd.Timestamp, dict[str, float]]],
    factors: Sequence[str],
) -> pd.Series:
    """按调仓日权重线性组合各因子的每日多空收益."""
    sorted_w = sorted(weights_history, key=lambda x: x[0])
    all_dates = sorted(
        set.intersection(
            *[set(ls_by_factor[k].index) for k in factors],
        )
    )
    if not all_dates:
        return pd.Series(dtype=float)

    combo = pd.Series(0.0, index=all_dates, dtype=float)
    last_w: dict[str, float] = {}

    for d in all_dates:
        for rd, w_dict in sorted_w:
            if rd == d:
                last_w = w_dict
                break
            if rd > d:
                break
        if not last_w:
            continue
        val = 0.0
        for k in factors:
            if k not in ls_by_factor or d not in ls_by_factor[k].index:
                continue
            ls_val = ls_by_factor[k].loc[d]
            if np.isfinite(ls_val):
                val += ls_val * last_w.get(k, 0.0)
        combo.loc[d] = val
    return combo


# ──────────────────────────────────────────────────────────────────
# 指标
# ──────────────────────────────────────────────────────────────────


def _metrics(daily_ret: pd.Series) -> dict[str, float]:
    if daily_ret.empty:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "monthly_win": 0.0,
            "n_days": 0,
            "n_months": 0,
            "vol": 0.0,
        }
    rets = daily_ret.dropna()
    n = len(rets)
    if n == 0:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "monthly_win": 0.0,
            "n_days": 0,
            "n_months": 0,
            "vol": 0.0,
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
        "monthly_win": monthly_win,
        "n_days": int(n),
        "n_months": len(monthly),
        "vol": vol,
    }


def _validate_risk_parity(cov: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """检查风险平价权重的实际风险贡献偏差."""
    if len(w) == 0:
        return {}
    sigma_p = float(np.sqrt(w @ cov @ w))
    mrc = cov @ w / sigma_p if sigma_p > 0 else np.zeros_like(w)
    rc = w * mrc
    target = rc.mean()
    rc_dev = float(np.abs(rc - target).max() / (target if target > 0 else 1.0))
    return {
        "sigma_p_daily": sigma_p,
        "rc_max_dev_pct": rc_dev,
        "rc_values": [float(v) for v in rc],
    }


def _evaluate_factor_quality(
    eval_engine: FactorEval,
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    factors: list[str],
) -> dict[str, dict]:
    """用 FactorEval 算每个因子的 IC/IR/quality."""
    out = {}
    print("  FactorEval 评估各因子 IC/质量:")
    for k in factors:
        f = factor_panels[k]
        try:
            ic = eval_engine.ic(f, returns, min_dates=IC_MIN_STOCKS)
            summary = (
                eval_engine.ic_summary(ic) if hasattr(eval_engine, "ic_summary") else {}
            )
            quality = eval_engine.quality(f) if hasattr(eval_engine, "quality") else {}
            out[k] = {
                "mean_ic": float(
                    summary.get(
                        "mean_ic",
                        float(np.nanmean(ic)) if isinstance(ic, pd.Series) else 0.0,
                    )
                ),
                "ir": float(summary.get("ir", 0.0)),
                "t_stat": float(summary.get("t_stat", 0.0)),
                "p_value": float(summary.get("p_value", 0.0)),
                "coverage": float(quality.get("coverage", 0.0)),
                "nan_ratio": float(quality.get("nan_ratio", 0.0)),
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
                "nan_ratio": 0.0,
            }
    return out


# ──────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────


def _compute_weights_for_window(
    train_ls: pd.DataFrame,
    factors: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """计算风险平价权重 + baseline 等权 + 记录信息.

    返回: (w_rp, w_base, mean_ret, rp_check)
    """
    n = len(factors)
    cov = _shrink_cov(train_ls, factors)
    mean_ret = np.array([train_ls[k].mean(skipna=True) for k in factors], dtype=float)
    mean_ret = np.nan_to_num(mean_ret, nan=0.0, posinf=0.0, neginf=0.0)
    sign_adj = np.where(mean_ret < 0, -1.0, 1.0)
    if abs(mean_ret).max() < 1e-10:
        sign_adj[:] = 1.0

    # 风险平价求解 (在 |Σ| 上求非负权重)
    w_rp = _risk_parity_weights(cov)
    # 因子方向修正: 训练期均收益为负 → 翻转符号 (做空该因子)
    w_rp_signed = w_rp * sign_adj
    s = np.abs(w_rp_signed).sum()
    if s > 0:
        w_rp_signed = w_rp_signed / s

    # baseline: 符号修正后的等权
    w_ew = np.sign(sign_adj).astype(float) / n
    s_ew = np.abs(w_ew).sum()
    if s_ew > 0:
        w_ew = w_ew / s_ew

    rp_check = _validate_risk_parity(cov, w_rp)  # 验证用非负权重
    return w_rp_signed, w_ew, mean_ret, rp_check


def _build_strategies(
    cache: FactorCache,
    eval_engine: FactorEval,
    factors: list[str],
    str_panel: pd.DataFrame | None,
) -> dict:
    """构造两条策略 (baseline 等权 / risk parity) 并回测."""
    cache_factors = [k for k in factors if k != STR_FACTOR]
    print(f"  加载 cache 因子 ({len(cache_factors)}) + returns ...")
    factor_panels, ret_panel = cache.with_returns(cache_factors, START, END)
    if str_panel is not None and STR_FACTOR in factors:
        # 对齐到 ret_panel
        common_sym = str_panel.columns.intersection(ret_panel.columns)
        common_dates = str_panel.index.intersection(ret_panel.index)
        factor_panels[STR_FACTOR] = str_panel.loc[common_dates, common_sym]

    for k in factors:
        if k not in factor_panels or factor_panels[k] is None or factor_panels[k].empty:
            msg = f"因子 {k} 数据缺失"
            raise RuntimeError(msg)

    # 对齐所有面板的日期
    date_sets = [set(factor_panels[k].index) for k in factors]
    date_sets.append(set(ret_panel.index))
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        msg = f"数据不足: {len(common_dates)}d (需要 ≥ {TRAIN_DAYS + HOLD_DAYS}d)"
        raise RuntimeError(msg)
    print(f"  共 {len(common_dates)} 个交易日")

    ret_panel = ret_panel.loc[common_dates]
    for k in factors:
        factor_panels[k] = factor_panels[k].loc[common_dates]

    # ── FactorEval 评估 ──
    factor_eval_results = _evaluate_factor_quality(
        eval_engine, factor_panels, ret_panel, factors
    )

    # ── 逐日单因子多空收益 (训练协方差) ──
    print("  计算每个因子的多空组合日收益 (训练数据) ...")
    ls_by_factor: dict[str, pd.Series] = {}
    for k in factors:
        ls = _compute_factor_ls_return(factor_panels[k], ret_panel)
        ls_by_factor[k] = ls
    ls_df = pd.DataFrame({k: ls_by_factor[k] for k in factors})
    print(f"  ls_df shape = {ls_df.shape}")

    n = len(common_dates)
    reb_dates_idx = list(range(TRAIN_DAYS, n, HOLD_DAYS))

    print(
        f"  滚动训练: 训练 {TRAIN_DAYS}d → 持有 {HOLD_DAYS}d "
        f"(共 {len(reb_dates_idx)} 次调仓)"
    )
    baseline_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
    rp_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
    per_rebalance: list[dict] = []

    for i in reb_dates_idx:
        d = common_dates[i]
        train_ls = ls_df.iloc[i - TRAIN_DAYS : i]
        w_rp, w_ew, mean_ret, rp_check = _compute_weights_for_window(train_ls, factors)

        baseline_w_hist.append((d, {k: float(w_ew[j]) for j, k in enumerate(factors)}))
        rp_w_hist.append((d, {k: float(w_rp[j]) for j, k in enumerate(factors)}))

        per_rebalance.append(
            {
                "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                "w_baseline": {k: float(w_ew[j]) for j, k in enumerate(factors)},
                "w_risk_parity": {k: float(w_rp[j]) for j, k in enumerate(factors)},
                "rp_sigma_p_daily": rp_check.get("sigma_p_daily", 0.0),
                "rp_rc_max_dev_pct": rp_check.get("rc_max_dev_pct", 0.0),
                "factor_mean_ret": {
                    k: float(mean_ret[j]) for j, k in enumerate(factors)
                },
            }
        )

    print("  组合每日多空收益 (baseline) ...")
    base_pnl = _combine_ls_daily(ls_by_factor, baseline_w_hist, factors)
    print("  组合每日多空收益 (risk parity) ...")
    rp_pnl = _combine_ls_daily(ls_by_factor, rp_w_hist, factors)

    return {
        "baseline": base_pnl,
        "risk_parity": rp_pnl,
        "weights_history": {
            "baseline": baseline_w_hist,
            "risk_parity": rp_w_hist,
        },
        "per_rebalance": per_rebalance,
        "factor_eval": factor_eval_results,
    }


# ──────────────────────────────────────────────────────────────────
# 输出
# ──────────────────────────────────────────────────────────────────


def _write_run_dir(content: dict, report_md: str) -> str:
    ts = datetime.now(tz=timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    run_id = f"f03_risk_parity_{ts}"
    run_dir = CACHE_DIR / "temp" / "research" / "fusion_agents" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(
        json.dumps(content, ensure_ascii=False, indent=2, default=str)
    )
    (run_dir / "report.md").write_text(report_md)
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
        "command": "f03_risk_parity",
        "params": {"start": START, "end": END, "factors": content["params"]["factors"]},
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    return str(run_dir)


def _render_report(
    factors: list[str],
    skipped: list[str],
    metrics: dict,
    per_rebalance: list[dict],
    factor_eval: dict,
    elapsed_sec: float,
) -> str:
    lines: list[str] = []
    lines.append("# f03 风险平价融合 — Risk Parity vs 等权 Baseline\n")
    lines.append(f"数据范围: {START} → {END}\n")
    lines.append(
        f"训练窗口: {TRAIN_DAYS}d  |  调仓周期: {HOLD_DAYS}d  |  "
        f"持仓: top-{TOP_N} 等权\n"
    )
    lines.append("协方差估计: sklearn LedoitWolf 收缩  |  优化器: scipy SLSQP\n")
    lines.append(f"使用因子 ({len(factors)}): {', '.join(factors)}\n")
    if skipped:
        lines.append(f"跳过因子: {', '.join(skipped)} (cache 中无数据)\n")

    lines.append("## 1. 因子 IC 评估 (FactorEval)\n")
    rows_ic = []
    for k in factors:
        ic = factor_eval.get(k, {})
        rows_ic.append(
            {
                "因子": k,
                "Mean IC": f"{ic.get('mean_ic', 0):+.4f}",
                "IR": f"{ic.get('ir', 0):+.3f}",
                "t-stat": f"{ic.get('t_stat', 0):+.2f}",
                "p-value": f"{ic.get('p_value', 0):.3f}",
                "覆盖率": f"{ic.get('coverage', 0):.2%}",
            }
        )
    df_ic = pd.DataFrame(rows_ic)
    lines.append("```")
    lines.append(df_ic.to_markdown(index=False))
    lines.append("```\n")

    lines.append("## 2. 策略绩效对比\n")
    rows = []
    for name, key in [
        ("baseline (等权)", "baseline"),
        ("risk_parity (风险平价)", "risk_parity"),
    ]:
        s = metrics[key]
        rows.append(
            {
                "策略": name,
                "年化收益": f"{s.get('ann_ret', 0) * 100:+.2f}%",
                "年化波动": f"{s.get('vol', 0) * 100:.2f}%",
                "夏普比": f"{s.get('sharpe', 0):.3f}",
                "最大回撤": f"{s.get('max_dd', 0) * 100:.2f}%",
                "Calmar": f"{s.get('calmar', 0):.2f}",
                "月胜率": f"{s.get('monthly_win', 0) * 100:.1f}%",
                "天数": s.get("n_days", 0),
            }
        )
    df = pd.DataFrame(rows)
    lines.append("```")
    lines.append(df.to_markdown(index=False))
    lines.append("```\n")

    base_m = metrics["baseline"]
    rp_m = metrics["risk_parity"]
    lines.append("## 3. 风险平价 vs Baseline — 优化目标对比\n")
    dd_improved = rp_m["max_dd"] > base_m["max_dd"]  # MDD 负, 大=浅
    lines.append(
        f"- Baseline MDD: {base_m['max_dd'] * 100:.2f}%  →  "
        f"Risk Parity MDD: {rp_m['max_dd'] * 100:.2f}%\n"
    )
    lines.append(
        f"- ΔMDD:    {(rp_m['max_dd'] - base_m['max_dd']) * 100:+.2f}%  "
        f"({'改善' if dd_improved else '恶化'} "
        f"(MDD 为负, 增大表示回撤变浅 = 改善))\n"
    )
    lines.append(
        f"- ΔSharpe: {rp_m['sharpe'] - base_m['sharpe']:+.3f}  "
        f"({base_m['sharpe']:.3f} → {rp_m['sharpe']:.3f})\n"
    )
    lines.append(
        f"- ΔCalmar: {rp_m['calmar'] - base_m['calmar']:+.2f}  "
        f"({base_m['calmar']:.2f} → {rp_m['calmar']:.2f})\n"
    )
    lines.append(
        f"**是否成功降低 MDD (vs baseline)**: "
        f"{'YES (回撤变浅)' if dd_improved else 'NO (回撤未改善)'}\n"
    )

    lines.append("## 4. 风险平价权重质量 (取最后一次调仓日)\n")
    if per_rebalance:
        last = per_rebalance[-1]
        rp_w = last["w_risk_parity"]
        rows2 = [
            {
                "因子": k,
                "w_baseline": f"{last['w_baseline'].get(k, 0) * 100:+.2f}%",
                "w_risk_parity": f"{rp_w.get(k, 0) * 100:+.2f}%",
                "训练期均收益": f"{last['factor_mean_ret'].get(k, 0) * 100:+.3f}%",
            }
            for k in factors
        ]
        df2 = pd.DataFrame(rows2)
        lines.append("```")
        lines.append(df2.to_markdown(index=False))
        lines.append("```\n")
        lines.append(f"组合日波动率 σ_p = {last['rp_sigma_p_daily'] * 100:.4f}%\n")
        lines.append(
            f"风险贡献最大偏差 = {last['rp_rc_max_dev_pct'] * 100:.2f}% "
            f"(理论 0%, 风险平价核心指标)\n"
        )

    lines.append("## 5. 调仓历史摘要\n")
    rows3 = []
    for r in per_rebalance:
        w_rp = r["w_risk_parity"]
        max_w = max(abs(v) for v in w_rp.values()) if w_rp else 0
        rows3.append(
            {
                "调仓日": r["date"],
                "σ_p(日)": f"{r['rp_sigma_p_daily'] * 100:.4f}%",
                "RC_max_dev": f"{r['rp_rc_max_dev_pct'] * 100:.2f}%",
                "最大单因子权重": f"{max_w * 100:.2f}%",
            }
        )
    df3 = pd.DataFrame(rows3)
    lines.append("```")
    lines.append(df3.to_markdown(index=False))
    lines.append("```\n")
    lines.append(f"耗时: {elapsed_sec:.1f}s\n")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    cache = FactorCache()
    eval_engine = FactorEval()

    print("=" * 70)
    print("f03 风险平价融合 (Risk Parity) vs 等权 Baseline")
    print("=" * 70)

    print("\n[1] 因子可用性检查 (8 个 cache 因子):")
    factors_cache, skipped = _select_available_factors(cache, CACHE_FACTORS)

    print("\n[2] 自算 STR (Short-Term Reversal Salience, 5d) ...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" not in ohlcv or ohlcv["close"].empty:
            msg = "close 面板不可用, 无法计算 STR"
            raise RuntimeError(msg)
        str_panel = _compute_str(ohlcv["close"], STR_WINDOW, STR_DELTA)
        if str_panel.empty or str_panel.notna().sum().sum() < 1000:
            print("  STR 计算后数据量不足, 跳过")
            factors = list(factors_cache)
            str_panel = None
        else:
            print(
                f"  STR 计算成功 shape={str_panel.shape}, "
                f"有效值={str_panel.notna().sum().sum()}"
            )
            factors = [*list(factors_cache), STR_FACTOR]
    except Exception as e:
        print(f"  STR 计算失败: {e}")
        factors = list(factors_cache)
        str_panel = None

    print(f"\n  最终使用 {len(factors)} 个因子: {factors}")

    print("\n[3] 构造策略 + 回测 ...")
    out = _build_strategies(cache, eval_engine, factors, str_panel)
    base_pnl = out["baseline"]
    rp_pnl = out["risk_parity"]

    m_base = _metrics(base_pnl)
    m_rp = _metrics(rp_pnl)
    metrics = {"baseline": m_base, "risk_parity": m_rp}

    print("\n[4] 策略绩效:")
    for name, s in metrics.items():
        print(
            f"  {name:18s}  ann_ret={s.get('ann_ret', 0) * 100:+.2f}%  "
            f"sharpe={s.get('sharpe', 0):.3f}  "
            f"max_dd={s.get('max_dd', 0) * 100:.2f}%  "
            f"calmar={s.get('calmar', 0):.2f}  "
            f"win={s.get('monthly_win', 0) * 100:.1f}%"
        )

    dd_improved = m_rp["max_dd"] > m_base["max_dd"]
    print(
        f"\n  风险平价是否成功降低 MDD (vs baseline): "
        f"{'YES' if dd_improved else 'NO'}  "
        f"(base={m_base['max_dd'] * 100:.2f}% → rp={m_rp['max_dd'] * 100:.2f}%)"
    )

    report_md = _render_report(
        factors,
        skipped,
        metrics,
        out["per_rebalance"],
        out.get("factor_eval", {}),
        time.time() - t0,
    )
    print("\n" + report_md)

    content = {
        "strategy": metrics,
        "factor_eval": out.get("factor_eval", {}),
        "params": {
            "factors": factors,
            "skipped": skipped,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_n": TOP_N,
            "str_window": STR_WINDOW,
            "str_delta": STR_DELTA,
            "cov_method": "sklearn.covariance.LedoitWolf",
            "optimizer": "scipy.optimize.minimize SLSQP",
            "objective": "min Σ_i (RC_i - RC_avg)², RC_i = w_i(Σw)_i/√(w'Σw)",
            "constraints": "Σw=1, w_i≥0",
        },
        "per_rebalance": out["per_rebalance"],
        "mdd_improvement": {
            "baseline_mdd": m_base["max_dd"],
            "risk_parity_mdd": m_rp["max_dd"],
            "delta_mdd": m_rp["max_dd"] - m_base["max_dd"],
            "improved": bool(dd_improved),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    run_dir = _write_run_dir(content, report_md)
    print(f"\n结果已写入: {run_dir}")
    print(f"  - result.json    {run_dir}/result.json")
    print(f"  - report.md      {run_dir}/report.md")
    print(f"  - manifest.json  {run_dir}/manifest.json")
    print(f"耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
