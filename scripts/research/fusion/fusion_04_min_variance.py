#!/usr/bin/env python3
"""fusion_04 最小方差融合 — 找到使组合波动率最小的因子权重.

思路:
   1. 因子:
      - corr_c10_amt20, corr_c10_only, bias_20, rsi_14
      - money_flow_20, amt_1m_3m, mom_1y, ma_20, str_salience
      - str_salience 在 cache 中无此因子 → 尝试从 close 计算, 失败则跳过
   2. 滚动训练: 前 6 个月 (~126 交易日) 算每个因子 top-50 多空组合的日收益
      → 训练期协方差矩阵 → 最小方差权重 (scipy.optimize.minimize)
   3. 下 1 个月用该权重 → 滚动
   4. 对比: baseline (等权) vs min_variance (最小方差)
   5. 优化目标: 最小化波动率, 降低回撤

最小方差权重定义:
   设 Σ 为 K×K 因子收益协方差矩阵, w 为 K×1 权重向量
   组合方差 σ_p² = wᵀΣw
   求解: minimize wᵀΣw   s.t. Σw_k = 1, w_k ≥ 0 (理论上无 sign 调整)
   训练期均收益 < 0 的因子按 sign 调整方向, 使所有因子在组合中指向正期望.

数据范围: 2024-01-01 → 2026-06-01
输出:
   data_cache/temp/research/fusion/fusion_04_min_variance_<ts>/
     ├── result.json    机器读
     ├── report.md      人读
     └── manifest.json  元数据

用法:
   uv run python3 scripts/research/fusion/fusion_04_min_variance.py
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

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CACHE_DIR

if TYPE_CHECKING:
    from collections.abc import Sequence

# ── 参数 ──────────────────────────────────────────────────────────────────────

CANDIDATE_FACTORS: list[str] = [
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "str_salience",
]

START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 126  # 训练窗口 ~6 个月交易日
HOLD_DAYS = 21  # 调仓周期 ~1 个月
TOP_N = 50  # top-50 等权持仓 (单因子组合内)
IC_MIN_STOCKS = 30
STR_SALIENCE_WINDOW = 5  # STR 计算窗口
STR_SALIENCE_DELTA = 1.0

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("fusion_04")


# ──────────────────────────────────────────────────────────────────
# 数据准备
# ──────────────────────────────────────────────────────────────────


def _select_available_factors(
    cache: FactorCache, candidates: list[str]
) -> tuple[list[str], list[str]]:
    """从候选因子中筛出 [START, END] 区间内可用的因子.

    返回 (kept, skipped). str_salience 在 cache 中无此因子 → 跳过, 后续由
    close 面板尝试构造.
    """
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


def _compute_str_salience(
    close: pd.DataFrame,
    window: int = STR_SALIENCE_WINDOW,
    delta: float = STR_SALIENCE_DELTA,
) -> pd.DataFrame:
    """从 close 面板计算 str_salience 因子.

    STR = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)   (i = latest `window` days)
    返回 date×symbol DataFrame.
    """
    ret = close.pct_change()
    dates = ret.index
    symbols = ret.columns
    out = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    arr = ret.values  # (T, N)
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
    """单因子 top-N 多空等权组合的日收益序列.

    每日: 按 factor 排序 → 做多 top_n, 做空 bottom_n → ret = mean(long) - mean(short)
    """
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
# 最小方差权重求解
# ──────────────────────────────────────────────────────────────────


def _min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """从协方差矩阵求最小方差权重.

    目标: minimize wᵀΣw  (组合方差)
         s.t. Σw_k = 1,  w_k ≥ 0

    解析解 (无约束): w* = Σ⁻¹·1 / (1ᵀΣ⁻¹1)
    这里用 SLSQP 解带非负约束的版本, 启动点为解析解 (会自动 clip 到 ≥ 0).
    """
    n = cov.shape[0]
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])

    # 加微小 jitter 保证正定性
    cov_reg = cov + np.eye(n) * 1e-10 * (
        np.trace(cov) / n if np.trace(cov) > 0 else 1e-8
    )
    diag = np.diag(cov_reg)
    if (diag <= 0).any():
        # 退化: 等权
        return np.ones(n) / n

    # 初始点: 解析解 (无约束最小方差) w* = Σ⁻¹·1 / (1ᵀΣ⁻¹1)
    try:
        inv_cov = np.linalg.inv(cov_reg)
        ones = np.ones(n)
        x0 = inv_cov @ ones
        s = ones @ x0
        if s > 0 and np.isfinite(s):
            x0 = x0 / s
            x0 = np.clip(x0, 1e-6, 1.0)
            x0 = x0 / x0.sum()
        else:
            x0 = np.ones(n) / n
    except np.linalg.LinAlgError:
        x0 = np.ones(n) / n

    def obj(w: np.ndarray) -> float:
        return float(w @ cov_reg @ w)

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * (cov_reg @ w)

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
        logger.warning("最小方差求解失败 (%s), 使用解析解", res.message)
        return x0
    w = res.x
    w = np.clip(w, 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.ones(n) / n


def _equal_weight(k: int) -> np.ndarray:
    return np.ones(k) / k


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


def _validate_min_variance(cov: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """检查解出的最小方差权重的实际组合波动率."""
    if len(w) == 0:
        return {}
    sigma_p = float(np.sqrt(w @ cov @ w))
    # 计算同等全(elem)条件下波动率做对比
    n = len(w)
    sigma_ew = (
        float(np.sqrt(np.ones(n) / n @ cov @ np.ones(n) / n)) if n > 0 else 0.0
    )
    return {
        "sigma_p_daily": sigma_p,
        "sigma_ew_daily": sigma_ew,
        "vol_reduction_pct": float(
            (sigma_ew - sigma_p) / sigma_ew if sigma_ew > 0 else 0.0
        ),
        "w_concentration": float(np.max(np.abs(w))),
    }


# ──────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────


def _compute_weights_for_window(
    train_ls: pd.DataFrame,
    factors: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """计算最小方差权重 + baseline 权重 + 记录信息."""
    n = len(factors)

    # 确保每个因子都有表观方差
    train_filled = train_ls.fillna(0.0)

    # 协方差矩阵
    cov = train_filled.cov().values
    mean_ret = np.array([train_ls[k].mean(skipna=True) for k in factors], dtype=float)
    mean_ret = np.nan_to_num(mean_ret, nan=0.0, posinf=0.0, neginf=0.0)
    sign_adj = np.where(mean_ret < 0, -1.0, 1.0)
    # 均收益过小 → 不调方向
    if abs(mean_ret).max() < 1e-10:
        sign_adj[:] = 1.0

    # 强正则化: 加对角 jitter + 收缩到等相关性目标, 保证正定
    diag_mean = np.mean(np.diag(cov)) if np.trace(cov) > 0 else 1e-8
    cov = cov + np.eye(n) * (diag_mean * 0.1)
    off_diag_mean = (np.sum(cov) - np.trace(cov)) / (n * (n - 1)) if n > 1 else 0.0
    target = np.eye(n) * diag_mean + (1 - np.eye(n)) * off_diag_mean
    shrinkage = 0.2
    cov = (1 - shrinkage) * cov + shrinkage * target
    cov = (cov + cov.T) / 2
    cov_pos = cov

    # 最小方差权重
    w_mv = _min_variance_weights(cov_pos)
    # 按 sign 调整方向 (训练期均收益 < 0 的因子取负)
    w_mv = w_mv * sign_adj
    s = np.abs(w_mv).sum()
    if s > 0:
        w_mv = w_mv / s

    # Baseline: 等权 + sign 调整
    w_ew = np.sign(sign_adj).astype(float) / n
    s_ew = np.abs(w_ew).sum()
    if s_ew > 0:
        w_ew = w_ew / s_ew

    mv_check = _validate_min_variance(cov_pos, np.abs(w_mv))
    return w_mv, w_ew, mean_ret, mv_check


def _build_strategies(
    cache: FactorCache, eval_engine: FactorEval, factors: list[str]
) -> dict:
    """构造两条策略 (baseline 等权 / min variance) 并回测."""
    _ = eval_engine  # 预留扩展
    print("  加载因子 + returns ...")
    factor_panels, ret_panel = cache.with_returns(factors, START, END)
    # 注入外部计算的 str_salience (若存在)
    if hasattr(cache, "_str_salience_panel") and "str_salience" in factors:
        factor_panels["str_salience"] = cache._str_salience_panel
    for k in factors:
        if k not in factor_panels or factor_panels[k] is None or factor_panels[k].empty:
            msg = f"因子 {k} 数据缺失"
            raise RuntimeError(msg)

    # 对齐日期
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

    # ── 逐日单因子多空收益 (用于训练协方差) ──
    print("  计算每个因子的多空组合日收益 (训练数据) ...")
    ls_by_factor: dict[str, pd.Series] = {}
    for k in factors:
        ls = _compute_factor_ls_return(factor_panels[k], ret_panel)
        ls_by_factor[k] = ls
    ls_df = pd.DataFrame({k: ls_by_factor[k] for k in factors})
    print(f"  ls_df shape = {ls_df.shape}")

    n = len(common_dates)
    reb_dates_idx = list(range(TRAIN_DAYS, n, HOLD_DAYS))

    # ── 每个调仓日算权重 ──
    print(
        f"  滚动训练: 训练 {TRAIN_DAYS}d → 持有 {HOLD_DAYS}d "
        f"(共 {len(reb_dates_idx)} 次调仓)"
    )
    baseline_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
    mv_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
    per_rebalance: list[dict] = []

    for i in reb_dates_idx:
        d = common_dates[i]
        train_ls = ls_df.iloc[i - TRAIN_DAYS : i]
        w_mv, w_ew, mean_ret, mv_check = _compute_weights_for_window(train_ls, factors)

        baseline_w_hist.append((d, {k: float(w_ew[j]) for j, k in enumerate(factors)}))
        mv_w_hist.append((d, {k: float(w_mv[j]) for j, k in enumerate(factors)}))

        per_rebalance.append(
            {
                "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                "w_baseline": {k: float(w_ew[j]) for j, k in enumerate(factors)},
                "w_min_variance": {k: float(w_mv[j]) for j, k in enumerate(factors)},
                "mv_sigma_p_daily": mv_check.get("sigma_p_daily", 0.0),
                "mv_sigma_ew_daily": mv_check.get("sigma_ew_daily", 0.0),
                "mv_vol_reduction_pct": mv_check.get("vol_reduction_pct", 0.0),
                "mv_w_concentration": mv_check.get("w_concentration", 0.0),
                "factor_mean_ret": {
                    k: float(mean_ret[j]) for j, k in enumerate(factors)
                },
            }
        )

    # ── 按 LS 收益线性组合回测 ──
    print("  组合每日多空收益 (baseline) ...")
    base_pnl = _combine_ls_daily(ls_by_factor, baseline_w_hist, factors)
    print("  组合每日多空收益 (min variance) ...")
    mv_pnl = _combine_ls_daily(ls_by_factor, mv_w_hist, factors)

    return {
        "baseline": base_pnl,
        "min_variance": mv_pnl,
        "weights_history": {
            "baseline": baseline_w_hist,
            "min_variance": mv_w_hist,
        },
        "per_rebalance": per_rebalance,
    }


# ──────────────────────────────────────────────────────────────────
# 输出
# ──────────────────────────────────────────────────────────────────


def _write_run_dir(content: dict, report_md: str) -> str:
    ts = datetime.now(tz=timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    run_id = f"fusion_04_min_variance_{ts}"
    run_dir = CACHE_DIR / "temp" / "research" / "fusion" / run_id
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
        "command": "fusion_04_min_variance",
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
    elapsed_sec: float,
) -> str:
    lines: list[str] = []
    lines.append("# Fusion 04 — 最小方差融合 vs 等权 Baseline\n")
    lines.append(f"数据范围: {START} → {END}\n")
    lines.append(
        f"训练窗口: {TRAIN_DAYS}d (~6 个月)  |  "
        f"调仓周期: {HOLD_DAYS}d  |  持仓: top-{TOP_N} 等权\n"
    )
    lines.append(f"使用因子 ({len(factors)}): {', '.join(factors)}\n")
    if skipped:
        lines.append(f"跳过因子: {', '.join(skipped)} (cache 中无数据)\n")

    lines.append("## 1. 策略绩效对比\n")
    rows = []
    for name, key in [
        ("baseline (等权)", "baseline"),
        ("min_variance (最小方差)", "min_variance"),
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
    mv_m = metrics["min_variance"]
    lines.append("## 2. 最小方差 vs Baseline — 优化目标对比\n")
    lines.append(
        f"- Δ波动率: {base_m['vol'] * 100:.2f}% → "
        f"{mv_m['vol'] * 100:.2f}%  "
        f"({(mv_m['vol'] - base_m['vol']) * 100:+.2f}%, "
        f"{'降低' if mv_m['vol'] < base_m['vol'] else '升高'})\n"
    )
    lines.append(
        f"- ΔMDD:    base={base_m['max_dd'] * 100:.2f}%  →  "
        f"mv={mv_m['max_dd'] * 100:.2f}%  "
        f"({'改善(回撤变浅)' if mv_m['max_dd'] > base_m['max_dd'] else '恶化(回撤加深)'})\n"
    )
    lines.append(
        f"- ΔSharpe: {base_m['sharpe']:.3f} → {mv_m['sharpe']:.3f}  "
        f"({mv_m['sharpe'] - base_m['sharpe']:+.3f})\n"
    )
    lines.append(
        f"- ΔCalmar: {base_m['calmar']:.2f} → {mv_m['calmar']:.2f}  "
        f"({mv_m['calmar'] - base_m['calmar']:+.2f})\n"
    )
    lines.append(
        f"**优化目标** (最小化波动率, 降低回撤): "
        f"{'达成' if (mv_m['vol'] < base_m['vol'] and mv_m['max_dd'] > base_m['max_dd']) else '部分达成 / 未达成'}\n"
    )

    lines.append("## 3. 最小方差权重质量 (取最后一次调仓日)\n")
    if per_rebalance:
        last = per_rebalance[-1]
        mv_w = last["w_min_variance"]
        rows2 = [
            {
                "因子": k,
                "w_baseline": f"{last['w_baseline'].get(k, 0) * 100:+.2f}%",
                "w_min_variance": f"{mv_w.get(k, 0) * 100:+.2f}%",
                "训练期均收益": f"{last['factor_mean_ret'].get(k, 0) * 100:+.3f}%",
            }
            for k in factors
        ]
        df2 = pd.DataFrame(rows2)
        lines.append("```")
        lines.append(df2.to_markdown(index=False))
        lines.append("```\n")
        lines.append(
            f"组合日波动率 σ_p = {last['mv_sigma_p_daily'] * 100:.4f}%  "
            f"(等权 σ_ew = {last['mv_sigma_ew_daily'] * 100:.4f}%)\n"
        )
        lines.append(
            f"训练期波动率降低 = {last['mv_vol_reduction_pct'] * 100:.2f}%  "
            f"(< 0 表示优化失败或因子相关性为负导致)\n"
        )
        lines.append(f"最大单因子权重 = {last['mv_w_concentration'] * 100:.2f}%\n")

    lines.append("## 4. 调仓历史摘要\n")
    rows3 = []
    for r in per_rebalance:
        w_mv = r["w_min_variance"]
        max_w = max(abs(v) for v in w_mv.values()) if w_mv else 0
        rows3.append(
            {
                "调仓日": r["date"],
                "σ_p(日)": f"{r['mv_sigma_p_daily'] * 100:.4f}%",
                "σ_ew(日)": f"{r['mv_sigma_ew_daily'] * 100:.4f}%",
                "波动率降低": f"{r['mv_vol_reduction_pct'] * 100:+.2f}%",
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
    print("fusion_04 最小方差融合 (Min Variance) vs 等权 Baseline")
    print("=" * 70)

    print("\n[1] 因子可用性检查:")
    factors, skipped = _select_available_factors(cache, CANDIDATE_FACTORS)

    # 尝试从 close 面板计算 str_salience
    if "str_salience" in skipped:
        print("\n  [extras] 尝试从 close 面板计算 str_salience ...")
        try:
            ohlcv = cache.load_market_panel(START, END)
            if "close" in ohlcv and not ohlcv["close"].empty:
                str_sal = _compute_str_salience(ohlcv["close"])
                if not str_sal.empty and str_sal.notna().sum().sum() > 1000:
                    factors.append("str_salience")
                    if "str_salience" in skipped:
                        skipped.remove("str_salience")
                    print("  str_salience 计算成功, 已加入候选")
                    cache._str_salience_panel = str_sal
                else:
                    print("  str_salience 计算后数据量不足, 跳过")
            else:
                print("  close 面板不可用, 跳过 str_salience")
        except Exception as e:
            print(f"  str_salience 计算失败: {e}")

    print(f"\n  最终使用 {len(factors)} 个因子: {factors}")
    print(f"  跳过: {skipped}")

    print("\n[2] 构造策略 + 回测 ...")
    out = _build_strategies(cache, eval_engine, factors)
    base_pnl = out["baseline"]
    mv_pnl = out["min_variance"]

    m_base = _metrics(base_pnl)
    m_mv = _metrics(mv_pnl)
    metrics = {"baseline": m_base, "min_variance": m_mv}

    print("\n[3] 策略绩效:")
    for name, s in metrics.items():
        print(
            f"  {name:24s}  ann_ret={s.get('ann_ret', 0) * 100:+.2f}%  "
            f"vol={s.get('vol', 0) * 100:.2f}%  "
            f"sharpe={s.get('sharpe', 0):.3f}  "
            f"max_dd={s.get('max_dd', 0) * 100:.2f}%  "
            f"calmar={s.get('calmar', 0):.2f}  "
            f"win={s.get('monthly_win', 0) * 100:.1f}%"
        )

    report_md = _render_report(
        factors,
        skipped,
        metrics,
        out["per_rebalance"],
        time.time() - t0,
    )
    print("\n" + report_md)

    content = {
        "strategy": metrics,
        "params": {
            "factors": factors,
            "skipped": skipped,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_n": TOP_N,
            "method": "scipy.optimize.minimize SLSQP - min variance "
            "(minimize wᵀΣw, sign-adjusted by training mean)",
        },
        "per_rebalance": out["per_rebalance"],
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
