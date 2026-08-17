#!/usr/bin/env python3
"""f04 — 最大 Sharpe 融合 (滚动 60d 训练, 月频调仓).

目标:
    直接最大化组合 Sharpe: 用过去 60d 的 Long-Short 日收益估计 μ 和 Σ,
    scipy.optimize.minimize 求解 max (w'μ)/sqrt(w'Σw).

策略对比:
    1. baseline: 等权 (9 因子)
    2. max_sharpe: 最大化 Sharpe (Ledoit-Wolf 收缩协方差)
    3. risk_parity: 等风险贡献 (简化: 逆方差)

约束: Σw=1, w_i ≥ 0, w_i ≤ 0.4
训练: 滚动 60 天, 持有 21 天 (月频)

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/f04_max_sharpe.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from scipy.optimize import minimize

from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("f04_max_sharpe")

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
TRAIN_DAYS = 60
HOLD_DAYS = 21
TOP_PCT = 0.3
MIN_STOCKS = 30
MAX_W = 0.4
STR_WINDOW = 5
STR_DELTA = 1.0


# ── 数据结构 ───────────────────────────────────────────────────────────────────


class LSReturns:
    """按因子存储每日 Long-Short 日收益 (%, top_pct - bottom_pct)."""

    def __init__(
        self,
        factors: dict[str, pd.DataFrame],
        returns: pd.DataFrame,
        top_pct: float = TOP_PCT,
        min_stocks: int = MIN_STOCKS,
    ):
        self.data: dict[str, pd.Series] = {}
        for name, panel in factors.items():
            self.data[name] = _ls_daily_returns(panel, returns, top_pct, min_stocks)

    def estimate(
        self, train_dates: list, names: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回 (μ, Σ) 基于 train_dates 时段的数据."""
        rows: dict[str, pd.Series] = {}
        all_idx: set = None
        for name in names:
            s = self.data[name].reindex(train_dates).dropna()
            if len(s) < 5:
                continue
            rows[name] = s
            if all_idx is None:
                all_idx = set(s.index)
            else:
                all_idx &= set(s.index)
        if all_idx is None or len(all_idx) < 5:
            T = len(train_dates)
            return np.zeros(len(names)), np.eye(len(names)) * 1e-4

        common_idx = sorted(all_idx)
        arr_list = [rows[n].loc[common_idx].values for n in names if n in rows]
        arr = np.column_stack(arr_list)
        mu = arr.mean(axis=0)
        T, N = arr.shape
        if T < 2:
            return mu, np.eye(N) * 1e-4
        sigma = np.cov(arr, rowvar=False)
        if N == 1:
            return mu, sigma
        shrink = _ledoit_wolf(arr, sigma)
        return mu, sigma * (1 - shrink) + np.trace(sigma) / N * np.eye(N) * shrink

    def factor_ls_series(self, name: str) -> pd.Series:
        return self.data.get(name, pd.Series(dtype=float))


# ── Ledoit-Wolf 收缩 ──────────────────────────────────────────────────────────


def _ledoit_wolf(x: np.ndarray, sample_cov: np.ndarray) -> float:
    """Ledoit-Wolf 收缩强度 (0~1)."""
    T, N = x.shape
    if T < 2 or N < 2:
        return 0.0
    # 计算收缩目标 F = mean(diag(S)) * I
    mean_var = np.trace(sample_cov) / N
    F = mean_var * np.eye(N)
    # 估算 shrinkage intensity
    x_centered = x - x.mean(axis=0)
    # Σ_{ij} 的方差估计
    var_sigma = np.zeros((N, N))
    for t in range(T):
        xt = x_centered[t].reshape(-1, 1)
        outer = xt @ xt.T
        var_sigma += (outer - sample_cov) ** 2
    var_sigma /= T
    # 分子: sum(var_sigma) 的近似
    num = np.sum(var_sigma)
    denom = np.sum((sample_cov - F) ** 2)
    if denom < 1e-12:
        return 0.0
    return max(0.0, min(1.0, num / denom / T))


# ── 辅助函数 ───────────────────────────────────────────────────────────────────


def _compute_str_salience(
    close: pd.DataFrame, window: int = STR_WINDOW, delta: float = STR_DELTA
) -> pd.DataFrame:
    """STR = sum(|r|^d * sign(r)) / sum(|r|^d) (近 window 日)."""
    ret = close.pct_change()
    out = pd.DataFrame(index=ret.index, columns=ret.columns, dtype=float)
    for i in range(window, len(ret)):
        chunk = ret.iloc[i - window : i]
        abs_d = chunk.abs() ** delta
        numer = (abs_d * np.sign(chunk)).sum(skipna=True)
        denom = abs_d.sum(skipna=True)
        out.iloc[i] = numer / denom.replace(0, np.nan)
    return out


def _ls_daily_returns(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = TOP_PCT,
    min_stocks: int = MIN_STOCKS,
) -> pd.Series:
    """单因子每日 Long-Short 收益 (%)，top_pct - bottom_pct."""
    common_dates = factor.index.intersection(returns.index)
    common_syms = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_syms]
    r = returns.loc[common_dates, common_syms]
    out: list[tuple[pd.Timestamp, float]] = []
    for dt in common_dates:
        f_t = f.loc[dt].dropna().sort_values()
        r_t = r.loc[dt]
        common = f_t.index.intersection(r_t.index)
        if len(common) < min_stocks:
            continue
        f_t = f_t[common]
        r_t = r_t[common]
        n = max(1, int(len(f_t) * top_pct))
        long_ret = float(r_t[f_t.index[-n:]].mean())
        short_ret = float(r_t[f_t.index[:n]].mean())
        out.append((dt, (long_ret - short_ret) * 100))
    return pd.Series(dict(out), name="ls_return")


def _select_factors(cache: FactorCache) -> list[str]:
    """筛选可用因子."""
    avail = cache.availability(
        [f for f in CANDIDATE_FACTORS if f != "str_salience"], START, END
    )
    keep = []
    for name in CANDIDATE_FACTORS:
        if name == "str_salience":
            keep.append(name)
            continue
        info = avail.get(name)
        if info is None or info.get("matched", 0) == 0:
            print(f"  [skip] {name}: 区间内无数据")
            continue
        keep.append(name)
        print(
            f"  [ok]   {name}: matched={info['matched']}/{info['total']} "
            f"coverage={info.get('coverage', 0):.2%}"
        )
    return keep


def _compute_ls_return_for_panel(
    combined: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = TOP_PCT,
    min_stocks: int = MIN_STOCKS,
) -> pd.Series:
    """对一个综合因子面板 (rank) 算 LS 收益."""
    return _ls_daily_returns(combined, returns, top_pct, min_stocks)


# ── 优化核心 ────────────────────────────────────────────────────────────────────


def _maximize_sharpe(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """最大化 (w'μ) / sqrt(w'Σw), 约束 sum(w)=1, 0≤w_i≤MAX_W."""
    N = len(mu)
    bounds = [(0.0, MAX_W) for _ in range(N)]
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1.0}

    # 初始值: 等权 (如果等权在范围内), 否则 max-weight 归一
    w0 = np.ones(N) / N
    if (w0 <= MAX_W).all():
        pass
    else:
        w0 = np.full(N, MAX_W / N)

    def neg_sharpe(w: np.ndarray) -> float:
        port_mu = w @ mu
        port_var = w @ sigma @ w
        if port_var <= 0 or port_mu <= 0:
            return 1e10
        return -port_mu / np.sqrt(port_var)

    # 多次随机起点
    best_w = w0.copy()
    best_val = neg_sharpe(w0)
    rng = np.random.default_rng(42)
    for _ in range(10):
        w_guess = rng.uniform(0, MAX_W, size=N)
        w_guess = w_guess / w_guess.sum()
        if (w_guess > MAX_W).any():
            w_guess = np.clip(w_guess, 0, MAX_W)
            w_guess = w_guess / w_guess.sum()
        result = minimize(
            neg_sharpe,
            w_guess,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        if result.success and result.fun < best_val:
            best_w = result.x
            best_val = result.fun
    return best_w


def _risk_parity_weights(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """简化风险平价: 逆方差归一化 (忽略相关性)."""
    inv_var = 1.0 / np.maximum(np.diag(sigma), 1e-10)
    w = np.clip(inv_var, 0, MAX_W)
    return w / w.sum()


# ── 回测 ─────────────────────────────────────────────────────────────────────


def _backtest(
    combined: pd.DataFrame,
    ret: pd.DataFrame,
    top_pct: float = TOP_PCT,
    min_stocks: int = MIN_STOCKS,
) -> pd.Series:
    """综合因子面板 → 月频调仓 LS 收益."""
    return _compute_ls_return_for_panel(combined, ret, top_pct, min_stocks)


def _metrics(daily_ret: pd.Series) -> dict[str, float]:
    if daily_ret.empty or len(daily_ret.dropna()) < 5:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "monthly_win": 0.0,
            "n_days": 0,
            "n_months": 0,
        }
    rets = daily_ret.dropna().values / 100  # % → decimal
    n = len(rets)
    total = float(np.prod(1 + rets))
    ann_ret = float(total ** (252 / n) - 1)
    sd = float(rets.std())
    sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd > 1e-10 else 0.0
    cum = np.cumprod(1 + rets)
    dd = cum / np.maximum.accumulate(cum) - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    monthly_vals = []
    m_start = 0
    # 月频 resample 手动
    daily_idx = daily_ret.dropna().index
    months = sorted(set((d.year, d.month) for d in daily_idx))
    for y, m in months:
        m_rets = rets[[d.year == y and d.month == m for d in daily_idx]]
        if len(m_rets) > 0:
            monthly_vals.append(float(np.prod(1 + m_rets) - 1))
    win = float(np.mean([v > 0 for v in monthly_vals])) if monthly_vals else 0.0
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "monthly_win": round(win, 4),
        "n_days": n,
        "n_months": len(monthly_vals),
    }


# ── 主流程 ─────────────────────────────────────────────────────────────────────


def run() -> dict:
    t0 = time.time()
    header("Fusion f04 — 最大 Sharpe 融合")

    cache = FactorCache()
    eval_engine = FactorEval()

    # 1. 因子可用性检查
    print("\n[1] 因子可用性检查:")
    factors = _select_factors(cache)

    # 2. 加载数据
    print(f"\n[2] 加载数据 ({START} → {END})...")
    factor_panels, returns = cache.with_returns(
        [f for f in factors if f != "str_salience"], START, END, ffill_days=20
    )
    returns = returns * 100  # 转 %
    factors_loaded = list(factor_panels.keys())

    # 自算 STR
    print("  ── 自算 str_salience...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        close = ohlcv["close"]
        common_syms = returns.columns.intersection(close.columns)
        close = close[common_syms]
        str_sal = _compute_str_salience(close)
        if str_sal.notna().sum().sum() > 1000:
            common_dt = sorted(set(str_sal.index) & set(returns.index))
            str_sal = str_sal.loc[common_dt]
            factor_panels["str_salience"] = str_sal
            factors_loaded.append("str_salience")
            print("  [ok]   str_salience 已加入")
        else:
            print("  [skip] str_salience 数据不足")
    except Exception as e:
        print(f"  [skip] str_salience 失败: {e}")

    # 对齐收益
    date_sets = [set(p.index) for p in factor_panels.values()] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        raise RuntimeError(f"数据不足: {len(common_dates)} 天")
    returns = returns.loc[common_dates]
    for k in factor_panels:
        factor_panels[k] = factor_panels[k].loc[common_dates]
    n_days = len(common_dates)
    print(f"  对齐后 {n_days} 个交易日, {len(factors_loaded)} 因子")
    final_factors = list(factor_panels.keys())

    # 3. 预算每因子 LS 日收益
    print("\n[3] 预算每因子 LS 日收益...")
    ls_data = LSReturns(factor_panels, returns)

    # 4. 滚动训练 + 调仓
    print(f"[4] 滚动训练 ({TRAIN_DAYS}d) → 三策略权重...")
    rebalance_idx = list(range(TRAIN_DAYS, n_days, HOLD_DAYS))

    baseline_pnl: list[tuple[pd.Timestamp, float]] = []
    ms_pnl: list[tuple[pd.Timestamp, float]] = []
    rp_pnl: list[tuple[pd.Timestamp, float]] = []
    weight_history: list[dict] = []
    oos_info: list[dict] = []

    for ri in rebalance_idx:
        d = common_dates[ri]
        train_dates = common_dates[max(0, ri - TRAIN_DAYS) : ri]

        if len(train_dates) < TRAIN_DAYS // 2:
            continue

        # 估计 μ, Σ (实际有数据的因子)
        mu, sigma = ls_data.estimate(train_dates, final_factors)
        active_n = len(mu)

        if active_n < 3:
            continue

        active_factors = final_factors[:active_n]

        # 等权
        w_eq = np.ones(active_n) / active_n

        # 最大 Sharpe 优化
        w_ms = _maximize_sharpe(mu, sigma)

        # 风险平价
        w_rp = _risk_parity_weights(mu, sigma)

        weight_history.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "mu": {f: round(float(mu[i]), 4) for i, f in enumerate(active_factors)},
                "w_eq": {f: round(w_eq[i], 4) for i, f in enumerate(active_factors)},
                "w_ms": {f: round(w_ms[i], 4) for i, f in enumerate(active_factors)},
                "w_rp": {f: round(w_rp[i], 4) for i, f in enumerate(active_factors)},
            }
        )

        # 持有期 LS 收益
        hold_end = common_dates[min(ri + HOLD_DAYS, n_days - 1)]
        hold_dates = [
            dd
            for dd in common_dates
            if ri < common_dates.index(dd) <= common_dates.index(hold_end)
        ]

        for hd in hold_dates:
            if hd not in common_dates:
                continue
            # 每日对综合分值做 LS
            date_returns = returns.loc[hd]
            ls_all = []
            for _j, fname in enumerate(active_factors):
                f_val = factor_panels[fname].loc[hd]
                # 按因子值排序
                common = f_val.dropna().index.intersection(date_returns.index)
                if len(common) < MIN_STOCKS:
                    continue
                f_sorted = f_val[common].sort_values()
                r_sorted = date_returns[common]
                n = max(1, int(len(f_sorted) * TOP_PCT))
                long = r_sorted[f_sorted.index[-n:]].mean()
                short = r_sorted[f_sorted.index[:n]].mean()
                ls_all.append(float(long - short))

            if len(ls_all) != active_n:
                continue

            baseline_pnl.append((hd, sum(w_eq[j] * ls_all[j] for j in range(active_n))))
            ms_pnl.append((hd, sum(w_ms[j] * ls_all[j] for j in range(active_n))))
            rp_pnl.append((hd, sum(w_rp[j] * ls_all[j] for j in range(active_n))))

    print(f"  共 {len(rebalance_idx)} 次调仓, {len(ms_pnl)} 个交易日")
    print("  最后 5 次权重 (w_ms):")
    for wh in weight_history[-5:]:
        w_str = ", ".join(f"{k}:{v:.3f}" for k, v in wh["w_ms"].items())
        print(f"    {wh['date']}: {w_str}")

    # 5. 绩效
    print("\n[5] 三策略绩效对比:")
    pw_eq = pd.Series(dict(baseline_pnl))
    pw_ms = pd.Series(dict(ms_pnl))
    pw_rp = pd.Series(dict(rp_pnl))

    m_eq = _metrics(pw_eq)
    m_ms = _metrics(pw_ms)
    m_rp = _metrics(pw_rp)

    metrics = {"baseline": m_eq, "max_sharpe": m_ms, "risk_parity": m_rp}

    rows = []
    for name, key in [
        ("等权 Baseline", "baseline"),
        ("最大 Sharpe", "max_sharpe"),
        ("风险平价", "risk_parity"),
    ]:
        s = metrics[key]
        rows.append(
            {
                "策略": name,
                "年化收益": f"{s['ann_ret'] * 100:+.2f}%",
                "Sharpe": f"{s['sharpe']:.3f}",
                "最大回撤": f"{s['max_dd'] * 100:.2f}%",
                "Calmar": f"{s['calmar']:.2f}",
                "月胜率": f"{s['monthly_win'] * 100:.0f}%",
                "天数": s["n_days"],
            }
        )
    cmp_df = pd.DataFrame(rows)
    print_table(cmp_df, title="三策略绩效对比")

    # 6. OOS 分析：最大 Sharpe 是否真比等权高
    print("\n[6] 最大 Sharpe vs 等权 — OOS 分析:")
    sharpe_diff = m_ms["sharpe"] - m_eq["sharpe"]
    mdd_diff = m_ms["max_dd"] - m_eq["max_dd"]
    ann_diff = m_ms["ann_ret"] - m_eq["ann_ret"]

    verdict_parts = []
    if sharpe_diff > 0.05:
        verdict_parts.append(f"Sharpe 提升显著 (+{sharpe_diff:.3f})")
    elif sharpe_diff > 0:
        verdict_parts.append(f"Sharpe 小幅提升 (+{sharpe_diff:.3f})")
    else:
        verdict_parts.append(f"Sharpe 未跑赢 ({sharpe_diff:+.3f}) — 过拟合信号")

    if ann_diff > 0:
        verdict_parts.append(f"年化收益改善 (+{ann_diff * 100:.2f}%)")
    else:
        verdict_parts.append(f"年化收益退化 ({ann_diff * 100:+.2f}%)")

    if mdd_diff < 0:
        verdict_parts.append(f"MaxDD 改善 ({mdd_diff * 100:.2f}%)")
    else:
        verdict_parts.append(f"MaxDD 恶化 (+{mdd_diff * 100:.2f}%)")

    verdict = ", ".join(verdict_parts)
    is_overfit = sharpe_diff < 0
    print(
        f"  Sharpe差: {sharpe_diff:+.4f}, AnnRet差: {ann_diff * 100:+.2f}%, MaxDD差: {mdd_diff * 100:+.2f}%"
    )
    print(f"  → 结论: {verdict}")
    if is_overfit:
        print("  ⚠ 最大 Sharpe OOS 未跑赢等权，存在过拟合风险")
    else:
        print("  ✓ 最大 Sharpe OOS 优于等权")

    # 7. 保存结果
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"f04_max_sharpe_{ts}"
    out_dir = CACHE_DIR / "temp" / "research" / "fusion_agents" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "strategy": metrics,
        "verdict": {
            "sharpe_diff": round(sharpe_diff, 4),
            "ann_ret_diff": round(ann_diff, 6),
            "max_dd_diff": round(mdd_diff, 6),
            "is_overfit": is_overfit,
            "summary": verdict,
        },
        "params": {
            "factors": final_factors,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_pct": TOP_PCT,
            "min_stocks": MIN_STOCKS,
            "max_weight": MAX_W,
        },
        "weight_history": weight_history,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str)
    )

    # manifest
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
        "command": "f04_max_sharpe",
        "params": {"start": START, "end": END, "factors": final_factors},
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )

    print(f"\n  ✓ 结果已保存: {out_dir}")
    print("    - result.json")
    print(f"  ✓ 耗时: {time.time() - t0:.1f}s")

    return result


if __name__ == "__main__":
    run()
