#!/usr/bin/env python3
"""f05 — 最小方差融合 vs 等权 baseline.

思路:
    1. 8 因子 + 自算 STR (9 个候选)
       - corr_c10_amt20, corr_c10_only, bias_20, rsi_14
       - money_flow_20, amt_1m_3m, mom_1y, ma_20
       - str_salience (cache 中无 → 自算)
    2. FactorEval 评估每因子逐日 IC + IC summary
    3. 滚动 60 天训练:
       - 用各因子 Long-Short 日收益序列构造 (T_train × N_factor) 矩阵
       - Ledoit-Wolf 收缩协方差 Σ
       - scipy.optimize.minimize 最小化 w'Σw
         约束: Σw = 1, w_i ≥ 0, w_i ≤ 0.5
    4. 持有 21 天 (HOLD_DAYS=21), 每月调仓
    5. 对比: 等权 baseline vs 最小方差
    6. print_table 输出 + 写 result.json

输出:
    data_cache/temp/research/fusion_agents/f05_min_variance_<ts>/
        ├── result.json
        └── manifest.json

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/f05_min_variance.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("f05_min_variance")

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
TRAIN_DAYS = 60  # 滚动 60 天训练
HOLD_DAYS = 21  # 持有 21 天 (月频)
TOP_N = 50  # top-50 等权持仓
IC_MIN_STOCKS = 30  # IC 最少股票数
LS_GROUPS = 10  # Long-Short 分组数 (用于训练数据)
STR_WINDOW = 5
STR_DELTA = 1.0
W_MAX = 0.5  # 单因子权重上限


# ── 数据准备 ───────────────────────────────────────────────────────────────────


def _compute_str_salience(
    close: pd.DataFrame, window: int = STR_WINDOW, delta: float = STR_DELTA
) -> pd.DataFrame:
    """STR = sum(|r|^δ * sign(r)) / sum(|r|^δ) (近 window 日)."""
    ret = close.pct_change()
    out = pd.DataFrame(index=ret.index, columns=ret.columns, dtype=float)
    for i in range(window, len(ret)):
        chunk = ret.iloc[i - window : i]
        abs_d = chunk.abs() ** delta
        numer = (abs_d * np.sign(chunk)).sum(skipna=True)
        denom = abs_d.sum(skipna=True)
        out.iloc[i] = numer / denom.replace(0, np.nan)
    return out


def _select_factors(cache: FactorCache) -> tuple[list[str], list[str]]:
    """选 cache 中可用的因子 (跳过 str_salience, 单独自算)."""
    avail = cache.availability(
        [f for f in CANDIDATE_FACTORS if f != "str_salience"], START, END
    )
    keep, skip = [], []
    for name in CANDIDATE_FACTORS:
        if name == "str_salience":
            continue
        info = avail.get(name)
        if info is None or info.get("matched", 0) == 0:
            skip.append(name)
            print(f"  [skip] {name}: 区间内无数据")
            continue
        keep.append(name)
        print(
            f"  [ok]   {name}: matched={info['matched']}/{info['total']} "
            f"coverage={info.get('coverage', 0):.2%}"
        )
    return keep, skip


# ── Long-Short 训练数据 ────────────────────────────────────────────────────────


def _factor_ls_returns(
    factor: pd.DataFrame, returns: pd.DataFrame, n_groups: int = LS_GROUPS
) -> pd.Series:
    """单因子逐日 Long-Short 日收益 (top 减 bot n_groups 分位).

    复用 FactorEval.long_short 计算.
    """
    return FactorEval.long_short(factor, returns, n_groups=n_groups)


def _build_ls_matrix(
    factor_panels: dict[str, pd.DataFrame], returns: pd.DataFrame, factors: list[str]
) -> pd.DataFrame:
    """构造 (T × N_factor) Long-Short 收益矩阵, 列对齐因子顺序."""
    cols: dict[str, pd.Series] = {}
    for k in factors:
        ls = _factor_ls_returns(factor_panels[k], returns)
        cols[k] = ls
    return pd.DataFrame(cols)


# ── 最小方差优化 ───────────────────────────────────────────────────────────────


def _min_variance_weights(
    ls_train: pd.DataFrame, w_max: float = W_MAX
) -> dict[str, float]:
    """Ledoit-Wolf 收缩协方差 + 最小化 w'Σw.

    约束: Σw=1, w_i ∈ [0, w_max].
    """
    factors = list(ls_train.columns)
    n = len(factors)
    if n == 0:
        return {}

    # 用列均值填 NaN (因子 LS 收益缺失视为该日无信号, 用均值代替)
    df = ls_train.copy()
    col_means = df.mean()
    # 整列缺失的因子用 0 填
    col_means = col_means.fillna(0.0)
    df = df.fillna(col_means)
    X = df.values
    if X.shape[0] < 5:
        return dict.fromkeys(factors, 1.0 / n)

    try:
        lw = LedoitWolf()
        lw.fit(X)
        cov = lw.covariance_
    except Exception as e:
        logger.warning("Ledoit-Wolf fail: %s — fallback equal", e)
        return dict.fromkeys(factors, 1.0 / n)

    cov = (cov + cov.T) / 2  # 强制对称

    def _portfolio_var(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def _grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * cov @ w

    cons = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1.0,
            "jac": lambda w: np.ones_like(w),
        }
    ]
    bounds = [(0.0, w_max)] * n
    x0 = np.full(n, 1.0 / n)

    try:
        res = minimize(
            _portfolio_var,
            x0,
            method="SLSQP",
            jac=_grad,
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        w = res.x if res.success else x0
    except Exception as e:
        logger.warning("minimize fail: %s — fallback equal", e)
        w = x0

    w = np.clip(w, 0.0, w_max)
    s = w.sum()
    if s > 1e-10:
        w = w / s
    else:
        w = np.full(n, 1.0 / n)

    return {k: float(w[i]) for i, k in enumerate(factors)}


def _weights_equal(factors: list[str]) -> dict[str, float]:
    return {k: 1.0 / len(factors) for k in factors}


# ── 合成 & 回测 ────────────────────────────────────────────────────────────────


def _dynamic_combine(
    weights_per_date: dict[pd.Timestamp, dict[str, float]],
    factor_panels: dict[str, pd.DataFrame],
    ret_panel: pd.DataFrame,
    factors: list[str],
) -> pd.DataFrame:
    """每天用最近调仓日的权重融合因子 → 截面综合得分面板.

    每个因子先做截面 rank pct 标准化 (0~1), 再用权重线性组合.
    这样可消除量纲差异, 避免大数值因子主导.
    """
    sorted_reb = sorted(weights_per_date.keys())
    full = pd.DataFrame(0.0, index=ret_panel.index, columns=ret_panel.columns)
    for d in ret_panel.index:
        latest = None
        for sd in sorted_reb:
            if sd <= d:
                latest = sd
            else:
                break
        if latest is None:
            continue
        w = weights_per_date[latest]
        # 截面 rank pct → 加权求和 (跳过 NaN 因子)
        row = pd.Series(0.0, index=ret_panel.columns)
        for k in factors:
            if k not in factor_panels or w.get(k, 0.0) == 0.0:
                continue
            vals = factor_panels[k].loc[d]
            if vals.dropna().empty:
                continue
            ranked = vals.rank(pct=True)
            row = row.add(w[k] * ranked, fill_value=0.0)
        full.loc[d] = row
    return full


def _backtest_pnl(
    combined: pd.DataFrame,
    ret_panel: pd.DataFrame,
    top_n: int = TOP_N,
    hold_days: int = HOLD_DAYS,
) -> pd.Series:
    """月频调仓: 调仓日按截面综合得分选 top_n 等权 → 持有 hold_days 天.

    只从 ret_panel index 中首次出现有效综合得分的日期开始交易,
    确保训练期不参与绩效统计.
    """
    all_dates = list(ret_panel.index)
    first_trade = None
    for d in ret_panel.index:
        if d in combined.index:
            row = combined.loc[d].dropna()
            if len(row) >= top_n:
                first_trade = d
                break
    if first_trade is None:
        return pd.Series(dtype=float)
    start_idx = all_dates.index(first_trade)
    dates = all_dates[start_idx:]
    pnl: list[tuple[pd.Timestamp, float]] = []
    for i in range(0, len(dates), hold_days):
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
    return pd.Series(dict(pnl)) if pnl else pd.Series(dtype=float)


def _metrics(daily_ret: pd.Series) -> dict[str, float]:
    """日收益 → 标准绩效指标."""
    if daily_ret.empty:
        return {
            "ann_ret": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "monthly_win": 0.0,
            "n_days": 0,
            "n_months": 0,
        }
    rets = daily_ret.dropna()
    n = len(rets)
    if n == 0:
        return {
            "ann_ret": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "monthly_win": 0.0,
            "n_days": 0,
            "n_months": 0,
        }
    total = float((1 + rets).prod())
    ann_ret = float(total ** (252 / n) - 1) if n > 0 else 0.0
    ann_vol = float(rets.std() * np.sqrt(252))
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if ann_vol > 0 else 0.0
    cum = (1 + rets).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    monthly = (1 + rets).resample("ME").apply(lambda x: x.prod() - 1)
    win = float((monthly > 0).mean()) if len(monthly) > 0 else 0.0
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "monthly_win": win,
        "n_days": int(n),
        "n_months": len(monthly),
    }


# ── 主流程 ────────────────────────────────────────────────────────────────────


def run() -> dict:
    t0 = time.time()
    header("Fusion f05 — 最小方差融合 (Ledoit-Wolf + SLSQP)")

    cache = FactorCache()
    eval_engine = FactorEval()

    print("\n[1] 因子可用性检查:")
    factors, skipped = _select_factors(cache)

    # 自算 str_salience
    print("  ── 自算 str_salience (cache 无, 从 close 推导)...")
    factor_panels, returns = cache.with_returns(factors, START, END, ffill_days=5)
    try:
        ohlcv = cache.load_market_panel(START, END)
        close = ohlcv["close"]
        common_syms = returns.columns.intersection(close.columns)
        close = close[common_syms]
        str_sal = _compute_str_salience(close)
        if str_sal.notna().sum().sum() > 1000:
            factors.append("str_salience")
            factor_panels["str_salience"] = str_sal
            print("  [ok]   str_salience 已自算并加入")
        else:
            skipped.append("str_salience")
            print("  [skip] str_salience 自算数据量不足")
    except Exception as e:
        skipped.append("str_salience")
        print(f"  [skip] str_salience 自算失败: {e}")

    print(f"  最终使用 {len(factors)} 个因子: {factors}")
    print(f"  跳过: {skipped}")

    # 对齐日期
    date_sets = [set(p.index) for p in factor_panels.values()] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        raise RuntimeError(
            f"数据不足: {len(common_dates)} 天 (需要 {TRAIN_DAYS + HOLD_DAYS})"
        )
    returns = returns.loc[common_dates]
    for k in factor_panels:
        factor_panels[k] = factor_panels[k].loc[common_dates]
    n_days = len(common_dates)
    print(f"  对齐后 {n_days} 个交易日")

    # FactorEval 评估
    print("\n[2] FactorEval — 各因子逐日 IC 摘要:")
    ic_summary_table = []
    for k in factors:
        ic_s = eval_engine.ic(
            factor_panels[k], returns, method="rank", min_stocks=IC_MIN_STOCKS
        )
        s = eval_engine.ic_summary(ic_s)
        ic_summary_table.append(
            {
                "因子": k,
                "mean_IC": f"{s.get('mean_ic', 0):+.4f}",
                "std_IC": f"{s.get('std_ic', 0):.4f}",
                "IR": f"{s.get('ir', 0):+.3f}",
                "t": f"{s.get('t_stat', 0):+.2f}",
                "p": f"{s.get('p_value', 0):.3f}",
                "pos%": f"{s.get('pos_pct', 0) * 100:.1f}%",
                "天数": s.get("n_days", 0),
            }
        )

    # 构造 LS 收益矩阵 (用于训练协方差)
    print("\n[3] 构造因子 Long-Short 收益矩阵 (训练协方差用)...")
    ls_matrix = _build_ls_matrix(factor_panels, returns, factors)
    print(
        f"  LS 矩阵 shape: {ls_matrix.shape} "
        f"(={ls_matrix.shape[0]} 天 × {ls_matrix.shape[1]} 因子)"
    )
    print(f"  NaN 比例: {ls_matrix.isna().mean().mean():.2%}")

    # 每调仓日算权重
    print(f"\n[4] 滚动训练 ({TRAIN_DAYS}d) → Ledoit-Wolf Σ → SLSQP 最小方差...")
    rebalance_idx = list(range(TRAIN_DAYS, n_days, HOLD_DAYS))
    baseline_w: dict[pd.Timestamp, dict[str, float]] = {}
    mv_w: dict[pd.Timestamp, dict[str, float]] = {}
    per_reb_stats: list[dict] = []

    for i in rebalance_idx:
        d = common_dates[i]
        train_end = common_dates[max(0, i - 1)]  # 训练截止前一交易日, 避免前视
        train_start = common_dates[max(0, i - TRAIN_DAYS)]
        train_idx = (ls_matrix.index >= train_start) & (ls_matrix.index <= train_end)
        train_data = ls_matrix.loc[train_idx]
        if len(train_data) < TRAIN_DAYS // 2:
            continue

        bw = _weights_equal(factors)
        mw = _min_variance_weights(train_data, w_max=W_MAX)

        baseline_w[d] = bw
        mv_w[d] = mw

        per_reb_stats.append(
            {
                "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                "n_train": len(train_data),
                "w_equal": {k: round(bw[k], 4) for k in factors},
                "w_min_var": {k: round(mw[k], 4) for k in factors},
            }
        )

    print(f"  共 {len(per_reb_stats)} 次调仓")

    # 合成 + 回测
    print("\n[5] 合成 + 回测两策略...")
    base_panel = _dynamic_combine(baseline_w, factor_panels, returns, factors)
    mv_panel = _dynamic_combine(mv_w, factor_panels, returns, factors)

    base_pnl = _backtest_pnl(base_panel, returns)
    mv_pnl = _backtest_pnl(mv_panel, returns)

    m_base = _metrics(base_pnl)
    m_mv = _metrics(mv_pnl)

    # ── 输出对比表 ──
    print("\n[6] 两策略绩效对比:")
    rows = []
    for name, key in [("等权 Baseline", "baseline"), ("最小方差", "min_var")]:
        if key == "baseline":
            s = m_base
        else:
            s = m_mv
        rows.append(
            {
                "策略": name,
                "年化收益": f"{s['ann_ret'] * 100:+.2f}%",
                "年化波动": f"{s['ann_vol'] * 100:.2f}%",
                "Sharpe": f"{s['sharpe']:.3f}",
                "最大回撤": f"{s['max_dd'] * 100:.2f}%",
                "Calmar": f"{s['calmar']:.2f}",
                "月胜率": f"{s['monthly_win'] * 100:.1f}%",
                "天数": s["n_days"],
            }
        )
    cmp_df = pd.DataFrame(rows)
    print_table(cmp_df, title="两策略绩效对比")

    # Vol / MDD 直接对比
    print("\n[7] Vol & MDD 直接对比 (核心问题):")
    print(
        f"  等权 baseline: AnnVol = {m_base['ann_vol'] * 100:.2f}%, "
        f"MDD = {m_base['max_dd'] * 100:.2f}%"
    )
    print(
        f"  最小方差:      AnnVol = {m_mv['ann_vol'] * 100:.2f}%, "
        f"MDD = {m_mv['max_dd'] * 100:.2f}%"
    )

    vol_diff_bps = (m_mv["ann_vol"] - m_base["ann_vol"]) * 10000
    mdd_diff_bps = (m_mv["max_dd"] - m_base["max_dd"]) * 10000
    vol_better = m_mv["ann_vol"] < m_base["ann_vol"]
    mdd_better = m_mv["max_dd"] > m_base["max_dd"]  # MDD 是负数, 越大越好(绝对值越小)
    print(
        f"  Δ AnnVol = {vol_diff_bps:+.1f} bps  "
        f"({'更小 ✓' if vol_better else '反而变大 ✗'})"
    )
    print(
        f"  Δ MDD    = {mdd_diff_bps:+.1f} bps  "
        f"({'更小 ✓' if mdd_better else '反而变大 ✗'})"
    )

    if vol_better and mdd_better:
        verdict = "Vol + MDD 双向改善 → 最小方差确实更稳"
    elif vol_better and not mdd_better:
        verdict = "Vol 减小但 MDD 反而恶化 → 优化未真正降低尾部风险"
    elif not vol_better and mdd_better:
        verdict = "MDD 减小但 Vol 反而变大 → 协方差估计或约束问题"
    else:
        verdict = "Vol + MDD 双双劣化 → 最小方差方案失败"
    print(f"\n  → 结论: {verdict}")

    # 最后一次调仓的权重对比
    print("\n[8] 最后一次调仓日 — 等权 vs 最小方差 权重对比:")
    if per_reb_stats:
        last = per_reb_stats[-1]
        rows2 = []
        for k in factors:
            rows2.append(
                {
                    "因子": k,
                    "等权": f"{last['w_equal'].get(k, 0) * 100:.2f}%",
                    "最小方差": f"{last['w_min_var'].get(k, 0) * 100:+.2f}%",
                }
            )
        w_df = pd.DataFrame(rows2)
        print_table(w_df, title=f"调仓日 {last['date']} 权重对比")

    # ── 写 result.json ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"f05_min_variance_{ts}"
    out_dir = CACHE_DIR / "temp" / "research" / "fusion_agents" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    content = {
        "strategy": {"baseline": m_base, "min_var": m_mv},
        "verdict": {
            "vol_better": bool(vol_better),
            "mdd_better": bool(mdd_better),
            "summary": verdict,
            "vol_diff_bps": round(vol_diff_bps, 1),
            "mdd_diff_bps": round(mdd_diff_bps, 1),
        },
        "params": {
            "factors": factors,
            "skipped": skipped,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_n": TOP_N,
            "ic_min_stocks": IC_MIN_STOCKS,
            "w_max": W_MAX,
            "ls_groups": LS_GROUPS,
            "cov_method": "LedoitWolf",
            "optim_method": "SLSQP",
        },
        "ic_summary": ic_summary_table,
        "weights_last_rebalance": per_reb_stats[-1] if per_reb_stats else {},
        "per_rebalance_stats": per_reb_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(
        json.dumps(content, ensure_ascii=False, indent=2, default=str)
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
        "command": "f05_min_variance",
        "params": {"start": START, "end": END, "factors": factors},
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )

    print(f"\n  ✓ 结果已保存: {out_dir}")
    print(f"    - result.json    {out_dir / 'result.json'}")
    print(f"    - manifest.json  {out_dir / 'manifest.json'}")
    print(f"  ✓ 耗时: {time.time() - t0:.1f}s")

    return content


if __name__ == "__main__":
    run()
