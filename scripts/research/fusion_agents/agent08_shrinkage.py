#!/usr/bin/env python3
"""agent08 — Ledoit-Wolf 收缩协方差 + 最小方差融合.

对比 3 种组合方法:
  A: 等权 baseline
  B: 裸协方差最小方差 (raw sample covariance)
  C: Ledoit-Wolf 收缩最小方差

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/agent08_shrinkage.py

输出: data_cache/temp/research/fusion_agents/agent08_<ts>/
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

from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("agent08_shrinkage")

# ── 参数 ──

CANDIDATE_FACTORS: list[str] = [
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
TOP_N = 50
LS_GROUPS = 10
W_MAX = 0.5


# ── 数据准备 ──


def _compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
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
    avail = cache.availability(CANDIDATE_FACTORS, START, END)
    keep, skip = [], []
    for name in CANDIDATE_FACTORS:
        info = avail.get(name)
        if info is None or info.get("matched", 0) == 0:
            skip.append(name)
            print(f"  [skip] {name}: 区间内无数据")
            continue
        keep.append(name)
        print(f"  [ok]   {name}: matched={info['matched']}/{info['total']}")
    return keep, skip


# ── Long-Short 训练数据 ──


def _build_ls_matrix(
    factor_panels: dict[str, pd.DataFrame], returns: pd.DataFrame, factors: list[str]
) -> pd.DataFrame:
    cols: dict[str, pd.Series] = {}
    for k in factors:
        f = factor_panels[k]
        common_d = f.index.intersection(returns.index)
        common_s = f.columns.intersection(returns.columns)
        f_a = f.loc[common_d, common_s]
        r_a = returns.loc[common_d, common_s]
        ls_series = FactorEval.long_short(f_a, r_a, n_groups=LS_GROUPS)
        cols[k] = ls_series
    return pd.DataFrame(cols)


# ── 最小方差优化 (支持不同协方差方法) ──


def _min_variance_weights(
    ls_train: pd.DataFrame, method: str = "ledoit_wolf", w_max: float = W_MAX
) -> dict[str, float]:
    factors = list(ls_train.columns)
    n = len(factors)
    if n == 0:
        return {}

    df = ls_train.copy()
    col_means = df.mean().fillna(0.0)
    df = df.fillna(col_means)
    X = df.values
    if X.shape[0] < 5:
        return dict.fromkeys(factors, 1.0 / n)

    try:
        if method == "raw":
            cov = np.cov(X, rowvar=False)
        elif method == "ledoit_wolf":
            from sklearn.covariance import LedoitWolf

            lw = LedoitWolf()
            lw.fit(X)
            cov = lw.covariance_
        else:
            raise ValueError(f"unknown method: {method}")
    except Exception as e:
        logger.warning("cov(%s) fail: %s — fallback equal", method, e)
        return dict.fromkeys(factors, 1.0 / n)

    cov = (cov + cov.T) / 2
    # 确保正定
    try:
        cov += np.eye(n) * 1e-8
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        cov += np.eye(n) * 1e-6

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


# ── 合成 & 回测 ──


def _dynamic_combine(
    weights_per_date: dict[pd.Timestamp, dict[str, float]],
    factor_panels: dict[str, pd.DataFrame],
    ret_panel: pd.DataFrame,
    factors: list[str],
) -> pd.DataFrame:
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
    if daily_ret.empty:
        return {
            "ann_ret": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "n_days": 0,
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
            "n_days": 0,
        }
    total = float((1 + rets).prod())
    ann_ret = float(total ** (252 / n) - 1) if n > 0 else 0.0
    ann_vol = float(rets.std() * np.sqrt(252))
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if ann_vol > 0 else 0.0
    cum = (1 + rets).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "n_days": int(n),
    }


# ── 主流程 ──


def run() -> dict:
    t0 = time.time()
    header("agent08 — Ledoit-Wolf 收缩协方差 + 最小方差融合")
    header("对比: 等权 baseline | 裸协方差最小方差 | LW 收缩最小方差")

    cache = FactorCache()

    print("\n[1] 因子可用性检查:")
    factors, skipped = _select_factors(cache)

    print("\n  ── 自算 STR (从 close 推导)...")
    factor_panels, returns = cache.with_returns(factors, START, END, ffill_days=5)
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    common_syms = returns.columns.intersection(close.columns)
    close = close[common_syms]
    str_sal = _compute_str(close)
    if str_sal.notna().sum().sum() > 1000:
        factors.append("STR")
        factor_panels["STR"] = str_sal
        print("  [ok]   STR 已自算并加入")
    else:
        skipped.append("STR")
        print("  [skip] STR 自算数据量不足")

    print(f"\n  最终使用 {len(factors)} 个因子: {factors}")
    print(f"  跳过: {skipped}")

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

    print("\n[2] 构造因子 Long-Short 收益矩阵...")
    ls_matrix = _build_ls_matrix(factor_panels, returns, factors)
    print(f"  LS 矩阵 shape: {ls_matrix.shape}")
    print(f"  NaN 比例: {ls_matrix.isna().mean().mean():.2%}")

    rebalance_idx = list(range(TRAIN_DAYS, n_days, HOLD_DAYS))
    weights: dict[str, dict[pd.Timestamp, dict[str, float]]] = {
        "equal": {},
        "raw_cov": {},
        "ledoit_wolf": {},
    }

    print(
        f"\n[3] 滚动训练 ({TRAIN_DAYS}d) → 计算 3 种策略权重 ({len(rebalance_idx)} 次调仓)..."
    )
    for i in rebalance_idx:
        d = common_dates[i]
        train_end = common_dates[max(0, i - 1)]
        train_start = common_dates[max(0, i - TRAIN_DAYS)]
        train_idx = (ls_matrix.index >= train_start) & (ls_matrix.index <= train_end)
        train_data = ls_matrix.loc[train_idx]
        if len(train_data) < TRAIN_DAYS // 2:
            continue

        weights["equal"][d] = _weights_equal(factors)
        weights["raw_cov"][d] = _min_variance_weights(train_data, method="raw")
        weights["ledoit_wolf"][d] = _min_variance_weights(
            train_data, method="ledoit_wolf"
        )

    print("\n[4] 合成 + 回测 3 策略...")
    pnls: dict[str, pd.DataFrame] = {}
    panels_cache: dict[str, pd.DataFrame] = {}
    for label in ["equal", "raw_cov", "ledoit_wolf"]:
        panels_cache[label] = _dynamic_combine(
            weights[label], factor_panels, returns, factors
        )
        pnls[label] = _backtest_pnl(panels_cache[label], returns)

    metrics = {
        label: _metrics(pnls[label]) for label in ["equal", "raw_cov", "ledoit_wolf"]
    }

    print("\n[5] 三策略绩效对比:")
    label_names = {
        "equal": "等权 Baseline",
        "raw_cov": "裸协方差最小方差",
        "ledoit_wolf": "LW 收缩最小方差",
    }
    rows = []
    for label in ["equal", "raw_cov", "ledoit_wolf"]:
        s = metrics[label]
        rows.append(
            {
                "策略": label_names[label],
                "年化收益": f"{s['ann_ret'] * 100:+.2f}%",
                "年化波动": f"{s['ann_vol'] * 100:.2f}%",
                "Sharpe": f"{s['sharpe']:.3f}",
                "最大回撤": f"{s['max_dd'] * 100:.2f}%",
                "Calmar": f"{s['calmar']:.2f}",
                "天数": s["n_days"],
            }
        )
    print_table(pd.DataFrame(rows), title="三策略绩效对比")

    print("\n[6] 比较: LW vs Equal, LW vs Raw:")
    for ref, name in [("equal", "等权"), ("raw_cov", "裸协方差")]:
        lw = metrics["ledoit_wolf"]
        r = metrics[ref]
        print(f"\n  LW 收缩 vs {name}:")
        print(
            f"    Sharpe:   {lw['sharpe']:.3f} vs {r['sharpe']:.3f} (Δ={lw['sharpe'] - r['sharpe']:+.3f})"
        )
        print(
            f"    AnnVol:   {lw['ann_vol'] * 100:.2f}% vs {r['ann_vol'] * 100:.2f}% (Δ={(lw['ann_vol'] - r['ann_vol']) * 10000:+.1f}bps)"
        )
        print(f"    MaxDD:    {lw['max_dd'] * 100:.2f}% vs {r['max_dd'] * 100:.2f}%")
        print(f"    Calmar:   {lw['calmar']:.2f} vs {r['calmar']:.2f}")

    best_sharpe = max(metrics.values(), key=lambda x: x["sharpe"])
    best_label = [
        k for k, v in metrics.items() if v["sharpe"] == best_sharpe["sharpe"]
    ][0]
    verdict = (
        f"结论: LW 收缩最小方差 Sharpe={metrics['ledoit_wolf']['sharpe']:.3f}, "
        f"裸协方差 Sharpe={metrics['raw_cov']['sharpe']:.3f}, "
        f"等权 Sharpe={metrics['equal']['sharpe']:.3f} → "
        f"最佳: {label_names[best_label]}"
    )
    print(f"\n  → {verdict}")

    # ── 写结果 ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"agent08_shrinkage_{ts}"
    out_dir = CACHE_DIR / "temp" / "research" / "fusion_agents" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    content = {
        "strategy": {k: metrics[k] for k in ["equal", "raw_cov", "ledoit_wolf"]},
        "verdict": verdict,
        "params": {
            "factors": factors,
            "skipped": skipped,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_n": TOP_N,
            "w_max": W_MAX,
            "ls_groups": LS_GROUPS,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(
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
        "command": "agent08_shrinkage",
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
