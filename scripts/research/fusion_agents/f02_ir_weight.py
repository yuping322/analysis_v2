#!/usr/bin/env python3
"""f02 — IR 加权融合 (稳定性惩罚) vs 等权 baseline vs IC 加权.

思路:
    1. 8 因子 + 自算 STR (9 个候选)
       - corr_c10_amt20, corr_c10_only, bias_20, rsi_14
       - money_flow_20, amt_1m_3m, mom_1y, ma_20
       - str_salience (cache 中无 → 自算)
    2. 滚动 60 天训练 → 算每因子 IC 序列 → IR = mean(IC) / std(IC)
    3. 权重方案
       - baseline: 等权
       - ic_only:  权重 ∝ max(0, mean(IC)), 归一
       - ir_weight: 权重 ∝ max(0, IR_i) / sum(max(0, IR_j))
    4. 月频调仓 (HOLD_DAYS=20), top-50 等权持仓
    5. 对比三策略: 年化收益 / Sharpe / 最大回撤 / 月胜率
    6. print_table 输出 + 写 result.json

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/f02_ir_weight.py

输出:
    data_cache/temp/research/fusion_agents/f02_ir_weight_<ts>/
        ├── result.json
        └── manifest.json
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

from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("f02_ir_weight")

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
TRAIN_DAYS = 60  # 滚动 60 天训练 (按需求)
HOLD_DAYS = 20  # 月频调仓
TOP_N = 50  # top-50 等权持仓
IC_MIN_STOCKS = 30  # IC 最少股票数
STR_WINDOW = 5  # str_salience 窗口
STR_DELTA = 1.0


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
    """选 cache 中可用的因子, 缺失的从 close 自算 STR."""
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


# ── IC / IR / 权重 ─────────────────────────────────────────────────────────────


def _ic_series(
    factor: pd.DataFrame, returns: pd.DataFrame, eval_engine: FactorEval
) -> pd.Series:
    """单因子逐日 IC (Spearman rank)."""
    return eval_engine.ic(factor, returns, method="rank", min_stocks=IC_MIN_STOCKS)


def _rolling_ic_stats(ic_s: pd.Series, train_dates: list) -> tuple[float, float]:
    """返回 (IC_mean, IC_std) 训练窗口内."""
    s = ic_s.loc[train_dates].dropna()
    if len(s) < 5:
        return 0.0, 0.0
    mu = float(s.mean())
    sd = float(s.std())
    if not np.isfinite(sd) or sd == 0:
        return mu, 0.0
    return mu, sd


def _weights_equal(factors: list[str]) -> dict[str, float]:
    return {k: 1.0 / len(factors) for k in factors}


def _weights_ic_only(ic_means: dict[str, float]) -> dict[str, float]:
    """IC 加权: 权重 ∝ max(0, mean(IC)) (只用正 IC, 屏蔽反向因子)."""
    arr = np.array([max(0.0, ic_means[k]) for k in ic_means], dtype=float)
    denom = arr.sum()
    if denom == 0:
        # 全 IC<0 退化为等权
        return {k: 1.0 / len(ic_means) for k in ic_means}
    return {k: float(v / denom) for k, v in zip(ic_means, arr, strict=False)}


def _weights_ir(ir_map: dict[str, float]) -> dict[str, float]:
    """IR 加权: 权重 = max(0, IR_i) / sum(max(0, IR_j))."""
    arr = np.array([max(0.0, ir_map[k]) for k in ir_map], dtype=float)
    denom = arr.sum()
    if denom == 0:
        # 所有 IR ≤ 0 → 退化为等权 (避免 0 权重导致空仓)
        return {k: 1.0 / len(ir_map) for k in ir_map}
    return {k: float(v / denom) for k, v in zip(ir_map, arr, strict=False)}


# ── 合成 & 回测 ────────────────────────────────────────────────────────────────


def _dynamic_combine(
    weights_per_date: dict[pd.Timestamp, dict[str, float]],
    factor_panels: dict[str, pd.DataFrame],
    ret_panel: pd.DataFrame,
    factors: list[str],
) -> pd.DataFrame:
    """每天用最近调仓日权重合成因子面板.

    每日对每个因子做截面 rank-normalize (0~1), 然后 0-fill, 加权求和.
    这样不同因子的 scale 差异 + 稀疏缺口不会导致组合后大面积 NaN.
    """
    sorted_reb = sorted(weights_per_date.keys())
    full = pd.DataFrame(0.0, index=ret_panel.index, columns=ret_panel.columns)
    # 预先算每因子的截面 rank (按列 rank → 除以 max)
    rank_panels: dict[str, pd.DataFrame] = {}
    for k in factors:
        if k not in factor_panels:
            continue
        # 横截面 rank, 然后归一化到 [0, 1]
        rk = factor_panels[k].rank(axis=1, pct=True)
        # 0.5 fill NaN (中性化), 避免加权后整行 NaN
        rk = rk.fillna(0.5)
        rank_panels[k] = rk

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
        row = sum(w[k] * rank_panels[k].loc[d] for k in factors if k in rank_panels)
        full.loc[d] = row
    return full


def _backtest_pnl(
    combined: pd.DataFrame,
    ret_panel: pd.DataFrame,
    top_n: int = TOP_N,
    hold_days: int = HOLD_DAYS,
) -> pd.Series:
    """月频调仓: top-n 等权持有 → 日收益序列.

    只从 ret_panel index 中 >= 第一个调仓日的日期开始交易,
    避免训练期 (无权重) 干扰绩效.
    """
    all_dates = list(ret_panel.index)
    # 从 combined 的首个非零行开始 (即第一个调仓日)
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
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "monthly_win": 0.0,
            "n_days": 0,
            "n_months": 0,
        }
    total = float((1 + rets).prod())
    ann_ret = float(total ** (252 / n) - 1) if n > 0 else 0.0
    sd = float(rets.std())
    sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    cum = (1 + rets).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    monthly = (1 + rets).resample("ME").apply(lambda x: x.prod() - 1)
    win = float((monthly > 0).mean()) if len(monthly) > 0 else 0.0
    return {
        "ann_ret": ann_ret,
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
    header("Fusion f02 — IR 加权融合 (稳定性惩罚)")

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

    # 对齐日期 (所有因子 + returns)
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

    # 逐日 IC (每因子)
    print("\n[2] 计算每因子逐日 IC...")
    ic_by_factor: dict[str, pd.Series] = {}
    for k in factors:
        ic_by_factor[k] = _ic_series(factor_panels[k], returns, eval_engine)

    # 每调仓日算权重
    print(f"[3] 滚动训练 ({TRAIN_DAYS}d) → 算 IC/IR → 三策略权重...")
    rebalance_idx = list(range(TRAIN_DAYS, n_days, HOLD_DAYS))
    baseline_w: dict[pd.Timestamp, dict[str, float]] = {}
    ic_only_w: dict[pd.Timestamp, dict[str, float]] = {}
    ir_w: dict[pd.Timestamp, dict[str, float]] = {}
    per_reb_stats: list[dict] = []

    for i in rebalance_idx:
        d = common_dates[i]
        train_dates = common_dates[max(0, i - TRAIN_DAYS) : i]
        if len(train_dates) < TRAIN_DAYS // 2:
            continue
        ic_means: dict[str, float] = {}
        ir_map: dict[str, float] = {}
        for k in factors:
            mu, sd = _rolling_ic_stats(ic_by_factor[k], train_dates)
            ic_means[k] = mu
            ir_map[k] = mu / sd if sd > 0 else 0.0

        baseline_w[d] = _weights_equal(factors)
        ic_only_w[d] = _weights_ic_only(ic_means)
        ir_w[d] = _weights_ir(ir_map)

        per_reb_stats.append(
            {
                "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                "ic_mean": {k: round(ic_means[k], 4) for k in factors},
                "ir": {k: round(ir_map[k], 4) for k in factors},
                "w_ic": {k: round(ic_only_w[d][k], 4) for k in factors},
                "w_ir": {k: round(ir_w[d][k], 4) for k in factors},
            }
        )

    print(f"  共 {len(rebalance_idx)} 次调仓")

    # 合成 + 回测
    print("\n[4] 合成 + 回测三策略...")
    base_panel = _dynamic_combine(baseline_w, factor_panels, returns, factors)
    ic_panel = _dynamic_combine(ic_only_w, factor_panels, returns, factors)
    ir_panel = _dynamic_combine(ir_w, factor_panels, returns, factors)

    base_pnl = _backtest_pnl(base_panel, returns)
    ic_pnl = _backtest_pnl(ic_panel, returns)
    ir_pnl = _backtest_pnl(ir_panel, returns)

    m_base = _metrics(base_pnl)
    m_ic = _metrics(ic_pnl)
    m_ir = _metrics(ir_pnl)
    metrics = {"baseline": m_base, "ic_only": m_ic, "ir_weight": m_ir}

    # ── 输出对比表 ──
    print("\n[5] 三策略绩效对比:")
    rows = []
    for name, key in [
        ("等权 Baseline", "baseline"),
        ("IC 加权", "ic_only"),
        ("IR 加权", "ir_weight"),
    ]:
        s = metrics[key]
        rows.append(
            {
                "策略": name,
                "年化收益": f"{s['ann_ret'] * 100:+.2f}%",
                "Sharpe": f"{s['sharpe']:.3f}",
                "最大回撤": f"{s['max_dd'] * 100:.2f}%",
                "Calmar": f"{s['calmar']:.2f}",
                "月胜率": f"{s['monthly_win'] * 100:.1f}%",
                "天数": s["n_days"],
            }
        )
    cmp_df = pd.DataFrame(rows)
    print_table(cmp_df, title="三策略绩效对比")

    # 最优策略 (按 Sharpe)
    by_sharpe = max(metrics.items(), key=lambda x: x[1]["sharpe"])
    print(
        f"\n  → 最优 (按 Sharpe): {by_sharpe[0]} (Sharpe={by_sharpe[1]['sharpe']:.3f})"
    )

    # 最后一次调仓的权重对比
    print("\n[6] 最后一次调仓日 — IC vs IR 权重对比:")
    if per_reb_stats:
        last = per_reb_stats[-1]
        rows2 = []
        for k in factors:
            rows2.append(
                {
                    "因子": k,
                    "IC_mean": f"{last['ic_mean'].get(k, 0):+.4f}",
                    "IR": f"{last['ir'].get(k, 0):+.4f}",
                    "w_ic": f"{last['w_ic'].get(k, 0) * 100:+.2f}%",
                    "w_ir": f"{last['w_ir'].get(k, 0) * 100:+.2f}%",
                }
            )
        w_df = pd.DataFrame(rows2)
        print_table(w_df, title=f"调仓日 {last['date']} 权重对比")

    # ── 写 result.json ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"f02_ir_weight_{ts}"
    out_dir = CACHE_DIR / "temp" / "research" / "fusion_agents" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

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
            "ic_min_stocks": IC_MIN_STOCKS,
        },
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
        "command": "f02_ir_weight",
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
