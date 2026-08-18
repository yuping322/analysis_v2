#!/usr/bin/env python3
"""
验证 MLT_TSMOM 核心创新——直接优化夏普比的损失函数。

对比三种因子组合加权方案在滚动回测中的表现：
  A. 等权 (1/N)
  B. IC 加权 (按历史 IC 均值)
  C. Sharpe 优化 (直接优化组合 Sharpe，MLT_TSMOM 核心)

数据范围：2024-01-01 ~ 2025-12-31
滚动窗口：6 个月训练 + 1 个月测试

用法:
  uv run python3 scripts/research/verify_mtl_tsmom_loss.py
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from scipy.optimize import minimize
from scipy.stats import ttest_1samp

from analysis_v2.core.cli_output import done, header, print_table, subheader
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


# ── 配置 ──────────────────────────────────────────────────────────────

FACTOR_NAMES: list[str] = [
    "price_1m",
    "flow_net_mom_20",
    "corr_c10_amt20",
    "corr_c10_only",
    "defense_price_stability",
]
START = "2024-01-01"
END = "2025-12-31"
TRAIN_MONTHS = 6
TC = 0.0003
N_ANN = 252

SCHEMES = ["A-等权", "B-IC加权", "C-Sharpe优化"]


# ══════════════════════════════════════════════════════════════════════
#  MLT_TSMOM 核心损失函数
# ══════════════════════════════════════════════════════════════════════


def calc_sharpe_ratio(returns: np.ndarray, n: int = N_ANN) -> float:
    if len(returns) < 2:
        return 0.0
    m, s = returns.mean(), returns.std()
    return m / s * np.sqrt(n) if s > 1e-10 else 0.0


def share_loss(
    theta: np.ndarray,
    returns: np.ndarray,
    prev_weight: np.ndarray | None = None,
    tc: float = TC,
) -> float:
    """直接优化夏普比的损失函数（MLT_TSMOM 核心创新）。

    将未约束参数 theta 通过 softmax 映射为因子权重，
    计算加权组合收益的负夏普比作为优化目标。

    Args:
        theta: (N,) 未约束参数
        returns: (T, N) 因子收益矩阵
        prev_weight: (N,) 上一期权重，用于计算调仓成本
        tc: 单边交易成本

    Returns:
        负夏普比（最小化即最大化夏普比）
    """
    w = _softmax(theta)
    port = returns @ w

    if prev_weight is not None:
        turnover = float(np.abs(w - prev_weight).sum())
        port[0] -= turnover * tc

    return -calc_sharpe_ratio(port, N_ANN)


def _softmax(theta: np.ndarray) -> np.ndarray:
    t = np.clip(theta, -500.0, 500.0) - theta.max()
    e = np.exp(t)
    return e / (e.sum() + 1e-15)


# ══════════════════════════════════════════════════════════════════════
#  辅助函数
# ══════════════════════════════════════════════════════════════════════


def _compute_perf(rets: np.ndarray) -> dict[str, Any]:
    n = len(rets)
    sharpe = calc_sharpe_ratio(rets, N_ANN)
    ann_ret = float(rets.mean()) * N_ANN
    ann_vol = float(rets.std()) * np.sqrt(N_ANN)
    cum = np.cumprod(1 + rets)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    mdd = float(dd.min())
    wr = float((rets > 0).mean())
    t_stat, p_val = ttest_1samp(rets, 0)
    return {
        "年化收益": f"{ann_ret * 100:.2f}%",
        "年化波动": f"{ann_vol * 100:.2f}%",
        "夏普比": f"{sharpe:.3f}",
        "最大回撤": f"{mdd * 100:.1f}%",
        "胜率": f"{wr * 100:.1f}%",
        "t统计量": f"{t_stat:.3f}",
        "p值": f"{p_val:.4f}",
        "天数": n,
    }


def _load_data(
    cache: FactorCache,
    eval_tool: FactorEval,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    factors_raw, returns_raw = cache.with_returns(FACTOR_NAMES, START, END)
    if not factors_raw or returns_raw.empty:
        print("  ✗ 数据加载失败（检查 data_cache/）")
        sys.exit(1)

    returns = returns_raw / 100.0
    print(f"  已加载 {len(factors_raw)} 因子, {len(returns)} 交易日")

    ls_data: dict[str, pd.Series] = {}
    ic_data: dict[str, pd.Series] = {}
    for name in FACTOR_NAMES:
        f = factors_raw.get(name)
        if f is None or f.empty:
            logger.warning("因子 %s 无数据，跳过", name)
            continue
        ls_data[name] = eval_tool.long_short(f, returns)
        ic_data[name] = eval_tool.ic(f, returns)

    ls_df = pd.DataFrame(ls_data).dropna()
    ic_df = pd.DataFrame(ic_data)

    print(f"  LS 收益矩阵: {ls_df.shape}  (日度 × 因子)")
    print(f"  IC 矩阵:     {ic_df.shape}")

    if ls_df.shape[1] < 2:
        print("  ✗ 有效因子不足 2 个")
        sys.exit(1)

    print(f"  因子 LS 收益相关性:\n{ls_df.corr().round(3).to_string()}\n")
    return ls_df, ic_df


def _optimize_sharpe_weights(
    train_r: np.ndarray,
    prev_w: np.ndarray,
    n_factors: int,
) -> np.ndarray:
    rng = np.random.default_rng(42)
    theta0 = rng.standard_normal(n_factors) * 0.01

    def _loss(theta: np.ndarray) -> float:
        return share_loss(theta, train_r, prev_w, TC)

    try:
        res = minimize(
            _loss,
            theta0,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-12},
        )
        return _softmax(res.x)
    except Exception as e:
        logger.warning("Sharpe 优化失败 (%s) → 退化为等权", e)
        return np.ones(n_factors) / n_factors


def _run_rolling_window(
    ls_df: pd.DataFrame,
    ic_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, list[np.ndarray]]]:
    dates = pd.Series(ls_df.index)
    months = dates.dt.to_period("M").unique()
    n_factors = ls_df.shape[1]

    records: list[dict[str, Any]] = []
    weight_log: dict[str, list[np.ndarray]] = {s: [] for s in SCHEMES}
    prev_w: dict[str, np.ndarray] = {s: np.ones(n_factors) / n_factors for s in SCHEMES}

    for i in range(TRAIN_MONTHS, len(months) - 1):
        train_months = months[i - TRAIN_MONTHS : i]
        test_month = months[i]

        train_msk = dates.dt.to_period("M").isin(train_months)
        test_msk = dates.dt.to_period("M") == test_month

        train_idx = ls_df.index[train_msk]
        test_idx = ls_df.index[test_msk]

        if len(train_idx) < 20 or len(test_idx) < 3:
            continue

        train_r = ls_df.loc[train_idx].values
        test_r = ls_df.loc[test_idx].values
        train_ic = ic_df.loc[train_idx]

        w_a = np.ones(n_factors) / n_factors

        mean_ics = train_ic.mean().values
        pos_ics = np.maximum(mean_ics, 0)
        w_b = (
            pos_ics / pos_ics.sum()
            if pos_ics.sum() > 1e-10
            else prev_w["B-IC加权"].copy()
        )

        w_c = _optimize_sharpe_weights(train_r, prev_w["C-Sharpe优化"], n_factors)

        for scheme, w in (("A-等权", w_a), ("B-IC加权", w_b), ("C-Sharpe优化", w_c)):
            weight_log[scheme].append(w)
            port = test_r @ w
            turnover = float(np.abs(w - prev_w[scheme]).sum())
            port[0] -= turnover * TC
            records.append(
                {
                    "scheme": scheme,
                    "test_month": str(test_month),
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "returns": port,
                    "weights": w.tolist(),
                    "turnover": turnover,
                }
            )
            prev_w[scheme] = w.copy()

    print(f"  回测完成: {len(records)} 个方案×月记录")
    if not records:
        print("  ✗ 无有效回测窗口")
        sys.exit(1)
    return records, weight_log


def _print_perf_table(records: list[dict[str, Any]]) -> None:
    perf_rows = []
    for scheme in SCHEMES:
        rows = [r for r in records if r["scheme"] == scheme]
        all_rets = np.concatenate([r["returns"] for r in rows])
        if len(all_rets) < 5:
            continue
        info = _compute_perf(all_rets)
        info["方案"] = scheme
        info["月数"] = len(rows)
        info["平均换手"] = f"{np.mean([r['turnover'] for r in rows]):.2f}"
        perf_rows.append(info)

    print_table(pd.DataFrame(perf_rows).set_index("方案"), "全区间绩效对比")


def _print_weight_table(
    weight_log: dict[str, list[np.ndarray]],
) -> None:
    weight_rows = []
    for scheme in SCHEMES:
        w_arr = np.array(weight_log[scheme])
        if len(w_arr) == 0:
            continue
        w_mean = w_arr.mean(axis=0)
        w_std = w_arr.std(axis=0)
        row: dict[str, str] = {"方案": scheme}
        for j, name in enumerate(FACTOR_NAMES):
            row[name] = f"{w_mean[j] * 100:.1f}% ± {w_std[j] * 100:.1f}%"
        weight_rows.append(row)

    print_table(pd.DataFrame(weight_rows).set_index("方案"), "平均权重（全期）")


def _print_monthly_sharpe(records: list[dict[str, Any]]) -> None:
    subheader("月度夏普比统计")
    ms_rows = []
    for scheme in SCHEMES:
        srs = [
            calc_sharpe_ratio(r["returns"], N_ANN)
            for r in records
            if r["scheme"] == scheme
        ]
        if not srs:
            continue
        arr = np.array(srs)
        ms_rows.append(
            {
                "方案": scheme,
                "均值": f"{arr.mean():.3f}",
                "中位数": f"{np.median(arr):.3f}",
                "正夏普比": f"{(arr > 0).mean() * 100:.0f}%",
                "最佳": f"{arr.max():.2f}",
                "最差": f"{arr.min():.2f}",
            }
        )
    print_table(pd.DataFrame(ms_rows).set_index("方案"), "月度夏普比分布")


def _print_beat_rates(records: list[dict[str, Any]]) -> None:
    subheader("Sharpe 优化方案 vs 基准")
    beat_a, beat_b = 0, 0
    a_recs = [r for r in records if r["scheme"] == "A-等权"]
    b_recs = [r for r in records if r["scheme"] == "B-IC加权"]
    c_recs = [r for r in records if r["scheme"] == "C-Sharpe优化"]
    total = len(a_recs)
    for a_rec, b_rec, c_rec in zip(a_recs, b_recs, c_recs, strict=True):
        sr_a = calc_sharpe_ratio(a_rec["returns"], N_ANN)
        sr_b = calc_sharpe_ratio(b_rec["returns"], N_ANN)
        sr_c = calc_sharpe_ratio(c_rec["returns"], N_ANN)
        if sr_c > sr_a:
            beat_a += 1
        if sr_c > sr_b:
            beat_b += 1

    print(f"  C 优于 A (等权): {beat_a}/{total} = {beat_a / total * 100:.0f}%")
    print(f"  C 优于 B (IC加权): {beat_b}/{total} = {beat_b / total * 100:.0f}%")


# ══════════════════════════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════════════════════════


def main() -> None:
    header("MLT_TSMOM 损失函数验证 — 直接优化夏普比")

    cache = FactorCache()
    eval_tool = FactorEval()

    print(f"\n  因子 ({len(FACTOR_NAMES)}): {', '.join(FACTOR_NAMES)}")
    print(f"  时间: {START} → {END}")
    print(f"  训练窗口: {TRAIN_MONTHS} 个月／测试: 1 个月")
    print(f"  交易成本: {TC * 10000:.0f}‱ / 边")

    subheader("1/4 加载因子与收益率面板")
    ls_df, ic_df = _load_data(cache, eval_tool)

    subheader("2/4 计算因子 LS 收益与日度 IC")
    print(f"  LS 收益矩阵: {ls_df.shape}  IC 矩阵: {ic_df.shape}")

    subheader("3/4 滚动回测")
    records, weight_log = _run_rolling_window(ls_df, ic_df)

    header("4/4 结果汇总")
    _print_perf_table(records)
    _print_weight_table(weight_log)
    _print_monthly_sharpe(records)
    _print_beat_rates(records)

    done("验证完成")


if __name__ == "__main__":
    main()
