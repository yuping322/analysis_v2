"""eval_beta_alpha_v20_credibility.py — W0.1 可信度校准（DSR/PBO）。

对 research_old_backup/archive/etf_to_stock_beta_alpha/ v1-v19 研究留下的
真实归档产物（NAV 序列 + 576 组参数扫描 CSV）做多重检验校正，回答：
"v19 报告的 OOS Sharpe 1.82 折价后还剩多少可信度？"

⚠️ 已知数据缺口（如实报告，不外推填补）：
v19 最终配置（纯 VPT20 Alpha 层）的 NAV 时间序列本身从未被持久化到仓库里，
只有 README 里的汇总数字。本脚本能做的最佳替代是对"确实留有 NAV 的"早期/
中间版本（原始版、修复版、v3_final Beta+Alpha、v3_final Pure Beta）做真实
DSR 校正，作为下界参考；再用 576 组 v3 ETF 参数扫描的截面 Sharpe 分布，
按 Bailey & de Prado (2014) 的期望最大值公式，独立估算"扫描 576 次后, 纯噪音
下预期能刷到多高的 Sharpe"，与实际选中的最优值对比。

用法：
    uv run python3 scripts/eval_beta_alpha_v20_credibility.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.evaluation.statistics.significance.dsr import compute_dsr

ARCHIVE_RESULTS = Path("research_old_backup/archive/etf_to_stock_beta_alpha/results")
OUT_DIR = Path("data_cache/temp/evaluation/beta_alpha_v20")

# 从 v11-v19 研究脚本用 AST 解析出的真实网格大小（见 PR 描述的核对过程）。
# Alpha 层搜索（v11→v19，产生 VPT20 结论的阶段）：
ALPHA_LAYER_TRIALS = {
    "v11_alpha": 24,
    "v12_alpha_mixed": 8,
    "v13_alpha_all9": 18,
    "v13_alpha_v11_rerun": 24,
    "v17_vpt_grid_labels": 5,
    "v17_vpt_multiwindow": 10,
    "v17_rsrs": 8,
    "v18_mom_window": 8,
    "v18_vpt_compound": 8,
    "v18_threefactor": 8,
    "v19_vpt_windows": 8,
    "v19_dual_combos": 7,
}
N_TRIALS_ALPHA_LAYER = sum(ALPHA_LAYER_TRIALS.values())  # ≈ 136

# 加上 Beta 层参数搜索（v1-v4，独立于 alpha 层但共享同一策略血统）：
N_TRIALS_BETA_V3_SCAN = 576  # param_scan_v3.csv 实际行数
N_TRIALS_BETA_V4_SCAN = 288 + 9  # README: v4 基础288组合 + 风控9组合
N_TRIALS_FULL_LINEAGE = (
    N_TRIALS_ALPHA_LAYER + N_TRIALS_BETA_V3_SCAN + N_TRIALS_BETA_V4_SCAN
)


def _load_nav(name: str) -> pd.Series:
    df = pd.read_parquet(ARCHIVE_RESULTS / name)
    s = df.iloc[:, 0]
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def _monthly_returns(nav: pd.Series) -> np.ndarray:
    m = nav.resample("ME").last().dropna()
    return m.pct_change().dropna().to_numpy()


def _annualized_sharpe(monthly_rets: np.ndarray) -> float:
    if len(monthly_rets) < 2 or monthly_rets.std(ddof=1) < 1e-12:
        return 0.0
    return float(monthly_rets.mean() / monthly_rets.std(ddof=1) * np.sqrt(12))


def dsr_on_nav(nav: pd.Series, n_trials: int) -> dict[str, Any]:
    """对一条真实 NAV 序列的月度收益做 DSR 校正。"""
    rets = _monthly_returns(nav)
    raw_sharpe = _annualized_sharpe(rets)
    z, p = compute_dsr(rets, n_trials=n_trials)
    return {
        "n_months": len(rets),
        "raw_annualized_sharpe": round(raw_sharpe, 4),
        "n_trials_assumed": n_trials,
        "dsr_z": round(z, 4),
        "dsr_p_value": round(p, 4),
        "dsr_significant_at_5pct": bool(p < 0.05),
    }


def is_oos_bootstrap_degradation(
    nav: pd.Series, split_date: str, n_bootstrap: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """IS/OOS Sharpe 退化的 bootstrap 检验（NAV 序列版 PBO 类比）。

    平台 compute_pbo() 需要 date×symbol 的 factor_panel/returns_panel
    做逐日截面 IC bootstrap；本环境没有个股/ETF 行情面板可以重建这些截面，
    所以这里退化为对同一条 NAV 序列自身的月度收益做 IS/OOS block bootstrap，
    检验"IS 表现好 OOS 表现差"这个过拟合模式出现的频率——概念上与 PBO 一致，
    但统计单位是收益序列而非因子 IC 序列，不能与 evaluation/statistics/pbo.py
    的输出直接等价，务必在报告里注明。
    """
    rets_all = nav.pct_change().dropna()
    is_rets = rets_all[rets_all.index < split_date]
    oos_rets = rets_all[rets_all.index >= split_date]
    if len(is_rets) < 30 or len(oos_rets) < 15:
        return {"error": "insufficient data for IS/OOS split"}

    is_m = (
        is_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1).dropna().to_numpy()
    )
    oos_m = (
        oos_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1).dropna().to_numpy()
    )

    real_is_sh = _annualized_sharpe(is_m)
    real_oos_sh = _annualized_sharpe(oos_m)

    rng = np.random.RandomState(seed)
    overfit_count = 0
    for _ in range(n_bootstrap):
        boot_is = _annualized_sharpe(rng.choice(is_m, size=len(is_m), replace=True))
        boot_oos = _annualized_sharpe(rng.choice(oos_m, size=len(oos_m), replace=True))
        if boot_is >= real_is_sh and boot_oos < real_oos_sh:
            overfit_count += 1
    pbo_like = overfit_count / n_bootstrap

    return {
        "split_date": split_date,
        "is_months": len(is_m),
        "oos_months": len(oos_m),
        "is_annualized_sharpe": round(real_is_sh, 4),
        "oos_annualized_sharpe": round(real_oos_sh, 4),
        "oos_sharpe_drop": round(real_is_sh - real_oos_sh, 4),
        "pbo_like_score": round(pbo_like, 4),
        "note": (
            "NAV-only bootstrap analogue of PBO, not evaluation/statistics/"
            "pbo.py::compute_pbo (which needs factor/returns panels unavailable "
            "in this environment)."
        ),
    }


def expected_max_sharpe_under_noise(
    observed_sharpes: np.ndarray, n_trials: int
) -> dict[str, Any]:
    """Bailey & de Prado (2014) E[max Sharpe] 闭式解，用于扫描型过拟合诊断。

    与 compute_dsr() 不同：compute_dsr 对单一策略自身的收益/IC 时间序列做
    deflation；这里反过来，用 576 组参数扫描"点估计" Sharpe 的经验截面标准差，
    估计"如果这些差异纯属噪音，预期能刷到的最大 Sharpe 是多少"，
    与实际选中的最优值做对比。是 compute_dsr 内部同一套 gamma/z_max 数学
    的独立实现，因为输入是截面点估计而非时间序列，不能直接调用 compute_dsr。
    """
    sharpes = np.asarray(observed_sharpes, dtype=float)
    sharpes = sharpes[np.isfinite(sharpes)]
    if len(sharpes) < 10:
        return {"error": "insufficient trials"}

    std_sr = float(sharpes.std(ddof=1))
    mean_sr = float(sharpes.mean())
    gamma = 0.5772
    inv_n = 1.0 / n_trials
    z_max_coarse = stats.norm.ppf(1 - inv_n)
    z_max_fine = stats.norm.ppf(1 - inv_n * np.exp(-1))
    e_max_z = (1 - gamma) * z_max_coarse + gamma * z_max_fine
    expected_max_sharpe = mean_sr + e_max_z * std_sr

    return {
        "n_trials": n_trials,
        "empirical_mean_sharpe": round(mean_sr, 4),
        "empirical_std_sharpe": round(std_sr, 4),
        "expected_max_sharpe_under_noise": round(expected_max_sharpe, 4),
        "actual_observed_max_sharpe": round(float(sharpes.max()), 4),
        "actual_exceeds_noise_expectation": bool(sharpes.max() > expected_max_sharpe),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Beta+Alpha W0.1 可信度校准（DSR/PBO）"
    )
    parser.add_argument(
        "--nav-path",
        type=str,
        default=None,
        help=(
            "真实 v19 NAV parquet 路径（通常来自 "
            "analysis-v2 etf backtest --mode beta_alpha 落盘的 "
            "data_cache/temp/research/etf_backtest_beta_alpha_*/nav.parquet）。"
            "提供后会对该 NAV 跑真实 DSR 校正，输出文件名加 _v19_real 后缀。"
            "省略时仅基于 research_old_backup/archive/ 内的归档 NAV 做下界代理。"
        ),
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # trial 计数方法论：v1→v19 真实试验数（脚本顶部硬编码，含 alpha 层 136 + beta v3 576 + beta v4 297）
    report: dict[str, Any] = {
        "trial_count_methodology": {
            "alpha_layer_breakdown": ALPHA_LAYER_TRIALS,
            "n_trials_alpha_layer": N_TRIALS_ALPHA_LAYER,
            "n_trials_beta_v3_scan": N_TRIALS_BETA_V3_SCAN,
            "n_trials_beta_v4_scan": N_TRIALS_BETA_V4_SCAN,
            "n_trials_full_lineage": N_TRIALS_FULL_LINEAGE,
        },
    }

    if args.nav_path:
        # ── 真实 v19 NAV 校准：直接对 1.82 这个数字做 DSR ──
        from pathlib import Path

        nav_path = Path(args.nav_path)
        if not nav_path.exists():
            raise FileNotFoundError(
                f"--nav-path 指定的文件不存在: {nav_path}\n"
                f"先跑: analysis-v2 etf backtest --mode beta_alpha"
            )
        nav_df = pd.read_parquet(nav_path)
        nav_real = nav_df.iloc[:, 0]
        nav_real.index = pd.to_datetime(nav_real.index)
        nav_real = nav_real.sort_index()

        report["v19_real_nav_calibration"] = {
            "nav_path": str(nav_path),
            "n_obs": int(len(nav_real)),
            "period": f"{nav_real.index[0]:%Y-%m-%d} → {nav_real.index[-1]:%Y-%m-%d}",
            "dsr_at_n_trials=alpha_layer": dsr_on_nav(nav_real, N_TRIALS_ALPHA_LAYER),
            "dsr_at_n_trials=full_lineage": dsr_on_nav(nav_real, N_TRIALS_FULL_LINEAGE),
            "pbo_like_split_at_2025_01_01": is_oos_bootstrap_degradation(
                nav_real, "2025-01-01"
            ),
        }
        # 用真实 NAV 的 Sharpe 替换"known_data_gap"——已不再有 gap
        report["conclusion"] = (
            f"v19 真实 NAV 校准完成，DSR 校正向后 Sharpe 见 v19_real_nav_calibration。"
            f"该数字直接对应 README 报告的 OOS Sharpe 1.82，与历史扫描 N_trials="
            f"{N_TRIALS_FULL_LINEAGE} 校正后比较，触发 Gate A 决策。"
        )
        out_path = OUT_DIR / "credibility_v19_real.json"
    else:
        # ── 归档代理校准：复用历史留盘的 NAV 做下界参考 ──
        report["known_data_gap"] = (
            "v19 最终配置（纯 VPT20 Alpha，README 报告 OOS Sharpe 1.82）的 NAV "
            "时间序列未持久化到仓库，只有 README 汇总数字。以下 DSR/PBO 分析基于"
            "确实留有 NAV 的早期/中间版本（作为可信度下界参考），并非直接对 1.82 "
            "这个数字做校正。需要用真实 ETF/HS300 数据重跑 v19 脚本，把 NAV 落盘"
            "后才能对 1.82 本身做直接校正。"
        )

        # ── 1. DSR：对确实留有 NAV 的版本做真实校正 ──
        nav_files = {
            "original_beta_alpha_v1": "nav.parquet",  # README: Sharpe 0.97 (原始版)
            "fixed_beta_alpha": "nav_fixed.parquet",  # README: Sharpe 0.49 (修复版 IS)
            "v3final_beta_alpha_hs300proxy": "nav_beta_alpha.parquet",  # Sharpe 0.65
            "v3final_pure_beta_control": "nav_pure_beta.parquet",  # Sharpe 0.67
            "v3_etf_aggressive": "nav_aggressive.parquet",  # Sharpe 0.73
            "v3_etf_defensive": "nav_defensive.parquet",  # Sharpe 0.72
        }
        dsr_results = {}
        for label, fname in nav_files.items():
            nav = _load_nav(fname)
            dsr_results[label] = {
                "at_n_trials=alpha_layer": dsr_on_nav(nav, N_TRIALS_ALPHA_LAYER),
                "at_n_trials=full_lineage": dsr_on_nav(nav, N_TRIALS_FULL_LINEAGE),
            }
        report["dsr_by_version"] = dsr_results

        # ── 2. IS/OOS bootstrap 退化检验（PBO 类比） ──
        pbo_like_results = {}
        for label, fname in nav_files.items():
            nav = _load_nav(fname)
            # 与 README 一致的 IS/OOS 分界（2020-2024 / 2025-2026）
            pbo_like_results[label] = is_oos_bootstrap_degradation(nav, "2025-01-01")
        report["pbo_like_by_version"] = pbo_like_results

        # ── 3. 576 组 v3 扫描的期望最大值诊断 ──
        scan_csv = ARCHIVE_RESULTS / "param_scan_v3.csv"
        scan_df = pd.read_csv(scan_csv)
        report["v3_576_scan_noise_diagnostic"] = expected_max_sharpe_under_noise(
            scan_df["sharpe_ratio"].to_numpy(), n_trials=len(scan_df)
        )
        out_path = OUT_DIR / "credibility_archive.json"

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Written: {out_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
