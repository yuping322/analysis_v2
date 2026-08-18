"""条件 IC 计算 — 在指定条件下计算截面 IC，评估因子在特定市场状态下的预测能力。

与 cross_sectional_ic 接口对齐，接收因子面板和收益面板。
条件子集 IC 通过把 condition=False 的格子置 NaN，再调用 cross_sectional_ic
(IC 单一源)实现，避免在 evaluation/ 内重新实现 spearmanr/pearsonr。

本文件下半部分（build_eligibility_mask / scan_factor_library 等）是 Beta+Alpha
策略 Alpha 层增强方案（docs/design/beta_alpha_alpha_enhancement_plan_20260720.md
W1.1）新增的行业内条件 IC 扫描能力，复用上面的 compute_conditional_ic 作为
2-D mask 条件 IC 的唯一实现，不重新写 masking 逻辑：

研究档案（research_old_backup/archive/etf_to_stock_beta_alpha/ v11-v19）一直用
"端到端回测 Sharpe"筛因子：6 年月度调仓只有约 70 个决策点，统计功效很低，因此
手工只试了不到 15 个因子。这里把评估单位下沉到"在 Beta 层选中行业 ∩ PIT 成分
的截面上算候选因子的条件 IC"，76 个月 × 每月数个行业能攒出远多于 70 个的独立
观测，再用 FDRController 做多重检验校正，可以一次扫描整个 FactorCache。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic, ic_newey_west_tstat
from analysis_v2.evaluation.statistics.significance.fdr import FDRController


def compute_conditional_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    condition_mask: pd.Series | pd.DataFrame,
    condition_name: str | None = None,
    method: str = "rank",
    min_stocks: int = 5,
) -> dict[str, Any]:
    """计算条件 IC 和全样本 IC，对比两者差异。

    Args:
        factor_panel: date × symbol 因子面板
        returns_panel: date × symbol 收益面板
        condition_mask: 布尔 Series（date 索引）或 DataFrame（date × symbol）
        condition_name: 条件名称
        method: 'rank' (Spearman) 或 'pearson'
        min_stocks: 每个截面日期最少股票数

    Returns:
        dict: ic_full_mean, ic_conditional_mean, ic_diff, n_conditional, conditional_pct,
              ic_full_series, ic_conditional_series, condition_name
    """
    # 全样本 IC
    ic_full = cross_sectional_ic(
        factor_panel, returns_panel, method=method, min_stocks=min_stocks
    )
    ic_full_mean = (
        float(ic_full.dropna().mean()) if len(ic_full.dropna()) > 0 else np.nan
    )

    # 条件子集 IC：把 condition=False 的格子置 NaN，交由 cross_sectional_ic
    # (IC 单一源)统一处理 per-date dropna + min_stocks + std 守卫。
    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)
    if len(common_dates) == 0 or len(common_symbols) == 0:
        ic_conditional_series = pd.Series(dtype=float)
    else:
        # 对齐 mask 到 (date × symbol) 网格；缺位视为 False（不计入条件子集）
        if isinstance(condition_mask, pd.Series):
            # 1-D mask：每行（同日）整体开/关
            row_mask = condition_mask.reindex(common_dates).fillna(False).astype(bool)
            keep = pd.DataFrame(
                np.broadcast_to(
                    row_mask.to_numpy()[:, None],
                    (len(common_dates), len(common_symbols)),
                ),
                index=common_dates,
                columns=common_symbols,
            )
        else:
            # 2-D mask：cell 级别开/关
            keep = (
                condition_mask.reindex(index=common_dates, columns=common_symbols)
                .fillna(False)
                .astype(bool)
            )

        f_masked = factor_panel.where(keep)
        r_masked = returns_panel.where(keep)
        ic_conditional_series = cross_sectional_ic(
            f_masked, r_masked, method=method, min_stocks=min_stocks
        )

    ic_conditional_clean = ic_conditional_series.dropna()
    n_total = len(ic_full.dropna())
    n_conditional = len(ic_conditional_clean)
    cond_mean = float(ic_conditional_clean.mean()) if n_conditional > 0 else np.nan

    return {
        "ic_full_mean": ic_full_mean,
        "ic_conditional_mean": cond_mean,
        "ic_diff": cond_mean - ic_full_mean
        if not (np.isnan(cond_mean) or np.isnan(ic_full_mean))
        else np.nan,
        "n_conditional": n_conditional,
        "conditional_pct": n_conditional / n_total if n_total > 0 else 0.0,
        "ic_full_series": ic_full,
        "ic_conditional_series": ic_conditional_series,
        "condition_name": condition_name or "unnamed",
    }


def build_eligibility_mask(
    dates: pd.DatetimeIndex,
    symbols: pd.Index,
    eligible_by_date: dict[str, set[str]],
) -> pd.DataFrame:
    """把"每个调仓日的合格股票集合"展开成 date × symbol 的 2-D 条件 mask。

    产出的 DataFrame 可以直接作为 compute_conditional_ic 的 condition_mask
    参数（2-D cell 级别分支）。

    Args:
        dates: 因子/收益面板的日期索引（决定输出面板的行）。
        symbols: 因子/收益面板的股票列索引（决定输出面板的列）。
        eligible_by_date: {date_str(YYYY-MM-DD): set(symbol)}，通常来自
            "Beta 层当月选中行业 ∩ HS300 PIT 成分"（与
            analysis_v2.backtesting.etf_backtest.run_beta_alpha 内部
            ind_map/hb_pit 拼出的候选集合口径一致）。调仓日之间的日期
            前向填充上一个调仓日的合格集合，对齐 run_beta_alpha 月末
            调仓、日间持仓不变的逻辑。
    """
    mask = pd.DataFrame(False, index=dates, columns=symbols)
    if not eligible_by_date:
        return mask

    sorted_keys = sorted(eligible_by_date)
    for d in dates:
        d_str = str(d)[:10]
        candidates = [k for k in sorted_keys if k <= d_str]
        if not candidates:
            continue
        eligible = eligible_by_date[candidates[-1]]
        cols = mask.columns.intersection(list(eligible))
        mask.loc[d, cols] = True
    return mask


@dataclass
class FactorScanResult:
    """单个候选因子的行业内条件 IC 扫描结果。"""

    factor: str
    ic_mean: float
    ic_ir: float
    n_dates: int
    t_stat: float
    p_value: float
    corr_with_reference: float | None = None
    p_value_fdr: float | None = None
    fdr_significant: bool | None = None


def scan_factor_library(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    eligibility_mask: pd.DataFrame,
    reference_panel: pd.DataFrame | None = None,
    fdr_alpha: float = 0.05,
    method: str = "rank",
    min_stocks: int = 5,
) -> pd.DataFrame:
    """批量评估因子库的行业内条件 IC，做 FDR 多重检验校正，按 |IC IR| 降序返回。

    是 Beta+Alpha 方案 W1.2（1432 因子全库扫描）的执行入口：调用方从
    FactorCache.list_available() + FactorCache.get() 拼出 factor_panels，
    传进来即可拿到一张"行业内条件 IC 榜单"。

    每个因子调用一次 compute_conditional_ic（2-D mask 分支）取得条件 IC
    序列，再用 ic_newey_west_tstat 算 HAC 稳健显著性——不重新实现相关系数
    或掩码逻辑，只是在其结果上叠加"批量 + 显著性 + FDR"。

    Args:
        reference_panel: 参照因子面板（如 VPT20）。若提供，对每个候选因子
            额外算"候选因子 vs 参照因子"的截面秩相关均值，用于筛选方案里
            要求的"|corr| < 0.3 的低相关因子"（阈值判断交给调用方）。
    """
    rows: list[FactorScanResult] = []
    for name, panel in factor_panels.items():
        result = compute_conditional_ic(
            panel,
            returns_panel,
            eligibility_mask,
            condition_name=name,
            method=method,
            min_stocks=min_stocks,
        )
        ic_cond_series = result["ic_conditional_series"].dropna()
        t_stat, p_value = ic_newey_west_tstat(ic_cond_series)
        ic_std = float(ic_cond_series.std()) if len(ic_cond_series) > 1 else 0.0
        ic_ir = (
            float(result["ic_conditional_mean"] / ic_std)
            if ic_std > 1e-12 and not np.isnan(result["ic_conditional_mean"])
            else 0.0
        )

        corr_with_reference = None
        if reference_panel is not None:
            ref_result = compute_conditional_ic(
                reference_panel,
                panel,
                eligibility_mask,
                method=method,
                min_stocks=min_stocks,
            )
            ref_series = ref_result["ic_conditional_series"].dropna()
            corr_with_reference = float(ref_series.mean()) if len(ref_series) else None

        rows.append(
            FactorScanResult(
                factor=name,
                ic_mean=result["ic_conditional_mean"],
                ic_ir=ic_ir,
                n_dates=result["n_conditional"],
                t_stat=t_stat,
                p_value=p_value,
                corr_with_reference=corr_with_reference,
            )
        )

    df = pd.DataFrame([r.__dict__ for r in rows])
    if df.empty:
        return df

    valid_p = df["p_value"].fillna(1.0).clip(0, 1)
    fdr_result = FDRController(config={"alpha": fdr_alpha}).correct_multiple_testing(
        valid_p.to_numpy()
    )
    df["p_value_fdr"] = fdr_result.corrected_pvalues
    df["fdr_significant"] = fdr_result.rejected

    return df.reindex(df["ic_ir"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )
