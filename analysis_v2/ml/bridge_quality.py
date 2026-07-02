"""ml → evaluation QualityGate 桥接

将 evaluation 模块的多维质量门禁（IC、分组收益、稳定性、容量）
暴露给 ml 模块的因子筛选流程使用。

用法:
    from analysis_v2.ml.bridge_quality import screen_factors_with_quality_gate

    good, neg, results = screen_factors_with_quality_gate(
        df=panel, factor_names=all_factors,
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import TEMP_ML_V3_DIR
from analysis_v2.evaluation.statistics.quality_gate import QualityGate

logger = logging.getLogger(__name__)


def screen_factors_with_quality_gate(
    df: pd.DataFrame,
    factor_names: list[str],
    label_col: str = "label",
    date_col: str = "trade_date",
    min_score: float = 40.0,
    min_status: str = "WARNING",
    verbose: bool = False,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """用 QualityGate 对因子做多维度筛选。

    Args:
        df: long-format DataFrame，含 date_col / factor columns / label_col
        factor_names: 候选因子列名
        label_col: 标签列
        date_col: 日期列
        min_score: 最低综合得分 (0-100)
        min_status: 最低状态 (PASSED / WARNING / FAILED)
        verbose: 是否打印详细

    Returns:
        (good_factors, neg_factors, gate_results)
        - good_factors: 通过筛选的因子
        - neg_factors: 需要取反的因子(负向IC)
        - gate_results: 每个因子的 QualityGateResult
    """
    gate = QualityGate()
    gate_results: dict[str, Any] = {}
    good_factors: list[str] = []
    neg_factors: list[str] = []

    status_rank = {"PASSED": 2, "WARNING": 1, "FAILED": 0}
    min_rank = status_rank.get(min_status, 0)

    for factor in factor_names:
        if factor not in df.columns:
            continue

        # 从 long format pivot 成 panel (date x symbol)
        factor_panel = df.pivot_table(
            index=date_col, columns="instrument", values=factor
        ).dropna(how="all")
        returns_panel = df.pivot_table(
            index=date_col, columns="instrument", values=label_col
        ).dropna(how="all")

        if len(factor_panel) < 10 or len(returns_panel) < 10:
            continue

        try:
            result = gate.validate_factor(
                factor_panel=factor_panel,
                returns_panel={1: returns_panel},
                factor_name=factor,
            )
        except Exception as e:
            logger.debug("QualityGate 跳过 %s: %s", factor, e)
            continue

        gate_results[factor] = result

        result_rank = status_rank.get(result.status, -1)
        if result_rank >= min_rank and result.score >= min_score:
            if result.ic_analysis.ic_mean < 0:
                neg_factors.append(factor)
            good_factors.append(factor)

        if verbose:
            ic = result.ic_analysis
            grp = result.group_analysis
            print(
                f"  {factor[:36]:36s} "
                f"score={result.score:5.1f} "
                f"status={result.status:7s} "
                f"IC_IR={ic.ic_ir:.4f} "
                f"spread={grp.spread_return:.4f} "
                f"mono={grp.monotonicity:.2f}"
            )

    logger.info(
        "QualityGate 筛选: %d → %d 个因子通过 (neg=%d)",
        len(factor_names),
        len(good_factors),
        len(neg_factors),
    )
    return good_factors, neg_factors, gate_results


def cache_factor_quality_gate(
    df: pd.DataFrame,
    factor_names: list[str],
    output_path: str | Path | None = None,
    **kwargs,
) -> str:
    """运行 QualityGate 筛选并将结果缓存到 CSV。

    替代 factor_ic_2024.csv 的多维评估版本。
    """
    if output_path is None:
        output_path = str(TEMP_ML_V3_DIR / "factor_quality_gate.csv")
    good, neg, results = screen_factors_with_quality_gate(
        df, factor_names, verbose=False, **kwargs
    )

    rows = []
    for name, r in results.items():
        rows.append(
            {
                "factor": name,
                "score": r.score,
                "status": r.status,
                "ic_mean": r.ic_analysis.ic_mean,
                "ic_std": r.ic_analysis.ic_std,
                "ic_ir": r.ic_analysis.ic_ir,
                "ic_positive_ratio": r.ic_analysis.ic_positive_ratio,
                "ic_significance": r.ic_analysis.ic_significance,
                "ic_half_life": r.ic_analysis.ic_half_life,
                "ic_decay": r.ic_analysis.ic_decay,
                "spread_return": r.group_analysis.spread_return,
                "monotonicity": r.group_analysis.monotonicity,
                "seasonality_score": r.stability_analysis.seasonality_score,
                "turnover_ratio": r.stability_analysis.turnover_ratio,
                "coverage_ratio": r.capacity_analysis.coverage_ratio,
                "warnings": "; ".join(r.warnings),
                "is_neg": name in neg,
            }
        )

    pd.DataFrame(rows).to_csv(output_path, index=False)
    logger.info("QualityGate 结果已缓存到 %s (%d 个因子)", output_path, len(rows))
    return output_path
