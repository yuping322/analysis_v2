"""walk_forward — alpha_lab 风格 walk-forward 评估(sliding-window 内置实现)。

注:仓库 ``mining.walk_forward_eval`` 期望长格式 + 内部 unstack,与 alpha_lab
已就绪的 wide 格式接口不一致。保留 alpha_lab 原生 sliding-window 实现,
后续如需统一可改用 ``evaluation.overfitting._walk_forward_test``。
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic, ic_ir, ic_mean

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardSummary:
    """alpha_lab 风格的 walk-forward 评估结果。"""

    factor_name: str
    expression: str
    n_splits: int
    avg_train_ic_ir: float
    avg_val_ic_ir: float
    overall_ic_ir: float
    consistency_score: float
    passed: bool
    train_results: list[dict[str, Any]] = field(default_factory=list)
    val_results: list[dict[str, Any]] = field(default_factory=list)
    ic_drops: list[float] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def walk_forward_eval(
    name: str,
    expression: str,
    factor_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    n_splits: int = 3,
    train_years: float = 1.0,
    val_years: float = 0.5,
    min_ic_ir: float = 0.3,
    consistency_threshold: float = 0.5,
) -> WalkForwardSummary:
    """对单因子跑 walk-forward 评估(sliding-window)。

    Args:
        name: 因子名
        expression: 表达式
        factor_wide: (date × symbol) 因子宽面板
        returns_wide: (date × symbol) 收益宽面板
        n_splits: 折数
        train_years: 训练年数
        val_years: 验证年数
        min_ic_ir: 通过 IC IR 阈值
        consistency_threshold: consistency 通过阈值

    Returns:
        WalkForwardSummary
    """
    try:
        common_dates = factor_wide.index.intersection(returns_wide.index)
        common_syms = factor_wide.columns.intersection(returns_wide.columns)
        f_w = factor_wide.loc[common_dates, common_syms]
        r_w = returns_wide.loc[common_dates, common_syms]

        ic_series = cross_sectional_ic(f_w, r_w)
        if len(ic_series) < 60:
            return WalkForwardSummary(
                factor_name=name,
                expression=expression,
                n_splits=0,
                avg_train_ic_ir=0.0,
                avg_val_ic_ir=0.0,
                overall_ic_ir=0.0,
                consistency_score=0.0,
                passed=False,
                error=f"insufficient IC series ({len(ic_series)} days)",
            )

        dates = ic_series.dropna().index
        n_total = len(dates)
        train_days = int(train_years * 252)
        val_days = int(val_years * 252)
        window = train_days + val_days
        if window < 60 or n_total < window + 1:
            train_days = max(60, n_total // (n_splits + 1) - 30)
            val_days = max(20, n_total // (n_splits + 1) - train_days)
            window = train_days + val_days

        train_results: list[dict[str, Any]] = []
        val_results: list[dict[str, Any]] = []
        ic_drops: list[float] = []

        for i in range(n_splits):
            start = n_total - (n_splits - i) * window
            train_start = max(0, start)
            train_end = train_start + train_days
            val_end = train_end + val_days
            if val_end > n_total:
                break
            train_dates = dates[train_start:train_end]
            val_dates = dates[train_end:val_end]
            if len(train_dates) < 30 or len(val_dates) < 10:
                continue
            tr_ic = ic_series.loc[train_dates].dropna()
            va_ic = ic_series.loc[val_dates].dropna()
            tr_ir = float(ic_ir(tr_ic)) if tr_ic.std() > 0 else 0.0
            va_ir = float(ic_ir(va_ic)) if va_ic.std() > 0 else 0.0
            tr_mean = float(ic_mean(tr_ic))
            va_mean = float(ic_mean(va_ic))
            drop = (tr_ir - va_ir) / max(abs(tr_ir), 0.01)
            train_results.append(
                {
                    "split": i,
                    "n_dates": len(tr_ic),
                    "ic_mean": tr_mean,
                    "ic_ir": tr_ir,
                }
            )
            val_results.append(
                {
                    "split": i,
                    "n_dates": len(va_ic),
                    "ic_mean": va_mean,
                    "ic_ir": va_ir,
                }
            )
            ic_drops.append(drop)

        if not train_results:
            return WalkForwardSummary(
                factor_name=name,
                expression=expression,
                n_splits=0,
                avg_train_ic_ir=0.0,
                avg_val_ic_ir=0.0,
                overall_ic_ir=0.0,
                consistency_score=0.0,
                passed=False,
                error="no valid splits",
            )

        avg_tr = float(np.mean([r["ic_ir"] for r in train_results]))
        avg_va = float(np.mean([r["ic_ir"] for r in val_results]))
        overall = 0.3 * avg_tr + 0.7 * avg_va

        n_passed = sum(
            1
            for tr, va, drop in zip(train_results, val_results, ic_drops, strict=False)
            if abs(va["ic_ir"]) >= min_ic_ir and drop <= 0.5
        )
        consistency = n_passed / len(train_results)

        return WalkForwardSummary(
            factor_name=name,
            expression=expression,
            n_splits=len(train_results),
            avg_train_ic_ir=avg_tr,
            avg_val_ic_ir=avg_va,
            overall_ic_ir=overall,
            consistency_score=consistency,
            passed=consistency >= consistency_threshold,
            train_results=train_results,
            val_results=val_results,
            ic_drops=ic_drops,
        )
    except Exception as e:
        logger.exception("walk_forward_eval %s failed: %s", name, e)
        return WalkForwardSummary(
            factor_name=name,
            expression=expression,
            n_splits=0,
            avg_train_ic_ir=0.0,
            avg_val_ic_ir=0.0,
            overall_ic_ir=0.0,
            consistency_score=0.0,
            passed=False,
            error=str(e),
        )


__all__ = ["WalkForwardSummary", "walk_forward_eval"]
