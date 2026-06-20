"""
Evaluator 统一入口

整合 quality_gate, fdr, overfitting, adversarial, anti_overfit,
monitoring, scoring 模块
"""

from __future__ import annotations

import logging
import pathlib
from typing import TYPE_CHECKING, Any

from .adversarial import AdversarialValidator
from .anti_overfit import AntiOverfitDetector
from .fdr import FDRController
from .monitoring import FactorMonitor
from .overfitting import OverfittingDetector
from .panel_utils import build_factor_panel, build_returns_panel
from .quality_gate import QualityGate
from .scoring import FactorScorer
from .types import (
    EvaluationResult,
    MonitoringAlert,
    QualityGateResult,
    RollingMonitorResult,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


class Evaluator:
    """
    因子评估统一入口。

    使用示例:

        evaluator = Evaluator()

        # 单个因子评估
        result = evaluator.evaluate(factor_df, close_data, factor_name="pe_ratio")
        print(result.summary())
        result.plot_tear_sheet("pe_ratio.png")

        # 批量评估
        results = evaluator.evaluate_batch(factors_data, close_data)
        ranking = FactorSelector.select(results, min_score=60)

        # 生产监控
        alerts = evaluator.monitor(factor_id="pe_ratio", ic_series=..., ...)
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        output_dir: str | None = None,
    ):
        self.config = config or {}
        from analysis_v2.core.config import TEMP_DIR
        self.output_dir = pathlib.Path(output_dir) if output_dir else TEMP_DIR / "evaluation"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Ensure sub-configs are never None — pass empty dict so components
        # fall back to their own defaults
        qg_cfg = self.config.get("quality_gate")
        if qg_cfg is None:
            qg_cfg = {}
        self._quality_gate = QualityGate(qg_cfg)

        fdr_cfg = self.config.get("fdr")
        if fdr_cfg is None:
            fdr_cfg = {}
        self._fdr = FDRController(fdr_cfg)

        of_cfg = self.config.get("overfitting")
        if of_cfg is None:
            of_cfg = {}
        self._overfitting = OverfittingDetector(of_cfg)

        monitor_cfg = self.config.get("monitoring")
        self._monitor = FactorMonitor(
            alert_thresholds=monitor_cfg,
            lookback_window=self.config.get("lookback_window", 63),
        )
        self._scorer = FactorScorer(
            weights=self.config.get("scoring_weights"),
        )

    def evaluate(
        self,
        factor_data: Any,
        close_data: pd.DataFrame,
        factor_name: str = "factor",
        periods: tuple[int, ...] = (1, 5, 10, 20),
        *,
        do_adversarial: bool = True,
        do_anti_overfit: bool = True,
    ) -> EvaluationResult:
        """
        完整因子评估流程。

        Args:
            factor_data: 因子数据 (DataFrame, Dict, FactorResult)
            close_data: 收盘价 DataFrame (date x symbol)
            factor_name: 因子名称
            periods: 持有期列表
            do_adversarial: 是否执行对抗验证
            do_anti_overfit: 是否执行统计稳健性检验

        Returns:
            EvaluationResult
        """
        fp = build_factor_panel(factor_data, factor_name)
        rp = build_returns_panel(close_data, periods=list(periods))

        result = EvaluationResult(factor_name=factor_name)

        # Phase 1: 现有评估链
        quality = self._quality_gate.validate_factor(
            fp,
            rp,
            factor_name=factor_name,
        )
        result.quality_gate = quality

        score = self._scorer.score(quality, period=periods[0], factor_name=factor_name)
        result.score = score

        oos = self._overfitting.detect_overfitting(fp, rp[periods[0]])
        result.overfitting = oos

        monitor_result = self._rolling_check(quality)
        result.rolling_monitor = monitor_result

        # Phase 2: 对抗验证
        if do_adversarial:
            try:
                validator = AdversarialValidator(fp, rp[periods[0]])
                result.adversarial = validator.run_all()
            except Exception as e:
                logger.warning("Adversarial validation failed: %s", e)

        # Phase 3: 统计稳健性
        if do_anti_overfit:
            try:
                detector = AntiOverfitDetector(fp, rp)
                result.anti_overfit_stats = detector.run_all()
            except Exception as e:
                logger.warning("Anti-overfit detection failed: %s", e)

        return result

    def evaluate_batch(
        self,
        factors_data: dict[str, Any],
        close_data: pd.DataFrame,
        periods: tuple[int, ...] = (1, 5, 10, 20),
    ) -> dict[str, EvaluationResult]:
        """
        批量评估多个因子。

        Args:
            factors_data: {factor_name: factor_data}
            close_data: 收盘价
            periods: 持有期列表

        Returns:
            {factor_name: EvaluationResult}
        """
        results = {}
        for name, fd in factors_data.items():
            try:
                r = self.evaluate(fd, close_data, factor_name=name, periods=periods)
                results[name] = r
            except Exception as e:
                logger.exception(f"Factor '{name}' evaluation failed: {e}")
                err_result = EvaluationResult(factor_name=name, error=str(e))
                err_result.quality_gate = None
                results[name] = err_result
        return results

    def quick_score(
        self,
        factor_data: Any,
        close_data: pd.DataFrame,
        factor_name: str = "factor",
    ) -> dict[str, str | float]:
        """
        快速评分（只算 IC + 分组收益，适合大量因子初步筛选）。
        """
        fp = build_factor_panel(factor_data, factor_name)
        rp = build_returns_panel(close_data, periods=[1])
        qg = self._quality_gate.validate_factor(fp, rp, factor_name=factor_name)
        score = self._scorer.score(qg, period=1, factor_name=factor_name)
        return {
            "factor_name": factor_name,
            "ic_mean": qg.ic_analysis.ic_mean,
            "ic_ir": qg.ic_analysis.ic_ir,
            "spread_return": qg.group_analysis.spread_return,
            "annualized_spread": qg.group_analysis.annualized_spread,
            "total_score": score.total_score,
            "grade": score.grade,
        }

    def monitor(
        self,
        factor_id: str,
        ic_series: pd.Series | None = None,
        coverage_series: pd.Series | None = None,
        turnover_series: pd.Series | None = None,
        current_values: pd.Series | None = None,
        reference_values: pd.Series | None = None,
        pnl_series: pd.Series | None = None,
    ) -> list[MonitoringAlert]:
        """
        生产监控。
        """
        monitoring_data = {}
        if ic_series is not None:
            monitoring_data["ic_series"] = ic_series
        if coverage_series is not None:
            monitoring_data["coverage_series"] = coverage_series
        if turnover_series is not None:
            monitoring_data["turnover_series"] = turnover_series
        if current_values is not None and reference_values is not None:
            monitoring_data["current_values"] = current_values
            monitoring_data["reference_values"] = reference_values
        if pnl_series is not None:
            monitoring_data["pnl_series"] = pnl_series

        return self._monitor.run_comprehensive_monitoring(factor_id, monitoring_data)

    def apply_fdr(
        self,
        results: list[QualityGateResult],
        alpha: float = 0.05,
    ) -> list[QualityGateResult]:
        """对多个因子结果做 FDR 校正。"""
        if not results:
            return results

        p_values = []
        valid_indices = []

        for i, r in enumerate(results):
            p = r.ic_analysis.ic_significance
            if 0 < p < 1:
                p_values.append(p)
                valid_indices.append(i)

        if not p_values:
            return results

        old_alpha = self._fdr.config.get("alpha")
        self._fdr.config["alpha"] = alpha
        try:
            fdr_result = self._fdr.correct_multiple_testing(p_values)
        finally:
            if old_alpha is not None:
                self._fdr.config["alpha"] = old_alpha
            else:
                del self._fdr.config["alpha"]

        updated = list(results)
        from .types import ICResult, QualityGateResult
        for idx, rej, fdr_p in zip(valid_indices, fdr_result.rejected, fdr_result.corrected_pvalues):
            result = updated[idx]
            ic = result.ic_analysis
            updated_ic = ICResult(
                ic_mean=ic.ic_mean,
                ic_std=ic.ic_std,
                ic_ir=ic.ic_ir,
                ic_positive_ratio=ic.ic_positive_ratio,
                ic_significance=fdr_p,
                rolling_ic=ic.rolling_ic,
                ic_decay=ic.ic_decay,
                ic_by_period=ic.ic_by_period,
                ic_half_life=ic.ic_half_life,
                ic_ci_lower=ic.ic_ci_lower,
                ic_ci_upper=ic.ic_ci_upper,
                ic_nw_t_stat=ic.ic_nw_t_stat,
                ic_nw_p_value=ic.ic_nw_p_value,
                monthly_ic=ic.monthly_ic,
            )
            new_status = result.status
            warnings = list(result.warnings)
            recs = list(result.recommendations)
            if not rej and result.status == "PASSED":
                new_status = "WARNING"
                warnings.append(f"FDR 校正未通过 (adjusted p={fdr_p:.4f})")
                recs.append("多重比较后不再显著，考虑降低因子数量或提高阈值")

            updated[idx] = QualityGateResult(
                status=new_status,
                ic_analysis=updated_ic,
                group_analysis=result.group_analysis,
                stability_analysis=result.stability_analysis,
                capacity_analysis=result.capacity_analysis,
                warnings=warnings,
                recommendations=recs,
            )
        return updated

    def _rolling_check(
        self,
        qg_result: QualityGateResult,
    ) -> RollingMonitorResult:
        """计算滚动监控指标。"""
        ic = qg_result.ic_analysis
        grp = qg_result.group_analysis

        ic_series = ic.rolling_ic
        spread_series = grp.cumulative_returns

        r = RollingMonitorResult()
        if ic_series is not None and len(ic_series) > 20:
            roll_win = 20
            r.roll_ic = float(ic_series.rolling(roll_win).mean().iloc[-1])
            roll_std = ic_series.rolling(roll_win).std().iloc[-1]
            r.roll_ir = r.roll_ic / roll_std if roll_std != 0 else 0.0
            r.win_rate = float((ic_series > 0).mean())
            n = len(ic_series.dropna())
            if n > 0 and ic_series.std() != 0:
                r.roll_t = r.roll_ic / (ic_series.std() / (n**0.5))

        if spread_series is not None and len(spread_series) > 0:
            r.top_std = float(spread_series.std())
            r.neg_day = float((spread_series < 0).mean())

        return r
