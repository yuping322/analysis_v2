"""Internal — legacy full evaluator. Use UnifiedEvaluator from evaluation.unified instead."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from analysis_v2.evaluation.batch_audit import run_batch_audit
from analysis_v2.evaluation.candidate import FactorCandidate
from analysis_v2.evaluation.certificate import (
    BatchEvaluationReport,
    FactorEvaluationCertificate,
)
from analysis_v2.evaluation.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig
from analysis_v2.evaluation.neutralized_ic import compute_neutralized_ic
from analysis_v2.evaluation.oos_certificate import (
    OOSGateConfig,
    OOSValidationConfig,
    generate_oos_certificate,
)
from analysis_v2.evaluation.orthogonality import compute_orthogonality
from analysis_v2.evaluation.panel_utils import build_factor_panel, build_returns_panel
from analysis_v2.evaluation.pit_audit import run_pit_audit

if TYPE_CHECKING:
    import pandas as pd

    from analysis_v2.backtesting.walk_forward import PurgedWalkForwardConfig

logger = logging.getLogger(__name__)


@dataclass
class FullEvaluationConfig:
    periods: tuple[int, ...] = (1, 5, 10, 20)
    min_oos_windows: int = 3
    min_oos_sharpe: float = 0.3
    max_decay: float = 0.7
    min_direction_consistency: float = 0.6
    min_coverage: float = 0.6
    max_drawdown: float = -0.4
    min_cost_adjusted_sharpe: float = 0.0
    top_k: int = 30
    rebalance: str = "weekly"
    commission: float = 0.0003
    slippage: float = 0.0005
    stamp_tax: float = 0.001
    max_single_weight: float = 0.1
    do_pit_audit: bool = True
    do_neutralized_ic: bool = False
    do_orthogonality: bool = True
    do_batch_audit: bool = True
    oos_config: PurgedWalkForwardConfig | None = None
    evaluator_config: dict[str, Any] = field(default_factory=dict)


class FullFactorEvaluator:
    def __init__(self, config: FullEvaluationConfig | None = None):
        self.config = config or FullEvaluationConfig()
        unified_cfg = UnifiedConfig(
            periods=self.config.periods,
            do_backtest=False,
            enabled_gates=["quality_gate"],
        )
        self._unified = UnifiedEvaluator(config=unified_cfg)
        warnings.warn(
            "FullFactorEvaluator is deprecated — use UnifiedEvaluator from evaluation.unified instead. "
            "This class will be removed in v2.0.",
            DeprecationWarning, stacklevel=2,
        )

    def evaluate_candidate(
        self,
        candidate: FactorCandidate | dict[str, Any],
        factor_data: pd.DataFrame | dict[str, pd.DataFrame],
        close_data: pd.DataFrame,
        *,
        benchmark: pd.Series | None = None,
    ) -> FactorEvaluationCertificate:
        cand = candidate if isinstance(candidate, FactorCandidate) else FactorCandidate.from_dict(candidate)
        try:
            factor_panel = build_factor_panel(factor_data, cand.name)
            factor_panel = factor_panel * cand.direction
            spec = FactorSpec(
                name=cand.name, panel=factor_panel, horizon=int(cand.horizon or 1)
            )
            cert = self._unified.evaluate(spec, close_data=close_data)
            from analysis_v2.backtesting.factor_strategy import (
                FactorStrategyConfig,
                run_factor_strategy_backtest,
            )
            strategy_config = FactorStrategyConfig(
                top_k=self.config.top_k,
                rebalance=self.config.rebalance,  # type: ignore[arg-type]
                direction="long",
                commission=self.config.commission,
                slippage=self.config.slippage,
                stamp_tax=self.config.stamp_tax,
                max_single_weight=self.config.max_single_weight,
            )
            strategy_bt = run_factor_strategy_backtest(
                close_data,
                factor_panel,
                config=strategy_config,
                benchmark=benchmark,
            )
            oos = generate_oos_certificate(
                factor_panel,
                close_data,
                config=OOSValidationConfig(
                    horizon=max(int(cand.horizon or 1), 1),
                    walk_forward_config=self.config.oos_config,
                    gate_config=OOSGateConfig(
                        min_windows=self.config.min_oos_windows,
                        min_oos_sharpe=self.config.min_oos_sharpe,
                        max_decay=self.config.max_decay,
                        min_direction_consistency=self.config.min_direction_consistency,
                    ),
                ),
                backtest_fn=self._oos_backtest_fn,
            )

            pit_result = None
            if self.config.do_pit_audit:
                try:
                    pit_result = run_pit_audit(factor_panel, close_data)
                except Exception:
                    logger.debug("PIT audit failed", exc_info=True)

            neutralized_ic = None
            if self.config.do_neutralized_ic:
                try:
                    returns_panel = build_returns_panel(close_data, periods=[cand.horizon])[cand.horizon]
                    neutralized_ic = compute_neutralized_ic(factor_panel, returns_panel)
                except Exception:
                    logger.debug("Neutralized IC failed", exc_info=True)

            return self._build_certificate(cand, cert, strategy_bt, oos, pit_result=pit_result, neutralized_ic=neutralized_ic)
        except Exception as exc:
            return FactorEvaluationCertificate(
                factor_id=cand.factor_id,
                factor_name=cand.name,
                status="fail",
                grade="F",
                qsearch_metrics=cand.qsearch_metrics,
                failure_reasons=[str(exc)],
                metadata=cand.metadata,
            )

    def evaluate_batch(
        self,
        candidates: list[FactorCandidate | dict[str, Any]],
        factors_data: dict[str, pd.DataFrame],
        close_data: pd.DataFrame,
        *,
        benchmark: pd.Series | None = None,
        batch_metadata: dict[str, Any] | None = None,
    ) -> BatchEvaluationReport:
        certificates = []
        for candidate in candidates:
            cand = candidate if isinstance(candidate, FactorCandidate) else FactorCandidate.from_dict(candidate)
            if cand.name not in factors_data:
                certificates.append(
                    FactorEvaluationCertificate(
                        factor_id=cand.factor_id,
                        factor_name=cand.name,
                        status="fail",
                        grade="F",
                        qsearch_metrics=cand.qsearch_metrics,
                        failure_reasons=[f"factor data not found: {cand.name}"],
                        metadata=cand.metadata,
                    )
                )
                continue
            certificates.append(self.evaluate_candidate(cand, {cand.name: factors_data[cand.name]}, close_data, benchmark=benchmark))

        if self.config.do_orthogonality and len(certificates) >= 2:
            try:
                ortho = compute_orthogonality({
                    c.factor_name: factors_data.get(c.factor_name, pd.DataFrame())
                    for c in certificates if c.status != "fail"
                })
                for cert in certificates:
                    cert.orthogonality = ortho.to_dict()
            except Exception:
                logger.debug("Orthogonality check failed", exc_info=True)

        if self.config.do_batch_audit and certificates:
            try:
                p_values = []
                for c in certificates:
                    ic_val = c.ic.get("ic_significance", None)
                    if ic_val is not None and 0 < ic_val < 1:
                        p_values.append(ic_val)
                if p_values:
                    batch_audit = run_batch_audit(p_values)
                    meta = dict(batch_metadata or {})
                    meta["batch_audit"] = batch_audit.to_dict()
                    batch_metadata = meta
            except Exception:
                logger.debug("Batch audit failed", exc_info=True)

        return BatchEvaluationReport.from_certificates(certificates, metadata=batch_metadata)

    def _oos_backtest_fn(self, close: pd.DataFrame, factor: pd.DataFrame, **_: Any) -> Any:
        from analysis_v2.backtesting.factor_strategy import (
            FactorStrategyConfig,
            run_factor_strategy_backtest,
        )
        return run_factor_strategy_backtest(
            close,
            factor,
            config=FactorStrategyConfig(
                top_k=self.config.top_k,
                rebalance=self.config.rebalance,  # type: ignore[arg-type]
                direction="long",
                commission=self.config.commission,
                slippage=self.config.slippage,
                stamp_tax=self.config.stamp_tax,
                max_single_weight=self.config.max_single_weight,
            ),
        ).result

    def _build_certificate(
        self,
        candidate: FactorCandidate,
        cert: Any,
        strategy_bt: Any,
        oos: Any,
        *,
        pit_result: Any = None,
        neutralized_ic: Any = None,
    ) -> FactorEvaluationCertificate:
        qg = cert.quality_gate_result
        bt = strategy_bt.result
        coverage = qg.capacity_analysis.coverage_ratio if qg else 0.0
        failure_reasons = self._failure_reasons(cert, bt, oos, strategy_bt.diagnostics)
        recommendations = self._recommendations(oos, strategy_bt.diagnostics)
        final_score = self._final_score(cert, bt, oos, strategy_bt.diagnostics)
        if failure_reasons:
            status = "fail"
        elif final_score >= 70 and oos.pass_gate:
            status = "pass"
        else:
            status = "watch"
        grade = self._grade(final_score) if status != "fail" else "F"
        return FactorEvaluationCertificate(
            factor_id=candidate.factor_id,
            factor_name=candidate.name,
            status=status,
            grade=grade,
            ic=self._ic_dict(cert),
            oos=oos.to_dict(),
            backtest={
                "total_return": bt.total_return,
                "annual_return": bt.annual_return,
                "sharpe_ratio": bt.sharpe_ratio,
                "max_drawdown": bt.max_drawdown,
                "win_rate": bt.win_rate,
                "trades": bt.trades,
            },
            cost_capacity={
                "avg_turnover": strategy_bt.diagnostics.get("avg_turnover", 0.0),
                "avg_names": strategy_bt.diagnostics.get("avg_names", 0.0),
                "max_single_weight": strategy_bt.diagnostics.get("max_single_weight", 0.0),
                "cost_bps_per_day": strategy_bt.diagnostics.get("cost_bps_per_day", 0.0),
                "coverage_ratio": coverage,
           },
            robustness=self._robustness_dict(cert),
            pit_audit=pit_result.to_dict() if pit_result else {"status": "not_run", "leakage_score": 0.0},
            neutralized_ic=neutralized_ic.to_dict() if neutralized_ic else {},
            qsearch_metrics=candidate.qsearch_metrics,
            final_score=final_score,
            failure_reasons=failure_reasons,
            recommendations=recommendations,
            metadata=candidate.metadata | {"source": candidate.source, "expr": candidate.expr, "universe": candidate.universe, "horizon": candidate.horizon},
        )

    def _failure_reasons(self, cert: Any, bt: Any, oos: Any, diagnostics: dict[str, Any]) -> list[str]:
        qg = cert.quality_gate_result
        coverage = qg.capacity_analysis.coverage_ratio if qg else 0.0
        failures = []
        if qg and qg.status.lower() in {"failed", "fail"}:
            failures.append("quality gate failed")
        if coverage < self.config.min_coverage:
            failures.append(f"coverage {coverage:.1%} < {self.config.min_coverage:.0%}")
        if not oos.pass_gate:
            failures.extend(oos.failure_reasons)
        if bt.max_drawdown < self.config.max_drawdown:
            failures.append(f"max drawdown {bt.max_drawdown:.1%} < {self.config.max_drawdown:.0%}")
        if bt.sharpe_ratio <= self.config.min_cost_adjusted_sharpe:
            failures.append(f"cost-adjusted Sharpe {bt.sharpe_ratio:.2f} <= {self.config.min_cost_adjusted_sharpe}")
        if diagnostics.get("avg_names", 0.0) < 10:
            failures.append("avg holdings < 10")
        return failures

    def _recommendations(self, oos: Any, diagnostics: dict[str, Any]) -> list[str]:
        recommendations = []
        if oos.oos_data_insufficient:
            recommendations.append("extend evaluation history before production use")
        if diagnostics.get("avg_turnover", 0.0) > 1.0:
            recommendations.append("turnover high; test lower rebalance frequency")
        return recommendations

    def _final_score(self, cert: Any, bt: Any, oos: Any, diagnostics: dict[str, Any]) -> float:
        qg = cert.quality_gate_result
        ic_score = _clip_score(abs(qg.ic_analysis.ic_ir if qg else 0.0), 0.0, 1.0)
        oos_score = _clip_score(oos.oos_sharpe, 0.0, 1.5)
        dd_score = _clip_score(1.0 + bt.max_drawdown, 0.5, 1.0)
        consistency_score = _clip_score(oos.direction_consistency, 0.5, 1.0)
        coverage_score = _clip_score(qg.capacity_analysis.coverage_ratio if qg else 0.0, 0.0, 1.0)
        turnover = diagnostics.get("avg_turnover", 0.0)
        turnover_score = _clip_score(1.0 - min(turnover, 1.0), 0.0, 1.0)
        return float(100.0 * (0.25 * ic_score + 0.25 * oos_score + 0.15 * dd_score + 0.15 * consistency_score + 0.1 * coverage_score + 0.1 * turnover_score))

    def _ic_dict(self, cert: Any) -> dict[str, Any]:
        qg = cert.quality_gate_result
        if not qg:
            return {}
        ic = qg.ic_analysis
        grp = qg.group_analysis
        return {
            "ic_mean": ic.ic_mean,
            "ic_ir": ic.ic_ir,
            "ic_positive_ratio": ic.ic_positive_ratio,
            "ic_decay": ic.ic_decay,
            "ic_half_life": ic.ic_half_life,
            "spread_return": grp.spread_return,
            "annualized_spread": grp.annualized_spread,
            "monotonicity": grp.monotonicity,
            "quality_status": qg.status,
        }

    def _robustness_dict(self, cert: Any) -> dict[str, Any]:
        data = {}
        if cert.adversarial_result:
            data["adversarial_score"] = cert.adversarial_result.score
            data["adversarial_recommendation"] = cert.adversarial_result.recommendation
        if cert.anti_overfit_result:
            data["anti_overfit_score"] = cert.anti_overfit_result.score
            data["anti_overfit_recommendation"] = cert.anti_overfit_result.recommendation
        return data

    @staticmethod
    def _grade(score: float) -> str:
        if score >= 85:
            return "A"
        if score >= 70:
            return "B"
        if score >= 55:
            return "C"
        return "D"


def _clip_score(value: float, low: float, high: float) -> float:
    if not np.isfinite(value) or high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))
