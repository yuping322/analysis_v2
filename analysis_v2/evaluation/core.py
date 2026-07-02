"""Evaluator — 因子评估统一入口（已废弃）

此模块已被 UnifiedEvaluator (evaluation.unified) 替代。
仅作为兼容包装保留，将在 v2.0 删除。

迁移指南:
    from analysis_v2.evaluation.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

    # 之前:
    #   evaluator = Evaluator(config={...})
    #   result = evaluator.evaluate(factor_data, close_data, "factor")
    #   score = result.score.total_score

    # 之后:
    #   evaluator = UnifiedEvaluator(config=UnifiedConfig(periods=(1,5,10,20)))
    #   cert = evaluator.evaluate(FactorSpec(name="factor", panel=factor_data), close_data=close_data)
    #   score = cert.score
"""

from __future__ import annotations

import logging
import pathlib
import warnings
from typing import TYPE_CHECKING, Any

from .panel_utils import build_factor_panel, build_returns_panel
from .types import (
    EvaluationResult,
    RollingMonitorResult,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


class Evaluator:
    """因子评估统一入口（已废弃）。

    使用 UnifiedEvaluator (evaluation.unified) 替代。
    将在 v2.0 删除。

    evaluate() 内部委托给 UnifiedEvaluator，返回映射后的 EvaluationResult。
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
        warnings.warn(
            "Evaluator is deprecated \u2014 use UnifiedEvaluator from evaluation.unified instead. "
            "This class will be removed in v2.0.",
            DeprecationWarning, stacklevel=2,
        )

        # 创建内部 UnifiedEvaluator 统一处理评估管道
        from .unified import UnifiedEvaluator
        from .unified_types import UnifiedConfig

        qg_cfg = self.config.get("quality_gate", {})

        unified_cfg = UnifiedConfig(
            periods=tuple(qg_cfg.get("periods", (1, 5, 10, 20))),
            do_backtest=False,
            report_dir=str(self.output_dir),
            export_json=self.config.get("export_json", False),
            export_html=False,
            enabled_gates=self.config.get("enabled_gates", None),
            quality_gate_cfg=qg_cfg,
            oos_cfg=self.config.get("overfitting", {}),
        )
        self._unified = UnifiedEvaluator(config=unified_cfg)

        # 保留 _quality_gate 引用供 engine.py 兼容访问（v2.0 前删除）
        from .quality_gate import QualityGate
        self._quality_gate = QualityGate(self.config.get("quality_gate", {}))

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
        """完整因子评估流程（委托 UnifiedEvaluator）。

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

        from .unified_types import FactorSpec

        spec = FactorSpec(name=factor_name, panel=fp, horizon=periods[0])

        # Per-call gate control
        old_gates = self._unified._gates
        if not do_adversarial or not do_anti_overfit:
            self._unified._gates = [
                g for g in old_gates
                if not (g.name == "adversarial" and not do_adversarial)
                and not (g.name == "anti_overfit" and not do_anti_overfit)
            ]
        try:
            cert = self._unified.evaluate(spec, close_data=close_data)
        finally:
            self._unified._gates = old_gates

        # FactorCertificate -> EvaluationResult 映射
        result = EvaluationResult(factor_name=factor_name)
        result.quality_gate = cert.quality_gate_result
        result.score = cert.score_result
        result.adversarial = cert.adversarial_result
        result.anti_overfit_stats = cert.anti_overfit_result
        if result.quality_gate:
            result.rolling_monitor = self._rolling_check(result.quality_gate)

        return result

    def evaluate_batch(
        self,
        factors_data: dict[str, Any],
        close_data: pd.DataFrame,
        periods: tuple[int, ...] = (1, 5, 10, 20),
    ) -> dict[str, EvaluationResult]:
        """批量评估多个因子。"""
        results = {}
        for name, fd in factors_data.items():
            try:
                r = self.evaluate(fd, close_data, factor_name=name, periods=periods)
                results[name] = r
            except Exception as e:
                logger.exception("Factor '%s' evaluation failed: %s", name, e)
                err_result = EvaluationResult(factor_name=name, error=str(e))
                results[name] = err_result
        return results

    def quick_score(
        self,
        factor_data: Any,
        close_data: pd.DataFrame,
        factor_name: str = "factor",
    ) -> dict[str, str | float]:
        """快速评分（委托 QualityGate）。
        
        直接从传入数据算 IC + 分组收益，不做完整管道评估（无 Gate 检测）。
        """
        fp = build_factor_panel(factor_data, factor_name)
        rp = build_returns_panel(close_data, periods=[1])
        from .quality_gate import QualityGate
        from .scoring import FactorScorer
        qg = QualityGate()
        qg_result = qg.validate_factor(fp, rp, factor_name=factor_name)
        scorer = FactorScorer()
        score = scorer.score(qg_result, period=1, factor_name=factor_name)
        return {
            "factor_name": factor_name,
            "ic_mean": qg_result.ic_analysis.ic_mean,
            "ic_ir": qg_result.ic_analysis.ic_ir,
            "spread_return": qg_result.group_analysis.spread_return,
            "annualized_spread": qg_result.group_analysis.annualized_spread,
            "total_score": score.total_score,
            "grade": score.grade,
        }

    def monitor(
        self,
        factor_id: str,
        **kwargs: Any,
    ) -> list[Any]:
        """生产监控（已废弃，将在 v2.0 删除）。"""
        logger.warning("Evaluator.monitor() is deprecated and will be removed in v2.0")
        return []

    def apply_fdr(
        self,
        results: list[Any],
        alpha: float = 0.05,
    ) -> list[Any]:
        """FDR 校正（委托 FDRGate）。"""
        from .gates.fdr_gate import FDRGate
        from .unified_types import GateContext
        fdr_gate = FDRGate(config={"alpha": alpha})
        if not results:
            return results
        ctx = GateContext(
            factor_panel=None,
            close_data=None,
            returns_panel={},
            universe="",
            config={},
            cache={"quality_gate_results": results},
        )
        gate_result = fdr_gate.evaluate(ctx)
        return gate_result.evidence.get("corrected_results", results)

    def _rolling_check(
        self,
        qg_result: Any,
    ) -> RollingMonitorResult:
        """计算滚动监控指标。"""
        from .types import QualityGateResult
        if not isinstance(qg_result, QualityGateResult):
            return RollingMonitorResult()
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
