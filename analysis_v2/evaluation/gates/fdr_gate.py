"""
FDRGate — 多重检验校正。

FDR (Benjamini-Hochberg/Yekutieli) 是跨"多个因子的显著性检验"做多重比较
校正的方法，天然是批级操作，不是单因子操作。旧版本把 `ctx.factor_panel`
（单因子的 date×symbol 面板）的列当成"多个因子"喂给 BH 校正——那些列其实
是股票代码，结果是对几千支股票各自算一次退化的截面 IC（单列面板求截面
相关性无定义 → NaN → p=1.0），FDR 恒不通过且计算量巨大。

FDRGate 因此是 scope="batch"：单因子管道（evaluate()）不会运行它；
UnifiedEvaluator.evaluate_batch() 在收集完一批证书后，调用 evaluate_batch()
（本类方法，注意与 Evaluator 同名但含义不同）对这批因子的 IC 显著性 p 值
做一次性 BH/BHY 校正，再把结果回填到各自证书的 cert.gates['fdr']。

alpha/method 来自 protocol/v1.yaml: statistical_tests.fdr。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate
from analysis_v2.evaluation.statistics.significance.fdr import FDRController

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class FDRGate(Gate):
    """批级 FDR 多重比较校正 Gate。"""

    scope = "batch"

    def __init__(self, **config: Any):
        self._config = config

    @property
    def name(self) -> str:
        return "fdr"

    def evaluate(self, ctx: GateContext) -> GateResult:
        """批级 Gate 不支持单因子 ctx——单因子管道里恒 SKIPPED，请用 evaluate_batch()。"""
        from analysis_v2.evaluation.unified_types import GateResult as GR

        return GR(
            gate_name=self.name,
            passed=True,
            status="SKIPPED",
            score=0.0,
            evidence={},
            warnings=[
                "fdr is scope=batch; call FDRGate.evaluate_batch(pvalues) instead"
            ],
        )

    def evaluate_batch(self, pvalues: dict[str, float]) -> dict[str, GateResult]:
        """对一批因子的 IC 显著性 p 值做多重检验校正。

        Args:
            pvalues: {factor_name: p_value}，通常取自各因子 QualityGate 的
                Newey-West IC 显著性 p 值（ICResult.ic_nw_p_value）。

        Returns:
            {factor_name: GateResult}，逐因子标注是否在校正后仍显著。
        """
        from analysis_v2.evaluation.unified_types import GateResult as GR

        names = list(pvalues.keys())
        if len(names) < 2:
            return {
                n: GR(
                    gate_name=self.name,
                    passed=True,
                    status="SKIPPED",
                    score=0.0,
                    evidence={"n_factors": len(names)},
                    warnings=["Need at least 2 factors for FDR correction"],
                )
                for n in names
            }

        raw_pvalues = [
            float(pvalues[n]) if pvalues[n] == pvalues[n] else 1.0 for n in names
        ]
        controller = FDRController(config=self._config)
        fdr_result = controller.correct_multiple_testing(raw_pvalues)

        results: dict[str, GateResult] = {}
        for i, n in enumerate(names):
            rejected = bool(fdr_result.rejected[i])
            corrected = float(fdr_result.corrected_pvalues[i])
            results[n] = GR(
                gate_name=self.name,
                passed=rejected,
                score=float(max(0.0, 1.0 - corrected)),
                evidence={
                    "n_factors": len(names),
                    "original_pvalue": raw_pvalues[i],
                    "corrected_pvalue": corrected,
                    "method": fdr_result.method,
                    "alpha": fdr_result.alpha,
                },
                warnings=(
                    []
                    if rejected
                    else [
                        f"FDR corrected p={corrected:.4f} >= alpha={fdr_result.alpha}"
                    ]
                ),
            )
        return results
