"""
风险控制体系

包含：
- 风格因子库补全
- 中性化Pipeline
- 质量检验门升级
- FDR校正和数据挖掘控制
- 过拟合检测
- 测试覆盖
"""

from .style_factors import StyleFactorLibrary
from .neutralization_pipeline import NeutralizationPipeline, NeutralizationStep, NeutralizationMethod
from .quality_gate import QualityGate
from .fdr_control import FDRController, CorrectionMethod
from .overfitting_detection import OverfittingDetector, OverfittingTest
from .tests.test_suite import TestSuite

__all__ = [
    "StyleFactorLibrary",
    "NeutralizationPipeline",
    "NeutralizationStep",
    "NeutralizationMethod",
    "QualityGate",
    "FDRController",
    "CorrectionMethod",
    "OverfittingDetector",
    "OverfittingTest",
    "TestSuite",
]</content>
<parameter name="filePath">analysis_v2/risk_control/__init__.py