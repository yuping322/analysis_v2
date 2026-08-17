"""analysis_v2.ml — 分数工厂（独立旁挂包，ADR-0009）

定位：训练模型、产出分数与权重、管理模型生命周期
（训练 → 注册 → 打分 → 漂移/衰减监控 → 再训练）。

与主链（strategies/backtesting/CLI 主路径）的唯一接口是**文件契约**，
不是 import——见 ``ml/contract.py``：

    train_and_score(...)          -> ScorePanel（date x symbol 分数宽表）
    export_weights / load_weights -> Weights（date x symbol 权重宽表）

ml 侧建仓合法，但执行数学唯一委托
``backtesting.strategy_runner.execute_weights``（ADR-0005 规则 4）。

组件框架（Component/PipelineBuilder）位于 ``ml.platform``，为分数工厂
服务；platform 之外的顶层旧模块（factor_combo、ml_config 等）已冻结，
不再开发（ADR-0009 Phase 5 处理）。

New infrastructure:
    MLDataLoader   — 统一数据加载，替代 47+ 手动 parquet/CSV 遍历
    ModelRegistry  — 版本管理模型持久化
    ModelEntry     — 模型元数据 dataclass
"""

# Note (Bug 27): For cross-sectional long/short strategies, monotonic transforms
# (rank, zscore, abs(rank)) produce identical backtest metrics. This is expected
# behavior. To compare transforms meaningfully, use a non-rank-based strategy or
# compare with directional exposure.

from __future__ import annotations

from analysis_v2.ml.contract import (
    SCORE_PANEL_DIR,
    WEIGHTS_DIR,
    build_weights,
    build_weights_from_file,
    export_weights,
    load_score_panel,
    load_weights,
    save_score_panel,
    to_score_panel,
    train_and_score,
)
from analysis_v2.ml.contracts import (
    DatasetSpec,
    EstimatorSpec,
    FeatureSchema,
    LabelSpec,
    SplitSpec,
    TrainingSpec,
)
from analysis_v2.ml.data_loader import MLDataLoader
from analysis_v2.ml.dataset import MLDatasetBuilder
from analysis_v2.ml.inference import MLInference, ModelBundle
from analysis_v2.ml.model_registry import ModelEntry, ModelRegistry
from analysis_v2.ml.service import MLService
from analysis_v2.ml.splitting import PurgedWalkForward
from analysis_v2.ml.trainer import MLTrainer


def __getattr__(name: str):
    """Lazy compatibility for legacy platform imports."""
    if name in {"Context", "Lifecycle", "PipelineBuilder", "registry"}:
        from analysis_v2.ml import platform

        return getattr(platform, name)
    raise AttributeError(name)


__all__ = [
    "SCORE_PANEL_DIR",
    "WEIGHTS_DIR",
    "Context",
    "DatasetSpec",
    "DatasetSpec",
    "EstimatorSpec",
    "EstimatorSpec",
    "FeatureSchema",
    "FeatureSchema",
    "LabelSpec",
    "LabelSpec",
    "Lifecycle",
    "MLDataLoader",
    "MLDatasetBuilder",
    "MLInference",
    "MLService",
    "MLTrainer",
    "ModelBundle",
    "ModelEntry",
    "ModelRegistry",
    "PipelineBuilder",
    "PurgedWalkForward",
    "SplitSpec",
    "TrainingSpec",
    "build_weights",
    "build_weights_from_file",
    "export_weights",
    "load_score_panel",
    "load_weights",
    "registry",
    "save_score_panel",
    "to_score_panel",
    "train_and_score",
]
