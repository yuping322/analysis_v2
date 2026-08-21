"""torch 时序模型后端（可选 extra: ``dl``，T8）。

不装 torch 时，本包整体仍可安全 import——``panel_to_sequence`` 不依赖
torch；``GRUSequenceModel`` / ``TorchSequenceTrainer`` / ``TrainerConfig``
通过 ``__getattr__`` 懒加载，只有真正访问它们时才会触发
``import torch``，缺失时抛出标准的 ``ModuleNotFoundError``——由
``ml/models/factory.py`` 捕获并转换为
``core.exceptions.ModelBackendUnavailable``。
"""

from __future__ import annotations

from typing import Any

from analysis_v2.ml.models.torch_backend.interpret import (
    linear_nonlinear_share,
    permutation_importance,
    prediction_correlation,
)
from analysis_v2.ml.models.torch_backend.panel import panel_to_sequence

_LAZY_TORCH_ATTRS = {
    "GRUSequenceModel": "analysis_v2.ml.models.torch_backend.sequence",
    "TorchSequenceTrainer": "analysis_v2.ml.models.torch_backend.trainer",
    "TrainerConfig": "analysis_v2.ml.models.torch_backend.trainer",
}


def __getattr__(name: str) -> Any:
    module_path = _LAZY_TORCH_ATTRS.get(name)
    if module_path is None:
        raise AttributeError(name)
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, name)


__all__ = [
    "GRUSequenceModel",
    "TorchSequenceTrainer",
    "TrainerConfig",
    "linear_nonlinear_share",
    "panel_to_sequence",
    "permutation_importance",
    "prediction_correlation",
]
