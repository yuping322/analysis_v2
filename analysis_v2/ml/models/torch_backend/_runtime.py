"""torch 运行时工具：设备选择、随机种子、确定性开关。

本模块顶层不 import torch，因此在未装 torch 的环境里也能被安全导入
（例如被测试 import 以验证 ``ModelBackendUnavailable`` 的异常路径）；
真正需要 torch 的地方才触发导入，缺失时按 Python 标准抛出
``ModuleNotFoundError``/``ImportError``，由调用方（``ml/models/factory.py``）
转换为 ``core.exceptions.ModelBackendUnavailable``。
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


def require_torch() -> None:
    """确认 torch 可用，否则抛出 ``ModuleNotFoundError``。

    统一入口：调用方（factory.py）在这里捕获缺失异常并转换为
    ``ModelBackendUnavailable``，不必在每个函数里各自 try/except。
    """
    import torch  # noqa: F401


def get_device(prefer_gpu: bool = True) -> torch.device:
    """选择训练/推理设备：优先 GPU（若可用且允许），否则 CPU。"""
    import torch

    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int, deterministic: bool = True) -> None:
    """固定 Python / numpy / torch 的随机种子，可选开启确定性算法。

    Args:
        seed: 随机种子。
        deterministic: 是否要求 torch 使用确定性算法（``warn_only=True``，
            遇到没有确定性实现的算子降级为警告而非报错，避免骨架代码在
            不同 torch 版本上直接崩溃）。同一种子 + 确定性开启下，两次
            训练的预测结果应逐值一致（见判据 4 的确定性测试）。
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
