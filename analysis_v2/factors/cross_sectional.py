"""横截面变换因子注册

将 factors/cross_sectional_transforms.py 中的变换函数注册为
CrossSectionalFactor 子类，使其在 FactorRegistry 中可发现。

命名规则:
    动态因子名为 ``cs_{col_name}``，category 为 ``guosheng``（保留
    guosheng 因子族命名空间归属，与文件名 ``cross_sectional`` 不一致是
    历史决策；调用 ``analysis-v2 factor list --category guosheng`` 可枚举）。

compute() 占位:
    本文件中 lambda compute 返回 ``pd.Series(dtype=float)`` 占位，真实计算
    依赖 factor_batch 通过类的 ``cs_transform`` 字段注入；详见
    ``factor_batch/_phase_compute.py::compute_batch_factors`` 中通过
    ``factor.cs_transform`` 调用的批量截面聚合路径。
"""

from __future__ import annotations

import logging

import pandas as pd

from .cross_sectional_transforms import CROSS_SECTIONAL_REGISTRY
from .base import CrossSectionalFactor, FactorRegistry

logger = logging.getLogger(__name__)


def _register_cross_sectional_factors() -> None:
    """将 CROSS_SECTIONAL_REGISTRY 中的每个条目注册为 CrossSectionalFactor。"""
    for col_name, entry in CROSS_SECTIONAL_REGISTRY.items():
        name = f"cs_{col_name}"
        try:
            FactorRegistry.get(name)
            continue  # already registered
        except ValueError:
            pass

        cls = type(
            name,
            (CrossSectionalFactor,),
            {
                "name": name,
                "category": "guosheng",
                "cs_transform": entry["transform_fn"],
                "depends_on": entry.get("depends_on", []),
                "compute": lambda self, symbol, end_date=None, **kwargs: pd.Series(
                    dtype=float
                ),
            },
        )
        FactorRegistry.register(name, category="guosheng")(cls)
        logger.debug("Registered cross-sectional factor: %s", name)


_register_cross_sectional_factors()
