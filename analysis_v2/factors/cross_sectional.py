"""横截面变换因子注册

将 factors/cross_sectional_transforms.py 中的变换函数注册为
CrossSectionalFactor 子类，使其在 FactorRegistry 中可发现。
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
