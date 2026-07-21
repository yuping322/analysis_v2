"""
CrossAssetGate — 跨资产验证。

在股票、转债、期货、ETF、利率等多个资产类别上评估因子。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult

logger = logging.getLogger(__name__)

# Only asset types with an actual data pipeline (downloader + cache directory)
# can be checked for real. convertible_bond / index_futures have no adapter or
# cache convention anywhere in the codebase yet, so they always report
# unavailable rather than pretending to check them.
_ASSET_DAILY_DIRS: dict[str, str] = {
    "stock": "stock_daily",
    "etf": "etf_hist",
}


class CrossAssetGate(Gate):
    """跨资产类别验证 Gate。

    protocol/v1.yaml 只覆盖股票资产，跨资产验证是补充信号，定为 advisory。
    """

    severity = "advisory"

    DEFAULT_ASSETS = ["stock", "convertible_bond", "index_futures", "etf"]

    def __init__(self, asset_types: list[str] | None = None):
        self.asset_types = asset_types or list(self.DEFAULT_ASSETS)

    @property
    def name(self) -> str:
        return "cross_asset"

    def _try_load_asset_data(self, asset_type: str) -> dict[str, Any]:
        dir_name = _ASSET_DAILY_DIRS.get(asset_type)
        if dir_name is None:
            return {
                "available": False,
                "n_symbols": 0,
                "date_range": None,
                "error": "no_data_pipeline_for_asset_type",
            }

        asset_dir = Path(MARKET_DATA_DIR) / "daily" / dir_name
        if not asset_dir.is_dir():
            return {
                "available": False,
                "n_symbols": 0,
                "date_range": None,
                "error": "cache_dir_not_found",
            }

        partitions = sorted(p.name for p in asset_dir.iterdir() if p.is_dir())
        n_files = sum(1 for _ in asset_dir.glob("*/*.parquet"))
        if n_files == 0:
            return {
                "available": False,
                "n_symbols": 0,
                "date_range": None,
                "error": "no_parquet_files",
            }

        return {
            "available": True,
            "n_symbols": n_files,
            "date_range": (partitions[0], partitions[-1]) if partitions else None,
            "error": None,
        }

    def evaluate(self, ctx: GateContext) -> GateResult:
        asset_availability: dict[str, dict[str, Any]] = {}
        n_available = 0

        for asset_type in self.asset_types:
            result = self._try_load_asset_data(asset_type)
            asset_availability[asset_type] = result
            if result["available"]:
                n_available += 1

        multi_asset_available = n_available >= 2

        recommendations: list[str] = []
        for asset_type, info in asset_availability.items():
            if not info["available"]:
                recommendations.append(
                    f"Consider adding data source for {asset_type}"
                )

        if not multi_asset_available:
            recommendations.append(
                "Only single asset type available, multi-asset evaluation limited"
            )
        else:
            recommendations.append(
                f"Multi-asset data available across {n_available} asset types"
            )

        from analysis_v2.evaluation.unified_types import GateResult

        return GateResult(
            gate_name=self.name,
            passed=multi_asset_available,
            score=1.0 if multi_asset_available else 0.5,
            evidence={
                "asset_availability": asset_availability,
                "n_asset_types_checked": len(self.asset_types),
                "n_asset_types_available": n_available,
            },
            recommendations=recommendations,
        )
