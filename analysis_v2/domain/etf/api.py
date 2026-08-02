"""Public ETF-domain APIs for local and remote research projects."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base import BaseETFStrategy
from .registry import strategy_registry


def list_strategies() -> tuple[str, ...]:
    """Return registered complete strategy names."""

    register_default_strategies()
    return strategy_registry.names()


def register_default_strategies() -> None:
    """Load built-in strategy classes exactly once."""

    from .strategies import (
        BroadBBIStrategy,
        IndustryRotationStrategy,
        LowCorrelationEPOStrategy,
        MomentumReturnStrategy,
        MomentumRotationStrategy,
        MomentumRSRSStrategy,
        PremiumDiscountStrategy,
    )

    strategy_registry.register_many(
        (
            MomentumRotationStrategy,
            MomentumRSRSStrategy,
            MomentumReturnStrategy,
            BroadBBIStrategy,
            IndustryRotationStrategy,
            LowCorrelationEPOStrategy,
            PremiumDiscountStrategy,
        )
    )


def create_strategy(name: str, **kwargs: Any) -> BaseETFStrategy:
    """Create a complete strategy class from Python constructor arguments."""

    register_default_strategies()
    return strategy_registry.create(name, **kwargs)


def export_run_manifest(
    strategy: BaseETFStrategy,
    *,
    start: str,
    end: str,
    output: str | Path,
    parameter_grid: Mapping[str, Sequence[Any]] | None = None,
    data_version: str | None = None,
    strategy_params: Mapping[str, Any] | None = None,
) -> Path:
    """Export a self-contained remote backtest manifest.

    ``output`` may be a directory or a JSON file path.  The function does not
    download data or run a backtest; it creates the hand-off artifact consumed
    by a remote worker.
    """

    target = Path(output)
    if target.suffix.lower() != ".json":
        target.mkdir(parents=True, exist_ok=True)
        target = target / "manifest.json"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "manifest_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy.to_manifest(),
        "strategy_params": dict(strategy_params or {}),
        "period": {"start": start, "end": end},
        "parameter_grid": {
            str(key): list(values) for key, values in (parameter_grid or {}).items()
        },
        "data_version": data_version,
        "entrypoint": (
            f"{strategy.__class__.__module__}:{strategy.__class__.__qualname__}"
        ),
        "runner_contract": {
            "input": "manifest.json + ETF data provider",
            "outputs": ["result.json", "report.md", "manifest.json"],
            "decision_contract": "BaseETFStrategy.decide",
        },
    }
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return target


__all__ = [
    "create_strategy",
    "export_run_manifest",
    "list_strategies",
    "register_default_strategies",
]
