"""Lock baseline weights for a strategy so future shell migrations can diff.

Usage::

    uv run python3 scripts/lock_strategy_baseline.py fscore_quality

Produces ``data_cache/temp/audit/strategy_shell/baselines/<name>.parquet``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.protocol import WeightedCompositeStrategy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


BASELINES_DIR = PROJECT_ROOT / "data_cache/temp/audit/strategy_shell/baselines"


# ═══════════════════════════════════════════════════════════════════════════
# Strategy definitions
# ═══════════════════════════════════════════════════════════════════════════

STRATEGY_DEFS: dict[str, StrategyMeta] = {
    "fscore_quality": StrategyMeta(
        name="fscore_quality",
        directional_weights={
            "f_score": 1.0,
            "accrual": -1.0,
            "grossprofit": 1.0,
            "debt_to_equity_ratio": -1.0,
            "current_ratio": 1.0,
        },
        standardize="zscore",
        top_k=30,
        rebalance_days=5,
        min_factors_required=2,
        weight_compose=WeightComposeSpec(op="equal"),
    ),
}


# ═══════════════════════════════════════════════════════════════════════════
# Synthetic data (deterministic, same seed every run)
# ═══════════════════════════════════════════════════════════════════════════


def _toy_panels(
    factor_names: list[str],
    n_dates: int = 252,
    n_symbols: int = 500,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    factor_panels = {}
    for fname in factor_names:
        data = rng.normal(0, 1, (n_dates, n_symbols))
        nan_mask = rng.random((n_dates, n_symbols)) < 0.05
        data[nan_mask] = np.nan
        factor_panels[fname] = pd.DataFrame(data, index=dates, columns=symbols)
    close = pd.DataFrame(
        rng.normal(100, 2, (n_dates, n_symbols)).cumsum(axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    return factor_panels, close


def lock_baseline(name: str) -> None:
    """Generate and persist the baseline weight matrix for a strategy."""
    if name not in STRATEGY_DEFS:
        print(f"Unknown strategy: {name}")
        print(f"Known: {list(STRATEGY_DEFS.keys())}")
        sys.exit(1)

    meta = STRATEGY_DEFS[name]
    factor_names = list(meta.directional_weights.keys())
    factor_panels, close = _toy_panels(factor_names)
    strategy = WeightedCompositeStrategy(meta=meta)
    weights = strategy.generate(factor_panels, close)

    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    path = BASELINES_DIR / f"{name}.parquet"
    weights.to_parquet(path)

    # Also save metadata
    import json

    meta_path = BASELINES_DIR / f"{name}.meta.json"
    meta_info = {
        "name": name,
        "shape": list(weights.shape),
        "dates_range": [str(weights.index[0].date()), str(weights.index[-1].date())],
        "n_rebalance_dates": int(
            (weights.sum(axis=1) > 0).sum()
        ),
        "avg_holdings": float(
            (weights > 0).sum(axis=1).replace(0, np.nan).mean()
        ),
        "directional_weights": {
            k: v for k, v in meta.directional_weights.items()
        },
        "standardize": meta.standardize,
        "top_k": meta.top_k,
        "rebalance_days": meta.rebalance_days,
        "min_factors_required": meta.min_factors_required,
        "weight_compose": meta.weight_compose.op,
    }
    meta_path.write_text(json.dumps(meta_info, indent=2, ensure_ascii=False))

    print(f"Baseline locked: {path}")
    print(f"Meta saved: {meta_path}")
    print(f"  Shape: {weights.shape}")
    print(f"  Non-zero rows: {(weights.sum(axis=1) > 0).sum()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python3 scripts/lock_strategy_baseline.py <name>")
        print(f"Known: {list(STRATEGY_DEFS.keys())}")
        sys.exit(1)
    lock_baseline(sys.argv[1])
