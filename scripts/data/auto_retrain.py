"""每日检查 → 条件触发自动重训模型。

用法:
    uv run python3 scripts/data/auto_retrain.py \\
        --model-name lgb_alpha158 \\
        --factor-names ma5,ma10,mom5 \\
        --start 2026-01-01
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.ml.monitoring.decay_tracker import ICSpy
from analysis_v2.ml.monitoring.drift_detector import FactorDriftDetector
from analysis_v2.ml.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


def check_and_retrain(
    model_name: str,
    factor_names: list[str],
    start: str,
    end: str,
    train_window: int = 180,
    val_window: int = 60,
    drift_threshold: float = 0.05,
    ic_decay_threshold: float = 0.40,
) -> bool:
    """检查漂移+衰减，需要时触发重训。

    Returns
    -------
    True if retrain was triggered.
    """
    registry = ModelRegistry()
    cache = FactorCache()

    try:
        _, meta = registry.load_model(model_name)
    except (FileNotFoundError, ValueError):
        logger.info("No existing model for '%s', training from scratch", model_name)
        meta = None

    if meta is not None:
        live_factors = cache.get_many(
            meta.factor_names or factor_names, start, end
        )
        if isinstance(live_factors, dict):
            live_panel = pd.concat(
                {k: v for k, v in live_factors.items() if v is not None},
                axis=1,
            )
        else:
            live_panel = live_factors

        if live_panel is not None and not live_panel.empty:
            ref_sample = cache.get_many(
                meta.factor_names or factor_names,
                pd.Timestamp(end) - pd.Timedelta(days=train_window),
                pd.Timestamp(end) - pd.Timedelta(days=val_window),
            )
            if isinstance(ref_sample, dict):
                ref_panel = pd.concat(
                    {k: v for k, v in ref_sample.items() if v is not None},
                    axis=1,
                )
            else:
                ref_panel = ref_sample

            if ref_panel is not None and not ref_panel.empty:
                detector = FactorDriftDetector(
                    ref_panel, threshold=drift_threshold
                )
                drift = detector.check(live_panel)
                if drift["drift_detected"]:
                    logger.warning(
                        "Drift %.0f%% → retrain '%s'",
                        drift["drift_pct"] * 100,
                        model_name,
                    )
                    return _do_retrain(model_name, factor_names, start, end)

    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv.get("close", pd.DataFrame())
    spy = ICSpy(model_name)
    predictions = _get_predictions(model_name, cache, factor_names, start, end)
    if predictions is not None and not close.empty:
        aligned_pred, aligned_ret = predictions.align(
            close.pct_change().shift(-1), join="inner", axis=0
        )
        for date in aligned_pred.index[-60:]:
            if date in aligned_pred.index and date in aligned_ret.index:
                spy.record(
                    str(date.date()),
                    aligned_pred.loc[date].values.astype(float),
                    aligned_ret.loc[date].values.astype(float),
                )
        decay = spy.check()
        if decay.get("decay_pct", 0) > ic_decay_threshold:
            logger.warning(
                "IC decay %.0f%% (%.4f→%.4f) → retrain '%s'",
                decay["decay_pct"] * 100,
                decay.get("baseline_ic", 0),
                decay.get("recent_ic", 0),
                model_name,
            )
            return _do_retrain(model_name, factor_names, start, end)
        logger.info(
            "Model '%s' healthy: drift=%.0f%%, IC decay=%.0f%%",
            model_name,
            drift.get("drift_pct", 0) * 100 if meta else 0,
            decay.get("decay_pct", 0) * 100,
        )
    return False


def _do_retrain(
    model_name: str,
    factor_names: list[str],
    start: str,
    end: str,
) -> bool:
    """实际训练新模型并保存。"""
    from analysis_v2.ml.platform.ml.v3_ml.model_training import (
        TrainingConfig,
        train_model,
    )

    config = TrainingConfig()
    result = train_model(config)
    logger.info("Retrained '%s': val_ic=%.4f", model_name, result.val_ic)
    registry = ModelRegistry()
    registry.save_model(
        name=model_name,
        model=result.model,
        train_end=end,
        factor_names=sorted(factor_names),
        hyperparams={},
        metrics={"val_ic": result.val_ic, "val_sharpe": result.val_sharpe},
    )
    return True


def _get_predictions(
    model_name: str, cache: FactorCache, factor_names: list[str], start: str, end: str
) -> pd.DataFrame | None:
    try:
        model, _ = ModelRegistry().load_model(model_name)
        factors = cache.get_many(factor_names, start, end)
        if isinstance(factors, dict):
            panel = pd.concat(
                {k: v for k, v in factors.items() if v is not None}, axis=1
            )
        else:
            panel = factors
        if panel is not None and not panel.empty:
            return panel.mean(axis=1).unstack()
    except Exception:
        return None
    return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--factor-names", required=True, help="comma-separated")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-07-08")
    args = parser.parse_args()
    check_and_retrain(
        args.model_name,
        [f.strip() for f in args.factor_names.split(",")],
        args.start,
        args.end,
    )
