"""
GoldenConfig — 从校准结果动态生成引擎配置

读取 pipeline_result.json，根据信号表现：
  - predictive (hit_rate ≥ 55%): 保留，权重提到 1.5×
  - anti (hit_rate < 45%): 保留但翻转方向，权重 0.5×
  - noise (45% ≤ hit_rate < 55%): 从信号列表中移除

同时读取 param_calibration 结果，输出 per-signal 最佳参数。
"""
from __future__ import annotations
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from .config import (
    PRE_MARKET_SIGNALS,
    INTRADAY_SIGNALS,
    MINUTE_SIGNALS,
    SIGNAL_WEIGHTS,
    RESONANCE_PAIRS,
)

logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
DEFAULT_RESULT_PATH = os.path.join(PROJECT_ROOT, "data_cache", "temp", "calibration", "pipeline_result.json")

PREDICTIVE_THRESHOLD = 0.55
NOISE_THRESHOLD = 0.45
MIN_EVENTS = 5


def load_pipeline_result(path: str = None) -> dict:
    if path is None:
        path = DEFAULT_RESULT_PATH
    with open(path) as f:
        return json.load(f)


def build_golden_config(
    pipeline_result: Optional[dict] = None,
    path: str = None,
    output_path: Optional[str] = None,
) -> dict:
    """Build an engine-ready configuration from pipeline calibration.

    Args:
        pipeline_result: In-memory result dict. Loaded from path if None.
        path: Path to pipeline_result.json.
        output_path: If set, save config to this path.

    Returns:
        Dict with structure:
            { "engine": { "intraday_signals", "minute_signals",
                          "signal_weights", "per_signal_min_strength",
                          "resonance_pairs" } }
    """
    if pipeline_result is None:
        pipeline_result = load_pipeline_result(path)

    golden_daily = {
        g["name"]: g for g in pipeline_result.get("golden_daily", [])
    }
    golden_minute = {
        g["name"]: g for g in pipeline_result.get("golden_minute", [])
    }
    param_cal = pipeline_result.get("param_calibration", {})

    # ── Filter signal lists ──
    def _filter_signal_list(
        signal_list: tuple,
        golden_map: dict,
        label: str,
    ) -> List[str]:
        result = []
        removed = []
        for name in signal_list:
            info = golden_map.get(name)
            if info is None:
                result.append(name)
                continue
            if info["tier"] == "predictive":
                result.append(name)
            elif info["tier"] == "anti":
                result.append(name)
                logger.info("  [%s] %s: anti-predictive (kept, auto-inverted)", label, name)
            else:
                removed.append(name)
        if removed:
            logger.info("  [%s] removed %d noise signals: %s", label, len(removed), removed)
        return result

    intraday_signals = _filter_signal_list(PRE_MARKET_SIGNALS, golden_daily, "daily")
    minute_signals = _filter_signal_list(MINUTE_SIGNALS, golden_minute, "minute")

    # ── Build weights from golden signals ──
    active_signals_set = set(intraday_signals) | set(minute_signals)
    weights = {k: v for k, v in SIGNAL_WEIGHTS.items() if k in active_signals_set}
    for name, info in golden_daily.items():
        if name not in active_signals_set:
            continue
        if info.get("tier") == "predictive":
            weights[name] = max(weights.get(name, 1.0), 1.5)
        elif info.get("tier") == "anti":
            weights[name] = min(weights.get(name, 1.0), 0.5)

    # ── Build per-signal min strength thresholds ──
    per_signal_min_strength = {}
    for name, info in param_cal.items():
        best_pct = info.get("best_params", {}).get("strength_percentile")
        if best_pct is not None:
            per_signal_min_strength[name] = best_pct

    # ── Filter resonance pairs ──
    active_signals = set(intraday_signals)
    resonance_pairs = [
        p for p in RESONANCE_PAIRS
        if p[0] in active_signals and p[1] in active_signals
    ]

    config = {
        "engine": {
            "intraday_signals": intraday_signals,
            "minute_signals": minute_signals,
            "signal_weights": weights,
            "per_signal_min_strength": per_signal_min_strength,
            "resonance_pairs": resonance_pairs,
        },
        "meta": {
            "generated_at": datetime.now().isoformat(),
            "source": path,
        },
    }

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        logger.info("Saved golden config to %s", output_path)

    return config


def print_golden_config(config: dict) -> None:
    """Pretty-print the golden config."""
    engine = config.get("engine", {})
    intraday = engine.get("intraday_signals", [])
    minute = engine.get("minute_signals", [])
    weights = engine.get("signal_weights", {})
    pairs = engine.get("resonance_pairs", [])
    meta = config.get("meta", {})

    print(f"\n{'='*70}")
    print(f"  Golden Engine Config")
    print(f"  Generated: {meta.get('generated_at', '?')[:19]}")
    print(f"{'='*70}")

    print(f"\n  ── Daily/Intraday Signals ({len(intraday)}) ──")
    for i, s in enumerate(intraday):
        w = weights.get(s, 1.0)
        flag = "✅" if w >= 1.5 else ("❌" if w <= 0.5 else "⚡")
        print(f"    {flag} {s:<26s} w={w:.1f}")

    print(f"\n  ── Minute Signals ({len(minute)}) ──")
    for s in minute:
        print(f"    {s}")

    print(f"\n  ── Resonance Pairs ({len(pairs)}) ──")
    for a, b, desc in pairs:
        print(f"    {a} + {b}  ({desc})")

    removed_pre = len(PRE_MARKET_SIGNALS) - len(intraday)
    if removed_pre:
        print(f"\n  Removed {removed_pre} noise signals from PRE_MARKET")
    print(f"{'='*70}")
