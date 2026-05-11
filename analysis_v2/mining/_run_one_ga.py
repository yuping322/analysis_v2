from __future__ import annotations

#!/usr/bin/env python3
"""Worker subprocess — runs one GA config and saves result JSON.

Usage: python _run_one_ga.py <config_index> [output_dir]
"""
import json
import logging
import os
import random
import sys
import time

os.environ["PYTHONWARNINGS"] = "ignore"
logging.basicConfig(level=logging.WARNING, format="%(asctime)s [W] %(message)s")

idx = int(sys.argv[1])
if len(sys.argv) > 2:
    output_dir = sys.argv[2]
else:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    output_dir = os.path.join(project_root, "data_cache", "temp", "ga_batch")
os.makedirs(output_dir, exist_ok=True)

# ── Factor groups (copied inline to avoid importlib issues) ────────────
FACTOR_GROUPS = {
    "value_size": [
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "market_cap",
        "circulating_market_cap",
        "natural_log_of_market_cap",
        "cube_of_size",
    ],
    "momentum_roc": ["momentum_10", "momentum_20", "roc_6", "roc_12", "roc_20"],
    "moving_avg": [
        "ma_5",
        "ma_10",
        "ma_20",
        "ma_60",
        "ma_120",
        "ema_5",
        "ema_12",
        "ema_26",
    ],
    "macd": ["macd_dif", "macd_dea", "macd_hist"],
    "oscillator": [
        "rsi_6",
        "rsi_14",
        "kdj_k",
        "kdj_d",
        "kdj_j",
        "bias_5",
        "bias_10",
        "bias_20",
    ],
    "bollinger": ["boll_mid", "boll_upper", "boll_lower"],
    "volume": [
        "vol_ma_5",
        "vol_ma_10",
        "vol_ma_20",
        "amount_ma_5",
        "amount_ma_10",
        "amount_ma_20",
    ],
    "volatility": ["atr_14", "volatility_20", "volatility_60"],
}
ALL_FACTORS = sorted({f for group in FACTOR_GROUPS.values() for f in group})

CONFIGS = [
    {
        "name": "A1_value_momentum",
        "desc": "Value + Momentum",
        "n_factors": 13,
        "factors": FACTOR_GROUPS["value_size"] + FACTOR_GROUPS["momentum_roc"],
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "A2_volume_price",
        "desc": "Volume + Price",
        "n_factors": 17,
        "factors": FACTOR_GROUPS["volume"]
        + FACTOR_GROUPS["moving_avg"]
        + FACTOR_GROUPS["bollinger"],
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "A3_mean_reversion",
        "desc": "Oscillators",
        "n_factors": 11,
        "factors": FACTOR_GROUPS["oscillator"] + FACTOR_GROUPS["bollinger"],
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "A4_trend_strength",
        "desc": "MACD+MA+Volatility",
        "n_factors": 16,
        "factors": FACTOR_GROUPS["moving_avg"]
        + FACTOR_GROUPS["macd"]
        + FACTOR_GROUPS["momentum_roc"]
        + FACTOR_GROUPS["volatility"],
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "B1_period_2024H2",
        "desc": "All factors 2024H2",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2024-07-01",
        "end": "2024-12-31",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "B2_period_2025H1",
        "desc": "All factors 2025H1",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-01-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "B3_period_2025H2",
        "desc": "All factors 2025H2",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-07-01",
        "end": "2025-12-31",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "C1_horizon_T5",
        "desc": "T+5 weekly",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 5,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "C2_horizon_T20",
        "desc": "T+20 monthly",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 20,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "D1_complex_deep",
        "desc": "Depth 8, large pop",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 120,
        "gens": 30,
        "depth": 8,
    },
]

cfg = CONFIGS[idx]
random.seed(hash(cfg["name"]) % (2**31))

from analysis_v2.mining.factor_panel import build_factor_panel
from analysis_v2.mining.genetic import GeneticMiner

name = cfg["name"]
print(
    f"[{name}] Start: {cfg['start']}→{cfg['end']}  horizon={cfg['horizon']}  "
    f"factors={len(cfg['factors'])}  pop={cfg['pop']}  depth={cfg['depth']}"
)
sys.stdout.flush()
t0 = time.time()

panel = build_factor_panel(
    start_date=cfg["start"],
    end_date=cfg["end"],
    max_symbols=500,
    return_horizon=cfg["horizon"],
    winsorize=True,
    standardize=True,
)
t1 = time.time()
print(f"[{name}] Panel: {panel.shape[0]}×{panel.shape[1]} [{t1 - t0:.0f}s]")
sys.stdout.flush()

available = [c for c in cfg["factors"] if c in panel.columns]
if not available:
    available = [c for c in panel.columns if c != "returns"]

print(f"[{name}] Available factors: {len(available)}")
sys.stdout.flush()

miner = GeneticMiner(
    base_factors=available,
    data=panel,
    return_column="returns",
    population_size=cfg["pop"],
    n_generations=cfg["gens"],
    cx_prob=0.7,
    mut_prob=0.35,
    max_depth=cfg["depth"],
    early_stop_patience=6,
    eval_sample_ratio=0.3,
)
result = miner.run()
t2 = time.time()

top_fit = result.best_factors[0]["fitness"] if result.best_factors else 0
print(f"[{name}] Done [{t2 - t0:.0f}s] — top fitness={top_fit:.4f}")
sys.stdout.flush()

result_data = {
    "config": cfg,
    "elapsed": round(t2 - t0, 1),
    "panel_shape": list(panel.shape),
    "n_base_factors": len(available),
    "early_stopped": result.early_stopped,
    "n_generations_run": len(result.fitness_history),
    "fitness_history": [[round(v, 4) for v in h] for h in result.fitness_history],
    "diversity_history": [round(d, 3) for d in (result.diversity_history or [])],
    "best_factors": [
        {
            "rank": f.get("rank", i + 1),
            "expression": f["expression"],
            "fitness": round(f.get("fitness", 0), 4),
            "ic_ir": round(f.get("ic_ir", 0), 4),
            "ic_mean": round(f.get("ic_mean", 0), 4),
            "ic_pos_ratio": round(f.get("ic_positive_ratio", 0), 4),
        }
        for i, f in enumerate(result.best_factors[:15])
    ],
}

out_path = os.path.join(output_dir, f"{name}.json")
with open(out_path, "w") as f:
    json.dump(result_data, f, indent=2, ensure_ascii=False, default=str)
print(f"[{name}] Saved → {out_path}")
print(f"[{name}] COMPLETE")
