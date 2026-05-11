"""Configuration for temporary factor exploration (GA on 2026 data).

All exploration results go to data_cache/temp/ — never pollute data_cache/factors/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent

# ── Output paths (fixed, not configurable via CLI) ──────────────────────

TEMP_ROOT = PROJECT_ROOT / "data_cache" / "temp"
TEMP_GA_OUTPUT_DIR = TEMP_ROOT / "ga_batch"
TEMP_CHAMPIONS_DIR = TEMP_ROOT / "champions"

# Ensure dirs exist
TEMP_GA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_CHAMPIONS_DIR.mkdir(parents=True, exist_ok=True)

# ── Default data source ────────────────────────────────────────────────

# Read-only production factor cache (used as base factors for GA)
PRODUCTION_FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"

# Market data is always read from production path (parent/market_data/)
PRODUCTION_MARKET_DATA = (
    PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
)


# ── ExploreConfig dataclass ─────────────────────────────────────────────


@dataclass
class ExploreConfig:
    """Configuration for a single GA exploration experiment.

    Attributes:
        name: Unique experiment name (used as output filename).
        start_date: Start date for factor panel (YYYY-MM-DD).
        end_date: End date for factor panel (YYYY-MM-DD).
        factors: List of factor columns to use as base variables.
                 None = auto-select by 80% coverage across dates.
        ohlcv_columns: OHLCV columns to include in base variables.
                       Always adds: close, volume, high, low, open, amount.
        horizon: Forward return horizon in trading days (default 1 = T+1).
        population_size: GA population size (default 80).
        n_generations: GA max generations (default 20).
        max_depth: Max expression tree depth (default 6).
        cx_prob: Crossover probability (default 0.7).
        mut_prob: Mutation probability (default 0.35).
        early_stop_patience: Early stop patience (default 6 generations).
        max_symbols: Max symbols to include in panel (default 500).
        top_k: How many top GA factors to save as champions (default 5).
        eval_sample_ratio: Fraction of data used for fitness eval (default 0.3).
        winsorize: Whether to winsorize factor values (default True).
        standardize: Whether to standardize factor values (default True).
        extra_metrics: Extra metrics to record in JSON output.
    """

    name: str = "explore_default"
    start_date: str = "2026-01-02"
    end_date: str = "2026-03-31"
    factors: list[str] | None = None  # None = auto-select
    horizon: int = 1
    population_size: int = 80
    n_generations: int = 20
    max_depth: int = 6
    cx_prob: float = 0.7
    mut_prob: float = 0.35
    early_stop_patience: int = 12  # was 6 — give GA more room to converge
    max_symbols: int = 500
    top_k: int = 5
    eval_sample_ratio: float = 1.0  # was 0.3 — must cover ≥10 dates for IC to compute
    winsorize: bool = True
    standardize: bool = True
    extra_metrics: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def current_run_tag() -> str:
        """Returns a stable run tag for the current process (set once)."""
        if not hasattr(ExploreConfig, "_run_tag"):
            from datetime import datetime

            ExploreConfig._run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        return ExploreConfig._run_tag

    def output_path(self) -> Path:
        """Path to the JSON result file for this experiment (in a run-tagged subdir)."""
        safe_name = self.name.replace(" ", "_").replace("/", "_")
        run_dir = TEMP_GA_OUTPUT_DIR / self.current_run_tag()
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir / f"{safe_name}.json"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "factors": self.factors,
            "horizon": self.horizon,
            "population_size": self.population_size,
            "n_generations": self.n_generations,
            "max_depth": self.max_depth,
            "max_symbols": self.max_symbols,
            "top_k": self.top_k,
        }


# ── Predefined experiment templates ───────────────────────────────────

DEFAULT_EXPERIMENTS_2026: list[ExploreConfig] = [
    ExploreConfig(
        name="2026_Q1_momentum",
        start_date="2026-01-02",
        end_date="2026-03-31",
        factors=[
            "momentum_5",
            "momentum_10",
            "momentum_20",
            "roc_5",
            "roc_10",
            "roc_20",
            "rsi_6",
            "rsi_14",
            "rsi_20",
            "kdj_k",
            "kdj_d",
            "kdj_j",
        ],
        horizon=1,
        population_size=80,
        n_generations=20,
        max_depth=6,
    ),
    ExploreConfig(
        name="2026_Q1_value",
        start_date="2026-01-02",
        end_date="2026-03-31",
        factors=[
            "pe_ratio",
            "pb_ratio",
            "ps_ratio",
            "pcf_ratio",
            "market_cap",
            "circulating_market_cap",
        ],
        horizon=1,
        population_size=80,
        n_generations=20,
        max_depth=6,
    ),
    ExploreConfig(
        name="2026_Q1_volatility",
        start_date="2026-01-02",
        end_date="2026-03-31",
        factors=[
            "atr_14",
            "atr_20",
            "volatility_5",
            "volatility_20",
            "volatility_60",
            "boll_width",
            "boll_up",
            "boll_down",
            "macd_dif",
            "macd_dea",
            "macd_hist",
        ],
        horizon=1,
        population_size=80,
        n_generations=20,
        max_depth=6,
    ),
    ExploreConfig(
        name="2026_Q1_volume",
        start_date="2026-01-02",
        end_date="2026-03-31",
        factors=[
            "vol_ma_5",
            "vol_ma_10",
            "vol_ma_20",
            "amount_ma_5",
            "amount_ma_10",
            "amount_ma_20",
            "vol_ratio",
            "amount_ratio",
            "turnover_rate",
            "float_volume_ratio",
        ],
        horizon=1,
        population_size=80,
        n_generations=20,
        max_depth=6,
    ),
    ExploreConfig(
        name="2026_Q1_all_factors",
        start_date="2026-01-02",
        end_date="2026-03-31",
        factors=None,  # auto-select by 80% coverage
        horizon=1,
        population_size=100,
        n_generations=25,
        max_depth=6,
    ),
]
