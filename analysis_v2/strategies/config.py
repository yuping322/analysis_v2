"""Strategy config — unified StrategyMeta dataclass and V4 combined-strategy config.

StrategyMeta is the single source of truth for all strategy definitions.
It merges the former ``strategies/config.py::StrategyMeta`` (lightweight metadata)
and ``backtesting/strategies/registry.py::StrategyMetadata`` (executable registry)
into one dataclass with all fields.

Base fields (16 — pre-P0):
    name            — unique strategy identifier (required)
    display         — human-readable display name
    group           — logical group (baseline / new_factor / production / legacy / ...)
    weights         — factor name -> weight mapping (legacy; superseded by directional_weights)
    description     — free-text description
    factors_needed  — factor names this strategy depends on
    holding_periods — typical holding periods (["5d","10d","20d"])
    version         — semver string (default "1.0.0")
    strategy_class  — fully-qualified class path for executable strategies; "" means metadata-only
    author          — author attribution
    tags            — free-form tags for filtering
    config          — extra configuration dict
    created_at      — ISO timestamp of first registration
    updated_at      — ISO timestamp of last update
    status          — lifecycle: "active" | "archived"
    stop_loss_config — serialized StopLossConfig or None.
                      NOTE: pass-through metadata — the declarative shell
                      does NOT execute stop losses (consumed by engines
                      such as backtesting/unified_bt only).

P0 declarative shell fields (8 — I7 v2 frozen at P0-c1):
    directional_weights     — factor name -> signed weight (negative flips direction)
    negate_factors          — subset of factor names to multiply by -1 before blending
    cross_section_weighting — equal | zscore | rank_pct.
                              RESERVED / INERT: no runtime consumer, and a
                              post-blend monotonic transform cannot change
                              top-K selection anyway (foundation audit C1).
                              Kept for back-compat; do not wire it up.
    standardize             — raw | zscore | rank_pct (per-factor transformation)
    weight_compose          — WeightComposeSpec; equal / ic_weighted / ir_weighted /
                              rolling_ic[:Nd] / risk_parity / inverse_vol
    top_k                   — number of symbols to select per rebalance
    rebalance_days          — trading days between rebalances
    min_factors_required    — minimum non-null factor count to emit score

Total field count: 24 (under I7 v2 hard cap of 42).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from analysis_v2.core.config import CACHE_DIR, PROJECT_ROOT

if TYPE_CHECKING:
    from analysis_v2.backtesting.portfolio.constraints import ConstraintSet

# ═══════════════════════════════════════════════════════════════════════════
# WeightComposeSpec — required split (I7 v2 节制原则)
# ═══════════════════════════════════════════════════════════════════════════


VALID_WEIGHT_COMPOSE_OPS: tuple[str, ...] = (
    "equal",
    "ic_weighted",
    "ir_weighted",
    "rolling_ic",
    "risk_parity",
    "inverse_vol",
    # T9 (docs/plans/backend_tasks/T9_fusion_ops.md): op-specific extra
    # params (gamma / cap / base_op / signal_equity_curves / use_ic_proxy)
    # are not modeled by WeightComposeSpec's window/min_periods/clip_ic —
    # pass them via Strategy.generate(**kwargs) instead.
    "corr_penalized",
    "return_drawdown_ratio",
    "cap_weights",
    "decay_gated",
)


@dataclass(frozen=True)
class WeightComposeSpec:
    """How to blend per-factor scores into a single composite score.

    ``op`` selects the algorithm; ``window`` / ``min_periods`` / ``clip_ic``
    are op-specific parameters (used by ``rolling_ic`` etc.).

    The string protocol (``"rolling_ic:60d"``) is supported via
    :meth:`parse`. The string form is read-only — callers that build a
    StrategyMeta directly must use the dataclass form (I7 v2 forbids silent
    coercion in ``__post_init__``).
    """

    op: str = "equal"
    window: int = 60
    min_periods: int = 20
    clip_ic: float = 0.05

    @classmethod
    def parse(cls, s: str | None) -> WeightComposeSpec:
        """Parse ``"rolling_ic:60d"`` style strings.

        Forms:
            ""           -> equal (op="equal", defaults)
            "equal"      -> equal
            "ic_weighted"-> ic_weighted
            "rolling_ic" -> rolling_ic (defaults window=60)
            "rolling_ic:60d" -> rolling_ic, window=60
            "rolling_ic:120" -> rolling_ic, window=120

        Raises ValueError on unrecognised ops or malformed params.
        """
        if s is None or s == "":
            return cls(op="equal")
        if ":" in s:
            base, params_str = s.split(":", 1)
            base = base.strip()
            params_str = params_str.strip().rstrip("d").rstrip("D")
            try:
                window = int(params_str)
            except ValueError as e:
                raise ValueError(f"无法解析 weight_compose 形参 {s!r}: {e}") from e
            if base not in VALID_WEIGHT_COMPOSE_OPS:
                raise ValueError(
                    f"unknown weight_compose op {base!r}; "
                    f"valid: {VALID_WEIGHT_COMPOSE_OPS}"
                )
            return cls(op=base, window=window)
        s = s.strip()
        if s not in VALID_WEIGHT_COMPOSE_OPS:
            raise ValueError(
                f"unknown weight_compose op {s!r}; valid: {VALID_WEIGHT_COMPOSE_OPS}"
            )
        return cls(op=s)


# ═══════════════════════════════════════════════════════════════════════════
# StrategyMeta
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class StrategyMeta:
    """Unified strategy metadata — single source of truth for all strategies."""

    name: str
    display: str = ""
    group: str = ""
    weights: dict[str, float] = field(default_factory=dict)
    description: str = ""
    # factors_needed defaults to keys of weights when not explicit
    factors_needed: list[str] | None = None
    holding_periods: list[str] | None = None

    # ── absorbed from former StrategyMetadata ──
    version: str = "1.0.0"
    strategy_class: str = ""  # "" = metadata-only, non-empty = executable
    author: str = ""
    tags: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    status: str = "active"
    stop_loss_config: dict[str, Any] | None = None

    # ── P0 declarative shell fields (I7 v2; frozen at P0-c1) ─────────────
    directional_weights: dict[str, float] = field(default_factory=dict)
    negate_factors: list[str] = field(default_factory=list)
    cross_section_weighting: str = "equal"  # equal | zscore | rank_pct
    standardize: str = "raw"  # raw | zscore | rank_pct
    weight_compose: WeightComposeSpec = field(default_factory=WeightComposeSpec)
    top_k: int = 30
    rebalance_days: int = 5
    min_factors_required: int = 2

    # ── T3: 组合约束（可选；默认 None = 无约束/沿用引擎默认）──────────
    constraints: ConstraintSet | None = None

    def __post_init__(self) -> None:
        if self.factors_needed is None:
            # I7 v2: prefer directional_weights; fall back to weights for back-compat
            if self.directional_weights:
                self.factors_needed = list(self.directional_weights.keys())
            else:
                self.factors_needed = list(self.weights.keys())
        if self.holding_periods is None:
            self.holding_periods = ["5d", "10d", "20d"]

        # I7 v2 validation: enum + range checks
        if self.cross_section_weighting not in ("equal", "zscore", "rank_pct"):
            raise ValueError(
                f"cross_section_weighting must be equal|zscore|rank_pct, "
                f"got {self.cross_section_weighting!r}"
            )
        if self.standardize not in ("raw", "zscore", "rank_pct"):
            raise ValueError(
                f"standardize must be raw|zscore|rank_pct, got {self.standardize!r}"
            )
        if not (1 <= self.top_k <= 1000):
            raise ValueError(f"top_k must be in [1, 1000], got {self.top_k}")
        if not (1 <= self.rebalance_days <= 252):
            raise ValueError(
                f"rebalance_days must be in [1, 252], got {self.rebalance_days}"
            )
        if self.min_factors_required < 1:
            raise ValueError(
                f"min_factors_required must be >= 1, got {self.min_factors_required}"
            )
        if not isinstance(self.weight_compose, WeightComposeSpec):
            msg = (
                "weight_compose must be a WeightComposeSpec instance; "
                "use WeightComposeSpec.parse('rolling_ic:60d') for the string form"
            )
            raise TypeError(msg)
        # I7 v2: directional_weights and weights must not both be non-empty
        if self.directional_weights and self.weights:
            msg = (
                "directional_weights and weights cannot both be non-empty; "
                "during migration, fill weights= and leave directional_weights empty, "
                "or vice versa"
            )
            raise ValueError(msg)


@dataclass
class V4Config:
    v2_percentile: float = 0.7
    v3_percentile: float = 0.8
    top_k: int = 30
    weighting: str = "equal"
    min_stocks_after_v2: int = 50
    execution_lag: int = 1
    v2_factors_dir: str = ""
    v3_factors_dir: str = ""
    v3_models_dir: str = field(
        default_factory=lambda: str(CACHE_DIR / "ml_models" / "v3")
    )
    output_dir: str = field(default_factory=lambda: str(PROJECT_ROOT / "output" / "v4"))

    def __post_init__(self):
        if not 0 <= self.v2_percentile <= 1:
            raise ValueError(
                f"v2_percentile must be in [0,1], got {self.v2_percentile}"
            )
        if not 0 <= self.v3_percentile <= 1:
            raise ValueError(
                f"v3_percentile must be in [0,1], got {self.v3_percentile}"
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.execution_lag < 0:
            raise ValueError(f"execution_lag must be >= 0, got {self.execution_lag}")
        if self.weighting not in ("equal", "score_weighted"):
            raise ValueError(
                f"weighting must be 'equal' or 'score_weighted', got {self.weighting}"
            )


DEFAULT_V4_CONFIG = V4Config()


# ═════════════════════════════════════════════════════════════════════════
#  Lifecycle / risk knobs (stored in StrategyMeta.config dict)
#
#  Foundation contract is frozen (I7 v2), so new StrategyMeta fields are
#  forbidden. These knobs live in the existing \ dict and are read
#  via the helpers below.
# ═════════════════════════════════════════════════════════════════════════

#: Possible values for \ lifecycle field.
PRODUCTION_STATUS_DRAFT = "draft"
PRODUCTION_STATUS_READY = "ready"
PRODUCTION_STATUS_RETIRED = "retired"

#: Default K for MinHoldingsWrapper. See strategies/risk/min_holdings.py.
DEFAULT_MIN_HOLDINGS = 10

#: Default decay-retire threshold. See strategies/risk/decay_monitor.py.
DEFAULT_DECAY_RETIRE_RATIO = 0.3
DEFAULT_DECAY_RETIRE_STREAK = 2

#: Default min cash ratio for CashAllocator. See strategies/risk/cash_allocator.py.
DEFAULT_MIN_CASH_RATIO = 0.0


def _cfg_get(meta, key, default):
    """Read key from meta.config with default. Safe on None / missing config."""
    if meta is None:
        return default
    cfg = getattr(meta, "config", None) or {}
    return cfg.get(key, default)


def get_min_holdings(meta):
    """Per-period minimum stocks to hold (K). Default 10."""
    return int(_cfg_get(meta, "min_holdings", DEFAULT_MIN_HOLDINGS))


def get_decay_config(meta):
    """Return {ratio, streak} dict for DecayMonitor configuration."""
    return {
        "decay_retire_ratio": float(
            _cfg_get(meta, "decay_retire_ratio", DEFAULT_DECAY_RETIRE_RATIO)
        ),
        "decay_retire_streak": int(
            _cfg_get(meta, "decay_retire_streak", DEFAULT_DECAY_RETIRE_STREAK)
        ),
    }


def get_min_cash_ratio(meta):
    """Bear-market minimum cash ratio for CashAllocator. Default 0.0."""
    return float(_cfg_get(meta, "min_cash_ratio", DEFAULT_MIN_CASH_RATIO))


def get_production_status(meta):
    """Lifecycle: 'draft' | 'ready' | 'retired'. Default 'draft'."""
    return str(_cfg_get(meta, "production_status", PRODUCTION_STATUS_DRAFT))


def get_oos_thresholds(meta):
    """Optional OOSGateConfig override fields. Empty dict means use defaults."""
    val = _cfg_get(meta, "oos_thresholds", {})
    return dict(val) if isinstance(val, dict) else {}


def set_lifecycle(
    meta,
    *,
    production_status=None,
    min_holdings=None,
    decay_retire_ratio=None,
    decay_retire_streak=None,
    min_cash_ratio=None,
    oos_thresholds=None,
):
    """Return a NEW StrategyMeta with requested knobs set in config.

    StrategyMeta is NOT mutated in place — callers decide whether to keep
    the old reference or replace the entry in the registry.
    """
    from dataclasses import replace as _dc_replace

    cfg = dict(meta.config)
    if production_status is not None:
        cfg["production_status"] = production_status
    if min_holdings is not None:
        cfg["min_holdings"] = int(min_holdings)
    if decay_retire_ratio is not None:
        cfg["decay_retire_ratio"] = float(decay_retire_ratio)
    if decay_retire_streak is not None:
        cfg["decay_retire_streak"] = int(decay_retire_streak)
    if min_cash_ratio is not None:
        cfg["min_cash_ratio"] = float(min_cash_ratio)
    if oos_thresholds is not None:
        cfg["oos_thresholds"] = dict(oos_thresholds)
    return _dc_replace(meta, config=cfg)


# Alias for the dict-shaped decay config returned by get_decay_config.
DecayConfigDict = dict

__all__ = [
    "DEFAULT_DECAY_RETIRE_RATIO",
    "DEFAULT_DECAY_RETIRE_STREAK",
    "DEFAULT_MIN_CASH_RATIO",
    "DEFAULT_MIN_HOLDINGS",
    "DEFAULT_V4_CONFIG",
    "PRODUCTION_STATUS_DRAFT",
    "PRODUCTION_STATUS_READY",
    "PRODUCTION_STATUS_RETIRED",
    "VALID_WEIGHT_COMPOSE_OPS",
    "StrategyMeta",
    "V4Config",
    "WeightComposeSpec",
    "get_decay_config",
    "get_min_cash_ratio",
    "get_min_holdings",
    "get_oos_thresholds",
    "get_production_status",
    "set_lifecycle",
]
