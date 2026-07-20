"""Strategy Registry — authoritative registry of all backtestable strategies.

Exports ALL_STRATEGIES dict, StrategyRegistry (executable), helper functions,
and group-level dicts.

This is the single source of truth for all strategies — both metadata and
executable registrations live here.

Usage::

    from analysis_v2.strategies.registry import (
        ALL_STRATEGIES, get_weights, get_strategies_by_group,
        strategy_registry,
    )
    weights = get_weights("S4_Composite")
    baseline_strategies = get_strategies_by_group("baseline")
    instance = strategy_registry.get("S1_CorrCore")
"""

from __future__ import annotations

import importlib
import threading
from typing import Dict, List, Tuple

from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.production import PRODUCTION_STRATEGIES
from analysis_v2.strategies.strategy_a_configs import STRATEGY_A_CONFIGS
from analysis_v2.strategies.legacy import LEGACY_STRATEGIES
from analysis_v2.strategies.regime import REGIME_STRATEGIES


# ── Baseline Strategies ────────────────────────────────────────────────

_BASELINE_DISPLAY_NAMES: Dict[str, str] = {
    "S8_GrowthDefense": "增长防御",
    "S16_QualityGrowth": "品质增长",
    "S1_YoyOnly": "纯成长",
    "S2_GrowthFlow": "成长+资金流",
    "S3_LiqOnly": "纯流动性",
    "S4_DefOnly": "纯防御",
    "S5_DimOnly": "纯质量",
    "S6_FlowOnly": "纯资金流",
    "S12_StrategyA": "原策略A",
}

_BASELINE_EXTRA_DESCRIPTIONS: Dict[str, str] = {
    "S8_GrowthDefense": "YOY(60%) + DEF(40%) — 质量多因子推荐策略",
    "S16_QualityGrowth": "DimQuality(60%) + YOY(40%) — 备选策略",
    "S1_YoyOnly": "纯 yoy_eps_q (成长) — 单因子 baseline",
    "S2_GrowthFlow": "YOY(50%) + Flow(50%)",
    "S3_LiqOnly": "纯 liquidity_amihud (非流动性溢价)",
    "S4_DefOnly": "纯 defense_profitability",
    "S5_DimOnly": "纯 dim_quality",
    "S6_FlowOnly": "纯 flow_net_mom_20",
    "S12_StrategyA": "原策略A四因子 (已弃用)",
}


def _build_baseline_strategies() -> Dict[str, StrategyMeta]:
    result: Dict[str, StrategyMeta] = {}
    for name, cfg in STRATEGY_A_CONFIGS.items():
        result[name] = StrategyMeta(
            name=name,
            display=_BASELINE_DISPLAY_NAMES.get(name, name),
            group="baseline",
            weights=dict(cfg["weights"]),
            description=_BASELINE_EXTRA_DESCRIPTIONS.get(name, cfg.get("description", "")),
            factors_needed=sorted(cfg["weights"].keys()),
        )
    return result


BASELINE_STRATEGIES: Dict[str, StrategyMeta] = _build_baseline_strategies()

# ── New Factor Strategies ──────────────────────────────────────────────

NEW_FACTOR_STRATEGIES: Dict[str, StrategyMeta] = {
    "S1_CorrCore": StrategyMeta(
        name="S1_CorrCore", display="价量稳定核心", group="new_factor",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"corr_c10_amt20": 1.0},
        description="价量稳定/成交额稳定 — 第一优先核心因子",
        factors_needed=["corr_c10_amt20"], holding_periods=["5d", "10d"],
    ),
    "S2_ValStable": StrategyMeta(
        name="S2_ValStable", display="价值稳定", group="new_factor",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"val_pb_amt_corr": 1.0},
        description="低PB + 成交额稳定 + 价量稳定 — 价值方向最强",
        factors_needed=["val_pb_amt_corr"], holding_periods=["5d", "10d"],
    ),
    "S3_XaRisk": StrategyMeta(
        name="S3_XaRisk", display="跨资产风险调制", group="new_factor",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"xa_qvix500_mom10_amt_corr": 1.0},
        description="跨资产风险状态 × 个股稳态动量 — 跨资产方向最强",
        factors_needed=["xa_qvix500_mom10_amt_corr"], holding_periods=["5d", "10d"],
    ),
    "S4_Composite": StrategyMeta(
        name="S4_Composite", display="综合多因子", group="new_factor",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        standardize="rank_pct",
        directional_weights={
            "corr_c10_amt20": 0.40, "val_pb_amt_corr": 0.35,
            "xa_qvix500_mom10_amt_corr": 0.20, "llr_low_corr_amt": 0.05,
        },
        description="Corr(40%)+Val(35%)+Xa(20%)+LLR(5%) — 多因子组合",
    ),
    "S5_Quick": StrategyMeta(
        name="S5_Quick", display="简配价量价值", group="new_factor",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        standardize="rank_pct",
        directional_weights={"corr_c10_amt20": 0.50, "val_pb_corr_only": 0.50},
        description="Corr(50%)+ValPbCorr(50%) — 极简双因子组合",
        factors_needed=["corr_c10_amt20", "val_pb_corr_only"], holding_periods=["5d", "10d"],
    ),
    "S6_Full": StrategyMeta(
        name="S6_Full", display="全因子综合", group="new_factor",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        standardize="rank_pct",
        directional_weights={
            "corr_c10_amt20": 0.40, "val_pb_amt_corr": 0.30,
            "xa_qvix500_mom10_amt_corr": 0.20, "v34a_simple": 0.10,
        },
        description="Corr(40%)+Val(30%)+Xa(20%)+V34a(10%) — 含低位压缩卫星",
    ),
}

# ── Single-Factor Strategies ───────────────────────────────────────────

SINGLE_FACTOR_STRATEGIES: Dict[str, StrategyMeta] = {
    "F1_CorrOnly": StrategyMeta(
        name="F1_CorrOnly", display="价量稳定 (纯corr)", group="single",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"corr_c10_only": 1.0},
        description="纯价量相关系数 — 极简 baseline",
        factors_needed=["corr_c10_only"], holding_periods=["5d", "10d"],
    ),
    "F2_CorrVol60": StrategyMeta(
        name="F2_CorrVol60", display="价量稳定 (含成交量稳定)", group="single",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"corr_c10_vol60": 1.0},
        description="价量不共振 + 中期成交量稳定",
        factors_needed=["corr_c10_vol60"], holding_periods=["5d", "10d"],
    ),
    "F3_ValPbCorr": StrategyMeta(
        name="F3_ValPbCorr", display="价值备选 (含价量稳定)", group="single",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"val_pb_corr_only": 1.0},
        description="低 PB + 价量稳定 — 简洁版价值因子",
        factors_needed=["val_pb_corr_only"], holding_periods=["5d", "10d"],
    ),
    "F4_LlrLow": StrategyMeta(
        name="F4_LlrLow", display="低位压缩观察", group="single",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"llr_low_corr_amt": 1.0},
        description="低位 + 价量稳定 + 成交额稳定",
        factors_needed=["llr_low_corr_amt"], holding_periods=["5d", "10d"],
    ),
    "F5_V34a": StrategyMeta(
        name="F5_V34a", display="低位压缩苏醒", group="single",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"v34a_simple": 1.0},
        description="低位窄幅价量背离小市值低换手",
        factors_needed=["v34a_simple"], holding_periods=["20d"],
    ),
}

# ── Combined Strategies ────────────────────────────────────────────────

COMBINED_STRATEGIES: Dict[str, StrategyMeta] = {
    "S7_Combo_S8_S3": StrategyMeta(
        name="S7_Combo_S8_S3", display="旧新正交组合", group="baseline",
        weights={
            "yoy_eps_q": 0.36, "defense_profitability": 0.24,
            "xa_qvix500_mom10_amt_corr": 0.40,
        },
        description="60% S8_GrowthDefense + 40% S3_XaRisk",
    ),
}

# ── Merged Registry ────────────────────────────────────────────────────

ALL_STRATEGIES: Dict[str, StrategyMeta] = {}
ALL_STRATEGIES.update(BASELINE_STRATEGIES)
ALL_STRATEGIES.update(NEW_FACTOR_STRATEGIES)
ALL_STRATEGIES.update(SINGLE_FACTOR_STRATEGIES)
ALL_STRATEGIES.update(COMBINED_STRATEGIES)
ALL_STRATEGIES.update(PRODUCTION_STRATEGIES)
from analysis_v2.strategies.jq.original import JQ_STRATEGIES
ALL_STRATEGIES.update(JQ_STRATEGIES)
from analysis_v2.strategies.jq.migrated import MIGRATED_JQ_STRATEGIES
from analysis_v2.strategies.composite.quantgpt_peak_v19 import QUANTGPT_PEAK_V19
ALL_STRATEGIES["QuantGPT_Peak_V19"] = QUANTGPT_PEAK_V19
ALL_STRATEGIES.update(MIGRATED_JQ_STRATEGIES)
ALL_STRATEGIES.update(LEGACY_STRATEGIES)
from analysis_v2.strategies.production import get_fusion_strategies
from analysis_v2.strategies.etf_rotation import ETF_ROTATION_STRATEGIES
ALL_STRATEGIES.update(ETF_ROTATION_STRATEGIES)
FUSION_STRATEGIES = get_fusion_strategies()
ALL_STRATEGIES.update(FUSION_STRATEGIES)
ALL_STRATEGIES.update(REGIME_STRATEGIES)


# ── Strategy Class Resolution Cache ────────────────────────────────────

_STRATEGY_CLASS_CACHE: dict[str, type] = {}


def _resolve_strategy_class(fq_name: str) -> type:
    if fq_name in _STRATEGY_CLASS_CACHE:
        return _STRATEGY_CLASS_CACHE[fq_name]
    mod_name, cls_name = fq_name.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    _STRATEGY_CLASS_CACHE[fq_name] = cls
    return cls


# ── Helpers ────────────────────────────────────────────────────────────

def get_weights(name: str) -> Dict[str, float]:
    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        raise KeyError(f"Unknown strategy: {name}")
    return dict(meta.weights)


def get_strategy_group(name: str) -> str:
    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        raise KeyError(f"Unknown strategy: {name}")
    return meta.group


def get_strategies_by_group(group: str) -> Dict[str, StrategyMeta]:
    return {k: v for k, v in ALL_STRATEGIES.items() if v.group == group}


def get_factor_names() -> List[str]:
    factors: set[str] = set()
    for meta in ALL_STRATEGIES.values():
        factors.update(meta.factors_needed)
    return sorted(factors)


def get_strategy_names() -> List[str]:
    return sorted(ALL_STRATEGIES.keys())


def get_strategy_display(name: str) -> str:
    meta = ALL_STRATEGIES.get(name)
    return meta.display if meta else name


# ═════════════════════════════════════════════════════════════════════════
#  Executable Strategy Registry
# ═════════════════════════════════════════════════════════════════════════


class StrategyRegistry:
    """Thread-safe registry for strategy discovery, versioning, and lifecycle.

    Stores executable strategies in an internal multi-version store
    (``_entries``).  Mirrors each registration into ``ALL_STRATEGIES`` so
    the dict remains the single place to list all strategies.

    Usage::

        from analysis_v2.strategies.registry import strategy_registry

        strategy_registry.register(MyStrategy, name="S_Custom")
        instance = strategy_registry.get("S_Custom")
    """

    def __init__(self):
        self._entries: dict[str, dict[str, StrategyMeta]] = {}
        self._defaults: dict[str, str] = {}
        self._lock = threading.RLock()

    # ── registration ──────────────────────────────────────────────────

    def register(
        self,
        cls_or_instance: type | Any,
        name: str | None = None,
        metadata: StrategyMeta | None = None,
    ) -> str:
        """Register a strategy class or instance.

        When *metadata* is provided the entry is stored as-is.
        Otherwise a ``StrategyMeta`` is built from the class/instance.
        In both cases the entry is mirrored into ``ALL_STRATEGIES``.
        """
        resolved_name: str = ""
        with self._lock:
            if metadata is not None:
                resolved_name = metadata.name
                self._sync_to_all_strategies(resolved_name, metadata)
                version = metadata.version
                if resolved_name not in self._entries:
                    self._entries[resolved_name] = {}
                self._entries[resolved_name][version] = metadata
                if (
                    resolved_name not in self._defaults
                    or self._defaults.get(resolved_name, "") < version
                ):
                    self._defaults[resolved_name] = version
                return resolved_name

            # Lazy import to avoid hard dependency on backtesting at module level
            from analysis_v2.strategies.base import BaseStrategy

            if isinstance(cls_or_instance, type) and issubclass(
                cls_or_instance, BaseStrategy
            ):
                resolved_name = name or cls_or_instance.__name__
                strategy_class = (
                    f"{cls_or_instance.__module__}.{cls_or_instance.__qualname__}"
                )
                version = "1.0.0"
            elif isinstance(cls_or_instance, BaseStrategy):
                resolved_name = name or type(cls_or_instance).__name__
                strategy_class = f"{type(cls_or_instance).__module__}.{type(cls_or_instance).__qualname__}"
                version = "1.0.0"
            else:
                raise TypeError(
                    f"Expected a BaseStrategy class or instance, got {type(cls_or_instance)}"
                )

            meta = StrategyMeta(
                name=resolved_name,
                version=version,
                strategy_class=strategy_class,
                tags=["executable"],
            )
            if resolved_name not in self._entries:
                self._entries[resolved_name] = {}
            self._entries[resolved_name][version] = meta
            if resolved_name not in self._defaults:
                self._defaults[resolved_name] = version
            else:
                existing = self._entries[resolved_name][self._defaults[resolved_name]]
                if version > existing.version:
                    self._defaults[resolved_name] = version
            self._sync_to_all_strategies(resolved_name, meta)
        return resolved_name

    # ── retrieval ─────────────────────────────────────────────────────

    def get(self, name: str, version: str | None = None):
        """Instantiate and return a strategy by name.

        Raises ``KeyError`` if the strategy is metadata-only (no executable class).
        """
        with self._lock:
            versions = self._entries.get(name)
            if versions is None:
                raise KeyError(f"Strategy '{name}' not found")
            ver = version or self._defaults.get(name)
            if ver is None:
                raise KeyError(f"No version found for strategy '{name}'")
            meta = versions.get(ver)
            if meta is None:
                raise KeyError(f"Strategy '{name}' version '{ver}' not found")
            if not meta.strategy_class:
                raise KeyError(
                    f"Strategy '{name}' is metadata-only (no executable class)"
                )
            if meta.status == "archived":
                raise KeyError(f"Strategy '{name}' version '{ver}' is archived")
            cls = _resolve_strategy_class(meta.strategy_class)
            instance = cls()
            if meta.config:
                for k, v in meta.config.items():
                    if hasattr(instance, k):
                        setattr(instance, k, v)
        return instance

    def list(self, filters: dict | None = None) -> list[StrategyMeta]:
        filters = filters or {}
        status_filter = filters.get("status")
        tag_filter = filters.get("tag")
        result: list[StrategyMeta] = []
        with self._lock:
            for versions in self._entries.values():
                for meta in versions.values():
                    if status_filter and meta.status != status_filter:
                        continue
                    if tag_filter and tag_filter not in meta.tags:
                        continue
                    result.append(meta)
        return result

    def deregister(self, name: str) -> bool:
        with self._lock:
            if name in self._entries:
                del self._entries[name]
                self._defaults.pop(name, None)
                return True
            return False

    def get_versions(self, name: str) -> list[StrategyMeta]:
        with self._lock:
            versions = self._entries.get(name)
            if versions is None:
                return []
            return sorted(versions.values(), key=lambda m: m.version, reverse=True)

    def get_default(self, name: str) -> StrategyMeta:
        with self._lock:
            versions = self._entries.get(name)
            if versions is None:
                raise KeyError(f"Strategy '{name}' not found")
            ver = self._defaults.get(name)
            if ver is None:
                raise KeyError(f"No default version for strategy '{name}'")
            meta = versions.get(ver)
            if meta is None:
                raise KeyError(f"Default version '{ver}' missing for strategy '{name}'")
            return meta

    def list_strategies(self, filters: dict | None = None) -> list[StrategyMeta]:
        return self.list(filters)

    def all(self) -> dict[str, StrategyMeta]:
        """Return the default metadata for every registered strategy."""
        with self._lock:
            result: dict[str, StrategyMeta] = {}
            for name, versions in self._entries.items():
                version = self._defaults.get(name)
                if version is not None and version in versions:
                    result[name] = versions[version]
            for name, meta in ALL_STRATEGIES.items():
                result.setdefault(name, meta)
            return result

    def list_active(self) -> list[StrategyMeta]:
        """List non-archived strategies that have not been retired."""
        from analysis_v2.strategies.config import (
            PRODUCTION_STATUS_RETIRED,
            get_production_status,
        )

        return [
            meta
            for meta in self.all().values()
            if meta.status != "archived"
            and get_production_status(meta) != PRODUCTION_STATUS_RETIRED
        ]

    def set_production_status(self, name: str, status: str) -> StrategyMeta:
        """Persist a lifecycle status in the frozen StrategyMeta.config shell."""
        from analysis_v2.strategies.config import set_lifecycle

        with self._lock:
            if name not in ALL_STRATEGIES:
                raise KeyError(f"Strategy {name!r} not found")
            old_meta = ALL_STRATEGIES[name]
            new_meta = set_lifecycle(old_meta, production_status=status)
            ALL_STRATEGIES[name] = new_meta
            versions = self._entries.get(name)
            if versions:
                for version, meta in list(versions.items()):
                    versions[version] = set_lifecycle(
                        meta, production_status=status
                    )
            return new_meta

    def build(
        self,
        name: str,
        providers: "RuntimeProviders",
        version: str | None = None,
    ) -> "Strategy":
        """Compile a registered strategy through the single compiler seam."""
        from analysis_v2.strategies.compiler import build_strategy

        with self._lock:
            versions = self._entries.get(name)
            if versions is None:
                raise KeyError(f"Strategy '{name}' not found")
            resolved_version = version or self._defaults.get(name)
            if resolved_version is None:
                raise KeyError(f"No version found for strategy '{name}'")
            meta = versions.get(resolved_version)
            if meta is None:
                raise KeyError(
                    f"Strategy '{name}' version '{resolved_version}' not found"
                )
        return build_strategy(meta, providers)

    # ── ALL_STRATEGIES sync ────────────────────────────────────────────

    def _sync_to_all_strategies(self, name: str, meta: StrategyMeta) -> None:
        """Mirror a registered executable strategy into ``ALL_STRATEGIES``.

        - If *name* does not exist in ``ALL_STRATEGIES``, a new entry is created.
        - If *name* exists but has an empty ``strategy_class``, the field is
          backfilled from *meta* (common for legacy strategies that exist in
          both registries but only have a class on the executable side).
        """
        existing = ALL_STRATEGIES.get(name)
        if existing is None:
            ALL_STRATEGIES[name] = StrategyMeta(
                name=meta.name,
                display=meta.display or meta.name,
                group=meta.tags[0] if meta.tags else "executable",
                weights=getattr(meta, "weights", {}),
                description=meta.description,
                version=meta.version,
                strategy_class=meta.strategy_class,
                author=meta.author,
                tags=list(meta.tags),
                status=meta.status,
            )
        elif not existing.strategy_class and meta.strategy_class:
            existing.strategy_class = meta.strategy_class


# ── Singleton ──────────────────────────────────────────────────────────

strategy_registry = StrategyRegistry()


# ── Bridge from ALL_STRATEGIES → StrategyRegistry ──────────────────────
# Auto-registers any StrategyMeta with a non-empty strategy_class that
# exists only in ALL_STRATEGIES but not yet in the executable registry.

_LEGACY_PATH = "analysis_v2.strategies.legacy."
_LEGACY_FILE_CACHE: list[str] = []


def _ensure_legacy_file_cache() -> None:
    if _LEGACY_FILE_CACHE:
        return
    import pkgutil
    try:
        legacy_pkg = importlib.import_module(_LEGACY_PATH.rstrip("."))
        _LEGACY_FILE_CACHE.extend(
            name_
            for _, name_, is_pkg_ in pkgutil.iter_modules(legacy_pkg.__path__)
            if not is_pkg_ and name_.startswith("strat_")
        )
    except ImportError:
        pass


def _resolve_class_via_meta(name: str) -> type | None:
    import re
    m = re.match(r"^Strat(\d+)_", name)
    if not m:
        return None
    num = m.group(1)
    prefix = f"strat_{num}_"
    _ensure_legacy_file_cache()
    candidates = [n for n in _LEGACY_FILE_CACHE if n.startswith(prefix)]
    for mod_name in candidates:
        try:
            mod = importlib.import_module(_LEGACY_PATH + mod_name)
            return getattr(mod, name)
        except (ImportError, AttributeError):
            continue
    return None


def _bridge_all_strategies() -> None:
    """Auto-register metadata-only strategies that have an executable class."""
    existing = {m.name for m in strategy_registry.list()}
    for name, meta in ALL_STRATEGIES.items():
        if name in existing:
            continue
        if not meta.strategy_class:
            continue
        # Already has strategy_class — register directly
        mod_path = meta.strategy_class.rsplit(".", 1)[0]
        try:
            strategy_registry.register(
                _resolve_strategy_class(meta.strategy_class),
                name=name,
                metadata=StrategyMeta(
                    name=name,
                    version=meta.version,
                    strategy_class=meta.strategy_class,
                    author=meta.author,
                    description=meta.description,
                    tags=meta.tags,
                    status=meta.status,
                ),
            )
        except (ImportError, AttributeError, KeyError):
            continue


# ── BT_PERIODS ─────────────────────────────────────────────────────────

BT_PERIODS: List[Tuple[str, str, str]] = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]


__all__ = [
    "ALL_STRATEGIES", "BASELINE_STRATEGIES", "BT_PERIODS", "COMBINED_STRATEGIES",
    "FUSION_STRATEGIES", "INDUSTRY_ROTATION_STRATEGIES", "JQ_STRATEGIES",
    "LEGACY_STRATEGIES", "MIGRATED_JQ_STRATEGIES", "NEW_FACTOR_STRATEGIES",
    "PRODUCTION_STRATEGIES", "REGIME_STRATEGIES",
    "SINGLE_FACTOR_STRATEGIES", "StrategyMetadata", "StrategyRegistry",
    "strategy_registry",
    "get_factor_names", "get_strategies_by_group", "get_strategy_display",
    "get_strategy_group", "get_strategy_names", "get_weights",
]

# ── Industry Rotation Strategies ───────────────────────────────────────

INDUSTRY_ROTATION_STRATEGIES: Dict[str, StrategyMeta] = {
    "IR1_IndustryRotation": StrategyMeta(
        name="IR1_IndustryRotation",
        display="行业轮动 V1",
        group="industry_rotation",
        description="composite_3f 选行业 + N_eps_dmi 选个股 (N=4 K=5 R=10 w_eps=0.5)",
        factors_needed=["dmi", "yoy_eps", "momentum_60d", "crowding_davol20", "prosperity_yoy"],
        holding_periods=["10d", "20d"],
        strategy_class="analysis_v2.strategies.industry_rotation.IndustryRotationV1",
        version="1.0.0",
        status="active",
    ),
}

ALL_STRATEGIES.update(INDUSTRY_ROTATION_STRATEGIES)


# ═════════════════════════════════════════════════════════════════════════
#  Built-in strategy registration
#  (absorbed from the former analysis_v2/backtesting/strategies/__init__.py)
# ═════════════════════════════════════════════════════════════════════════

# Backward-compatible alias (old registry exported this name)
StrategyMetadata = StrategyMeta


def _register_builtin_strategies() -> None:
    """Register templates, Strategy A, Quant Lab, ETF, and value-defense strategies."""
    import logging

    logger = logging.getLogger(__name__)

    # ── Template strategies ──
    from analysis_v2.strategies.templates import (
        EqualWeightStrategy,
        MarketCapWeightStrategy,
        MeanReversionStrategy,
        MomentumStrategy,
        MultiFactorLayeredStrategy,
        RegimeAwareStrategy,
        RegimeTimingStrategy,
        SignalTimingStrategy,
        TopKRankStrategy,
    )

    for _tcls in (
        EqualWeightStrategy,
        MarketCapWeightStrategy,
        MomentumStrategy,
        MeanReversionStrategy,
        RegimeAwareStrategy,
        MultiFactorLayeredStrategy,
        TopKRankStrategy,
        RegimeTimingStrategy,
        SignalTimingStrategy,
    ):
        strategy_registry.register(_tcls)

    # ── Strategy A variants (real classes built from STRATEGY_A_CONFIGS) ──
    try:
        from analysis_v2.strategies.strategy_a import STRATEGY_A_CLASSES

        for _sname, _scls in STRATEGY_A_CLASSES.items():
            strategy_registry.register(_scls, name=_sname)
    except ImportError as _e:  # pragma: no cover
        logger.warning("Failed to register Strategy A variants: %s", _e)

    # ── Quant Lab strategies ──
    try:
        from analysis_v2.signals.quant_lab import (
            S1EnsEqualPvSignal,
            S2RegimeConditionalSignal,
            S3WeakComboSignal,
            S4FscoreLongrevSignal,
            S5DynamicWeightsSignal,
        )

        for _name, _cls, _desc in [
            ("S1_EnsEqualPv", S1EnsEqualPvSignal, "量价等权策略"),
            ("S2_RegimeConditional", S2RegimeConditionalSignal, "市场状态条件策略"),
            ("S3_WeakCombo", S3WeakComboSignal, "弱组合策略"),
            ("S4_FscoreLongrev", S4FscoreLongrevSignal, "F-Score 长反转策略"),
            ("S5_DynamicWeights", S5DynamicWeightsSignal, "动态权重策略"),
        ]:
            strategy_registry.register(
                _cls,
                name=_name,
                metadata=StrategyMetadata(
                    name=_name,
                    version="1.0.0",
                    strategy_class=(f"analysis_v2.signals.quant_lab.{_cls.__name__}"),
                    author="Quant Lab",
                    description=_desc,
                    tags=["quant-lab", "signal"],
                ),
            )
    except ImportError:  # pragma: no cover
        pass

    # ── Self-registering strategy modules (register on import) ──
    for _mod in (
        "analysis_v2.strategies.rfscore7_pb10_strategy",
        "analysis_v2.strategies.second_board_strategy",
        "analysis_v2.strategies.etf_rotation_rsrs_strategy",
        "analysis_v2.strategies.etf_kalman_rotation",
        "analysis_v2.strategies.etf_alpha_two_layer",
        "analysis_v2.strategies.etf_momentum_gated",
    ):
        try:
            importlib.import_module(_mod)
        except ImportError as _e:  # pragma: no cover
            logger.warning("Failed to register strategies from %s: %s", _mod, _e)

    # ── Value-defense strategies (strat 11/12/13) ──
    _value_defense = [
        (
            "analysis_v2.strategies.legacy.strat_11_pb_value_dual_stop",
            "Strat11_PBValue_DualStop",
            "Small-cap value (15-60yi / PB<1.5 / PE<20) with dual stop-loss: "
            "individual -15%, portfolio -20%.",
            ["small-cap", "value", "stop-loss", "dual-stop", "defensive"],
        ),
        (
            "analysis_v2.strategies.legacy.strat_12_breadth_gated_position",
            "Strat12_BreadthGatedPosition",
            "Small-cap value (15-60yi / PB<1.5 / PE<20) with 4-tier HS300 "
            "breadth gating (10/7/5/3).",
            ["small-cap", "value", "breadth", "gated", "defensive"],
        ),
        (
            "analysis_v2.strategies.legacy.strat_13_dividend_stability_screen",
            "Strat13_DividendStability",
            "Small-cap (15-60yi) PE<100 + 3y continuous dividends + "
            "dividend_yield>=2%%.",
            ["small-cap", "value", "dividend", "defensive"],
        ),
    ]
    for _mod_path, _cls_name, _desc, _tags in _value_defense:
        try:
            _mod = importlib.import_module(_mod_path)
            _cls = getattr(_mod, _cls_name)
            strategy_registry.register(
                _cls,
                metadata=StrategyMetadata(
                    name=_cls_name,
                    version="1.0.0",
                    strategy_class=f"{_mod_path}.{_cls_name}",
                    author="testlixingren -> analysis_v2.strategies",
                    description=_desc,
                    tags=_tags,
                ),
            )
        except (ImportError, AttributeError):  # pragma: no cover
            pass



# ── OOSDeployGate: demote any "ready" strategy that lacks a valid OOS certificate ──
def _oos_deploy_guard() -> None:
    """Run the OOS deploy gate against all "ready" strategies at registration time.

    The guard runs once at module import. Strategies whose production_status
    resolves to "ready" but lack a valid certificate (or fail threshold checks)
    are demoted to "draft" with a warning. This implements the "hard gate" from
    ADR-0007 and the strategy-hardening plan §1.2.
    """
    import logging

    logger = logging.getLogger(__name__)
    try:
        from analysis_v2.strategies.config import (
            PRODUCTION_STATUS_READY,
            get_production_status,
        )
        from analysis_v2.strategies.risk.oos_deploy_gate import OOSDeployGate
    except ImportError:
        logger.debug("OOSDeployGate not available; skipping guard.")
        return

    gate = OOSDeployGate(auto_demote=True)
    for name, meta in list(ALL_STRATEGIES.items()):
        if get_production_status(meta) != PRODUCTION_STATUS_READY:
            continue
        result = gate.check(meta)
        if not result.passed:
            logger.warning(
                "[OOSDeployGate] %s -> demoted to draft: %s",
                name,
                "; ".join(result.failures) or "(no failures recorded)",
            )

_register_builtin_strategies()
_bridge_all_strategies()
_oos_deploy_guard()

