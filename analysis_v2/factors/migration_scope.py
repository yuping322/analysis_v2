"""§12 已实现因子发现：迁移验收范围与分级阈值。

与 ``docs/design/factor-unified-design.md`` §6.2 对齐；供 ``scripts/verify_migration.py`` 与
``tests/test_migration_equivalence.py`` 共用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .base import Factor, FactorBase, FactorRegistry
from .compute_fallback_factor import ComputeFallbackFactor
from .cube_financial_specs import VALUATION_CUBE_FIELDS
from .factory import IndicatorFactor
from .financial_cube_bases import (
    FinancialCashflowCubeTTM,
    FinancialCubePassthroughFactor,
    FinancialIncomeCubeTTM,
    FinancialIncomeCubeTTMDualFallback,
    FinancialIncomeCubeTTMTripleFallback,
)
from .macro_base import MacroFactorBase

InputTier = Literal[
    "ohlcv", "valuation", "financial", "macro", "industry", "gs_quant", "mixed"
]

# §6.2 ❌ — 未纳入统一 evaluate 验收
# 只保留仍有因子使用此 category 且未完成迁移的类目。
# 已清理 10 个死类别（因子实际使用其他 category 名）：
#   style_quality→quality, style_growth→growth, news_sentiment→sentiment,
#   qlib_alpha→alpha101/alpha191, analyst→sentiment, commercial→financial 等,
#   risk→risk_factors, trend_efficiency→technical, volume_extended→technical, alpha(无使用)
EXCLUDED_CATEGORIES: frozenset[str] = frozenset(
    {
        "barra",
        "guosheng",
        "signal",
        "northbound",
        "news",
        "qlib",
        "alpha101",
        "alpha191",
        "ai_gen",
        "champion",
        "compound",
        "expression",
        "intraday",
        "events",
        "custom",
    }
)

# §6.2 ✅ 类目（含 talib / gs_quant）
INCLUDED_CATEGORIES: frozenset[str] = frozenset(
    {
        "technical",
        "momentum",
        "volume",
        "volatility",
        "volatility_extended",
        "talib",
        "candlestick",
        "price_position",
        "money_flow",
        "return_derived",
        "gs_quant",
        "valuation",
        "style_value",
        "sentiment",
        "macro",
        "industry",
        "financial",
    }
)

# gs_quant：全样本标量 / 非滚动统计，放宽阈值或标记 relaxed
GS_QUANT_RELAX_THRESHOLD: float = 1e-2
GS_QUANT_FULL_SAMPLE_NAMES: frozenset[str] = frozenset(
    {
        "gs_sharpe_ratio",
        "gs_sortino_ratio",
        "gs_calmar_ratio",
        "gs_mar_ratio",
        "gs_omega_ratio",
        "gs_cagr",
        "gs_var_historical",
        "gs_es_historical",
        "gs_skewness",
        "gs_kurtosis",
        "gs_excess_kurtosis",
        "gs_autocorrelation",
        "gs_partial_autocorrelation",
        "gs_drawdown_duration",
        "gs_average_drawdown",
        "gs_average_recovery_time",
    }
)

# 财务 / 估值 mock ffill 略宽
FINANCIAL_DEFAULT_THRESHOLD: float = 1e-2
VALUATION_DEFAULT_THRESHOLD: float = 1e-4

# L1 冒烟：每 input_tier 一个代表 + 关键 OHLCV
SMOKE_REPRESENTATIVE_BY_TIER: dict[InputTier, str] = {
    "ohlcv": "ma_5",
    "valuation": "market_cap",
    "financial": "ebit",
    "macro": "shibor_overnight",
    "industry": "banking",
    "gs_quant": "gs_volatility",
}

SMOKE_EXTRA_OHLCV: tuple[str, ...] = (
    "ma_10",
    "ma_20",
    "ma_60",
    "ema_5",
    "ema_12",
    "rsi_6",
    "rsi_14",
    "macd_dif",
    "macd_dea",
    "atr_14",
    "cci_20",
)


@dataclass(frozen=True)
class FactorScopeEntry:
    """单个已实现因子的验收元数据。"""

    name: str
    input_tier: InputTier
    threshold: float
    skip_reason: str | None = None
    relaxed: bool = False


def migration_threshold_for_factor(factor_name: str) -> float:
    """分级验收阈值（``docs/design/factor-unified-design.md`` §12.3）。"""
    n = factor_name.lower()
    if n in GS_QUANT_FULL_SAMPLE_NAMES:
        return GS_QUANT_RELAX_THRESHOLD
    if n.startswith("gs_"):
        return 5e-4
    if n.startswith(("atr_", "atr_norm")):
        return 1e-4
    if (
        "skewness_" in n
        or "kurtosis_" in n
        or n.startswith("cci_")
        or "_skew" in n
        or "_kurt" in n
    ):
        return 5e-4
    if "_ewm" in n or n.startswith("ewm_"):
        return 1e-3
    if (
        n.startswith(
            (
                "ma_",
                "ema_",
                "a_ema_",
                "rsi_",
                "kdj_",
                "trix",
                "mass",
                "aroon",
                "talib_",
            )
        )
        or "macd" in n
        or "boll" in n
    ):
        return 1e-5
    return 1e-5


def _is_legacy_delegate(inst: FactorBase) -> bool:
    return type(inst).__name__.startswith("LegacyDeleg_")


def _is_financial_cube_factor(inst: FactorBase) -> bool:
    return isinstance(
        inst,
        (
            FinancialCubePassthroughFactor,
            FinancialIncomeCubeTTM,
            FinancialIncomeCubeTTMDualFallback,
            FinancialIncomeCubeTTMTripleFallback,
            FinancialCashflowCubeTTM,
        ),
    )


def _is_financial_formula_factor(cls: type) -> bool:
    """多列立方体公式（非 cube 基类子类）。"""
    mod = getattr(cls, "__module__", "")
    if not mod.endswith(".financials"):
        return False
    if not issubclass(cls, Factor):
        return False
    if _is_financial_cube_factor(cls):  # type: ignore[arg-type]
        return False
    if issubclass(cls, ComputeFallbackFactor):
        return False
    inputs = getattr(cls, "inputs", None) or {}
    return any(spec[0] == "financial" for spec in inputs.values())


def _is_macro_broadcast(inst: FactorBase) -> bool:
    if not isinstance(inst, MacroFactorBase):
        return False
    return bool(getattr(inst, "_broadcast_to_all", False))


def _resolve_input_tier(
    inst: FactorBase, specs: dict[str, tuple[str, str, str]]
) -> InputTier:
    sources = {v[0] for v in specs.values()}
    if inst.category == "industry" or inst.name in _industry_factor_names():
        return "industry"
    if inst.category == "gs_quant" or inst.name.startswith("gs_"):
        return "gs_quant"
    if inst.category == "macro" or "macro" in sources:
        return "macro"
    if "financial" in sources:
        return "financial"
    if "valuation" in sources or inst.name in VALUATION_CUBE_FIELDS:
        return "valuation"
    if sources <= {"ohlcv"}:
        return "ohlcv"
    if len(sources) > 1:
        return "mixed"
    return "ohlcv"


def _industry_factor_names() -> frozenset[str]:
    try:
        from .industry import INDUSTRY_FACTORS

        return frozenset(INDUSTRY_FACTORS)
    except ImportError:
        return frozenset()


def _talib_available() -> bool:
    try:
        from ..indicators.talib_wrapper import _TALIB_AVAILABLE

        return bool(_TALIB_AVAILABLE)
    except ImportError:
        return False


def _skip_reason_for(inst: FactorBase, name: str) -> str | None:
    if inst.category == "talib" or name.lower().startswith("talib_"):
        if not _talib_available():
            return "talib_unavailable"
    return None


def _is_implemented_factor(inst: FactorBase, name: str) -> bool:
    if _is_legacy_delegate(inst):
        return False

    cat = (inst.category or "").lower()
    if cat in EXCLUDED_CATEGORIES:
        return False

    if _is_financial_cube_factor(inst) or _is_financial_formula_factor(type(inst)):
        return True

    if name in _industry_factor_names() or cat == "industry":
        return isinstance(inst, Factor)

    if _is_macro_broadcast(inst):
        return True

    if isinstance(inst, IndicatorFactor):
        return cat in INCLUDED_CATEGORIES or cat == "gs_quant" or cat == "talib"

    if not isinstance(inst, Factor):
        return False

    if isinstance(inst, ComputeFallbackFactor) and not _is_macro_broadcast(inst):
        return False

    specs = inst.batch_input_map()
    if not specs:
        return False

    if cat and cat not in INCLUDED_CATEGORIES:
        # 允许无 category 但属于 P0 模块的 Factor（少见）
        if cat not in ("technical", "momentum", "volume"):
            return False

    return True


def iter_implemented_factors(
    *,
    input_tier: InputTier | None = None,
    smoke_only: bool = False,
) -> list[FactorScopeEntry]:
    """遍历 §6.2 已实现因子（canonical 名，去重排序）。"""
    entries: list[FactorScopeEntry] = []
    seen: set[str] = set()

    for name in sorted(FactorRegistry.list_factors()):
        if name in seen:
            continue
        try:
            inst = FactorRegistry.get(name)
        except ValueError:
            continue
        if inst.name != name:
            continue
        if not _is_implemented_factor(inst, name):
            continue

        specs = inst.batch_input_map()
        tier = _resolve_input_tier(inst, specs)
        if input_tier is not None and tier != input_tier:
            continue

        skip = _skip_reason_for(inst, name)
        relaxed = name in GS_QUANT_FULL_SAMPLE_NAMES
        th = migration_threshold_for_factor(name)
        if _is_financial_cube_factor(inst) or _is_financial_formula_factor(type(inst)):
            th = max(th, FINANCIAL_DEFAULT_THRESHOLD)
        if tier == "valuation":
            th = max(th, VALUATION_DEFAULT_THRESHOLD)

        entries.append(
            FactorScopeEntry(
                name=name,
                input_tier=tier,
                threshold=th,
                skip_reason=skip,
                relaxed=relaxed,
            )
        )
        seen.add(name)

    if smoke_only:
        smoke_names: set[str] = set(SMOKE_EXTRA_OHLCV)
        for rep in SMOKE_REPRESENTATIVE_BY_TIER.values():
            smoke_names.add(rep)
        entries = [e for e in entries if e.name in smoke_names]

    return entries


def iter_smoke_factors() -> list[FactorScopeEntry]:
    """PR 默认冒烟子集（~20）。"""
    return iter_implemented_factors(smoke_only=True)


def implemented_factor_names(
    *,
    input_tier: InputTier | None = None,
    smoke_only: bool = False,
) -> list[str]:
    return [e.name for e in iter_implemented_factors(input_tier=input_tier, smoke_only=smoke_only)]


def engine_group_implemented_factors() -> dict[str, list[str]]:
    """ENGINE_GROUP_SPECS 中且属于已实现范围的因子名（仅 canonical 小写名）。"""
    from ..factor_batch.engine_group_specs import ENGINE_GROUP_SPECS

    impl = set(implemented_factor_names())
    out: dict[str, list[str]] = {}
    for gid, _fn, names in ENGINE_GROUP_SPECS:
        cols: list[str] = []
        for n in names:
            if n not in impl or n != n.lower():
                continue
            try:
                if FactorRegistry.get(n).name == n:
                    cols.append(n)
            except ValueError:
                continue
        if cols:
            out[gid] = sorted(set(cols))
    return out


def l2_panel_eligible_factors() -> list[str]:
    """适合 L2（evaluate vs compute_batch_factors）的因子：有 ohlcv/financial inputs。"""
    eligible: list[str] = []
    for entry in iter_implemented_factors():
        if entry.skip_reason:
            continue
        if entry.input_tier in ("industry", "macro"):
            continue
        try:
            inst = FactorRegistry.get(entry.name)
            specs = inst.batch_input_map()
            if any(s[0] in ("ohlcv", "financial", "valuation") for s in specs.values()):
                eligible.append(entry.name)
        except ValueError:
            continue
    return eligible


__all__ = [
    "EXCLUDED_CATEGORIES",
    "FINANCIAL_DEFAULT_THRESHOLD",
    "GS_QUANT_FULL_SAMPLE_NAMES",
    "GS_QUANT_RELAX_THRESHOLD",
    "FactorScopeEntry",
    "InputTier",
    "engine_group_implemented_factors",
    "implemented_factor_names",
    "iter_implemented_factors",
    "iter_smoke_factors",
    "l2_panel_eligible_factors",
    "migration_threshold_for_factor",
]
