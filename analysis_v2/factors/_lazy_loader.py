"""Lazy factor module loader.

Instead of importing all 30+ factor submodules at startup (triggering 979+
FactorRegistry.register calls), modules are registered as lazy entries and
only imported when FactorRegistry.get() or list_factors() is called.

Ordering groups ensure modules with dependencies load in correct sequence:
  - Group 0: Core factor modules (no ordering constraints)
  - Group 1: Extended modules (ai_gen, champion, commercial, etc.)
  - Group 2: commercial.register_all() post-load hook
  - Group 3: guosheng (must come after commercial.register_all)
  - Group 4: Bridge registrations (must come after all static factors)
  - Group 10: External plugins via entry_points

External factor plugins discovered via
importlib.metadata.entry_points(group="analysis_v2.factors").
"""

from __future__ import annotations

import importlib
import logging
import threading
from typing import Callable

logger = logging.getLogger(__name__)

_LAZY_ENTRIES: list[_LazyEntry] = []
_LOADED: set[str] = set()
_LOCK = threading.RLock()
_PLUGIN_DISCOVERED = False
_IN_PROGRESS: set[str] = set()  # modules currently being imported


class _LazyEntry:
    __slots__ = ("module_path", "post_hook", "order", "optional")

    def __init__(
        self,
        module_path: str,
        post_hook: Callable[[], None] | None = None,
        order: int = 0,
        optional: bool = False,
    ):
        self.module_path = module_path
        self.post_hook = post_hook
        self.order = order
        self.optional = optional


def register_lazy(
    module_path: str,
    post_hook: Callable[[], None] | None = None,
    order: int = 0,
    optional: bool = False,
) -> None:
    """Register a factor module to be loaded lazily.

    Args:
        module_path: Dotted import path, e.g. "analysis_v2.factors.barra"
        post_hook: Callable to run after the module is loaded (e.g.
            commercial.register_all)
        order: Ordering group — modules load in ascending order
        optional: If True, ModuleNotFoundError is silently skipped
    """
    with _LOCK:
        _LAZY_ENTRIES.append(_LazyEntry(module_path, post_hook, order, optional))


def register_post_hook(
    hook: Callable[[], None],
    order: int = 0,
    name: str = "",
) -> None:
    """Register a post-load hook without a module to import.

    Use for ordering constraints that need code to run after a set of
    modules has been loaded (e.g. bridge registrations, signal bridge).
    """
    with _LOCK:
        _LAZY_ENTRIES.append(_LazyEntry(module_path="", post_hook=hook, order=order))


def _load_one(entry: _LazyEntry) -> bool:
    """Load a single lazy module entry. Returns True on success.

    If module_path is empty, only runs the post_hook (if any).
    Skips modules currently being imported to prevent recursive loops.
    """
    with _LOCK:
        if entry.module_path and entry.module_path in _IN_PROGRESS:
            return True
        if entry.module_path and entry.module_path in _LOADED:
            return True

    if not entry.module_path:
        _run_hook(entry)
        return True

    with _LOCK:
        if entry.module_path in _LOADED:
            return True
        _IN_PROGRESS.add(entry.module_path)

    try:
        importlib.import_module(entry.module_path)
    except ModuleNotFoundError:
        with _LOCK:
            _IN_PROGRESS.discard(entry.module_path)
        if entry.optional:
            logger.debug(
                "Optional module %s skipped (dependency missing)", entry.module_path
            )
            with _LOCK:
                _LOADED.add(entry.module_path)
            return False
        raise
    except Exception:
        with _LOCK:
            _IN_PROGRESS.discard(entry.module_path)
        logger.warning(
            "Failed to load factor module %s", entry.module_path, exc_info=True
        )
        with _LOCK:
            _LOADED.add(entry.module_path)
        return False

    with _LOCK:
        _IN_PROGRESS.discard(entry.module_path)
        _LOADED.add(entry.module_path)

    if entry.post_hook:
        entry.post_hook()

    return True


def _run_hook(entry: _LazyEntry) -> None:
    """Execute a hook-only entry and mark it as done."""
    with _LOCK:
        if entry.module_path in _LOADED:
            return
        _LOADED.add(entry.module_path)
    if entry.post_hook:
        try:
            entry.post_hook()
        except Exception:  # noqa: BLE001
            logger.warning(
                "Post-hook %s failed",
                getattr(entry.post_hook, "__name__", str(entry.post_hook)),
                exc_info=True,
            )


def ensure_all_loaded() -> None:
    """Load all registered lazy modules in their ordering groups."""
    _discover_plugins()
    with _LOCK:
        entries = sorted(_LAZY_ENTRIES, key=lambda e: e.order)

    for entry in entries:
        if entry.module_path not in _LOADED:
            _load_one(entry)


def ensure_loaded_up_to(max_order: int) -> None:
    """Load all lazy modules with order <= max_order."""
    _discover_plugins()
    with _LOCK:
        entries = [e for e in sorted(_LAZY_ENTRIES, key=lambda e: e.order) if e.order <= max_order]

    for entry in entries:
        if entry.module_path not in _LOADED:
            _load_one(entry)


def try_load_for_factor(name: str) -> bool:
    """Try to load the module that provides the given factor name.

    Strategy:
    1. If factor already in registry → True
    2. Try heuristic module matching → True if found after targeted load
    3. Load all remaining modules → True if found
    4. False if still not found

    Modules are loaded respecting ordering groups — prerequisites load first.
    """
    from .base import FactorRegistry

    if FactorRegistry._lookup(name) is not None:
        return True

    _discover_plugins()

    name_lower = name.lower()
    with _LOCK:
        unloaded = sorted(
            [e for e in _LAZY_ENTRIES if e.module_path not in _LOADED],
            key=lambda e: e.order,
        )

    if not unloaded:
        return False

    # Phase 1: heuristic — try modules whose path matches the factor name
    hints = _name_hints(name_lower)
    for entry in unloaded:
        mod_lower = entry.module_path.lower()
        if any(h in mod_lower for h in hints):
            _ensure_prerequisites_loaded(entry.order)
            _load_one(entry)
            if FactorRegistry._lookup(name) is not None:
                return True

    # Phase 2: load all remaining in order
    for entry in unloaded:
        if entry.module_path not in _LOADED:
            _load_one(entry)

    return FactorRegistry._lookup(name) is not None

    # Phase 1: heuristic — try modules whose path matches the factor name
    hints = _name_hints(name_lower)
    for entry in unloaded:
        mod_lower = entry.module_path.lower()
        if any(h in mod_lower for h in hints):
            _ensure_prerequisites_loaded(entry.order)
            _load_one(entry)
            try:
                FactorRegistry.get(name)
                return True
            except ValueError:
                continue

    # Phase 2: load all remaining in order
    for entry in unloaded:
        if entry.module_path not in _LOADED:
            _load_one(entry)

    try:
        FactorRegistry.get(name)
        return True
    except ValueError:
        return False


def _ensure_prerequisites_loaded(min_order: int) -> None:
    """Load all unloaded modules with order < min_order."""
    with _LOCK:
        prereqs = [
            e
            for e in sorted(_LAZY_ENTRIES, key=lambda e: e.order)
            if e.order < min_order and e.module_path not in _LOADED
        ]
    for entry in prereqs:
        _load_one(entry)


def _name_hints(name_lower: str) -> list[str]:
    """Map factor name patterns to likely module path substrings."""
    hints: list[str] = []
    if name_lower.startswith("gs_") or "guosheng" in name_lower:
        hints.extend(["guosheng", "gs_quant"])
    if name_lower.startswith("ai_") or name_lower.startswith("ai_flow") or name_lower.startswith("ai_foren") or name_lower.startswith("ai_earn"):
        hints.append("ai_gen")
    if name_lower.startswith("qlib_alpha"):
        hints.append("qlib_alpha")
    if name_lower.startswith("qlib_") and not name_lower.startswith("qlib_alpha"):
        hints.append("qlib_factor")
    if name_lower.startswith("macro") and not name_lower.startswith("macro_beta"):
        hints.extend(["macro_base", "macro"])
    if name_lower.startswith("macro_beta"):
        hints.append("macro_beta")
    if name_lower.startswith("intraday_") or name_lower.startswith("intra_"):
        hints.append("intraday")
    if name_lower.startswith("barra_"):
        hints.append("barra")
    if "northbound" in name_lower:
        hints.append("northbound")
    if name_lower.startswith("style_"):
        hints.extend(["style_growth", "style_quality", "style_value"])
    if name_lower.startswith("rsi") or name_lower.startswith("macd"):
        hints.extend(["technical", "technical_talib"])
    if name_lower.startswith("ma_") or name_lower.startswith("ema_") or name_lower.startswith("sma_"):
        hints.extend(["technical", "technical_talib"])
    if name_lower.startswith("pe") or name_lower.startswith("pb") or name_lower.startswith("ps_ratio") or name_lower.startswith("pcf"):
        hints.extend(["financials", "style_value"])
    if name_lower.startswith("momentum") or name_lower.startswith("ret_"):
        hints.append("momentum")
    if name_lower.startswith("volume") or name_lower.startswith("vol_") or name_lower.startswith("turnover"):
        hints.extend(["volume", "volume_extended"])
    if name_lower.startswith("money_flow") or name_lower.startswith("flow_"):
        hints.append("money_flow")
    if name_lower.startswith("sentiment"):
        hints.append("sentiment")
    if name_lower.startswith("signal_"):
        hints.append("signal_factor")
    if name_lower.startswith("risk"):
        hints.extend(["risk", "commercial"])
    if name_lower.startswith("champion_"):
        hints.append("champion")
    if name_lower.startswith("compound_"):
        hints.append("compound")
    if name_lower.startswith("analyst"):
        hints.append("analyst")
    if name_lower.startswith("news"):
        hints.extend(["news_factor", "news_sentiment"])
    if name_lower.startswith("event"):
        hints.append("event")
    if name_lower.startswith("candle"):
        hints.append("candlestick")
    if name_lower.startswith("price_pos"):
        hints.append("price_position")
    if name_lower.startswith("industry") or name_lower.startswith("sector"):
        hints.append("industry")
    if name_lower.startswith("volatility") or name_lower.startswith("ivol"):
        hints.append("volatility_extended")
    if name_lower.startswith("trend_eff"):
        hints.append("trend_efficiency")
    if name_lower.startswith("return_") and not name_lower.startswith("ret_"):
        hints.append("return_derived")
    if name_lower.startswith("custom"):
        hints.append("custom")
    if any(x in name_lower for x in ["comm_", "bridge_", "mac_ratio", "atr_raw"]):
        hints.extend(["commercial", "commercial_bridge"])
    if name_lower.startswith("financial") or name_lower.startswith("eps") or name_lower.startswith("bps") or name_lower.startswith("roe") or name_lower.startswith("roa"):
        hints.append("financials")
    return hints


def _discover_plugins() -> None:
    """Discover external factor plugins via importlib.metadata.entry_points."""
    global _PLUGIN_DISCOVERED
    if _PLUGIN_DISCOVERED:
        return
    _PLUGIN_DISCOVERED = True

    try:
        from importlib.metadata import entry_points

        eps = entry_points(group="analysis_v2.factors")
        for ep in eps:
            register_lazy(ep.value, order=10, optional=True)
            logger.info("Discovered factor plugin: %s = %s", ep.name, ep.value)
    except (TypeError, ImportError):
        logger.debug("No entry_points plugins discovered")


def is_all_loaded() -> bool:
    """Check if all lazy modules have been loaded."""
    with _LOCK:
        return all(e.module_path in _LOADED for e in _LAZY_ENTRIES)