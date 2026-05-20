"""Champion factor bridge — sync ChampionRegistry → FactorRegistry.

Reads champion factors discovered by the GA mining pipeline from
``champions/champions_registry.json`` and registers them as
:class:`CompoundExpressionFactor` instances in :class:`FactorRegistry`.

This closes the feedback loop::

    factors → mining → evaluation → factors (registration)

so that GA-discovered factors are immediately usable in batch compute,
signals, backtesting, and the :class:`~.api.FactorAPI`.

每个因子包含 detail 字段，提供数据来源、构造方法、经济含义等详细说明。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .base import FactorRegistry
from .compound import (
    CompoundExpressionFactor,
    _all_builtins,
    extract_variable_names,
    register_missing_dependency,
    resolve_dependencies,
)
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

logger = logging.getLogger(__name__)

DEFAULT_CHAMPIONS_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data_cache"
    / "champions"
    / "champions_registry.json"
)


def sync_champions_to_factors(champions_path: str | None = None) -> int:
    """Read active champions and register them as CompoundExpressionFactors.

    First unregisters any existing champion-category factors from FactorRegistry,
    then registers all active champions from the file.

    Args:
        champions_path: Path to ``champions_registry.json``.
                        Defaults to ``<project_root>/champions/champions_registry.json``.

    Returns:
        Number of champion factors successfully registered.
    """
    path = Path(champions_path) if champions_path else DEFAULT_CHAMPIONS_PATH
    if not path.exists():
        logger.info("No champion registry at %s, skipping", path)
        return 0

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except API_EXCEPTIONS as exc:
        logger.exception("Failed to read champion registry %s: %s", path, exc)
        return 0

    champions = data.get("champions", [])
    if not champions:
        logger.info("No champions in registry at %s", path)
        return 0

    # Replace all existing champion-category factors with current registry state
    unregister_champion_factors()

    registered = 0
    for champion in champions:
        if champion.get("status", "active") != "active":
            continue

        name: str = champion["name"]
        expression: str = champion["expression"]
        metrics: dict = champion.get("metrics", {})

        # Auto-register missing base factors referenced by this champion
        builtins = _all_builtins()
        for var_name in extract_variable_names(expression):
            if var_name in builtins:
                continue
            try:
                FactorRegistry.get(var_name)
            except ValueError:
                # Not registered — try to auto-register
                register_missing_dependency(var_name)

        try:
            deps = resolve_dependencies(expression)
            fitness = metrics.get("fitness", "N/A")
            factor = CompoundExpressionFactor(
                name=name,
                expression=expression,
                description=f"Champion factor (fitness={fitness})",
                category="champion",
                dependencies=deps,
            )
            FactorRegistry.register(name, factor)
            logger.info(
                "Registered champion factor '%s': %s (deps: %s)",
                name,
                expression,
                deps,
            )
            registered += 1
        except API_EXCEPTIONS as exc:
            logger.exception(
                "Failed to register champion factor '%s' (%s): %s",
                name,
                expression,
                exc,
            )

    logger.info("Registered %d champion factors from %s", registered, path)
    return registered


def unregister_champion_factors() -> int:
    """Remove all champion-class factors from FactorRegistry.

    Returns:
        Number of factors removed.
    """
    count = 0
    for name in list(FactorRegistry.list_factors(category="champion")):
        try:
            FactorRegistry._FactorRegistry__factors.pop(name, None)
            if name.lower() in FactorRegistry._FactorRegistry__aliases:
                FactorRegistry._FactorRegistry__aliases.pop(name.lower(), None)
            count += 1
        except API_EXCEPTIONS:
            pass
    if count:
        logger.info("Unregistered %d champion factors", count)
    return count


# Auto-sync on module import — same pattern as ai_gen_factors.register_ai_gen_factors()
_sync_result: int = sync_champions_to_factors()
