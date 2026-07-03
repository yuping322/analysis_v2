"""CLI domain modules — each exposes a `register(subparsers)` function.

6 domains organized by 4-layer architecture:
- data:     Layer 0 · 数据管理 (data_download)
- signal:   Layer 2 · 信号检测 (signals)
- backtest: Layer 2 · 回测+组合+风控 (backtesting)
- timing:   Layer 2 · 择时引擎 (timing_engine)
- research: Layer 3 · 研究挖掘 (mining → ML → reports)
- viz:      Layer 3 · 可视化 (charts)
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

DOMAINS = []
_domain_names = ("data", "pool", "signal", "backtest", "timing", "research", "viz", "news", "market_assessment", "market_state", "market_4d", "attribution", "theme")

_PACKAGE = __package__


class _LazyDomain:
    """Defers importlib.import_module until register() is called."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._mod = None

    def register(self, subparsers) -> None:
        if self._mod is None:
            self._mod = importlib.import_module(f".{self._name}", _PACKAGE)
        self._mod.register(subparsers)


for _name in _domain_names:
    DOMAINS.append(_LazyDomain(_name))


# ── Lazy module-level attributes ──
# These are imported on demand via __getattr__ to keep `import cli_commands` fast.
_LAZY_ATTRS = {
    "factor_batch": ("analysis_v2.factor_batch.cli", "register"),
    "factor": ("analysis_v2.cli_commands.factor.adapter", "register"),
    "cli_test": ("analysis_v2.cli_commands.pipeline._cli_test.cli", "register"),
    "alpha_lab": ("analysis_v2.cli_commands.alpha_lab", "register"),
    "evaluation": ("analysis_v2.cli_commands.evaluation", "register"),
    "external": ("analysis_v2.cli_commands.external", "register"),
}


def __getattr__(name: str):
    """Lazy-load modules and domains on first attribute access."""
    # Domain modules (e.g. `from cli_commands import research`)
    if name in _domain_names:
        try:
            mod = importlib.import_module(f".{name}", _PACKAGE)
            globals()[name] = mod
            return mod
        except ImportError as e:
            raise AttributeError(str(e)) from e
    # Lazy attributes (factor_batch, factor, cli_test, alpha_lab, evaluation, external)
    if name in _LAZY_ATTRS:
        import_path, register_func = _LAZY_ATTRS[name]
        try:
            register_fn = importlib.import_module(import_path)
            if register_func:
                register_fn = getattr(register_fn, register_func)

            class _LazyModule:
                def register(self, subparsers):
                    register_fn(subparsers)

            mod = _LazyModule()
            globals()[name] = mod
            DOMAINS.append(mod)
            return mod
        except ImportError as e:
            logger.warning("Failed to load %s: %s", name, e)
            raise AttributeError(str(e)) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DOMAINS",
    "alpha_lab",
    "backtest",
    "cli_test",
    "data",
    "evaluation",
    "external",
    "factor",
    "factor_batch",
    "research",
    "signal",
    "timing",
    "viz",
    "attribution",
]
