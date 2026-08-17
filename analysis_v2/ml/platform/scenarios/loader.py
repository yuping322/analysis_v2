"""ScenarioLoader — YAML → PipelineBuilder 自动组装."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import yaml

from analysis_v2.ml.platform import (
    Context,
    PanelMeta,
    PipelineBuilder,
    registry,
)


class ScenarioError(Exception):
    """Raised on scenario loading/validation errors."""


class ScenarioLoader:
    """Load YAML scenario files and convert to PipelineBuilder + Context."""

    def __init__(self, scenarios_dir: str | Path | None = None) -> None:
        self._scenarios_dir = (
            Path(scenarios_dir) if scenarios_dir else Path("scenarios")
        )

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(
        self,
        path: str | Path,
    ) -> PipelineBuilder:
        """Load a YAML scenario file and return a configured PipelineBuilder."""
        data = self._read(path)
        builder = PipelineBuilder()
        self._register_components(data)
        self._build(builder, data)
        return builder

    def build_context(self, path: str | Path, **panels: Any) -> Context:
        """Build a Context from a scenario's ``panels`` section."""
        data = self._read(path)
        panel_specs = data.get("panels", {})
        ctx_panels: dict[str, tuple[Any, PanelMeta]] = {}

        for panel_name, spec in panel_specs.items():
            df = panels.get(panel_name)
            if df is None and spec.get("required", True):
                msg = f"Required panel {panel_name!r} not provided"
                raise ScenarioError(msg)
            if df is None:
                continue
            pm = PanelMeta(
                name=panel_name,
                instrument_col=spec.get("instrument_col", "instrument"),
                time_col=spec.get("time_col", "datetime"),
                frequency=spec.get("frequency", "1d"),
            )
            ctx_panels[panel_name] = (df, pm)

        run_id = data.get("meta", {}).get("name", "scenario")
        return Context(run_id=run_id, panels=ctx_panels)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _read(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        if not p.is_absolute():
            p = self._scenarios_dir / p
        if not p.exists():
            msg = f"Scenario file not found: {p}"
            raise ScenarioError(msg)
        with p.open() as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            msg = (
                f"Scenario file must contain a YAML mapping, got {type(data).__name__}"
            )
            raise ScenarioError(msg)
        return data

    def _register_components(self, data: dict[str, Any]) -> None:
        components = data.get("components", [])
        for comp_cfg in components:
            self._ensure_registered(comp_cfg)

    def _build(self, builder: PipelineBuilder, data: dict[str, Any]) -> None:
        pipeline = data.get("pipeline", [])
        for step_cfg in pipeline:
            self._add_step(builder, step_cfg)

    def _add_step(self, builder: PipelineBuilder, cfg: dict[str, Any]) -> None:
        name: str = cfg.get("name", "")
        if not name:
            msg = "Pipeline step missing 'name'"
            raise ScenarioError(msg)
        depends_on: list[str] | None = cfg.get("depends_on")
        builder.add(name, depends_on=depends_on)

    def _ensure_registered(self, cfg: dict[str, Any]) -> None:
        name = cfg.get("name", "")
        if not name:
            return
        if registry.has(name):
            return
        class_path = cfg.get("class_path")
        if class_path:
            self._import_and_register(class_path)

    def _import_and_register(self, class_path: str) -> None:
        module_path, _, class_name = class_path.rpartition(".")
        if not module_path or not class_name:
            msg = f"Invalid class_path: {class_path!r} (expected module.ClassName)"
            raise ScenarioError(msg)
        try:
            module = import_module(module_path)
        except ImportError as exc:
            msg = f"Cannot import module {module_path!r}: {exc}"
            raise ScenarioError(msg) from exc
        cls = getattr(module, class_name, None)
        if cls is None:
            msg = f"Class {class_name!r} not found in module {module_path!r}"
            raise ScenarioError(msg)
        if hasattr(cls, "meta"):
            instance = cls() if callable(cls) else cls
            registry.register(instance)


loader = ScenarioLoader()

__all__ = [
    "ScenarioError",
    "ScenarioLoader",
    "loader",
]
