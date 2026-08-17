"""PipelineBuilder — topological pipeline construction and execution."""

from __future__ import annotations

import functools
import hashlib
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

import pandas as pd

from analysis_v2.core.component import (
    Component,
    ComponentMeta,
    Lifecycle,
)
from analysis_v2.ml.platform.registry import RegistryError
from analysis_v2.ml.platform.registry import registry as _default_registry

logger = logging.getLogger(__name__)


class PipelineBuildError(Exception):
    """Raised when pipeline construction fails."""


class PipelineRunError(Exception):
    """Raised when a CORE component fails at runtime."""


@functools.total_ordering
class Step:
    """A single pipeline step wrapping a Component."""

    def __init__(self, component: Component) -> None:
        self.component: Component = component
        self.meta: ComponentMeta = component.meta  # type: ignore[union-attr]

    @property
    def name(self) -> str:
        return self.meta.name

    @property
    def lifecycle(self) -> Lifecycle:
        lc = self.meta.lifecycle
        return Lifecycle(lc) if isinstance(lc, str) else lc

    def cache_key(self, ctx: Context) -> str:
        """Derive cache key from component identity + all panel content hashes.

        Uses all panels in the context so that different input data produces
        different keys. Content hashing ensures deterministic results.
        """
        panel_ids = []
        for name, (df, pm) in sorted(ctx.panels.items()):
            # Skip the step's own output panel so that looking up
            # with ctx (without panel) and ctx_with_panel (with panel)
            # produce the same cache key.
            if name == self.name:
                continue
            panel_ids.append(f"{name}:{pm.frequency}")
            try:
                content_hash = pd.util.hash_pandas_object(df).values.tobytes()
                panel_ids.append(
                    hashlib.md5(content_hash, usedforsecurity=False).hexdigest()[:8]
                )
            except TypeError:
                # Panel contains unhashable types (e.g. dict cells) — fall back
                # to a text-based hash that skips object columns.
                num = df.select_dtypes(include=["number"])
                text_repr = num.to_string() + str(df.shape)
                text_digest = hashlib.md5(
                    text_repr.encode(), usedforsecurity=False
                ).hexdigest()[:8]
                panel_ids.append(text_digest)
        raw = f"{self.name}:{','.join(panel_ids)}"
        return hashlib.md5(raw.encode(), usedforsecurity=False).hexdigest()[:12]

    def run(self, ctx: Context) -> tuple[Context, Any]:
        result = self.component(ctx)
        return ctx, result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Step):
            return NotImplemented
        return self.name == other.name

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Step):
            return NotImplemented
        return self.name < other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return f"Step({self.name}, {self.lifecycle})"


class PipelineBuilder:
    """Construct and run a pipeline DAG from registered components."""

    def __init__(self, registry: Any = None) -> None:
        self._registry = registry or _default_registry
        self._steps: dict[str, Step] = {}
        self._deps: dict[str, set[str]] = {}
        self._cache: dict[str, Any] = {}
        self._enable_cache: bool = True

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def add(self, name: str, depends_on: list[str] | None = None) -> PipelineBuilder:
        comp = self._get(name)
        step = Step(comp)

        deps: set[str] = (
            set(depends_on) if depends_on is not None else set(comp.meta.depends_on)
        )

        if name in deps:
            msg = f"Component {name!r} depends on itself"
            raise PipelineBuildError(msg)

        for dep in deps:
            self._get(dep)

        self._steps[name] = step
        self._deps[name] = deps
        return self

    def _get(self, name: str) -> Component:
        try:
            return self._registry.get(name)
        except RegistryError as exc:
            raise PipelineBuildError(str(exc)) from exc

    def remove(self, name: str) -> PipelineBuilder:
        self._steps.pop(name, None)
        self._deps.pop(name, None)
        for deps in self._deps.values():
            deps.discard(name)
        return self

    # ------------------------------------------------------------------
    # Topological sort
    # ------------------------------------------------------------------

    def _resolve_order(self) -> list[Step]:
        in_degree: dict[str, int] = dict.fromkeys(self._steps, 0)
        adj: dict[str, list[str]] = {n: [] for n in self._steps}

        for name, deps in self._deps.items():
            for dep in deps:
                if dep not in self._steps:
                    msg = f"Dependency {dep!r} required by {name!r} is not in the pipeline"
                    raise PipelineBuildError(msg)
                adj[dep].append(name)
                in_degree[name] = in_degree.get(name, 0) + 1

        lc_order = {
            Lifecycle.CORE: 0,
            Lifecycle.EXPERIMENTAL: 1,
            Lifecycle.PERIPHERY: 2,
        }
        queue = sorted(
            [n for n, deg in in_degree.items() if deg == 0],
            key=lambda n: (lc_order.get(self._steps[n].lifecycle, 99), n),
        )

        ordered: list[Step] = []
        while queue:
            name = queue.pop(0)
            ordered.append(self._steps[name])
            for neighbor in adj[name]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
                    queue.sort(
                        key=lambda n: (lc_order.get(self._steps[n].lifecycle, 99), n)
                    )

        if len(ordered) != len(self._steps):
            msg = "Pipeline contains a cycle"
            raise PipelineBuildError(msg)

        return ordered

    @property
    def order(self) -> list[str]:
        return [s.name for s in self._resolve_order()]

    @property
    def steps(self) -> list[str]:
        return list(self._steps)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run(
        self,
        ctx: Context,
        *,
        lifecycle_filter: Lifecycle | None = None,
    ) -> Context:
        ordered = self._resolve_order()
        current_ctx = ctx

        for step in ordered:
            if lifecycle_filter is not None and _lc_rank(step.lifecycle) > _lc_rank(
                lifecycle_filter
            ):
                continue
            current_ctx = self._run_step(step, current_ctx)

        return current_ctx

    def _run_step(self, step: Step, ctx: Context) -> Context:
        if self._enable_cache and step.lifecycle != Lifecycle.PERIPHERY:
            ck = step.cache_key(ctx)
            if ck in self._cache:
                return ctx.with_panel(step.name, self._cache[ck])

        try:
            _, result = step.run(ctx)
        except Exception as exc:
            return self._handle_step_error(step, ctx, exc)

        if self._enable_cache and step.lifecycle != Lifecycle.PERIPHERY:
            self._cache[step.cache_key(ctx.with_panel(step.name, result))] = result

        return ctx.with_panel(step.name, result)

    def _handle_step_error(self, step: Step, ctx: Context, exc: Exception) -> Context:
        if step.lifecycle == Lifecycle.CORE:
            msg = f"CORE component {step.name!r} failed: {exc}"
            raise PipelineRunError(msg) from exc

        if step.lifecycle == Lifecycle.EXPERIMENTAL:
            logger.warning("EXPERIMENTAL component %r skipped: %s", step.name, exc)

        return ctx

    def clear_cache(self) -> None:
        self._cache.clear()

    @property
    def cache_enabled(self) -> bool:
        return self._enable_cache

    @cache_enabled.setter
    def cache_enabled(self, value: bool) -> None:
        self._enable_cache = value

    def parallel_group(self, *names: str) -> PipelineBuilder:
        for n in names:
            if n not in self._steps:
                msg = f"Unknown component {n!r} in parallel_group"
                raise PipelineBuildError(msg)
        return self


def _lc_rank(lc: Lifecycle) -> int:
    return {Lifecycle.CORE: 0, Lifecycle.EXPERIMENTAL: 1, Lifecycle.PERIPHERY: 2}.get(
        lc, 99
    )
