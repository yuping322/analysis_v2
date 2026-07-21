"""Champion factor registry — persistence, versioning, and comparison."""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analysis_v2.core.types import MiningResult

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_CHAMPIONS_DIR = os.path.join(PROJECT_ROOT, "data_cache", "champions")

logger = logging.getLogger(__name__)


@dataclass
class ChampionFactor:
    name: str
    expression: str
    version: int = 1
    created_at: str = ""
    updated_at: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    status: str = "active"

    # Schema v2 fields (all optional, backward compatible).
    schema_version: int = 1
    certificate_path: str | None = None
    real_value_path: str | None = None
    real_value_sha256: str | None = None
    real_value_asof: str | None = None
    ingested_at: str | None = None
    graduation_status: str = "raw"  # raw | certified | graduated
    citation_count: int = 0
    graduated_at: str | None = None
    graduation_path: str | None = None
    generation: int = 0
    parent_names: list[str] = field(default_factory=list)
    a_plus_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChampionFactor:
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class ChampionRegistrySnapshot:
    champions: list[ChampionFactor] = field(default_factory=list)
    registry_version: str = "1.0"
    last_updated: str = ""


class ChampionRegistry:
    """Persistent registry for champion factors with versioning and comparison."""

    def __init__(self, storage_path: str = DEFAULT_CHAMPIONS_DIR):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self._registry_file = self.storage_path / "champions_registry.json"
        self._champions: dict[str, ChampionFactor] = {}
        self._lock = threading.Lock()
        self._dirty = False
        self._load()

    # ── Public API ─────────────────────────────────────────────────────

    def register(
        self,
        name: str,
        expression: str,
        metrics: dict[str, float],
        generation: int = 0,
        parent_names: list[str] | None = None,
    ) -> ChampionFactor:
        with self._lock:
            existing = self._champions.get(name)
            now = datetime.now(timezone.utc).isoformat()

            if existing is not None:
                existing.version += 1
                existing.expression = expression
                existing.metrics = metrics
                existing.updated_at = now
                existing.generation = generation
                if parent_names:
                    existing.parent_names = parent_names
                self._dirty = True
                self._save()
                return existing

            champion = ChampionFactor(
                name=name,
                expression=expression,
                version=1,
                created_at=now,
                updated_at=now,
                metrics=metrics,
                status="active",
                generation=generation,
                parent_names=list(parent_names) if parent_names else [],
            )
            self._champions[name] = champion
            self._dirty = True
            self._save()
            return champion

    def upsert(self, champion: ChampionFactor) -> ChampionFactor:
        """Insert or update a ChampionFactor preserving created_at.

        Used by the v2 ingestion/graduation pipeline where the caller
        already has a fully-populated ChampionFactor instance.
        """
        with self._lock:
            existing = self._champions.get(champion.name)
            now = datetime.now(timezone.utc).isoformat()
            if existing is not None:
                # Preserve immutable audit fields; copy mutable updated
                # fields from the incoming champion.
                champion.version = existing.version + 1
                champion.created_at = existing.created_at or now
                champion.updated_at = now
                self._champions[champion.name] = champion
                self._dirty = True
                self._save()
                return champion

            # New entry.
            if not champion.created_at:
                champion.created_at = now
            champion.updated_at = now
            self._champions[champion.name] = champion
            self._dirty = True
            self._save()
            return champion

    def demote(self, name: str, status: str = "archived") -> bool:
        with self._lock:
            champion = self._champions.get(name)
            if champion is None:
                logger.warning("Champion '%s' not found for demotion", name)
                return False
            champion.status = status
            champion.updated_at = datetime.now(timezone.utc).isoformat()
            self._dirty = True
            self._save()
            return True

    def promote(self, name: str) -> bool:
        with self._lock:
            champion = self._champions.get(name)
            if champion is None:
                logger.warning("Champion '%s' not found for promotion", name)
                return False
            champion.status = "active"
            champion.updated_at = datetime.now(timezone.utc).isoformat()
            self._dirty = True
            self._save()
            return True

    def update_metrics(self, name: str, metrics: dict[str, float]) -> bool:
        with self._lock:
            champion = self._champions.get(name)
            if champion is None:
                logger.warning("Champion '%s' not found for metric update", name)
                return False
            champion.metrics.update(metrics)
            champion.updated_at = datetime.now(timezone.utc).isoformat()
            self._dirty = True
            self._save()
            return True

    def get(self, name: str) -> ChampionFactor | None:
        with self._lock:
            return self._champions.get(name)

    def list_active(self) -> list[ChampionFactor]:
        with self._lock:
            return [c for c in self._champions.values() if c.status == "active"]

    def list_all(self) -> list[ChampionFactor]:
        with self._lock:
            return list(self._champions.values())

    def compare(self, name1: str, name2: str) -> dict[str, Any]:
        with self._lock:
            c1 = self._champions.get(name1)
            c2 = self._champions.get(name2)
            if c1 is None or c2 is None:
                missing = [n for n, c in [(name1, c1), (name2, c2)] if c is None]
                raise ValueError(f"Champion(s) not found: {missing}")

        all_metrics = sorted(set(list(c1.metrics.keys()) + list(c2.metrics.keys())))
        metric_comparison: dict[str, dict[str, float | str]] = {}
        for m in all_metrics:
            v1 = c1.metrics.get(m)
            v2 = c2.metrics.get(m)
            better = None
            if v1 is not None and v2 is not None:
                better = name1 if v1 > v2 else name2
            metric_comparison[m] = {
                name1: v1,
                name2: v2,
                "better": better,
            }

        return {
            "champion1": {
                "name": c1.name,
                "version": c1.version,
                "status": c1.status,
                "generation": c1.generation,
            },
            "champion2": {
                "name": c2.name,
                "version": c2.version,
                "status": c2.status,
                "generation": c2.generation,
            },
            "metrics": metric_comparison,
            "summary": {
                "winner": name1
                if sum(
                    1
                    for m in metric_comparison.values()
                    if isinstance(m.get(name1), (int, float))
                    and isinstance(m.get(name2), (int, float))
                    and m[name1] > m[name2]
                )
                >= sum(
                    1
                    for m in metric_comparison.values()
                    if isinstance(m.get(name1), (int, float))
                    and isinstance(m.get(name2), (int, float))
                    and m[name2] > m[name1]
                )
                else name2,
            },
        }

    def register_from_mining(
        self,
        mining_result: MiningResult,
        top_k: int = 5,
    ) -> list[ChampionFactor]:
        registered: list[ChampionFactor] = []
        for factor in mining_result.best_factors[:top_k]:
            expression = factor.get("expression", "")
            fitness = factor.get("fitness", 0.0)
            rank = factor.get("rank", 0)
            name = f"champion_gen{rank}_{datetime.now():%Y%m%d_%H%M%S}"

            metrics: dict[str, float] = {"fitness": fitness}
            extra = factor.get("metrics", {})
            if isinstance(extra, dict):
                metrics.update(extra)

            champion = self.register(
                name=name,
                expression=expression,
                metrics=metrics,
                generation=rank,
            )
            registered.append(champion)

        return registered

    def get_leaderboard(self, sort_by: str = "IC_IR") -> list[ChampionFactor]:
        champions = self.list_active()
        if not champions:
            return []

        def sort_key(c: ChampionFactor) -> float:
            val = c.metrics.get(sort_by, c.metrics.get("fitness", 0.0))
            if val is None:
                return 0.0
            return float(val)

        return sorted(champions, key=sort_key, reverse=True)

    # ── Persistence ────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._registry_file.exists():
            logger.info(
                "No champion registry found at %s, starting fresh", self._registry_file
            )
            return
        try:
            data = json.loads(self._registry_file.read_text(encoding="utf-8"))
            champions_list = data.get("champions", [])
            # Convert dict to ChampionFactor objects
            champions = []
            for c_data in champions_list:
                if isinstance(c_data, dict):
                    champions.append(ChampionFactor.from_dict(c_data))
                else:
                    champions.append(c_data)
            self._champions = {c.name: c for c in champions}
            logger.info("Loaded %d champions from registry", len(self._champions))
        except Exception as exc:
            logger.error("Failed to load champion registry: %s", exc)

    def list_top(self, top_k: int = 20, sort_by: str = "IC_IR") -> list[ChampionFactor]:
        """List top K champions sorted by specified metric."""
        return self.get_leaderboard(sort_by=sort_by)[:top_k]

    def _save(self) -> None:
        if not self._dirty:
            return
        try:
            snapshot = ChampionRegistrySnapshot(
                champions=list(self._champions.values()),
                last_updated=datetime.now(timezone.utc).isoformat(),
            )
            self._registry_file.write_text(
                json.dumps(asdict(snapshot), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._dirty = False
        except Exception as exc:
            logger.error("Failed to save champion registry: %s", exc)
