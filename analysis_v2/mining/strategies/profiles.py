"""Factor profile configuration management."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import BaseStrategy
from .templates import (
    EqualWeightStrategy,
    MarketCapWeightStrategy,
    MomentumStrategy,
    MeanReversionStrategy,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MINING_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
PROJECT_ROOT = os.path.dirname(os.path.dirname(MINING_DIR))
DEFAULT_PROFILES_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "profiles")


@dataclass
class FactorProfile:
    name: str
    description: str = ""
    factors: list[dict] = field(default_factory=list)
    strategy_config: dict = field(default_factory=dict)
    rebalancing_config: dict = field(default_factory=dict)
    risk_config: dict = field(default_factory=dict)
    created_at: str = ""
    version: str = "1.0.0"


_PROFILE_STRATEGY_MAP: dict[str, type[BaseStrategy]] = {
    "equal_weight": EqualWeightStrategy,
    "market_cap_weight": MarketCapWeightStrategy,
    "momentum": MomentumStrategy,
    "mean_reversion": MeanReversionStrategy,
}


class ProfileManager:
    def __init__(self, profiles_dir: str = DEFAULT_PROFILES_DIR):
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, FactorProfile] = {}

    def create_profile(
        self,
        name: str,
        factors: list[dict],
        strategy_config: dict | None = None,
        rebalancing_config: dict | None = None,
        risk_config: dict | None = None,
        description: str = "",
    ) -> FactorProfile:
        profile = FactorProfile(
            name=name,
            description=description,
            factors=factors,
            strategy_config=strategy_config or {},
            rebalancing_config=rebalancing_config or {},
            risk_config=risk_config or {},
        )
        self.save(profile)
        self._cache[name] = profile
        return profile

    def get_profile(self, name: str) -> FactorProfile:
        if name in self._cache:
            return self._cache[name]
        path = self.profiles_dir / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Profile '{name}' not found at {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = FactorProfile(**data)
        self._cache[name] = profile
        return profile

    def list_profiles(self) -> list[str]:
        return sorted(
            p.stem for p in self.profiles_dir.glob("*.json")
        )

    def delete_profile(self, name: str) -> bool:
        path = self.profiles_dir / f"{name}.json"
        if path.exists():
            path.unlink()
            self._cache.pop(name, None)
            return True
        return False

    def update_profile(self, name: str, updates: dict) -> FactorProfile:
        profile = self.get_profile(name)
        for key, value in updates.items():
            if hasattr(profile, key):
                setattr(profile, key, value)
        self.save(profile)
        self._cache[name] = profile
        return profile

    def validate_profile(self, profile: FactorProfile) -> list[str]:
        errors: list[str] = []
        if not profile.name:
            errors.append("Profile name is required")
        if not profile.factors:
            errors.append("At least one factor is required")
        else:
            for i, f in enumerate(profile.factors):
                if "name" not in f:
                    errors.append(f"Factor at index {i} is missing 'name'")
                if "weight" not in f:
                    errors.append(f"Factor '{f.get('name', i)}' is missing 'weight'")
        if not profile.strategy_config.get("type"):
            errors.append("strategy_config must specify a 'type'")
        return errors

    def load_all(self) -> list[FactorProfile]:
        profiles: list[FactorProfile] = []
        for path in sorted(self.profiles_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                profile = FactorProfile(**data)
                self._cache[profile.name] = profile
                profiles.append(profile)
            except Exception:
                continue
        return profiles

    def save(self, profile: FactorProfile) -> None:
        path = self.profiles_dir / f"{profile.name}.json"
        path.write_text(
            json.dumps(
                {
                    "name": profile.name,
                    "description": profile.description,
                    "factors": profile.factors,
                    "strategy_config": profile.strategy_config,
                    "rebalancing_config": profile.rebalancing_config,
                    "risk_config": profile.risk_config,
                    "created_at": profile.created_at,
                    "version": profile.version,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


def profile_to_strategy(profile: FactorProfile) -> BaseStrategy:
    strategy_type_name = profile.strategy_config.get("type", "equal_weight")
    cls = _PROFILE_STRATEGY_MAP.get(strategy_type_name)
    if cls is None:
        raise ValueError(f"Unknown strategy type: '{strategy_type_name}'")
    init_kwargs = {
        k: v
        for k, v in profile.strategy_config.items()
        if k != "type"
    }
    return cls(**init_kwargs)
