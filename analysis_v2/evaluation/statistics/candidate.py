from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class FactorCandidate:
    factor_id: str
    name: str
    expr: str = ""
    source: str = "qsearch"
    universe: str = ""
    horizon: int = 1
    direction: int = 1
    discovered_at: str = ""
    qsearch_metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorCandidate:
        payload = dict(data)
        if "factor_id" not in payload:
            payload["factor_id"] = str(payload.get("name", "factor"))
        if "name" not in payload:
            payload["name"] = str(payload["factor_id"])
        return cls(
            **{k: v for k, v in payload.items() if k in cls.__dataclass_fields__}
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
