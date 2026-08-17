from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

VALID_TYPES = frozenset({"expression", "panel", "stored"})
REQUIRED_FACTOR_FIELDS = frozenset({"name", "type"})


class FactorSchemaError(ValueError):
    pass


class ExternalFactorSpec:
    def __init__(
        self,
        name: str,
        type_: str,
        expression: str | None = None,
        category: str = "expression",
        description: str = "",
        detail: str = "",
        values_file: str | None = None,
        values: dict[str, dict[str, float]] | None = None,
        meta: dict[str, Any] | None = None,
    ):
        self.name = name
        self.type = type_
        self.expression = expression
        self.category = category
        self.description = description
        self.detail = detail
        self.values_file = values_file
        self.values = values
        self.meta = meta or {}

    @classmethod
    def from_dict(cls, d: dict) -> ExternalFactorSpec:
        return cls(
            name=d["name"],
            type_=d["type"],
            expression=d.get("expression"),
            category=d.get("category", "expression"),
            description=d.get("description", ""),
            detail=_build_detail(d),
            values_file=d.get("values_file"),
            values=d.get("values"),
            meta=d.get("meta", {}),
        )


def _build_detail(d: dict) -> str:
    parts = []
    meta = d.get("meta", {})
    if meta.get("source"):
        parts.append(f"source={meta['source']}")
    if meta.get("stock_pool"):
        parts.append(f"pool={meta['stock_pool']}")
    if meta.get("horizon") is not None:
        parts.append(f"h={meta['horizon']}")
    for k in (
        "rank_ic",
        "ic_mean",
        "ic_ir",
        "oos_rank_ic",
        "oos_ic_ir",
        "sharpe",
        "turnover",
    ):
        v = meta.get(k)
        if v is not None:
            parts.append(f"{k}={v:.4f}")
    return " | ".join(parts) if parts else ""


def validate_document(doc: dict) -> list[ExternalFactorSpec]:
    if not isinstance(doc, dict):
        msg = "Root must be a JSON object with 'factors' array"
        raise FactorSchemaError(msg)
    if "factors" not in doc:
        msg = "Missing required 'factors' array"
        raise FactorSchemaError(msg)
    if not isinstance(doc["factors"], list):
        msg = "'factors' must be an array"
        raise FactorSchemaError(msg)
    if not doc["factors"]:
        logger.warning("Empty factors array, nothing to import")
        return []

    specs = []
    for i, entry in enumerate(doc["factors"]):
        try:
            spec = _validate_single(entry, i)
            specs.append(spec)
        except FactorSchemaError as e:
            logger.warning("Entry[%d] skipped: %s", i, e)
    return specs


def _validate_single(entry: dict, idx: int) -> ExternalFactorSpec:
    missing = REQUIRED_FACTOR_FIELDS - set(entry)
    if missing:
        raise FactorSchemaError(f"Missing fields: {missing}")

    type_ = entry["type"]
    if type_ not in VALID_TYPES:
        raise FactorSchemaError(f"Invalid type '{type_}', must be one of {VALID_TYPES}")

    name: str = entry["name"]
    if not isinstance(name, str) or not name.strip():
        msg = "'name' must be a non-empty string"
        raise FactorSchemaError(msg)
    name = name.strip()

    expression = entry.get("expression")
    if type_ in ("expression", "panel"):
        if not expression:
            raise FactorSchemaError(f"type='{type_}' requires non-empty 'expression'")
    if type_ == "stored":
        values_file = entry.get("values_file")
        values = entry.get("values")
        if not values_file and not values:
            msg = "type='stored' requires 'values_file' or inline 'values'"
            raise FactorSchemaError(
                msg
            )

    return ExternalFactorSpec.from_dict(entry)
