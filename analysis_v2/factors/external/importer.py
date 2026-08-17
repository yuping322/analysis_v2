from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..base import FactorRegistry
from .panel_factor import PanelExpressionFactor
from .stored_factor import StoredValueFactor

logger = logging.getLogger(__name__)


@dataclass
class ImportReport:
    total: int = 0
    registered: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)
    details: list[dict] = field(default_factory=list)

    def merge(self, other: ImportReport) -> None:
        self.total += other.total
        self.registered += other.registered
        self.skipped += other.skipped
        self.errors.extend(other.errors)
        self.details.extend(other.details)

    @property
    def summary(self) -> str:
        parts = [
            f"total={self.total}",
            f"registered={self.registered}",
            f"skipped={self.skipped}",
        ]
        if self.errors:
            parts.append(f"errors={len(self.errors)}")
        return " | ".join(parts)


_EXPRESSION_DENY_OPS = frozenset(
    {
        "import",
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
    }
)


def _expression_safe(expr: str) -> bool:
    if not expr:
        return False
    import ast

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in _EXPRESSION_DENY_OPS:
                return False
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
    return True


def _infer_category_from_expression(
    expression: str, operators: list[str] | None = None
) -> str:
    if operators:
        ops_set = set(operators)
        corr_ops = {"ts_corr", "ts_cov", "corr", "cov", "weighted_ts_corr"}
        vol_ops = {"ts_std", "ts_variance", "vari", "std", "atr"}
        mom_ops = {"ts_delta", "ts_rank", "ts_argmax", "ts_argmin", "roc", "momentum"}
        tech_ops = {
            "sma",
            "ema",
            "rsi",
            "macd",
            "boll",
            "cci",
            "kdj",
            "wr",
            "adx",
            "mfi",
        }

        if ops_set & corr_ops:
            return "cross_sectional"
        if ops_set & vol_ops:
            return "volatility"
        if ops_set & mom_ops:
            return "momentum"
        if ops_set & tech_ops:
            return "technical"

    expr_lower = expression.lower()
    corr_keywords = {"ts_corr", "ts_cov", "corr("}
    vol_keywords = {"ts_std", "ts_variance", "vari(", "atr("}
    mom_keywords = {"ts_delta", "ts_rank", "ts_argmax", "roc(", "momentum"}
    tech_keywords = {
        "sma(",
        "ema(",
        "rsi(",
        "macd(",
        "boll",
        "cci(",
        "kdj(",
        "wr(",
        "adx(",
    }

    if any(k in expr_lower for k in corr_keywords):
        return "cross_sectional"
    if any(k in expr_lower for k in vol_keywords):
        return "volatility"
    if any(k in expr_lower for k in mom_keywords):
        return "momentum"
    if any(k in expr_lower for k in tech_keywords):
        return "technical"

    return "expression"


def _detect_cross_sectional_ops(expression: str) -> list[str]:
    import ast

    cs_ops = {
        "rank",
        "zscore",
        "group_rank",
        "group_zscore",
        "indneutralize",
        "group_neutralize",
    }
    found: list[str] = []
    try:
        tree = ast.parse(expression, mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in cs_ops:
                    found.append(node.func.id)
    except SyntaxError:
        pass
    return found


def _generate_name(spec, existing: set[str]) -> str:
    base = spec.name
    if base not in existing:
        return base
    for i in range(1, 100):
        candidate = f"{base}_{i:03d}"
        if candidate not in existing:
            return candidate
    return f"{base}_{len(existing)}"


def _load_json(path: str) -> dict[str, Any]:
    import os

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def register_external_factors(
    json_path: str | dict | list,
    category: str = "expression",
    limit: int | None = None,
    min_rank_ic: float | None = None,
    min_oos_ic: float | None = None,
    dry_run: bool = False,
) -> ImportReport:
    from .schema import FactorSchemaError, validate_document

    report = ImportReport()

    if isinstance(json_path, str):
        try:
            doc = _load_json(json_path)
        except FileNotFoundError as e:
            report.errors.append(str(e))
            return report
    elif isinstance(json_path, dict):
        doc = json_path
    elif isinstance(json_path, list):
        doc = {"factors": json_path}
    else:
        report.errors.append(f"Unsupported input type: {type(json_path)}")
        return report

    try:
        specs = validate_document(doc)
    except FactorSchemaError as e:
        report.errors.append(str(e))
        return report

    if limit is not None and limit > 0:
        specs = specs[:limit]

    existing_names: set[str] = set()
    try:
        for f in FactorRegistry.list_factors():
            existing_names.add(f)
    except Exception:
        pass

    for spec in specs:
        report.total += 1
        meta = spec.meta

        if min_rank_ic is not None:
            ric = meta.get("rank_ic") or meta.get("ic_mean")
            if ric is not None and ric < min_rank_ic:
                report.skipped += 1
                continue
        if min_oos_ic is not None:
            oic = meta.get("oos_rank_ic") or meta.get("oos_ic_ir")
            if oic is not None and oic < min_oos_ic:
                report.skipped += 1
                continue

        name = _generate_name(spec, existing_names)
        desc = spec.description or f"External factor: {spec.type}"
        cat = spec.category or category

        if dry_run:
            report.details.append(
                {
                    "name": name,
                    "type": spec.type,
                    "category": cat,
                    "expression": spec.expression,
                    "meta": meta,
                }
            )
            report.registered += 1
            continue

        try:
            if spec.type == "expression":
                if not _expression_safe(spec.expression):
                    report.skipped += 1
                    report.errors.append(f"'{name}': expression safety check failed")
                    continue
                FactorRegistry.register_expression(
                    name=name,
                    expression=spec.expression,
                    description=desc,
                    category=cat,
                    detail=spec.detail,
                )
                report.registered += 1
                existing_names.add(name)

            elif spec.type == "panel":
                if not _expression_safe(spec.expression):
                    report.skipped += 1
                    report.errors.append(f"'{name}': expression safety check failed")
                    continue
                factor = PanelExpressionFactor(
                    name=name,
                    expression=spec.expression,
                    description=desc,
                    category=cat,
                    detail=spec.detail,
                )
                FactorRegistry.register(name, factor)
                report.registered += 1
                existing_names.add(name)

            elif spec.type == "stored":
                factor = StoredValueFactor(
                    name=name,
                    values=spec.values,
                    description=desc,
                    category=cat,
                    detail=spec.detail,
                    parquet_path=spec.values_file,
                )
                FactorRegistry.register(name, factor)
                report.registered += 1
                existing_names.add(name)

        except Exception as e:
            report.errors.append(f"'{name}': {e}")
            report.skipped += 1

    return report
