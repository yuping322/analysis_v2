"""复权计算：前复权 qfq / 后复权 hfq。"""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def load_factors(store: Any, code: str) -> dict[str, float]:
    """从 '复权' 表读取累积复权因子。"""
    factors: dict[str, float] = {}
    prefix = f"复权:{code}:"
    for key, value in store.iter_prefix(prefix):
        parts = key.split(":")
        if len(parts) != 3:
            continue
        date = parts[2]
        if isinstance(value, dict) and "cum" in value:
            try:
                factors[date] = float(value["cum"])
            except (TypeError, ValueError):
                continue
    return factors


def apply_fq(
    records: list[dict[str, Any]],
    factors: dict[str, float],
    fq_type: str,
    code: str | None = None,
) -> list[dict[str, Any]]:
    """对 K 线记录做动态复权折算。"""
    if not records or fq_type not in ("qfq", "hfq"):
        return records
    if not factors:
        return records

    if fq_type == "qfq":
        latest_date = max(factors.keys())
        f_latest = factors[latest_date]

    code_str = str(code) if code else ""
    decimals = 3 if code_str.startswith(("1", "5")) else 2

    adjusted: list[dict[str, Any]] = []
    for r in records:
        r_date = str(r.get("date", ""))[:8]
        if not r_date:
            adjusted.append(r)
            continue

        prev = [d for d in factors if d <= r_date]
        f_current = factors[max(prev)] if prev else 1.0

        if fq_type == "qfq":
            ratio = f_latest / f_current
        else:
            ratio = 1.0 / f_current

        if abs(ratio - 1.0) < 1e-6:
            adjusted.append(r)
            continue

        rc = deepcopy(r)
        for field in ("open", "high", "low", "close", "pre_close"):
            if field in rc and rc[field] is not None:
                try:
                    rc[field] = round(float(rc[field]) / ratio, decimals)
                except (TypeError, ValueError):
                    pass
        adjusted.append(rc)
    return adjusted
