from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any

from analysis_v2.evaluation.unified_types import FactorCertificate
from analysis_v2.failure_kb.schema import FAILURE_KB_SCHEMA, FAILURE_SUMMARY_VIEW, TABLE_NAME


class FailureKB:
    def __init__(self, db_path: str | None = None):
        if db_path is None:
            from analysis_v2.core.config import TEMP_FAILURE_KB_DIR
            db_path = str(TEMP_FAILURE_KB_DIR / "kb.db")
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        for stmt in FAILURE_KB_SCHEMA.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                self._conn.execute(cleaned)
        for stmt in FAILURE_SUMMARY_VIEW.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                self._conn.execute(cleaned)
        self._conn.commit()

    def record_failure(
        self,
        factor_name: str,
        expression: str | None = None,
        universe: str | None = None,
        failure_reason: str | None = None,
        failure_detail: str | dict | None = None,
        ic_mean: float | None = None,
        ic_ir: float | None = None,
        oos_sharpe: float | None = None,
        failing_gates: list[str] | None = None,
        tags: str | None = None,
    ) -> int:
        detail_json = json.dumps(failure_detail, ensure_ascii=False) if isinstance(failure_detail, dict) else failure_detail
        gates_json = json.dumps(failing_gates, ensure_ascii=False) if failing_gates else None
        cur = self._conn.execute(
            f"""INSERT INTO {TABLE_NAME}
                (factor_name, expression, universe, failure_reason, failure_detail,
                 ic_mean, ic_ir, oos_sharpe, failing_gates, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (factor_name, expression, universe, failure_reason, detail_json,
             ic_mean, ic_ir, oos_sharpe, gates_json, tags),
        )
        self._conn.commit()
        return cur.lastrowid

    def record_certificate_failure(self, cert: FactorCertificate) -> int:
        failing_gates = [
            name for name, g in cert.gates.items() if not g.passed
        ]
        ic_mean = None
        ic_ir = None
        if cert.quality_gate_result is not None:
            ic_mean = getattr(cert.quality_gate_result.ic_analysis, "ic_mean", None)
            ic_ir = getattr(cert.quality_gate_result.ic_analysis, "ic_ir", None)
        oos_sharpe = None
        if cert.oos_certificate is not None:
            oos_sharpe = getattr(cert.oos_certificate, "oos_sharpe", None)
        return self.record_failure(
            factor_name=cert.factor_name,
            expression=cert.spec.expression if cert.spec else None,
            universe=cert.spec.universe if cert.spec else None,
            failure_reason="; ".join(cert.failure_reasons) if cert.failure_reasons else "FAIL",
            failure_detail=cert.to_dict(),
            ic_mean=ic_mean,
            ic_ir=ic_ir,
            oos_sharpe=oos_sharpe,
            failing_gates=failing_gates,
        )

    def query(self, **filters: Any) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if "factor_name" in filters:
            clauses.append("factor_name = ?")
            params.append(filters["factor_name"])
        if "universe" in filters:
            clauses.append("universe = ?")
            params.append(filters["universe"])
        if "reason" in filters:
            clauses.append("failure_reason LIKE ?")
            params.append(f"%{filters['reason']}%")
        if "tags" in filters:
            clauses.append("tags LIKE ?")
            params.append(f"%{filters['tags']}%")
        if "date_from" in filters:
            clauses.append("created_at >= ?")
            params.append(filters["date_from"])
        if "date_to" in filters:
            clauses.append("created_at <= ?")
            params.append(filters["date_to"])
        where = ""
        if clauses:
            where = "WHERE " + " AND ".join(clauses)
        limit = filters.get("limit", 100)
        offset = filters.get("offset", 0)
        order_by = filters.get("order_by", "created_at DESC")
        rows = self._conn.execute(
            f"SELECT * FROM {TABLE_NAME} {where} ORDER BY {order_by} LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        return [dict(r) for r in rows]

    def is_known_failure(self, expression: str, universe: str | None = None) -> bool:
        if universe:
            row = self._conn.execute(
                f"SELECT 1 FROM {TABLE_NAME} WHERE expression = ? AND universe = ? LIMIT 1",
                (expression, universe),
            ).fetchone()
        else:
            row = self._conn.execute(
                f"SELECT 1 FROM {TABLE_NAME} WHERE expression = ? LIMIT 1",
                (expression,),
            ).fetchone()
        return row is not None

    def get_failure_rate(self, universe: str | None = None) -> float:
        if universe:
            total = self._conn.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE universe = ?", (universe,)
            ).fetchone()[0]
        else:
            total = self._conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]
        distinct = self._conn.execute(
            f"SELECT COUNT(DISTINCT factor_name) FROM {TABLE_NAME}"
        ).fetchone()[0]
        if distinct == 0:
            return 0.0
        return total / distinct

    def get_common_failure_reasons(self, top_n: int = 5) -> list[tuple[str, int]]:
        rows = self._conn.execute(
            f"SELECT failure_reason, COUNT(*) AS cnt FROM {TABLE_NAME} "
            "GROUP BY failure_reason ORDER BY cnt DESC LIMIT ?",
            (top_n,),
        ).fetchall()
        return [(r["failure_reason"], r["cnt"]) for r in rows]

    def get_factors_that_are_safe_to_retry(self) -> list[dict[str, Any]]:
        cutoff = (datetime.utcnow() - timedelta(days=30)).isoformat()
        rows = self._conn.execute(
            f"SELECT * FROM {TABLE_NAME} WHERE failure_reason LIKE '%OOS%' "
            "AND created_at < ? ORDER BY created_at DESC",
            (cutoff,),
        ).fetchall()
        seen: set[str] = set()
        results: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            key = d["factor_name"]
            if key not in seen:
                seen.add(key)
                results.append(d)
        return results

    def close(self) -> None:
        if self._conn:
            self._conn.close()

    def __enter__(self) -> FailureKB:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
