"""
Calibration drift detection.

Monitors the health of a fitted calibration by checking its age,
slope change, and IC drop.  Snapshots are persisted in a SQLite
database for historical tracking.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any


def _default_db_path() -> str:
    from analysis_v2.core.config import TEMP_CALIBRATION_DIR

    return str(TEMP_CALIBRATION_DIR / "calibration_drift.db")


def check_calibration_health(
    calibration: dict[str, Any],
    age_days: int = 30,
    slope_change: float = 0.2,
    ic_drop: float = 0.3,
) -> dict[str, Any]:
    """Check whether *calibration* is still healthy.

    Parameters
    ----------
    calibration : dict
        Must contain keys ``slope``, ``intercept``, ``r2``,
        ``n_samples``, and optionally ``source`` and
        ``timestamp`` (Unix seconds).  If ``timestamp`` is absent
        the age check is skipped.
    age_days : int
        Maximum allowed age before the calibration is considered
        stale.
    slope_change : float
        Maximum acceptable absolute change in slope relative to 1.0.
    ic_drop : float
        Maximum acceptable drop in predicted IC at local_ic=0.03
        relative to slope=1.0, intercept=0.0 baseline.

    Returns
    -------
    dict with keys:
        healthy (bool), stale (bool), slope_drift (bool),
        ic_drift (bool), messages (list[str]).
    """
    healthy = True
    stale = False
    slope_drift = False
    ic_drift = False
    messages: list[str] = []

    ts = calibration.get("timestamp")
    if ts is not None:
        age_seconds = time.time() - ts
        age_days_actual = age_seconds / 86400.0
        if age_days_actual > age_days:
            stale = True
            healthy = False
            messages.append(
                f"Calibration is {age_days_actual:.1f} days old "
                f"(limit {age_days} days)"
            )

    slope = calibration.get("slope", 1.0)
    if abs(slope - 1.0) > slope_change:
        slope_drift = True
        healthy = False
        messages.append(
            f"Slope {slope:.3f} drifts more than {slope_change} "
            f"from 1.0"
        )

    intercept = calibration.get("intercept", 0.0)
    predicted_ic = slope * 0.03 + intercept
    baseline_ic = 1.0 * 0.03 + 0.0
    if baseline_ic - predicted_ic > ic_drop:
        ic_drift = True
        healthy = False
        messages.append(
            f"Predicted IC at local_ic=0.03 is {predicted_ic:.4f}, "
            f"drop of {baseline_ic - predicted_ic:.4f} exceeds "
            f"{ic_drop}"
        )

    return {
        "healthy": healthy,
        "stale": stale,
        "slope_drift": slope_drift,
        "ic_drift": ic_drift,
        "messages": messages,
    }


def save_snapshot(
    calibration: dict[str, Any],
    db_path: str | None = None,
) -> None:
    """Persist *calibration* as a new row in the SQLite DB.

    The table ``calibration_snapshots`` is created on first write.
    """
    if db_path is None:
        db_path = _default_db_path()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS calibration_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                slope REAL,
                intercept REAL,
                r2 REAL,
                n_samples INTEGER,
                source TEXT
            )
            """
        )
        ts = calibration.get("timestamp", time.time())
        conn.execute(
            """
            INSERT INTO calibration_snapshots
                (timestamp, slope, intercept, r2, n_samples, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                calibration.get("slope"),
                calibration.get("intercept"),
                calibration.get("r2"),
                calibration.get("n_samples"),
                calibration.get("source", ""),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_latest_snapshot(
    db_path: str | None = None,
) -> dict[str, Any] | None:
    """Load the most recent calibration snapshot, or None."""
    if db_path is None:
        db_path = _default_db_path()
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT timestamp, slope, intercept, r2, n_samples, source
            FROM calibration_snapshots
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        return {
            "timestamp": row[0],
            "slope": row[1],
            "intercept": row[2],
            "r2": row[3],
            "n_samples": row[4],
            "source": row[5],
        }
    finally:
        conn.close()
