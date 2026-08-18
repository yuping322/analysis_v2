"""Common utilities shared by all P0..P3 scripts.

Output convention (per AGENTS.md):
    data_cache/temp/evaluation/regime_gate_ammo/<run_id>/

Per-run artifacts:
    manifest.json   - run metadata (command, params, exit, git SHA, ts)
    result.json     - structured summary (machine readable)
    report.md       - human-readable summary
    <phase>_*.{json,md,csv} - per-phase outputs
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE = PROJECT_ROOT / "data_cache"
MARKET_DATA = DATA_CACHE / "market_data" / "daily"
FACTORS_DIR = DATA_CACHE / "factors"
CALIBRATION_DIR = DATA_CACHE / "calibration"
EVAL_BASE = DATA_CACHE / "temp" / "evaluation" / "regime_gate_ammo"

DEFAULT_START = "2018-01-01"
DEFAULT_END = "2026-07-09"


# Output / run context


def make_run_id(prefix: str = "regime") -> str:
    """Generate a run id like 'regime_20260724_a3f2e1'."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"{prefix}_{ts}_{suffix}"


def ensure_run_dir(run_id: str) -> Path:
    """Create the per-run output dir and return its Path."""
    run_dir = EVAL_BASE / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


@dataclass
class Manifest:
    run_id: str
    command: str
    phase: str
    start_date: str
    end_date: str
    exit_code: int = 0
    started_at: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    finished_at: str = ""
    git_sha: str = ""
    notes: list = field(default_factory=list)

    def finish(self, exit_code: int) -> None:
        self.finished_at = datetime.now().isoformat(timespec="seconds")
        self.exit_code = exit_code

    def to_dict(self) -> dict:
        return asdict(self)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def write_text(path: Path, text: str) -> None:
    path.write_text(text)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=True)


def git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return ""


# Parquet table loading (date-partitioned)


def list_date_dirs(table_dir: Path) -> list:
    """Return sorted list of date partition dirs under table_dir."""
    if not table_dir.exists():
        return []
    return sorted([p for p in table_dir.iterdir() if p.name.startswith("date=")])


def parquet_files(pdir: Path) -> list:
    """Return all parquet files in a date partition dir, sorted."""
    return sorted(pdir.glob("*.parquet"))


def load_daily_table(
    table: str,
    start: str,
    end: str,
    columns: list | None = None,
) -> pd.DataFrame:
    """Load a date-partitioned table as a single DataFrame.

    Args:
        table: relative path under MARKET_DATA, e.g. "gold_price"
        start, end: inclusive date range (YYYY-MM-DD)
        columns: optional column projection
    """
    base = MARKET_DATA / table
    if not base.exists():
        logger.warning("Table dir not found: %s", base)
        return pd.DataFrame()
    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)
    frames = []
    for pdir in list_date_dirs(base):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in parquet_files(pdir):
            try:
                if columns:
                    df = pd.read_parquet(fp)
                    keep = [c for c in columns if c in df.columns]
                    if keep:
                        df = df[keep]
                    else:
                        df = pd.read_parquet(fp, columns=columns)
                else:
                    df = pd.read_parquet(fp)
            except Exception:
                continue
            if df.empty:
                continue
            # Always anchor on partition date — the parquet files often omit
            # a 'date' column or carry a stale/None copy from an old rewrite.
            df["date"] = dt
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_daily_series(
    table: str,
    value_col: str,
    start: str,
    end: str,
) -> pd.Series:
    """Load a single-value-per-day time series from a date-partitioned table."""
    df = load_daily_table(table, start=start, end=end, columns=[value_col, "date"])
    if df.empty or value_col not in df.columns:
        return pd.Series(dtype=float)
    s = df.groupby("date")[value_col].last()
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


# Stock_daily panel loader (date x symbol)


def load_market_panel(
    start: str,
    end: str,
    columns: list | None = None,
    min_symbols: int = 500,
) -> dict:
    """Load OHLCV market panel(s), one DataFrame(date x symbol) per column."""
    if columns is None:
        columns = ["close", "amount", "turnover_rate"]
    base = MARKET_DATA / "stock_daily"
    if not base.exists():
        logger.warning("stock_daily not found: %s", base)
        return {}
    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)
    frames = []
    for pdir in list_date_dirs(base):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in parquet_files(pdir):
            try:
                df = pd.read_parquet(fp, columns=list(set([*columns, "symbol"])))
            except Exception:
                continue
            if df.empty:
                continue
            df["date"] = dt
            df["symbol"] = df["symbol"].astype(str).str.lower()
            frames.append(df)
            break  # one file per date partition is the normal layout
    if not frames:
        return {}
    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    panels = {}
    for col in columns:
        if col not in raw.columns:
            continue
        panel = raw.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first"
        )
        panel = panel.apply(pd.to_numeric, errors="coerce").sort_index()
        bad = [d for d in panel.index if panel.loc[d].notna().sum() < min_symbols]
        if bad:
            panel = panel.drop(index=bad)
        panels[col] = panel
    return panels


# FactorCache panel loader


def load_factor_panel(
    factor_name: str,
    start: str,
    end: str,
    ffill_days: int = 0,
) -> pd.DataFrame:
    """Load a single factor panel (date x symbol) via FactorCache."""
    from analysis_v2.core import FactorCache  # lazy import

    cache = FactorCache(cache_dir=str(DATA_CACHE))
    panel = cache.get(
        factor_name, start, end, ffill_days=ffill_days, ohlcv_fallback=False
    )
    return panel if panel is not None else pd.DataFrame()


def file_fingerprint(path: Path) -> str:
    """Compute sha256 of a file's first 64KB for quick fingerprinting."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()[:16]


def timing(fn, *args, **kwargs):
    """Run fn with timing, return (result, seconds)."""
    t0 = time.time()
    out = fn(*args, **kwargs)
    return out, time.time() - t0
