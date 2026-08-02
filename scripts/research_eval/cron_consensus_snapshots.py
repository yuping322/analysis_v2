#!/usr/bin/env python3
"""Daily consensus/analyst snapshots data download for AV2.

Downloads stock_analyst_detail_em for latest analyst rating data,
saves to: ``CONSENSUS_SNAPSHOT_DIR`` (defined in
``analysis_v2/core/config.py``) under
``date=YYYY-MM-DD/analyst_forecast.parquet`` — the same path that
:class:`ConsensusSnapshotDownloader` (data_download/consensus_snapshot.py) and
the four ``consensus_*`` factors (factors/consensus_revision.py) read from.

Usage:
    python scripts/research_eval/cron_consensus_snapshots.py                          # today
    python scripts/research_eval/cron_consensus_snapshots.py --backfill 2024-01-01 2026-07-20
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd

# Ensure repo root on sys.path so we can import analysis_v2.core.config when
# this script is run directly (e.g. by launchd) without `uv run python -m`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analysis_v2.core.config import CONSENSUS_SNAPSHOT_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("cron_consensus")

# Bug 2026-07-31 fix: write to the same dir downstream factors read from.
# Filename is analyst_forecast.parquet to match ConsensusSnapshotDownloader
# (factors/consensus_revision.py:_load_consensus_snapshot).
CS_DIR = Path(CONSENSUS_SNAPSHOT_DIR)
CS_DIR.mkdir(parents=True, exist_ok=True)
_SNAPSHOT_FILENAME = "analyst_forecast.parquet"


# Mapping from akshare raw Chinese column names -> the schema both
# ConsensusSnapshotDownloader writes and factors/consensus_revision.py reads.
_AKSHARE_RENAME = {
    "代码": "symbol",
    "EPS预测均值": "eps_mean",
    "EPS预测最小": "eps_min",
    "EPS预测最大": "eps_max",
    "机构数": "num_analysts",
}


def _fetch_analyst() -> pd.DataFrame:
    """Download latest analyst rating data and normalize column names.

    Returns akshare's raw data with Chinese columns translated to the
    canonical schema (symbol / eps_mean / eps_min / eps_max / num_analysts).
    The snapshot date and _source columns are added by ``download_date`` so
    that callers (and tests) can mock ``_fetch_analyst`` independently.
    """
    try:
        df = ak.stock_analyst_detail_em()
    except Exception:
        logger.exception("stock_analyst_detail_em failed")
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    for src, dst in _AKSHARE_RENAME.items():
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})
    return df


def download_date(d: date, *, force: bool = False) -> bool:
    out_dir = CS_DIR / f"date={d.isoformat()}"
    out_file = out_dir / _SNAPSHOT_FILENAME
    if out_file.exists() and not force:
        return False
    df = _fetch_analyst()
    if df.empty:
        return False
    # Stamp snapshot date + source so downstream readers know provenance.
    df = df.copy()
    df["date"] = d.isoformat()
    df["_source"] = "akshare"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_file, index=False)
    logger.info("saved %d rows -> %s", len(df), out_file)
    return True


def backfill(start: date, end: date) -> tuple[int, int]:
    downloaded = skipped = 0
    d = start
    while d <= end:
        if d.weekday() >= 5:
            skipped += 1
            d += timedelta(days=1)
            continue
        logger.info("Fetching %s...", d)
        if download_date(d):
            downloaded += 1
        else:
            skipped += 1
        d += timedelta(days=1)
    return downloaded, skipped


def main():
    ap = argparse.ArgumentParser(description="Daily consensus snapshots download")
    ap.add_argument(
        "date", nargs="?", default=None, help="Date YYYYMMDD (default: today)"
    )
    ap.add_argument("--backfill", nargs=2, metavar=("START", "END"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.backfill:
        start = date.fromisoformat(args.backfill[0])
        end = date.fromisoformat(args.backfill[1])
        logger.info("Backfill: %s -> %s", start, end)
        d, s = backfill(start, end)
        logger.info("Done. Downloaded: %d, Skipped: %d", d, s)
    else:
        if args.date:
            d = (
                datetime.strptime(args.date, "%Y%m%d")
                .replace(tzinfo=ZoneInfo("Asia/Shanghai"))
                .date()
            )
        else:
            d = datetime.now(ZoneInfo("Asia/Shanghai")).date()
        logger.info("Downloading %s...", d)
        ok = download_date(d, force=args.force)
        logger.info("Done." if ok else "No new data.")


if __name__ == "__main__":
    main()
