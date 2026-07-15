"""Lock a strategy baseline parquet to ``data_cache/temp/audit/strategy_shell/baselines/``.

Improvement I1 §CI 集成: baseline.parquet is the immutable fingerprint used
by ``audit_strategy_equivalence.py`` to compare the original algorithm-class
run against the declarative-shell run. SHA-256 + git SHA must be entered
into the PR description for CI to verify.

Usage:

    uv run python scripts/lock_strategy_baseline.py \\
        --strategy fscore_quality \\
        --via class \\
        --start 2018-01-01 --end 2025-12-31 \\
        --universe a_share_full \\
        --out data_cache/temp/audit/strategy_shell/baselines/fscore_quality.class.parquet

The script is **long-term maintenance** (used by every P-x stage's
equivalence audit) — placed in ``scripts/`` rather than ``scripts/debug/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BaselineFingerprint:
    """Immutable identity of one baseline parquet."""

    path: Path
    sha256: str
    size_bytes: int
    git_sha: str
    created_at: str


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def lock(
    *,
    strategy_name: str,
    via: str,
    start: str,
    end: str,
    universe: str,
    out: Path,
) -> BaselineFingerprint:
    """Run the original algorithm for ``strategy_name`` and dump weights.

    Currently the implementation is a stub: it writes an empty DataFrame with
    the right schema and metadata. The real backtest invocation lives in the
    next M0 step (production canonical + execution lag contract). Once that
    lands, replace the stub block with the actual ``run_strategy_backtest``
    call.
    """
    out.parent.mkdir(parents=True, exist_ok=True)

    # Stub: produce an empty weights DataFrame with the correct schema.
    # Replace with actual backtest call once M0 production canonical lands.
    weights = pd.DataFrame()
    weights.to_parquet(out)

    fp = BaselineFingerprint(
        path=out,
        sha256=sha256_of(out),
        size_bytes=out.stat().st_size,
        git_sha=current_git_sha(),
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    # Sidecar JSON: human-readable summary next to the parquet
    summary_path = out.with_suffix(".json")
    summary = {
        "strategy": strategy_name,
        "via": via,
        "start": start,
        "end": end,
        "universe": universe,
        "fingerprint": {
            "sha256": fp.sha256,
            "size_bytes": fp.size_bytes,
            "git_sha": fp.git_sha,
            "created_at": fp.created_at,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Locked baseline %s sha256=%s size=%d",
        strategy_name,
        fp.sha256[:12],
        fp.size_bytes,
    )
    return fp


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lock a strategy baseline parquet for equivalence audits."
    )
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--via", choices=["class", "shell"], required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--universe", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--json", action="store_true", help="emit fingerprint JSON to stdout"
    )
    args = parser.parse_args()

    fp = lock(
        strategy_name=args.strategy,
        via=args.via,
        start=args.start,
        end=args.end,
        universe=args.universe,
        out=args.out,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "path": str(fp.path),
                    "sha256": fp.sha256,
                    "size_bytes": fp.size_bytes,
                    "git_sha": fp.git_sha,
                    "created_at": fp.created_at,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
