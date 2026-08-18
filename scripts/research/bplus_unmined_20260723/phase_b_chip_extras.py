"""Phase B for chip ASR/CKDW, the two candidates independent from CGO."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from analysis_v2.factors.chip_distribution import compute_chip_panels

if TYPE_CHECKING:
    import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _phase_b_run import run_phase_b


def compute(market: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    panels = compute_chip_panels(
        close=market["close"],
        high=market["high"],
        low=market["low"],
        volume=market["volume"],
        turnover=market["turnover_rate"],
        symbols=list(market["close"].columns),
    )
    return {name: panels[name] for name in ("chip_asr", "chip_ckdw")}


if __name__ == "__main__":
    raise SystemExit(run_phase_b("chip_extras", compute, max_symbols=300))
