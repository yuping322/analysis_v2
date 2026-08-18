"""Phase B for salience STR on CSI1000 and 5d/10d forward returns."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from analysis_v2.factors.salience_str import compute_str_panel

if TYPE_CHECKING:
    import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _phase_b_run import run_phase_b


def compute(market: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    pct = market["close"].pct_change(fill_method=None)
    return {
        "salience_str_5d": compute_str_panel(pct, window=5),
        "salience_str_20d": compute_str_panel(pct, window=20),
    }


if __name__ == "__main__":
    raise SystemExit(run_phase_b("salience_str", compute))
