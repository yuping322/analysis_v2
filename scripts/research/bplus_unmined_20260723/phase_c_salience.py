"""Phase C — salience_str D5 组合 + 可成交性/成本压力 (0/15/30bp)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _phase_c_run import run_phase_c


def compute(market: dict) -> dict[str, "pd.DataFrame"]:
    from analysis_v2.factors.salience_str import compute_str_panel
    pct = market["close"].pct_change(fill_method=None)
    return {
        "salience_str_5d": compute_str_panel(pct, window=5),
        "salience_str_20d": compute_str_panel(pct, window=20),
    }


if __name__ == "__main__":
    raise SystemExit(run_phase_c("salience_str", compute))
