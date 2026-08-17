#!/usr/bin/env python3
"""Small-cap Value Defense - single-date snapshot restored script."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.strategies.legacy.strat_12_breadth_gated_position import (
    Strat12_BreadthGatedPosition,
    calc_hs300_breadth,
)

_OUT_BASE = TEMP_DIR / "research"


def _latest_date(cache):
    panel = cache.load_market_panel("2020-01-01", "2030-01-01", columns=["close"])
    close = panel.get("close", pd.DataFrame())
    if close.empty:
        msg = "no market data"
        raise RuntimeError(msg)
    return close.index[-1].strftime("%Y-%m-%d")


def snapshot(date=None):
    cache = FactorCache()
    watch_date = date or _latest_date(cache)
    started = time.time()
    raw = cache.load_meta_panel("stock_valuation", watch_date, watch_date)
    val = (
        raw
        if isinstance(raw, pd.DataFrame)
        else (
            next(iter(raw.values()))
            if isinstance(raw, dict) and raw
            else pd.DataFrame()
        )
    )
    if "symbol" in val.columns:
        val = val.copy()
    else:
        val = val.reset_index().rename(columns={val.index.name or "index": "symbol"})
    if "symbol" in val.columns:
        val["symbol"] = val["symbol"].astype(str).str.lower()
    mcap_raw = val.get(
        "market_cap_float", val.get("market_cap", pd.Series(dtype=float))
    )
    if mcap_raw.dtype.kind in "fi" and mcap_raw.max() > 1e6:
        mcap = mcap_raw / 1e8
    else:
        mcap = mcap_raw
    pb = val.get("pb", val.get("pb_ratio", pd.Series(dtype=float)))
    pe = val.get("pe", val.get("pe_ratio", pd.Series(dtype=float)))
    end = pd.to_datetime(watch_date)
    history = cache.load_market_panel(
        (end - pd.DateOffset(days=60)).strftime("%Y-%m-%d"),
        watch_date,
        columns=["close"],
    ).get("close", pd.DataFrame())
    breadth = (
        calc_hs300_breadth(history, hs300_symbols=None, ma_window=20)
        if not history.empty
        else 0.5
    )
    strat = Strat12_BreadthGatedPosition()
    factor = pd.Series(0.0, index=mcap.index, dtype=float)
    try:
        signals = strat.generate_signals(
            factor,
            mcap_panel=mcap,
            pb_panel=pb,
            pe_panel=pe,
            breadth=breadth,
            date=watch_date,
        )
    except Exception:
        signals = pd.Series(0.0, index=mcap.index)
    selected = signals[signals > 0].index.tolist()
    n_candidates = int(((mcap >= 15) & (mcap <= 60)).sum()) if not mcap.empty else 0
    elapsed = time.time() - started
    return {
        "date": watch_date,
        "breadth": round(breadth, 4),
        "hold_nums": strat._last_target_hold_num,
        "actual_hold_nums": strat._last_actual_hold_num,
        "selected_symbols": selected,
        "n_candidates": n_candidates,
        "n_selected": len(selected),
        "elapsed": round(elapsed, 2),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=None)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    base = Path(args.out_dir) if args.out_dir else _OUT_BASE
    run_id = f"smallcap_defense_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    out_dir = base / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = snapshot(args.date)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "cmd": "smallcap_defense",
                "date": result["date"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "exit_code": 0,
            },
            indent=2,
        )
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
