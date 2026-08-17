#!/usr/bin/env python3
"""R5: Industry rotation paper trading monitor.

Daily run (after market close):
    uv run python3 scripts/monitor/industry_rotation_monitor.py --date 2026-07-13

Batch backfill (initialize NAV history from past dates):
    uv run python3 scripts/monitor/industry_rotation_monitor.py --from 2026-06-01

Output per run:
    data_cache/temp/monitor/<YYYY-MM-DD>/
    ├── signal.csv          # composite_3f scores + top/bottom industries
    ├── positions.csv        # actual holdings (symbol, weight, industry)
    └── manifest.json        # run metadata

Cumulative NAV:
    data_cache/temp/monitor/nav_history.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import subprocess
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.strategies.industry_rotation import IndustryRotationV1

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ── Paths ──
MONITOR_DIR = Path("data_cache/temp/monitor")
NAV_PATH = MONITOR_DIR / "nav_history.csv"

# ── Frozen strategy params (W1 walk-forward validated) ──
N_INDUSTRIES = 4
K_STOCKS_PER_INDUSTRY = 5
REBAL_DAYS = 10
W_EPS = 0.5
MIN_PRICE = 2.0
MIN_LIQ_RANK = 0.3

# ── Import research module helpers ──
RESEARCH_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "docs"
    / "research"
    / "industry_rotation_research"
)
sys.path.insert(0, str(RESEARCH_DIR))

from industry_multi_factor_ic import (
    compute_davol,
    compute_momentum_sharpe,
    load_industry_daily_l1,
    load_prosperity_l1,
    zscore_cross_section,
)

_v2_path = RESEARCH_DIR / "01_industry_rotation_v2.py"
_spec = importlib.util.spec_from_file_location("ir_v2_monitor", str(_v2_path))
_v2_mod = importlib.util.module_from_spec(_spec)
sys.modules["ir_v2_monitor"] = _v2_mod
_spec.loader.exec_module(_v2_mod)


# ═════════════════════════════════════════════════════════════════════
#  Data loading (extended from industry_signal._load_data_and_compute)
# ═════════════════════════════════════════════════════════════════════


@dataclass
class MonitorData:
    """All data needed for monitor run."""

    composite_3f: pd.DataFrame  # date × industry
    close_stock: pd.DataFrame  # date × symbol
    volume_stock: pd.DataFrame  # date × symbol
    returns: pd.DataFrame  # date × symbol
    adv20: pd.DataFrame  # date × symbol
    high_stock: pd.DataFrame  # date × symbol
    low_stock: pd.DataFrame  # date × symbol
    dmi_panel: pd.DataFrame  # date × symbol
    yoy_eps_panel: pd.DataFrame  # date × symbol
    stock_to_l1: dict[str, str]  # symbol → SW L1 industry


def load_monitor_data(con: duckdb.DuckDBPyConnection) -> MonitorData:
    """Load all data required for a monitor run."""
    panels = load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]
    prosperity = load_prosperity_l1(con)

    cache = FactorCache()
    stock_to_l1 = _v2_mod.load_stock_l1_mapping()
    mkt = _v2_mod.load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20_raw = mkt.get("adv20")
    if adv20_raw is None:
        adv20 = volume_stock.rolling(20).mean()
    else:
        adv20 = adv20_raw

    close_l1_self = _v2_mod.compute_industry_index(
        close_stock, volume_stock, stock_to_l1, 5
    )
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1_self = _v2_mod.compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )

    momentum_60d = compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = compute_davol(volume_l1, window=20)
    composite_3f = (
        zscore_cross_section(momentum_60d)
        - zscore_cross_section(crowding_davol)
        + 0.5 * zscore_cross_section(prosperity)
    )

    # Stock-level factors
    dmi_panel = _v2_mod.compute_dmi_panel(high_stock, low_stock, close_stock, period=14)
    stock_factors = _v2_mod.load_stock_factors(cache)
    yoy_eps = stock_factors.get("yoy_eps", pd.DataFrame())

    return MonitorData(
        composite_3f=composite_3f,
        close_stock=close_stock,
        volume_stock=volume_stock,
        returns=returns,
        adv20=adv20,
        high_stock=high_stock,
        low_stock=low_stock,
        dmi_panel=dmi_panel,
        yoy_eps_panel=yoy_eps,
        stock_to_l1=stock_to_l1,
    )


# ═════════════════════════════════════════════════════════════════════
#  Signal + position generation for a single date
# ═════════════════════════════════════════════════════════════════════


@dataclass
class DaySignal:
    """Signal and positions for one trading day."""

    date: str
    top_industries: list[str]  # bottom-N by composite_3f (buy)
    bottom_industries: list[str]  # top-N by composite_3f (avoid)
    composite_scores: dict[str, float]
    positions: dict[str, float]  # symbol → weight
    gate_open: bool
    gate_breadth: float
    gate_vol_ratio: float
    is_rebal: bool


def _select_stocks(
    dt: str,
    industries: list[str],
    data: MonitorData,
) -> dict[str, float]:
    """Select top-K stocks per industry by EPS+DMI composite score."""
    dmi_row = (
        data.dmi_panel.loc[dt].dropna()
        if dt in data.dmi_panel.index
        else pd.Series(dtype=float)
    )
    eps_row = (
        data.yoy_eps_panel.loc[dt].dropna()
        if dt in data.yoy_eps_panel.index
        else pd.Series(dtype=float)
    )
    price_row = (
        data.close_stock.loc[dt]
        if dt in data.close_stock.index
        else pd.Series(dtype=float)
    )
    adv_row = data.adv20.loc[dt] if dt in data.adv20.index else pd.Series(dtype=float)

    positions: dict[str, float] = {}
    for ind in industries:
        ind_stocks = [s for s, i in data.stock_to_l1.items() if i == ind]
        if not ind_stocks:
            continue

        # Liquidity filter
        liq_ok: list[str] = []
        if not adv_row.empty:
            adv_slice = adv_row.reindex(ind_stocks).dropna()
            if len(adv_slice) > 0:
                adv_rank = adv_slice.rank(pct=True)
                liq_ok = adv_rank[adv_rank >= MIN_LIQ_RANK].index.tolist()
        if not liq_ok:
            liq_ok = ind_stocks

        # Price filter
        if not price_row.empty:
            px = price_row.reindex(liq_ok).dropna()
            liq_ok = px[px >= MIN_PRICE].index.tolist()
        if not liq_ok:
            continue

        # EPS + DMI ranking
        common = list(set(liq_ok) & set(dmi_row.index) & set(eps_row.index))
        if len(common) == 0:
            common = list(set(liq_ok) & (set(dmi_row.index) | set(eps_row.index)))
            if len(common) == 0:
                common = liq_ok[:K_STOCKS_PER_INDUSTRY]

        dmi_slice = dmi_row.reindex(common)
        eps_slice = eps_row.reindex(common)
        dmi_rank = dmi_slice.rank(pct=True).fillna(0.5)
        eps_rank = eps_slice.rank(pct=True).fillna(0.5)
        score = W_EPS * eps_rank + (1 - W_EPS) * dmi_rank
        top = score.nlargest(min(K_STOCKS_PER_INDUSTRY, len(score)))
        if top.empty:
            continue

        weight_per_stock = 1.0 / (len(industries) * K_STOCKS_PER_INDUSTRY)
        for sym in top.index:
            positions[sym] = positions.get(sym, 0.0) + weight_per_stock

    return positions


def compute_day_signal(
    dt: str,
    day_idx: int,
    data: MonitorData,
) -> DaySignal:
    """Compute signal and positions for a single trading day."""
    is_rebal = day_idx % REBAL_DAYS == 0

    # Regime gate check
    if dt in data.close_stock.index:
        date_pos = data.close_stock.index.get_loc(dt)
        is_safe, gate_info = IndustryRotationV1._check_market_gate(
            data.close_stock,
            int(date_pos),
        )
    else:
        is_safe, gate_info = True, {"breadth": 1.0, "vol_ratio": 0.0}

    # Industry scores
    if dt in data.composite_3f.index:
        row = data.composite_3f.loc[dt].dropna()
        scores = row.to_dict()
        bottom_n = (
            row.nsmallest(N_INDUSTRIES).index.tolist()
            if len(row) >= N_INDUSTRIES
            else []
        )
        top_n = (
            row.nlargest(N_INDUSTRIES).index.tolist()
            if len(row) >= N_INDUSTRIES
            else []
        )
    else:
        scores = {}
        bottom_n = []
        top_n = []

    # Positions: only change on rebalance day with gate open
    positions: dict[str, float] = {}
    if is_rebal and is_safe and bottom_n:
        positions = _select_stocks(dt, bottom_n, data)

    return DaySignal(
        date=str(dt),
        top_industries=bottom_n,
        bottom_industries=top_n,
        composite_scores=scores,
        positions=positions,
        gate_open=is_safe,
        gate_breadth=gate_info["breadth"],
        gate_vol_ratio=gate_info["vol_ratio"],
        is_rebal=is_rebal,
    )


# ═════════════════════════════════════════════════════════════════════
#  NAV tracking
# ═════════════════════════════════════════════════════════════════════


@dataclass
class NavRow:
    """One row in nav_history.csv."""

    date: str
    nav: float
    cash: float
    position_count: int
    gate_open: bool
    notes: str


def load_nav_history() -> list[NavRow]:
    """Load cumulative NAV history, returning empty list if no file exists."""
    if not NAV_PATH.exists():
        return []
    df = pd.read_csv(NAV_PATH)
    rows: list[NavRow] = []
    for _, r in df.iterrows():
        rows.append(
            NavRow(
                date=str(r["date"]),
                nav=float(r["nav"]),
                cash=float(r.get("cash", 0.0)),
                position_count=int(r.get("position_count", 0)),
                gate_open=bool(r.get("gate_open", True)),
                notes=str(r.get("notes", "")),
            )
        )
    return rows


def save_nav_history(rows: list[NavRow]) -> None:
    """Save cumulative NAV history to CSV."""
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            {
                "date": r.date,
                "nav": round(r.nav, 6),
                "cash": round(r.cash, 6),
                "position_count": r.position_count,
                "gate_open": r.gate_open,
                "notes": r.notes,
            }
            for r in rows
        ]
    )
    df.to_csv(NAV_PATH, index=False, encoding="utf-8-sig")


def append_nav(
    date: str,
    daily_return: float,
    positions: dict[str, float],
    gate_open: bool,
    prev_nav: list[NavRow],
    notes: str = "",
) -> list[NavRow]:
    """Compute daily NAV and append to history."""
    if not prev_nav:
        start_nav = 1.0
    else:
        start_nav = prev_nav[-1].nav

    new_nav = start_nav * (1.0 + daily_return)
    position_count = len([w for w in positions.values() if w > 1e-10])

    new_rows = list(prev_nav)
    new_rows.append(
        NavRow(
            date=date,
            nav=new_nav,
            cash=0.0,
            position_count=position_count,
            gate_open=gate_open,
            notes=notes,
        )
    )
    return new_rows


# ═════════════════════════════════════════════════════════════════════
#  Run
# ═════════════════════════════════════════════════════════════════════


def run_one_day(
    date: str,
    data: MonitorData,
    prev_nav: list[NavRow],
    prev_positions: dict[str, float],
) -> tuple[DaySignal, list[NavRow], dict[str, float], dict[str, Any]]:
    """Run monitor for a single trading day.

    Returns:
        (signal, updated_nav, current_positions, stats_dict)
    """
    if date not in data.composite_3f.index:
        empty_signal = DaySignal(
            date=date,
            top_industries=[],
            bottom_industries=[],
            composite_scores={},
            positions={},
            gate_open=True,
            gate_breadth=1.0,
            gate_vol_ratio=0.0,
            is_rebal=False,
        )
        return empty_signal, prev_nav, prev_positions, {"status": "no_data"}

    day_idx = data.composite_3f.index.get_loc(date)
    signal = compute_day_signal(date, int(day_idx), data)

    # Positions: use new if rebal day + gate open, else carry forward
    if signal.is_rebal and signal.gate_open and signal.positions:
        cur_positions = dict(signal.positions)
    elif signal.is_rebal and (not signal.gate_open):
        cur_positions = {}
    else:
        cur_positions = dict(prev_positions)

    # Compute daily return
    if cur_positions and date in data.returns.index:
        ret_row = data.returns.loc[date]
        daily_ret = 0.0
        w_sum = 0.0  # for renormalizing over NaN-returning symbols
        for sym, w in cur_positions.items():
            if sym in ret_row.index:
                r = float(ret_row[sym])
                if np.isfinite(r):
                    daily_ret += w * r
                    w_sum += w
        if w_sum > 0:
            # Stocks with NaN return on this date are de-facto cash; renormalize.
            daily_ret = daily_ret / w_sum if abs(w_sum - 1.0) > 1e-6 else daily_ret
    else:
        daily_ret = 0.0

    notes_parts = []
    if signal.is_rebal and signal.gate_open:
        notes_parts.append("rebal=Y")
    elif signal.is_rebal and not signal.gate_open:
        notes_parts.append("rebal=N(gate_closed)")
    else:
        notes_parts.append("hold")
    notes = "; ".join(notes_parts) if notes_parts else ""

    new_nav = append_nav(
        date=date,
        daily_return=daily_ret,
        positions=cur_positions,
        gate_open=signal.gate_open,
        prev_nav=prev_nav,
        notes=notes,
    )

    stats = {
        "status": "ok",
        "daily_return": round(daily_ret, 6),
        "nav": round(new_nav[-1].nav, 6),
        "position_count": len([w for w in cur_positions.values() if w > 1e-10]),
        "gate_open": signal.gate_open,
        "is_rebal": signal.is_rebal,
    }

    return signal, new_nav, cur_positions, stats


def run_batch(
    dates: list[str],
    data: MonitorData,
    prev_nav: list[NavRow] | None = None,
) -> tuple[list[DaySignal], list[NavRow], dict[str, Any]]:
    """Run monitor over a range of dates."""
    nav = list(prev_nav) if prev_nav else []
    positions: dict[str, float] = {}
    all_signals: list[DaySignal] = []
    n_gate_closed = 0
    n_rebal = 0

    for date in dates:
        signal, nav, positions, _stats = run_one_day(date, data, nav, positions)
        all_signals.append(signal)
        if not signal.gate_open:
            n_gate_closed += 1
        if signal.is_rebal:
            n_rebal += 1

    summary = {
        "n_dates": len(dates),
        "n_rebal": n_rebal,
        "n_gate_closed": n_gate_closed,
        "final_nav": nav[-1].nav if nav else 1.0,
        "total_return": (nav[-1].nav - 1.0) if nav else 0.0,
    }
    return all_signals, nav, summary


def write_outputs(
    signals: list[DaySignal],
    nav: list[NavRow],
    date_str: str,
    summary: dict[str, Any],
) -> Path:
    """Write per-run outputs to data_cache/temp/monitor/<date>/."""
    out_dir = MONITOR_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)

    # signal.csv
    sig_rows = []
    for sig in signals:
        sig_rows.append(
            {
                "date": sig.date,
                "top_industries": " | ".join(sig.top_industries),
                "bottom_industries": " | ".join(sig.bottom_industries),
                "gate_open": sig.gate_open,
                "breadth": f"{sig.gate_breadth:.2%}",
                "vol_ratio": f"{sig.gate_vol_ratio:.2f}",
                "is_rebal": sig.is_rebal,
                "n_positions": len(sig.positions),
            }
        )
    pd.DataFrame(sig_rows).to_csv(
        out_dir / "signal.csv", index=False, encoding="utf-8-sig"
    )

    # positions.csv (last day)
    last_sig = signals[-1] if signals else None
    if last_sig and last_sig.positions:
        pos_rows = [{"symbol": s, "weight": w} for s, w in last_sig.positions.items()]
        pd.DataFrame(pos_rows).to_csv(
            out_dir / "positions.csv", index=False, encoding="utf-8-sig"
        )

    # manifest.json
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass
    manifest = {
        "run_date": date_str,
        "script": "scripts/monitor/industry_rotation_monitor.py",
        "params": {
            "n_industries": N_INDUSTRIES,
            "k_stocks_per_industry": K_STOCKS_PER_INDUSTRY,
            "rebal_days": REBAL_DAYS,
            "w_eps": W_EPS,
        },
        "summary": summary,
        "final_nav": nav[-1].nav if nav else 1.0,
        "git_sha": git_sha,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return out_dir


# ═════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════


def main():
    global REBAL_DAYS
    parser = argparse.ArgumentParser(
        description="R5: Industry rotation paper trading monitor",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Single date to run (YYYY-MM-DD). Default: latest available.",
    )
    parser.add_argument(
        "--from",
        type=str,
        default=None,
        dest="from_date",
        help="Start date for batch run (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--to",
        type=str,
        default=None,
        help="End date for batch run (YYYY-MM-DD). Default: latest available.",
    )
    parser.add_argument(
        "--rebal-days",
        type=int,
        default=REBAL_DAYS,
        help=f"Rebalance frequency (default: {REBAL_DAYS}).",
    )
    parser.add_argument(
        "--reset-nav",
        action="store_true",
        help="Reset NAV history to 1.0.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  R5: Industry Rotation Paper Trading Monitor")
    print(f"  N={N_INDUSTRIES} K={K_STOCKS_PER_INDUSTRY} R={REBAL_DAYS} w_eps={W_EPS}")
    print("=" * 60)

    # Load data
    print("\n[1/3] Loading data...")
    con = duckdb.connect()
    try:
        data = load_monitor_data(con)
    finally:
        con.close()
    print(
        f"  Stocks: {data.close_stock.shape[1]}, Industries: {data.composite_3f.shape[1]}"
    )
    print(f"  Period: {data.composite_3f.index[0]} ~ {data.composite_3f.index[-1]}")

    # Determine dates
    all_dates = sorted(data.composite_3f.index)
    if args.from_date:
        start_dt = args.from_date
    elif args.date:
        start_dt = args.date
    else:
        start_dt = str(all_dates[-1])

    end_dt = args.to or str(all_dates[-1])

    run_dates = [d for d in all_dates if start_dt <= str(d) <= end_dt]
    if not run_dates:
        print(f"ERROR: No data in range {start_dt} ~ {end_dt}")
        sys.exit(1)

    print(f"  Running: {run_dates[0]} ~ {run_dates[-1]} ({len(run_dates)} days)")

    # NAV history
    if args.reset_nav:
        prev_nav: list[NavRow] = []
        print("  NAV: reset to 1.0")
    else:
        prev_nav = load_nav_history()
        if prev_nav:
            print(
                f"  NAV: loaded {len(prev_nav)} rows, last={prev_nav[-1].date} nav={prev_nav[-1].nav:.4f}"
            )
        else:
            print("  NAV: no history, starting at 1.0")

    # Run
    print("\n[2/3] Running...")
    signals, nav, summary = run_batch(
        [str(d) for d in run_dates],
        data,
        prev_nav,
    )

    # Persist NAV
    save_nav_history(nav)

    # Write outputs
    print("\n[3/3] Writing outputs...")
    date_label = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = write_outputs(signals, nav, date_label, summary)

    # Print summary
    print(f"\n  Output: {out_dir}")
    print(f"  Final NAV: {summary['final_nav']:.4f}")
    print(f"  Total Return: {summary['total_return']:+.2%}")
    print(f"  Gate closed: {summary['n_gate_closed']}/{len(run_dates)} days")
    print(f"  Rebalance days: {summary['n_rebal']}")


if __name__ == "__main__":
    main()
