"""Market-cap stratification analysis for OOS factor backtests.

Tests whether top GA factors' impressive OOS Sharpe ratios are driven by
genuine alpha or simply small-cap / liquidity style exposure.

Usage: uv run python scripts/oos_cap_stratify.py
"""

from __future__ import annotations

import ast
import json
import logging
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────────────────────
RESULTS_FILE = Path("data_cache/temp/mining/oos_final_2026.json")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

N_GROUPS = 3  # Large / Mid / Small
GROUP_LABELS = ["Large-cap (top 33%)", "Mid-cap (mid 33%)", "Small-cap (bot 33%)"]
COMMISSION = 0.0003

# ── Safe eval (same as oos_backtest.py) ────────────────────────────────────
_ALLOWED = {
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.Mod, ast.USub, ast.Name, ast.Constant, ast.Load,
    ast.Call, ast.Subscript,
}


def safe_eval(expr: str, panel: pd.DataFrame) -> pd.Series | None:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    for n in ast.walk(tree):
        if type(n) not in _ALLOWED:
            return None
    safe: dict = {c: panel[c] for c in panel.columns}
    safe.update({
        "abs": np.abs,
        "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
        "rank": lambda x: x.rank(pct=True),
        "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        "sma": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).mean(),
        "ema": lambda x, w=5: x.ewm(span=w, min_periods=1).mean(),
        "std": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).std(),
    })
    try:
        r = eval(expr, {"__builtins__": {}}, safe)
        if isinstance(r, pd.Series):
            return r.replace([np.inf, -np.inf], np.nan)
        return pd.Series(r, index=panel.index)
    except Exception:
        return None


# ── Market-cap stratified backtest ──────────────────────────────────────────
def bt_stratified(
    factor_s: pd.Series,
    cap_s: pd.Series,
    close_wide: pd.DataFrame,
    direction: str = "long",
    nq: int = 5,
    comm: float = COMMISSION,
) -> list[dict]:
    """Run backtest separately within each market-cap tertile.

    Returns one result dict per group.
    """
    # Build factor + cap wide frames
    fw = factor_s.unstack(level="symbol")
    fw.index = pd.DatetimeIndex(fw.index)
    cw = cap_s.unstack(level="symbol")
    cw.index = pd.DatetimeIndex(cw.index)

    # Align dates and symbols with close data
    common_dates = fw.index.intersection(close_wide.index)
    common_symbols = fw.columns.intersection(close_wide.columns)
    fw = fw.loc[common_dates, common_symbols]
    cw = cw.loc[common_dates, common_symbols]
    ca = close_wide.loc[common_dates, common_symbols]

    if fw.empty:
        return []

    results = []
    for gi in range(N_GROUPS):
        # Assign stocks to groups each date based on market cap tertile
        # cw.rank(axis=1, pct=True) gives percentile rank each date
        rank_pct = cw.rank(axis=1, pct=True)
        if gi == 0:
            mask = rank_pct >= 2 / 3
        elif gi == 1:
            mask = (rank_pct >= 1 / 3) & (rank_pct < 2 / 3)
        else:
            mask = rank_pct < 1 / 3

        # Build signal: within-group quantile
        fw_masked = fw.where(mask, np.nan)
        if direction == "long":
            sig = (fw_masked.rank(axis=1, pct=True) >= 1 - 1 / nq).astype(float)
        else:
            sig = (fw_masked.rank(axis=1, pct=True) <= 1 / nq).astype(float)

        sig = sig.shift(1)
        sig.iloc[0] = 0

        ret = ca.pct_change().fillna(0).replace([np.inf, -np.inf], 0)
        # Only positions where we have a signal *and* the stock is in this group
        # (mask already applied to signal)
        pr = (ret * sig).sum(axis=1) / sig.sum(axis=1).clip(lower=1)
        chg = (sig.shift(1).fillna(0) != sig).sum(axis=1)
        prn = pr - (chg > 0).astype(float) * comm

        nav = (1 + prn).cumprod() * 1e6
        nav = nav.fillna(1e6)
        tr = (nav.iloc[-1] / 1e6 - 1) if len(nav) > 1 else 0
        ar = (1 + tr) ** (252 / max(len(nav), 1)) - 1
        mdd = ((nav - nav.cummax()) / nav.cummax()).min()
        dr = prn.dropna()
        sh = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 1e-10 else 0
        wr = (dr > 0).mean()
        n_trades = int(sig.sum().sum())

        results.append({
            "group": GROUP_LABELS[gi],
            "group_idx": gi,
            "total_return": float(tr),
            "annual_return": float(ar),
            "sharpe_ratio": float(sh),
            "max_drawdown": float(mdd),
            "win_rate": float(wr),
            "n_days": len(nav),
            "n_trades": n_trades,
        })

    return results


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    # 1. Build 2026 panel (factors + OHLCV)
    print("=" * 80)
    print("Building 2026 factor panel...")
    print("=" * 80)

    from analysis_v2.mining.explore.panel import build_explore_panel

    panel_2026 = build_explore_panel(
        start_date="2026-01-02",
        end_date="2026-05-08",
        factors=None,
        max_symbols=500,
        return_horizon=1,
        winsorize=True,
        standardize=True,
    )
    print(f"  Panel shape: {panel_2026.shape}")
    print(f"  Panel columns: {list(panel_2026.columns[:10])}...")
    print(f"  Has market_cap: {'market_cap' in panel_2026.columns}")
    print(f"  Has amount: {'amount' in panel_2026.columns}")

    # 2. Build close price wide frame
    print("\nBuilding close price frame...")
    from analysis_v2.core.config import MARKET_DATA_DIR

    market_dir = Path(MARKET_DATA_DIR) / "daily" / "stock_daily"
    extra_end = "2026-05-20"
    paths = [
        str(p)
        for d in sorted(market_dir.iterdir())
        if d.is_dir() and "2026-01-02" <= d.name.replace("date=", "") <= extra_end
        for p in d.iterdir()
        if p.suffix == ".parquet"
    ]
    conn = duckdb.connect()
    close_df = conn.execute(
        "SELECT symbol, date, close FROM read_parquet(%s, union_by_name=true) "
        "WHERE close IS NOT NULL" % repr(paths)
    ).fetchdf()
    conn.close()
    close_df["date"] = pd.to_datetime(close_df["date"])
    close_df = close_df.drop_duplicates(subset=["symbol", "date"], keep="last")
    close_wide = close_df.pivot_table(
        index="date", columns="symbol", values="close"
    )
    close_wide.index = pd.DatetimeIndex(close_wide.index).sort_values()
    print(f"  Close wide: {close_wide.shape}")

    # 3. Load OOS results
    results_data = json.loads(RESULTS_FILE.read_text())
    expressions = list(
        dict.fromkeys(r["expression"] for r in results_data["results"])
    )
    print(f"\n  Loaded {len(expressions)} unique expressions from OOS results")

    # 4. For each expression, run stratified backtest
    print(f"\n{'=' * 100}")
    print(f"  Market-Cap Stratified Backtest (2026 OOS)")
    print(f"{'=' * 100}")

    all_output = []

    for expr in expressions:
        fs = safe_eval(expr, panel_2026)
        if fs is None or fs.dropna().empty:
            print(f"  [SKIP] Cannot eval: {expr[:50]}")
            continue

        # Get market_cap series
        cap_s = panel_2026["market_cap"] if "market_cap" in panel_2026.columns else None
        if cap_s is None:
            print("  [ERROR] market_cap not in panel!")
            continue

        # Run stratified backtest for both directions
        for direction in ["long", "short"]:
            results = bt_stratified(fs, cap_s, close_wide, direction)

            # Print header
            print(f"\n  Expression: {expr[:60]}")
            print(f"  Direction:  {direction}")
            print(f"  {'─' * 95}")
            print(f"  {'Group':<25} {'Ret%':>8} {'Ann%':>8} {'Sharpe':>8} "
                  f"{'Win%':>6} {'MDD%':>8} {'Days':<5} {'Trades':<7}")
            print(f"  {'─' * 95}")

            for res in results:
                print(
                    f"  {res['group']:<25} "
                    f"{res['total_return']*100:>8.3f} "
                    f"{res['annual_return']*100:>8.3f} "
                    f"{res['sharpe_ratio']:>8.3f} "
                    f"{res['win_rate']*100:>6.1f} "
                    f"{res['max_drawdown']*100:>8.3f} "
                    f"{res['n_days']:<5} "
                    f"{res['n_trades']:<7}"
                )

                all_output.append({
                    "expression": expr,
                    "direction": direction,
                    **res,
                })

        # Add a blank line between factors
        print()

    # 5. Save full stratified results
    out_file = PROJECT_ROOT / "data_cache" / "temp" / "mining" / "oos_stratified_2026.json"
    out_file.write_text(
        json.dumps(all_output, indent=2, ensure_ascii=False, default=str)
    )
    print(f"{'=' * 100}")
    print(f"  Full results saved to {out_file}")
    print(f"  Total records: {len(all_output)}")
    print(f"{'=' * 100}")


if __name__ == "__main__":
    main()
