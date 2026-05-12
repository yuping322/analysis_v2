"""Market-cap stratification with ABSOLUTE thresholds (not relative tertiles).

Used to check if top GA factors are just small-cap style exposure.

Thresholds (A-share standard):
  - Small : < 100亿  (micro + small cap, ~北交所/创业板小票)
  - Mid   : 100-300亿 (mid cap, ~中证500 level)
  - Large : > 300亿  (large cap, ~沪深300 level)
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

RESULTS_FILE = Path("data_cache/temp/mining/oos_final_2026.json")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

COMMISSION = 0.0003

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


def bt_cap_split(
    factor_s: pd.Series,
    cap_s: pd.Series,
    close_wide: pd.DataFrame,
    direction: str = "long",
    nq: int = 5,
    comm: float = COMMISSION,
) -> list[dict]:
    """Run backtest split by ABSOLUTE market cap thresholds.

    Groups:
      0: < 100亿  (small)
      1: 100-300亿 (mid)
      2: > 300亿  (large)
    """
    fw = factor_s.unstack(level="symbol")
    fw.index = pd.DatetimeIndex(fw.index)
    cw = cap_s.unstack(level="symbol")
    cw.index = pd.DatetimeIndex(cw.index)

    common_dates = fw.index.intersection(close_wide.index)
    common_symbols = fw.columns.intersection(close_wide.columns)
    fw = fw.loc[common_dates, common_symbols]
    cw = cw.loc[common_dates, common_symbols]
    ca = close_wide.loc[common_dates, common_symbols]

    if fw.empty:
        return []

    # Define absolute thresholds
    thresholds = [
        ("< 100亿 (small)", lambda c: c < 1e10),
        ("100-300亿 (mid)",  lambda c: (c >= 1e10) & (c < 3e10)),
        ("> 300亿 (large)",  lambda c: c >= 3e10),
    ]

    results = []
    for label, condition in thresholds:
        mask = condition(cw).astype(bool)
        n_stocks = mask.sum(axis=1)

        fw_masked = fw.where(mask, np.nan)
        if direction == "long":
            sig = (fw_masked.rank(axis=1, pct=True) >= 1 - 1 / nq).astype(float)
        else:
            sig = (fw_masked.rank(axis=1, pct=True) <= 1 / nq).astype(float)

        sig = sig.shift(1)
        sig.iloc[0] = 0

        ret = ca.pct_change().fillna(0).replace([np.inf, -np.inf], 0)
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
            "group": label,
            "avg_n_stocks": float(n_stocks.mean()),
            "total_return": float(tr),
            "annual_return": float(ar),
            "sharpe_ratio": float(sh),
            "max_drawdown": float(mdd),
            "win_rate": float(wr),
            "n_days": len(nav),
            "n_trades": n_trades,
        })

    return results


def main():
    print("=" * 90)
    print("Building 2026 factor panel...")
    print("=" * 90)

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

    # Build close price wide frame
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

    # Load OOS results
    results_data = json.loads(RESULTS_FILE.read_text())
    expressions = list(
        dict.fromkeys(r["expression"] for r in results_data["results"])
    )
    print(f"  {len(expressions)} unique expressions")

    # Run stratified backtest
    print(f"\n{'=' * 100}")
    print(f"  Market-Cap Stratified (绝对阈值: 100亿/300亿)")
    print(f"{'=' * 100}")

    all_output = []

    for expr in expressions:
        fs = safe_eval(expr, panel_2026)
        if fs is None or fs.dropna().empty:
            print(f"  [SKIP] {expr[:50]}")
            continue

        cap_s = panel_2026.get("market_cap")
        if cap_s is None:
            print("  [ERROR] market_cap not in panel!")
            continue

        for direction in ["long", "short"]:
            results = bt_cap_split(fs, cap_s, close_wide, direction)

            print(f"\n  {expr[:50]}")
            print(f"  Direction: {direction}")
            print(f"  {'─' * 95}")
            print(f"  {'Group':<25} {'#Stks':>7} {'Ret%':>8} {'Ann%':>8} "
                  f"{'Sharpe':>8} {'Win%':>6} {'MDD%':>8} {'Trades'}")
            print(f"  {'─' * 95}")

            for res in results:
                print(
                    f"  {res['group']:<25} "
                    f"{res['avg_n_stocks']:>7.0f} "
                    f"{res['total_return']*100:>8.3f} "
                    f"{res['annual_return']*100:>8.3f} "
                    f"{res['sharpe_ratio']:>8.3f} "
                    f"{res['win_rate']*100:>6.1f} "
                    f"{res['max_drawdown']*100:>8.3f} "
                    f"{res['n_trades']:<7}"
                )
                all_output.append({
                    "expression": expr,
                    "direction": direction,
                    **res,
                })

        print()

    # Save
    out_file = PROJECT_ROOT / "data_cache" / "temp" / "mining" / "oos_stratified_v2_2026.json"
    out_file.write_text(
        json.dumps(all_output, indent=2, ensure_ascii=False, default=str)
    )
    print(f"  Results saved to {out_file}")
    print(f"  Total: {len(all_output)} records")


if __name__ == "__main__":
    main()
