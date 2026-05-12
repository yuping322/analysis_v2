"""Market-cap stratification — v3: use circulating_market_cap from factor cache.

The build_explore_panel drops market_cap due to NaN in Jan 2026 factor files.
Here we load market_cap DIRECTLY from factor cache Parquet files for Feb-May dates.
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


def load_market_cap_from_cache(
    start_date: str = "2026-01-02",
    end_date: str = "2026-05-08",
) -> pd.DataFrame:
    """Load market_cap & circulating_market_cap from factor cache."""
    paths = []
    cache_dir = PROJECT_ROOT / "data_cache" / "factors"
    for year_dir in sorted(cache_dir.iterdir()):
        if not year_dir.is_dir():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            d = date_dir.name
            if start_date <= d <= end_date:
                p = date_dir / "factors.parquet"
                if p.exists():
                    paths.append(str(p))

    if not paths:
        print("  [WARN] No factor files found!")
        return pd.DataFrame()

    conn = duckdb.connect()
    df = conn.execute(
        f"SELECT date, symbol, market_cap, circulating_market_cap "
        f"FROM read_parquet({repr(paths)}, union_by_name=true) "
        f"WHERE market_cap IS NOT NULL AND market_cap > 0"
    ).fetchdf()
    conn.close()

    df["date"] = pd.to_datetime(df["date"])
    print(f"  Loaded market_cap: {len(df)} rows, {df['date'].nunique()} dates, "
          f"{df['symbol'].nunique()} symbols")

    mcap_stats = df.groupby("date")["market_cap"].agg(["mean", "median", "count"])
    print(f"  Daily stocks with market_cap: {mcap_stats['count'].min()}-{mcap_stats['count'].max()}")
    print(f"  Median market_cap: {mcap_stats['median'].median()/1e8:.1f}亿")

    return df


def bt_cap_split(
    factor_s: pd.Series,
    cap_df: pd.DataFrame,  # columns: date, symbol, market_cap
    close_wide: pd.DataFrame,
    direction: str = "long",
    nq: int = 5,
    comm: float = COMMISSION,
) -> list[dict]:
    """Run backtest split by ABSOLUTE market cap thresholds.

    Groups:
      small: < 100亿
      mid:   100-300亿
      large: > 300亿
    """
    fw = factor_s.unstack(level="symbol")
    fw.index = pd.DatetimeIndex(fw.index)

    # Convert cap_df to wide format
    cw = cap_df.pivot_table(index="date", columns="symbol", values="market_cap")
    cw.index = pd.DatetimeIndex(cw.index)

    common_dates = fw.index.intersection(close_wide.index)
    common_symbols = fw.columns.intersection(close_wide.columns)

    # Also intersect with available cap data
    cap_symbols = cw.columns
    cap_dates = cw.index
    common_symbols = common_symbols.intersection(cap_symbols)
    common_dates = common_dates.intersection(cap_dates)

    fw = fw.loc[common_dates, common_symbols]
    cw = cw.loc[common_dates, common_symbols]
    ca = close_wide.loc[common_dates, common_symbols]

    if fw.empty:
        return []

    thresholds = [
        ("< 100亿 (small)",   lambda c: c < 1e10),
        ("100-300亿 (mid)",   lambda c: (c >= 1e10) & (c < 3e10)),
        ("> 300亿 (large)",   lambda c: c >= 3e10),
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
    print("Building 2026 factor panel & market cap data...")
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

    # Load market_cap separately from factor cache (bypasses panel's NaN issue)
    print("\nLoading market_cap from factor cache...")
    cap_data = load_market_cap_from_cache()
    if cap_data.empty:
        print("  [FATAL] No market_cap data loaded. Aborting.")
        return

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
    close_wide = close_df.pivot_table(index="date", columns="symbol", values="close")
    close_wide.index = pd.DatetimeIndex(close_wide.index).sort_values()
    print(f"  Close wide: {close_wide.shape}")

    # Load OOS results
    results_data = json.loads(RESULTS_FILE.read_text())
    expressions = list(dict.fromkeys(r["expression"] for r in results_data["results"]))
    print(f"  {len(expressions)} unique expressions")

    # Run stratified backtest
    print(f"\n{'=' * 110}")
    print(f"  Market-Cap Stratified (绝对阈值: <100亿 / 100-300亿 / >300亿)")
    print(f"{'=' * 110}")

    all_output = []

    for expr in expressions:
        fs = safe_eval(expr, panel_2026)
        if fs is None or fs.dropna().empty:
            print(f"  [SKIP] {expr[:50]}")
            continue

        for direction in ["long", "short"]:
            results = bt_cap_split(fs, cap_data, close_wide, direction)
            if not results:
                continue

            print(f"\n  {expr[:55]}")
            print(f"  Direction: {direction}")
            print(f"  {'─' * 105}")
            print(f"  {'Group':<25} {'#Stks':>7} {'Ret%':>8} {'Ann%':>8} "
                  f"{'Sharpe':>8} {'Win%':>6} {'MDD%':>8} {'Trades'}")
            print(f"  {'─' * 105}")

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

            # Analyze
            groups_by_label = {r["group"]: r for r in results}
            small = groups_by_label.get("< 100亿 (small)")
            mid = groups_by_label.get("100-300亿 (mid)")
            large = groups_by_label.get("> 300亿 (large)")

            if small and large and large["avg_n_stocks"] >= 5:
                if large["sharpe_ratio"] > 1.5:
                    ratio = small["sharpe_ratio"] / large["sharpe_ratio"]
                    if ratio > 2:
                        print(f"  >>> ⚠️ 小盘驱动 (小/大 Sharpe={ratio:.1f}x)")
                    elif ratio > 1.3:
                        print(f"  >>> ⚡ 略偏小盘 ({ratio:.1f}x)")
                    else:
                        print(f"  >>> ✅ 跨市值稳健")
                else:
                    print(f"  >>> ❌ 大盘失效 (Sharpe={large['sharpe_ratio']:.2f})")
            elif large and large["avg_n_stocks"] < 5:
                print(f"  >>> ⚠️ 大盘组样本不足 ({large['avg_n_stocks']:.0f}只)")

        print()

    # Save
    out_file = PROJECT_ROOT / "data_cache" / "temp" / "mining" / "oos_stratified_v3_2026.json"
    out_file.write_text(
        json.dumps(all_output, indent=2, ensure_ascii=False, default=str)
    )
    print(f"  Results saved to {out_file}")
    print(f"  Total: {len(all_output)} records")


if __name__ == "__main__":
    main()
