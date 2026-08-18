"""Compute migrated_jq factors, write to parquet cache, then evaluate with FactorEval.

Output: per-factor IC/IR/group/LS for 1d/3d/1w/1m/3m windows.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FACTOR_NAMES = [
    "computed_rev5",
    "computed_davol",
    "meta_value",
    "neg_amount_ratio",
    "raw_money_flow_large_net_inflow_lag0",
]


def compute_factor(name: str, panels: dict) -> pd.DataFrame | None:
    close = panels.get("close")
    volume = panels.get("volume")
    amount = panels.get("amount")
    pb = panels.get("pb")
    lni = panels.get("large_net_inflow")

    if name == "computed_rev5":
        return None if close is None else -close.pct_change(5)
    if name == "computed_davol":
        return None if volume is None else volume / volume.rolling(20).mean()
    if name == "meta_value":
        return None if pb is None else -pb.rank(axis=1, pct=True, ascending=True)
    if name == "neg_amount_ratio":
        if amount is None:
            return None
        return -amount / amount.rolling(5).mean()
    if name == "raw_money_flow_large_net_inflow_lag0":
        return None if lni is None else lni.shift(1)
    return None


def write_to_cache(name: str, fp: pd.DataFrame, base: Path):
    years = set(pd.DatetimeIndex(fp.index).year)
    for yr in years:
        d = base / str(yr)
        d.mkdir(parents=True, exist_ok=True)
        yr_panel = fp.loc[fp.index.year == yr]
        if yr_panel.empty:
            continue
        f = d / f"{name}.parquet"
        if f.exists():
            existing = pd.read_parquet(f)
            existing.index.name = "date"
            yr_panel.index.name = "date"
            # merge: existing has columns [symbol1, symbol2, ...], yr_panel same
            common_col = existing.columns.intersection(yr_panel.columns)
            new_col = yr_panel.columns.difference(existing.columns)
            # update existing + add new
            merged = existing.copy()
            merged[new_col] = yr_panel[new_col]
            merged.to_parquet(f)
        else:
            yr_panel.to_parquet(f)


def load_from_cache(name: str, base: Path) -> pd.DataFrame | None:
    parts = []
    for yr_dir in sorted(base.iterdir()):
        if not yr_dir.is_dir():
            continue
        pf = yr_dir / f"{name}.parquet"
        if pf.exists():
            parts.append(pd.read_parquet(pf))
    if not parts:
        return None
    combined = pd.concat(parts).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    start, end = "2024-01-01", "2026-07-06"

    from analysis_v2.core.config import FACTOR_CACHE_DIR

    cache_base = FACTOR_CACHE_DIR / "consolidated"

    # Step 1: Check if cache already exists
    existing = {}
    for name in FACTOR_NAMES:
        fp = load_from_cache(name, cache_base)
        if fp is not None and not fp.empty:
            existing[name] = fp
            logger.info("[cache] %s: loaded (%s × %s)", name, *fp.shape)

    if len(existing) < len(FACTOR_NAMES):
        # Step 2: Load market data for missing factors
        from analysis_v2.core.factor_cache import FactorCache

        cache = FactorCache()
        ohlcv = cache.load_market_panel(start, end)
        close = ohlcv["close"]

        panels = {
            "close": close,
            "volume": ohlcv.get("volume"),
            "amount": ohlcv.get("amount"),
        }
        try:
            pb = cache.get("pb_ratio", start, end)
            if pb is not None:
                panels["pb"] = pb
        except Exception:
            pass
        try:
            lni = cache.get("large_net_inflow", start, end)
            if lni is not None:
                panels["large_net_inflow"] = lni
        except Exception:
            pass

        logger.info(
            "[data] close=%s pb=%s lni=%s",
            panels["close"].shape if panels.get("close") is not None else None,
            panels.get("pb").shape if panels.get("pb") is not None else None,
            panels.get("large_net_inflow").shape
            if panels.get("large_net_inflow") is not None
            else None,
        )

        for name in FACTOR_NAMES:
            if name in existing:
                continue
            fp = compute_factor(name, panels)
            if fp is None or fp.empty:
                logger.warning("[skip] %s: no data", name)
                continue
            write_to_cache(name, fp, cache_base)
            logger.info("[write] %s: %s × %s", name, *fp.shape)
            existing[name] = fp

    if not existing:
        logger.error("No factors available")
        return

    # Step 3: Evaluate
    from analysis_v2.evaluation.unified import FactorEval

    evaluator = FactorEval()
    close = None
    for name, fp in existing.items():
        if name == "computed_rev5":
            # computed_rev5 needs at least 6 data points, use it as reference
            pass

    # Load close for returns
    from analysis_v2.core.factor_cache import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]

    horizon, lookbacks = 5, {"1d": 3, "3d": 5, "1w": 7, "1m": 21, "3m": 63}
    ret = close.shift(-horizon) / close - 1

    all_rows = []
    for name, fp in existing.items():
        ci = fp.index.intersection(ret.index)
        cc = fp.columns.intersection(ret.columns)
        if len(ci) < 5 or len(cc) < 10:
            continue
        fa, ra = fp.loc[ci, cc], ret.loc[ci, cc]
        ic_all = evaluator.ic(fa, ra)

        for lb, days in lookbacks.items():
            dates = pd.DatetimeIndex(ic_all.index)
            cut = dates[-1] - pd.Timedelta(days=days * 2)
            ic_sub = ic_all.loc[dates >= cut]
            if len(ic_sub) < 2:
                ic_sub = ic_all.tail(max(2, days // 2))
            n = len(ic_sub)
            if n < 2:
                continue

            ic_s = evaluator.ic_summary(ic_sub)
            sd, ed = ic_sub.index[0], ic_sub.index[-1]
            fs, rs = fa.loc[sd:ed], ra.loc[sd:ed]

            try:
                grp = evaluator.group_returns(fs, rs, n_groups=5)
                gm = evaluator.group_metrics(grp)
                ls = evaluator.long_short(fs, rs, n_groups=10)
                sig = evaluator.significance(ls)
            except Exception:
                grp, gm, ls, sig = pd.DataFrame(), {}, pd.Series(dtype=float), {}

            all_rows.append(
                {
                    "factor": name,
                    "lookback": lb,
                    "n": n,
                    "mean_ic": ic_s.get("mean_ic"),
                    "ir": ic_s.get("ir"),
                    "t_stat": ic_s.get("t_stat"),
                    "p_value": ic_s.get("p_value"),
                    "pos_ratio": ic_s.get("pos_pct"),
                    "ls_ann": float(ls.mean() * 252) if not ls.empty else None,
                    "ls_sharpe": float(ls.mean() / ls.std() * np.sqrt(252))
                    if not ls.empty and ls.std() > 1e-12
                    else None,
                    "g1": float(grp.iloc[0].mean()) if not grp.empty else None,
                    "g5": float(grp.iloc[-1].mean()) if not grp.empty else None,
                    "spread": float(grp.iloc[-1].mean() - grp.iloc[0].mean())
                    if not grp.empty and len(grp) >= 2
                    else None,
                    "mono": gm.get("monotonicity"),
                }
            )

    df = pd.DataFrame(all_rows)
    if df.empty:
        print("\nNo results")
        return

    cols = [
        c
        for c in [
            "factor",
            "lookback",
            "n",
            "mean_ic",
            "ir",
            "t_stat",
            "p_value",
            "pos_ratio",
            "ls_ann",
            "ls_sharpe",
            "g1",
            "g5",
            "spread",
            "mono",
        ]
        if c in df.columns
    ]
    df_out = df[cols].round(4)

    print("\n" + "=" * 110)
    print("MIGRATED JQ FACTOR EVALUATION (5d horizon)")
    print("=" * 110)
    for fname in FACTOR_NAMES:
        sub = df_out[df_out["factor"] == fname]
        if sub.empty:
            continue
        print(f"\n{'─' * 110}")
        print(f"  {fname}")
        print(f"{'─' * 110}")
        print(sub.drop(columns=["factor"]).to_string(index=False))

    print(f"\n{'=' * 110}")
    print("SUMMARY (cross-factor average)")
    print(f"{'=' * 110}")
    gb = (
        df.groupby("lookback")[["mean_ic", "ir", "pos_ratio", "ls_sharpe", "mono"]]
        .mean()
        .round(4)
    )
    print(gb.to_string())

    json_out = {}
    for _, r in df.iterrows():
        json_out.setdefault(r["factor"], {})[r["lookback"]] = {
            k: (None if pd.isna(v) else v)
            for k, v in r.drop(["factor", "lookback"]).items()
        }
    print(f"\nJSON:\n{json.dumps(json_out, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
