"""Verify network centrality factors (SCC/TCC/CC) using existing infrastructure.

Computes:
  - SCC (Spatial Centrality):  1 / (2 * (1 - mean_pairwise_corr))
  - TCC (Temporal Centrality): 1 / E[z²]
  - CC = (SCC + TCC) / 2

Usage:
  uv run python3 scripts/research/verify_network_centrality.py
"""

from __future__ import annotations

import logging
import sys
import warnings

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified.evaluator import FactorEval

from analysis_v2.core.cli_output import done, header, print_table, subheader, summary
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.core.symbols import get_stock_pool

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

START = "2024-01-01"
END = "2026-06-01"
WINDOW = 20

eval_api = FactorEval()


def load_hs300_panel(cache: FactorCache) -> dict[str, pd.DataFrame]:
    ohlcv = cache.load_market_panel(START, END, columns=["close", "volume", "amount"])
    hs300_raw = get_stock_pool("HS300", END)
    hs300_lower = {s.lower() for s in hs300_raw}
    for col in ohlcv:
        panel = ohlcv[col]
        lower_map = {c.lower(): c for c in panel.columns}
        matched = [lower_map[s] for s in hs300_lower if s in lower_map]
        avail = matched if len(matched) >= 50 else list(panel.columns[:300])
        ohlcv[col] = panel[sorted(avail)]
    print(f"  HS300 matched: {len(next(iter(ohlcv.values())).columns)} stocks")
    return ohlcv


def compute_scc(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    vals = returns.values.astype(np.float64)
    dates = returns.index
    symbols = returns.columns
    out = np.full_like(vals, np.nan)

    for i in range(window, len(vals)):
        block = vals[i - window : i]
        good = ~np.isnan(block).any(axis=0)
        if good.sum() < 30:
            continue
        b = block[:, good]
        centered = b - b.mean(axis=0, keepdims=True)
        stds = np.sqrt(np.nanmean(centered**2, axis=0))
        stds = np.where(stds < 1e-12, 1.0, stds)
        z = centered / stds
        corr = (z.T @ z) / (window - 1)
        mean_corr = (corr.sum(axis=1) - 1.0) / max(len(symbols) - 1, 1)
        out[i, good] = 1.0 / (2.0 * (1.0 - mean_corr) + 1e-12)

    return pd.DataFrame(out, index=dates, columns=symbols)


def compute_tcc(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    rolling_mean = returns.rolling(window, min_periods=window).mean()
    rolling_std = (
        returns.rolling(window, min_periods=window).std(ddof=1).replace(0, np.nan)
    )
    z = (returns - rolling_mean) / rolling_std
    mean_z2 = z.pow(2).rolling(window, min_periods=window).mean()
    return 1.0 / (mean_z2 + 1e-12)


def _align(
    factor: pd.DataFrame, ret: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cd = factor.index.intersection(ret.index)
    cs = factor.columns.intersection(ret.columns)
    return factor.loc[cd, cs], ret.loc[cd, cs]


def report_quality(factors: dict[str, pd.DataFrame]) -> None:
    subheader("Factor quality")
    rows = []
    for name, panel in factors.items():
        q = eval_api.quality(panel)
        rows.append(
            {
                "factor": name,
                "coverage": f"{q['coverage']:.2%}",
                "nan_ratio": f"{q['nan_ratio']:.2%}",
                "mean": f"{q['mean']:.4f}" if q["mean"] is not None else "N/A",
                "std": f"{q['std']:.4f}" if q["std"] is not None else "N/A",
                "pct_outlier": f"{q['pct_outlier']:.2%}",
            }
        )
    print_table(pd.DataFrame(rows).set_index("factor"), title="Quality metrics")


def report_ic(factors: dict[str, pd.DataFrame], ret: pd.DataFrame) -> dict[str, dict]:
    subheader("IC analysis")
    results = {}
    rows = []
    for name in ("scc", "tcc", "cc"):
        f_a, r_a = _align(factors[name], ret)
        ic_s = eval_api.ic(f_a, r_a, min_stocks=30)
        s = eval_api.ic_summary(ic_s)
        results[name] = s
        rows.append(
            {
                "factor": name.upper(),
                "mean_ic": s["mean_ic"],
                "std_ic": s["std_ic"],
                "IR": s["ir"],
                "t_stat": s["t_stat"],
                "p_value": s["p_value"],
                "pos_pct": f"{s['pos_pct']:.1%}",
                "n_days": s["n_days"],
            }
        )
    print_table(pd.DataFrame(rows).set_index("factor"), title="IC Statistics")
    return results


def report_group_returns(factors: dict[str, pd.DataFrame], ret: pd.DataFrame) -> None:
    subheader("Group returns (quintile)")
    grp_rows = []
    for name in ("scc", "tcc", "cc"):
        f_a, r_a = _align(factors[name], ret)
        grp = eval_api.group_returns(f_a, r_a, n_groups=5)
        if not grp.empty:
            grp["factor"] = name.upper()
            grp_rows.append(grp)
    if grp_rows:
        grp_all = pd.concat(grp_rows, ignore_index=True)
        print_table(
            grp_all.pivot_table(
                index="group",
                columns="factor",
                values="mean",
            ).round(6)
        )


def report_correlation(
    cache: FactorCache,
    factors: dict[str, pd.DataFrame],
) -> None:
    subheader("Correlation with existing factors")
    existing_names = ["corr_c10_amt20", "a_vstd_20", "tvstd_6"]
    try:
        panels = cache.get_many(existing_names, START, END, return_format="dict")
        if not panels:
            print("  No existing factors loaded from cache.")
            return
        parts = []
        for k, v in factors.items():
            melted = v.stack().to_frame(k)  # noqa: PD013
            melted.index.names = ["date", "symbol"]
            parts.append(melted)
        network = pd.concat(parts, axis=1)

        parts2 = []
        for k, v in panels.items():
            melted = v.stack().to_frame(k)  # noqa: PD013
            melted.index.names = ["date", "symbol"]
            parts2.append(melted)
        existing_df = pd.concat(parts2, axis=1)

        joint = existing_df.join(network, how="inner").dropna()
        if len(joint) <= 100:
            print(f"  Not enough data: only {len(joint)} overlapping rows")
            return
        corr = joint.corr(method="spearman")
        show = corr.loc[list(panels.keys()), ["scc", "tcc", "cc"]]
        print_table(show.round(4), title="Spearman correlation (existing × network)")
    except Exception as e:
        print(f"  Could not load existing factors: {e}")


def print_summary(results: dict[str, dict]) -> None:
    header("Summary")
    for name in ("scc", "tcc", "cc"):
        s = results[name]
        summary(
            {
                f"{name.upper()} mean_IC": f"{s['mean_ic']:.6f}",
                f"{name.upper()} IR": f"{s['ir']:.4f}",
                f"{name.upper()} p_value": f"{s['p_value']:.6f}",
                f"{name.upper()} pos_pct": f"{s['pos_pct']:.1%}",
                f"{name.upper()} n_days": s["n_days"],
            },
            title=f"{name.upper()}",
        )


def main() -> None:
    header("Network Centrality Factor Verification")
    print(f"  Period: {START} → {END}   Window: {WINDOW}d   Pool: HS300\n")

    cache = FactorCache()

    subheader("Loading market data (close / volume / amount)")
    ohlcv = load_hs300_panel(cache)
    close = ohlcv.get("close")
    if close is None or close.empty:
        print("  ERROR: no close data loaded. Aborting.")
        sys.exit(1)
    print(f"  Close: {close.shape[0]} dates × {close.shape[1]} stocks")
    for col in ("volume", "amount"):
        if col in ohlcv:
            print(
                f"  {col.capitalize()}: {ohlcv[col].shape[0]} dates × {ohlcv[col].shape[1]} stocks"
            )

    subheader("Computing daily returns")
    returns = close.pct_change(fill_method=None).iloc[1:]
    print(f"  Returns: {returns.shape[0]} dates × {returns.shape[1]} stocks")

    subheader("Computing SCC (Spatial Centrality)")
    scc = compute_scc(returns, WINDOW)
    print(f"  SCC valid range: {scc.min().min():.4f} ~ {scc.max().max():.4f}")
    print(f"  SCC NaN ratio: {scc.isna().mean().mean():.2%}")

    subheader("Computing TCC (Temporal Centrality)")
    tcc = compute_tcc(returns, WINDOW)
    print(f"  TCC valid range: {tcc.min().min():.4f} ~ {tcc.max().max():.4f}")
    print(f"  TCC NaN ratio: {tcc.isna().mean().mean():.2%}")

    subheader("Computing CC = (SCC + TCC) / 2")
    cc = (scc + tcc) / 2.0
    print(f"  CC valid range: {cc.min().min():.4f} ~ {cc.max().max():.4f}")
    print(f"  CC NaN ratio: {cc.isna().mean().mean():.2%}")

    factors = {"scc": scc, "tcc": tcc, "cc": cc}

    report_quality(factors)
    returns_aligned = returns.loc[cc.index.intersection(returns.index)]
    ic_results = report_ic(factors, returns_aligned)
    report_group_returns(factors, returns_aligned)
    report_correlation(cache, factors)
    print_summary(ic_results)

    done("Network centrality verification complete")


if __name__ == "__main__":
    main()
