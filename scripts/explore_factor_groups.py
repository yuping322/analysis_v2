#!/usr/bin/env python3
"""explore_factor_groups.py — Strategy comparison across factor groups.

Discovers factor groups from parquet files, loads all factors via duckdb
bulk reads (fast), computes IC for each factor, then runs 4 strategies
per group and compares performance.

Strategies:
  1. single_best — best factor within group by |IC|
  2. top_ew      — top factors equal-weight
  3. ic_weighted — top factors IC-weighted
  4. ml_v2_ridge — intra-family PCA+ridge → cross-family ridge

Usage:
    uv run python3 scripts/explore_factor_groups.py
    uv run python3 scripts/explore_factor_groups.py --groups momentum,strategy_a
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

FACTOR_DIR = Path("data_cache/factors")
OUTPUT_DIR = Path("data_cache/temp/evaluation/explore_report")
TOP_N_EW = 5
TOP_N_ICW = 10
RIDGE_ALPHA = 1.0
DATE_START = "2025-07-01"
DATE_END = "2026-07-01"


# ── Discovery ──────────────────────────────────────────────────────────


def discover_factor_groups() -> dict[str, list[str]]:
    """Discover factor groups from parquet file structure.

    Reads one representative date's parquet files and groups factors
    by which file they're stored in. This gives us natural semantic groups.
    """
    s_dt, e_dt = pd.Timestamp(DATE_START), pd.Timestamp(DATE_END)
    base = FACTOR_DIR
    import pyarrow.parquet as pq

    # Find the first date with factor files
    for yr in range(s_dt.year, e_dt.year + 1):
        yr_dir = base / str(yr)
        if not yr_dir.is_dir():
            continue
        for sub in sorted(yr_dir.iterdir()):
            if not sub.is_dir():
                continue
            try:
                dt = pd.Timestamp(sub.name)
                if s_dt <= dt <= e_dt and list(sub.glob("*.parquet")):
                    first_dir = sub
                    break
            except Exception:
                continue
        else:
            continue
        break
    else:
        logger.error("No factor data found")
        sys.exit(1)

    groups: dict[str, list[str]] = {}
    for pf in sorted(first_dir.glob("*.parquet")):
        gname = pf.stem.replace("factors_", "").replace("-", "_")
        schema = pq.ParquetFile(pf).schema_arrow
        cols = [s.name for s in schema if s.name not in ("symbol", "date", "date_")]
        groups[gname] = cols

    logger.info(
        "Discovered %d groups from parquet files: %s", len(groups), list(groups.keys())
    )
    for gname, factors in groups.items():
        logger.info("  %15s: %s", gname, ", ".join(factors))
    return groups


# ── Data Loading ──────────────────────────────────────────────────────


def load_all_factors(
    groups: dict[str, list[str]], start: str, end: str
) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    """Load all factors across all groups via duckdb bulk reads.

    Returns:
        (panels, group_factors_available)
    """
    all_factors = set()
    for factors in groups.values():
        all_factors.update(factors)
    logger.info("Total unique factors: %d", len(all_factors))

    s_dt, e_dt = pd.Timestamp(start), pd.Timestamp(end)
    base = FACTOR_DIR
    import pyarrow.parquet as pq

    # Find first date dir to discover which files hold which factors
    first_dir = None
    for yr in range(s_dt.year, e_dt.year + 1):
        yr_dir = base / str(yr)
        if not yr_dir.is_dir():
            continue
        for sub in sorted(yr_dir.iterdir()):
            if not sub.is_dir():
                continue
            try:
                dt = pd.Timestamp(sub.name)
                if s_dt <= dt <= e_dt:
                    first_dir = sub
                    break
            except Exception:
                continue
        if first_dir:
            break

    # Map parquet filename → columns in that file
    file_schemas: dict[str, set[str]] = {}
    for pf in sorted(first_dir.glob("*.parquet")):
        s = pq.ParquetFile(pf).schema_arrow
        cols = {s.name for s in s} - {"symbol", "date", "date_"}
        file_schemas[pf.name] = cols

    # Map each factor to its file
    factor_file: dict[str, str] = {}
    for factor in all_factors:
        for fname, cols in file_schemas.items():
            if factor in cols:
                factor_file[factor] = fname
                break

    unmapped = all_factors - set(factor_file)
    if unmapped:
        logger.warning("  Unmappable factors: %d", len(unmapped))

    # Group factors by file
    file_groups: dict[str, list[str]] = defaultdict(list)
    for factor, fname in factor_file.items():
        file_groups[fname].append(factor)

    # Collect all parquet file paths (one per date per file group)
    file_paths: dict[str, list[str]] = defaultdict(list)
    for yr in range(s_dt.year, e_dt.year + 1):
        yr_dir = base / str(yr)
        if not yr_dir.is_dir():
            continue
        for sub in sorted(yr_dir.iterdir()):
            if not sub.is_dir():
                continue
            try:
                dt = pd.Timestamp(sub.name)
                if s_dt <= dt <= e_dt:
                    for fname in file_groups:
                        fp = sub / fname
                        if fp.exists():
                            file_paths[fname].append(str(fp))
            except Exception:
                continue

    logger.info("Reading %d parquet file groups via duckdb ...", len(file_groups))

    panels: dict[str, pd.DataFrame] = {}
    con = duckdb.connect()
    try:
        for fname, factors in file_groups.items():
            paths = file_paths.get(fname, [])
            if len(paths) < 10:
                logger.warning("  Too few files for %s: %d", fname, len(paths))
                continue
            cols = ["symbol", "date", *factors]
            paths_sql = ", ".join(f"'{p}'" for p in paths)
            sql = (
                f"SELECT {', '.join(cols)} "
                f"FROM read_parquet([{paths_sql}], union_by_name=true) "
                f"WHERE symbol IS NOT NULL"
            )
            try:
                df = con.execute(sql).fetchdf()
            except Exception as e:
                logger.warning("  DuckDB error for %s: %s", fname, e)
                continue
            if df.empty:
                continue

            df["symbol"] = df["symbol"].astype(str).str.lower()
            df["date"] = pd.to_datetime(df["date"])

            for factor in factors:
                if factor not in df.columns:
                    continue
                sub = df[["date", "symbol", factor]].dropna()
                if len(sub) < 1000:
                    continue
                panel = (
                    sub.pivot_table(
                        index="date", columns="symbol", values=factor, aggfunc="first"
                    )
                    .sort_index()
                    .dropna(axis=1, how="all")
                )
                if panel.shape[1] >= 30:
                    panels[factor] = panel

        logger.info("Loaded %d factor panels", len(panels))
        return panels, {}
    finally:
        con.close()


# ── Returns Loading ──────────────────────────────────────────────────


def load_returns(start: str, end: str) -> pd.DataFrame:
    """Load daily returns directly from market_data parquet (fast, no FactorCache)."""
    s_dt, e_dt = pd.Timestamp(start), pd.Timestamp(end)
    base = Path("data_cache/market_data/daily/stock_daily")
    paths = []
    for pdir in sorted(base.glob("date=*")):
        try:
            dt = pd.Timestamp(pdir.name.replace("date=", ""))
            if s_dt <= dt <= e_dt:
                for fp in pdir.glob("*.parquet"):
                    paths.append(str(fp))
        except Exception:
            continue

    if not paths:
        logger.error("No market data found")
        return pd.DataFrame()

    paths_sql = ", ".join(f"'{p}'" for p in paths)
    sql = f"SELECT symbol, date, change_pct FROM read_parquet([{paths_sql}], union_by_name=true)"
    con = duckdb.connect()
    try:
        df = con.execute(sql).fetchdf()
    finally:
        con.close()

    df["symbol"] = df["symbol"].astype(str).str.lower()
    df["date"] = pd.to_datetime(df["date"])
    panel = (
        df.pivot_table(
            index="date", columns="symbol", values="change_pct", aggfunc="first"
        )
        .apply(pd.to_numeric, errors="coerce")
        .sort_index()
    )

    # Filter low-quality dates
    bad = []
    for dt in panel.index:
        row = panel.loc[dt].dropna()
        if len(row) < 500 or row.nunique() < 50:
            bad.append(dt)
    if bad:
        panel = panel.drop(index=bad)

    panel = panel / 100.0  # percentage → decimal
    logger.info("Returns: %d dates × %d symbols", len(panel), panel.shape[1])
    return panel


# ── Strategy Helpers ──────────────────────────────────────────────────


def rank_norm(panel: pd.DataFrame) -> pd.DataFrame:
    r = panel.rank(axis=1, pct=True)
    return (r - 0.5) * 2


def compute_ic(factor: pd.DataFrame, ret: pd.DataFrame) -> pd.Series:
    """Daily cross-sectional rank IC."""
    common = factor.index.intersection(ret.index)
    if len(common) < 5:
        return pd.Series(dtype=float)
    ic_vals = []
    for dt in common:
        f_row = factor.loc[dt].dropna()
        r_row = ret.loc[dt]
        cs = f_row.index.intersection(r_row.index)
        if len(cs) < 30:
            continue
        from scipy.stats import spearmanr

        ic_vals.append(spearmanr(f_row[cs], r_row[cs])[0])
    return pd.Series(ic_vals, index=common[: len(ic_vals)])


def compute_ls(
    factor: pd.DataFrame, ret: pd.DataFrame, top_pct=0.2, min_stocks=50
) -> pd.Series:
    """Long-short return series (quintile spread)."""
    common = factor.index.intersection(ret.index)
    if len(common) < 5:
        return pd.Series(dtype=float)
    fp = factor.loc[common]
    rp = ret.loc[common].clip(-0.20, 0.20)
    vals = []
    for dt in fp.index:
        f_row = fp.loc[dt].dropna()
        r_row = rp.loc[dt]
        cs = f_row.index.intersection(r_row.index)
        if len(cs) < min_stocks:
            continue
        sf = f_row[cs].sort_values()
        n = len(sf)
        nl = max(1, int(n * top_pct))
        ns = max(1, int(n * top_pct))
        vals.append(r_row[sf.tail(nl).index].mean() - r_row[sf.head(ns).index].mean())
    if not vals:
        return pd.Series(dtype=float)
    return pd.Series(vals, index=common[: len(vals)])


def compute_multi_ls(panels: dict, ret: pd.DataFrame, weights: dict) -> pd.Series:
    if not panels or not weights:
        return pd.Series(dtype=float)
    common = sorted(set.intersection(*(set(p.index) for p in panels.values())))
    if not common:
        return pd.Series(dtype=float)
    combined = None
    for name, panel in panels.items():
        if name not in weights:
            continue
        norm = rank_norm(panel)
        dates = [d for d in common if d in norm.index]
        if not dates:
            continue
        if combined is None:
            combined = norm.loc[dates] * weights[name]
        else:
            combined = combined.add(norm.loc[dates] * weights[name], fill_value=0)
    if combined is None:
        return pd.Series(dtype=float)
    return compute_ls(combined, ret)


def perf(ret: pd.Series) -> dict:
    if len(ret) < 5:
        return dict.fromkeys(
            ["total_return", "annual_return", "sharpe", "max_dd", "win_rate", "n_days"],
            0.0,
        ) | {"n_days": len(ret)}
    tr = float((1 + ret).prod() - 1)
    nd = len(ret)
    af = 252.0 / nd
    ar = -1.0 if tr <= -1 else float((1 + tr) ** af - 1)
    ds = float(ret.std())
    sh = float(ret.mean() / ds * np.sqrt(252)) if ds > 0 else 0.0
    sh = max(min(sh, 10.0), -10.0)
    cum = (1 + ret).cumprod()
    dd = float(((cum - cum.cummax()) / cum.cummax()).min())
    wr = float((ret > 0).mean())
    return {
        "total_return": tr,
        "annual_return": ar,
        "sharpe": sh,
        "max_dd": dd,
        "win_rate": wr,
        "n_days": nd,
    }


# ── ml/v2 Ridge (lightweight) ──────────────────────────────────────────


def intra_family_ridge(
    panels: dict, ret: pd.DataFrame, cat_map: dict
) -> dict[str, pd.Series]:
    cf: dict[str, list[str]] = defaultdict(list)
    for fn in panels:
        cf[cat_map.get(fn, "unknown")].append(fn)
    logger.info("    Intra-family: %d categories (%d factors)", len(cf), len(panels))
    cum = (1 + ret).cumprod()
    fwd1 = (cum.shift(-1) / cum - 1).iloc[:-1]
    result: dict[str, pd.Series] = {}
    for cat, factors in cf.items():
        if len(factors) < 2:
            continue
        common = sorted(set.intersection(*(set(panels[f].index) for f in factors)))
        if len(common) < 30:
            continue
        nt = int(len(common) * 0.8)
        train_dates, test_dates = common[:nt], common[nt:]
        Xt, yt = [], []
        for dt in train_dates:
            if dt not in fwd1.index:
                continue
            sv = {}
            for fn in factors:
                if dt in panels[fn].index:
                    for sym, val in panels[fn].loc[dt].dropna().items():
                        sv.setdefault(sym, {})[fn] = val
            fr = fwd1.loc[dt]
            for sym, fv in sv.items():
                if sym not in fr.index or np.isnan(yv := fr[sym]):
                    continue
                xv = [fv.get(f, np.nan) for f in factors]
                if any(np.isnan(v) for v in xv):
                    continue
                Xt.append(xv)
                yt.append(yv)
        if len(Xt) < 100:
            continue
        Xa, ya = np.array(Xt), np.array(yt)
        if Xa.shape[1] > 50:
            from analysis_v2.ml.platform.components.synthesis.intra_family import (
                _pca_preprocess,
            )

            Xa = _pca_preprocess(Xa, 50)
        from analysis_v2.ml.platform.components.synthesis.intra_family import (
            _ridge_predict,
        )

        vs = len(Xa) // 2
        best_a, best_l = RIDGE_ALPHA, float("inf")
        for a in [0.1, 0.5, 1.0, 5.0, 10.0]:
            try:
                p = _ridge_predict(Xa[:vs], ya[:vs], Xa[vs:], alpha=a)
                l = ((ya[vs:] - p) ** 2).mean()
                if l < best_l:
                    best_l, best_a = l, a
            except Exception:
                continue

        cd = {}
        for dt in test_dates:
            if dt not in fwd1.index:
                continue
            sv = {}
            for fn in factors:
                if dt in panels[fn].index:
                    for sym, val in panels[fn].loc[dt].dropna().items():
                        sv.setdefault(sym, {})[fn] = val
            Xt2, syms = [], []
            for sym, fv in sv.items():
                xv = [fv.get(f, np.nan) for f in factors]
                if any(np.isnan(v) for v in xv):
                    continue
                Xt2.append(xv)
                syms.append(sym)
            if not Xt2:
                continue
            Xt2a = np.array(Xt2)
            if Xa.shape[1] > 50 and Xt2a.shape[1] > 50:
                Xt2a = _pca_preprocess(Xt2a, 50)
            try:
                for sym, pv in zip(syms, _ridge_predict(Xa, ya, Xt2a, alpha=best_a), strict=False):
                    cd[(dt.strftime("%Y-%m-%d"), sym)] = pv
            except Exception:
                continue
        if cd:
            result[cat] = pd.Series(cd, name=cat)
    return result


def cross_family_ridge(scores: dict, ret: pd.DataFrame) -> pd.Series:
    if not scores:
        return pd.Series(dtype=float)
    S = pd.DataFrame(scores)
    if S.empty:
        return pd.Series(dtype=float)
    cum = (1 + ret).cumprod()
    fwd1 = (cum.shift(-1) / cum - 1).iloc[:-1]
    if hasattr(S.index, "nlevels") and S.index.nlevels >= 2:
        score_dates = sorted(S.index.get_level_values(0).unique())
    else:
        score_dates = sorted(S.index.unique())
    if len(score_dates) < 20:
        return pd.Series(dtype=float)
    nt = int(len(score_dates) * 0.8)
    train_dates, test_dates = score_dates[:nt], score_dates[nt:]
    Xt, yt = [], []
    for dt in train_dates:
        try:
            ds = S.loc[dt]
        except Exception:
            continue
        for sym in ds.index:
            if dt not in fwd1.index or sym not in fwd1.columns:
                continue
            if np.isnan(yv := fwd1.loc[dt, sym]):
                continue
            xv = (
                ds.loc[sym].values
                if hasattr(ds.loc[sym], "values")
                else np.array(list(ds.loc[sym]))
            )
            if any(np.isnan(v) for v in xv):
                continue
            Xt.append(list(xv))
            yt.append(yv)
    if len(Xt) < 100:
        return pd.Series(dtype=float)
    Xa, ya = np.array(Xt), np.array(yt)
    from analysis_v2.ml.platform.components.synthesis.cross_family import _ridge_fit

    nf = Xa.shape[1]
    vs = len(Xa) // 2
    best_a = 1.0
    best_l = float("inf")
    for a in [0.1, 0.5, 1.0, 5.0, 10.0]:
        try:
            reg = float(a) * np.eye(nf)
            beta = np.linalg.solve(Xa[:vs].T @ Xa[:vs] + reg, Xa[:vs].T @ ya[:vs])
            pred = Xa[vs:] @ beta
            l = ((ya[vs:] - pred) ** 2).mean()
            if l < best_l:
                best_l, best_a = l, a
        except Exception:
            continue
    beta = _ridge_fit(Xa, ya, alpha=best_a)
    logger.info("    Cross-family: %d families, %d train, α=%.1f", nf, len(Xa), best_a)
    vals = {}
    for dt in test_dates:
        try:
            ds = S.loc[dt]
        except Exception:
            continue
        for sym, pv in zip(ds.index, ds.values @ beta, strict=False):
            vals[(str(dt), sym)] = pv
    return pd.Series(vals) if vals else pd.Series(dtype=float)


# ── Main ──────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Explore factor groups and compare strategies"
    )
    parser.add_argument("--groups", help="Comma-separated group names (default: all)")
    parser.add_argument("--start", default=DATE_START)
    parser.add_argument("--end", default=DATE_END)
    args = parser.parse_args()

    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Discover factor groups from parquet files
    all_groups = discover_factor_groups()
    if args.groups:
        sel = set(args.groups.split(","))
        groups = {k: v for k, v in all_groups.items() if k in sel}
    else:
        groups = all_groups

    # Add a "global" group with all factors
    all_factors = sorted(set().union(*groups.values()))
    groups["global"] = all_factors
    logger.info("Added 'global' group with all %d factors", len(all_factors))

    # Load daily returns
    logger.info("Loading daily returns (duckdb direct)...")
    ret = load_returns(args.start, args.end)
    if ret.empty:
        logger.error("No returns data")
        sys.exit(1)
    fwd_ret = ret.shift(-1).iloc[:-1].clip(-0.20, 0.20)

    # Load all factors via duckdb bulk read
    panels, _ = load_all_factors(groups, args.start, args.end)
    if not panels:
        logger.error("No factor panels loaded")
        sys.exit(1)

    # Pre-compute per-factor IC
    logger.info("Computing per-factor IC ...")
    factor_ic: dict[str, float] = {}
    for fname, panel in panels.items():
        ic_series = compute_ic(panel, fwd_ret)
        if not ic_series.empty and len(ic_series) >= 10:
            factor_ic[fname] = float(ic_series.mean())

    # Sort factors by |IC|
    factor_ranking = sorted(factor_ic.items(), key=lambda x: abs(x[1]), reverse=True)
    logger.info("Top 10 factors by |IC|:")
    for fname, ic_val in factor_ranking[:10]:
        logger.info("  %30s: IC=%.4f", fname, ic_val)

    # Get category map from parquet file grouping (no CLI needed)
    # Map: factor_name → parquet_file_name (as category)
    cat_map: dict[str, str] = {}
    for gname, factors in all_groups.items():
        for f in factors:
            cat_map[f] = gname

    # Run strategies per group
    all_rows = []
    for gname, factor_list in groups.items():
        avail = [f for f in factor_list if f in panels and f in factor_ic]
        n_avail = len(avail)
        if n_avail < 2:
            logger.warning("Group %s: only %d available, skipping", gname, n_avail)
            continue

        # Sort available factors by |IC|
        avail_sorted = sorted(
            avail, key=lambda f: abs(factor_ic.get(f, 0)), reverse=True
        )
        top_ew = avail_sorted[:TOP_N_EW]
        top_icw_names = avail_sorted[:TOP_N_ICW]

        gp = {f: panels[f] for f in avail_sorted if f in panels}

        logger.info("=" * 60)
        logger.info("Group: %s (%d factors)", gname, n_avail)

        # Strategy 1: Single-best
        best = avail_sorted[0]
        s1 = compute_ls(gp[best], fwd_ret)
        p1 = perf(s1)
        all_rows.append(
            {
                "group": gname,
                "strategy": "single_best",
                "detail": best,
                "n_factors": n_avail,
                **p1,
            }
        )
        logger.info(
            "  best(%s): S=%.3f Ann=%.2f%% DD=%.2f%%",
            best,
            p1["sharpe"],
            p1["annual_return"] * 100,
            p1["max_dd"] * 100,
        )

        # Strategy 2: Top-N EW
        if len(top_ew) >= 2:
            ew_panels = {f: gp[f] for f in top_ew if f in gp}
            if len(ew_panels) >= 2:
                ew_w = {f: 1.0 / len(ew_panels) for f in ew_panels}
                s2 = compute_multi_ls(ew_panels, fwd_ret, ew_w)
                if not s2.empty:
                    p2 = perf(s2)
                    all_rows.append(
                        {
                            "group": gname,
                            "strategy": "top_ew",
                            "detail": f"n={len(ew_panels)}",
                            "n_factors": n_avail,
                            **p2,
                        }
                    )
                    logger.info(
                        "  EW(n=%d): S=%.3f Ann=%.2f%% DD=%.2f%%",
                        len(ew_panels),
                        p2["sharpe"],
                        p2["annual_return"] * 100,
                        p2["max_dd"] * 100,
                    )

        # Strategy 3: IC-weighted
        if len(top_icw_names) >= 2:
            iw = {f: abs(factor_ic.get(f, 0)) for f in top_icw_names if f in gp}
            tw = sum(iw.values())
            if tw > 0 and len(iw) >= 2:
                iw = {f: w / tw for f, w in iw.items()}
                ip = {f: gp[f] for f in iw if f in gp}
                if len(ip) >= 2:
                    s3 = compute_multi_ls(ip, fwd_ret, iw)
                    if not s3.empty:
                        p3 = perf(s3)
                        all_rows.append(
                            {
                                "group": gname,
                                "strategy": "ic_weighted",
                                "detail": f"n={len(ip)}",
                                "n_factors": n_avail,
                                **p3,
                            }
                        )
                        logger.info(
                            "  ICW(n=%d): S=%.3f Ann=%.2f%% DD=%.2f%%",
                            len(ip),
                            p3["sharpe"],
                            p3["annual_return"] * 100,
                            p3["max_dd"] * 100,
                        )

        # Strategy 4: ml/v2 ridge (only for groups with ≥3 factors and ≥2 categories)
        if n_avail >= 3:
            logger.info("  ml/v2 ridge ...")
            family = intra_family_ridge(gp, ret, cat_map)
            if family:
                alpha = cross_family_ridge(family, ret)
                if not alpha.empty:
                    af = alpha.reset_index()
                    if af.shape[1] >= 3:
                        af.columns = ["date", "symbol", "val"]
                        af["date"] = pd.to_datetime(af["date"])
                        ap = af.pivot_table(
                            index="date", columns="symbol", values="val"
                        ).sort_index()
                        s4 = compute_ls(ap, ret)
                        if not s4.empty:
                            p4 = perf(s4)
                            all_rows.append(
                                {
                                    "group": gname,
                                    "strategy": "ml_v2_ridge",
                                    "detail": f"cat={len(family)}/n={n_avail}",
                                    "n_factors": n_avail,
                                    **p4,
                                }
                            )
                            logger.info(
                                "  MLv2: S=%.3f Ann=%.2f%% DD=%.2f%%",
                                p4["sharpe"],
                                p4["annual_return"] * 100,
                                p4["max_dd"] * 100,
                            )

        gc.collect()

    # ── Output ──
    if not all_rows:
        logger.warning("No results produced")
        return

    df = pd.DataFrame(all_rows)
    print("\n" + "=" * 110)
    print("STRATEGY COMPARISON ACROSS FACTOR GROUPS")
    print("=" * 110)
    display = df.copy()
    for c in ["total_return", "annual_return", "max_dd"]:
        if c in display:
            display[c] = display[c].apply(
                lambda x: f"{x * 100:.2f}%" if pd.notna(x) else "N/A"
            )
    for c in ["sharpe", "win_rate"]:
        if c in display:
            display[c] = display[c].apply(
                lambda x: f"{x:.3f}" if pd.notna(x) else "N/A"
            )
    print(display.to_string(index=False))

    csv_p = OUTPUT_DIR / "explore_comparison.csv"
    df.to_csv(csv_p, index=False)
    logger.info("Saved CSV: %s", csv_p)
    json_p = OUTPUT_DIR / "explore_comparison.json"
    with open(json_p, "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2, default=str)
    logger.info("Saved JSON: %s", json_p)
    logger.info("Total time: %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
