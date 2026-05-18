"""因子质量验证 — 自有因子 vs 商业因子交叉验证与清洗"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.core.config import CACHE_DIR, FACTOR_CACHE_DIR

logger = logging.getLogger(__name__)

from .cleaning import _load_own_raw, _load_commercial_raw



def _norm(s):
    return str(s).split(".")[0].zfill(6)


def _comp_load_commercial(date_str: str) -> pd.DataFrame:
    """Load commercial (BigQuant) CSV data for comprehensive validation."""
    df = _load_commercial_raw(date_str)
    df["code"] = df["symbol"].apply(_norm)
    return df


def _comp_load_own(date_str: str) -> pd.DataFrame:
    """Load own computed factor parquet for comprehensive validation."""
    df = _load_own_raw(date_str)
    df["code"] = df["symbol"].apply(_norm)
    return df


def run_comprehensive_validation(
    date1: str = "2026-04-28",
    date2: str = "2026-04-29",
) -> dict:
    """Run comprehensive factor validation: stability, IC, distribution.

    Parameters
    ----------
    date1 : str
        First date (YYYY-MM-DD).
    date2 : str
        Second date (YYYY-MM-DD).

    Returns
    -------
    dict with keys: stability, ic, distribution, grade

    Note: financial factors (TTM, ROE, etc.) must already exist in the factor cache.
    """
    t0 = time.time()
    logger.info("Loading data for %s and %s...", date1, date2)

    c1 = _comp_load_commercial(date1)
    c2 = _comp_load_commercial(date2)
    o1 = _comp_load_own(date1)
    o2 = _comp_load_own(date2)

    o1 = o1.drop_duplicates("code").set_index("code")
    o2 = o2.drop_duplicates("code").set_index("code")
    c1 = c1.drop_duplicates("code").set_index("code")
    c2 = c2.drop_duplicates("code").set_index("code")

    common = sorted(set(o1.index) & set(o2.index) & set(c1.index) & set(c2.index))
    logger.info(
        "Common stocks across all 4 datasets: %d [%.0fs]", len(common), time.time() - t0
    )

    commercial_cols = [
        c for c in c1.columns if c not in ("instrument", "trade_date", "symbol", "code")
    ]
    own_cols_lower = {
        c.lower(): c for c in o1.columns if c not in ("date", "symbol", "code")
    }
    comm_cols_lower = {c.lower(): c for c in commercial_cols}
    common_factors = sorted(set(comm_cols_lower) & set(own_cols_lower))

    # 1. Cross-day stability
    stable = []
    for k in common_factors:
        cc, oc = comm_cols_lower[k], own_cols_lower[k]
        a = np.array(c1.loc[common].get(cc, np.nan), dtype=float)
        b = np.array(o1.loc[common].get(oc, np.nan), dtype=float)
        x = np.array(c2.loc[common].get(cc, np.nan), dtype=float)
        y = np.array(o2.loc[common].get(oc, np.nan), dtype=float)
        m = ~np.isnan(a) & ~np.isnan(b) & ~np.isnan(x) & ~np.isnan(y)
        if m.sum() < 5:
            continue
        r1 = float(np.corrcoef(a[m], b[m])[0, 1])
        r2 = float(np.corrcoef(x[m], y[m])[0, 1])
        rd = float(np.corrcoef(x[m] - a[m], y[m] - b[m])[0, 1])
        stable.append((k, r1, r2, rd, int(m.sum())))

    stable.sort(key=lambda x: -x[1])
    n_stable = sum(1 for s in stable if s[1] > 0.90 and s[2] > 0.90)
    stability_result = {
        "n_factors": len(stable),
        "n_stable": n_stable,
        "stable_pct": n_stable / max(len(stable), 1),
        "details": [
            {
                "factor": s[0],
                "d1_corr": s[1],
                "d2_corr": s[2],
                "delta_corr": s[3],
                "n": s[4],
            }
            for s in stable[:50]
        ],
    }

    # 2. IC verification
    fr = np.array(c2.loc[common, "future_return_1d"].values, dtype=float)
    ic_rows = []
    for k in common_factors:
        cc, oc = comm_cols_lower[k], own_cols_lower[k]
        a = np.array(c2.loc[common].get(cc, np.nan), dtype=float)
        b = np.array(o2.loc[common].get(oc, np.nan), dtype=float)
        ma = ~np.isnan(a) & ~np.isnan(fr)
        mb = ~np.isnan(b) & ~np.isnan(fr)
        icc = float(stats.spearmanr(a[ma], fr[ma])[0]) if ma.sum() >= 10 else np.nan
        ico = float(stats.spearmanr(b[mb], fr[mb])[0]) if mb.sum() >= 10 else np.nan
        if not np.isnan(icc) and not np.isnan(ico):
            ic_rows.append((k, icc, ico, abs(icc - ico), np.sign(icc) == np.sign(ico)))

    ic_rows.sort(key=lambda x: -x[3])
    n_sign_agree = sum(1 for r in ic_rows if r[4])
    ic_result = {
        "n_factors": len(ic_rows),
        "n_sign_agreement": n_sign_agree,
        "agreement_pct": n_sign_agree / max(len(ic_rows), 1),
        "details": [
            {
                "factor": r[0],
                "comm_ic": r[1],
                "own_ic": r[2],
                "delta": r[3],
                "same_sign": r[4],
            }
            for r in ic_rows[:30]
        ],
    }

    # 3. Distribution comparison
    dist_rows = []
    for k in common_factors:
        cc, oc = comm_cols_lower[k], own_cols_lower[k]
        a = np.array(c2.loc[common].get(cc, np.nan), dtype=float)
        b = np.array(o2.loc[common].get(oc, np.nan), dtype=float)
        m = ~np.isnan(a) & ~np.isnan(b)
        if m.sum() < 50:
            continue
        r = float(np.corrcoef(a[m], b[m])[0, 1])
        if r > 0.95:
            percentiles = {}
            for q in [10, 25, 50, 75, 90]:
                percentiles[f"p{q}"] = {
                    "comm": float(np.percentile(a[m], q)),
                    "own": float(np.percentile(b[m], q)),
                }
            dist_rows.append(
                {
                    "factor": k,
                    "correlation": r,
                    "n": int(m.sum()),
                    "percentiles": percentiles,
                }
            )

    dist_rows.sort(key=lambda x: -x["correlation"])
    dist_result = {"n_matched": len(dist_rows), "details": dist_rows[:30]}

    elapsed = time.time() - t0
    grade = (
        "A"
        if stability_result["stable_pct"] >= 0.90 and ic_result["agreement_pct"] >= 0.80
        else "B"
        if stability_result["stable_pct"] >= 0.80
        else "C"
    )

    return {
        "stability": stability_result,
        "ic": ic_result,
        "distribution": dist_result,
        "grade": grade,
        "elapsed": elapsed,
    }
