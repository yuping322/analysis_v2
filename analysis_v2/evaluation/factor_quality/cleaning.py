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


def _load_own_raw(date_str: str) -> pd.DataFrame:
    """加载自研因子 parquet，返回基础 DataFrame (未设 index)。"""
    fp = FACTOR_CACHE_DIR / date_str[:4] / date_str / "factors.parquet"
    df = pd.read_parquet(fp)
    df = df.drop_duplicates(subset="symbol", keep="first")
    df["symbol"] = df["symbol"].str.strip()
    return df


def _load_commercial_raw(date_str: str) -> pd.DataFrame:
    """加载商业因子 CSV，返回带 symbol 列的基础 DataFrame (未设 index)。"""
    ds = date_str.replace("-", "")
    fp = CACHE_DIR / "ml_data" / "factors" / date_str[:4] / f"factors_{ds}.csv"
    df = pd.read_csv(fp)
    df["symbol"] = (
        df["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    )
    df = df.drop_duplicates(subset="symbol", keep="first")
    return df


def _clean_own_factors(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if c in ("symbol", "date", "instrument", "trade_date"):
            continue
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].replace([np.inf, -np.inf], np.nan)
    return d


def _clean_commercial_factors(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if c in ("symbol", "date", "instrument", "trade_date"):
            continue
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].replace([np.inf, -np.inf], np.nan)

    bad = pd.Series(False, index=d.index)
    if "operating_cost_ttm" in d.columns and "operating_revenue_ttm" in d.columns:
        bad |= (
            (d["operating_cost_ttm"] == 0)
            & d["operating_revenue_ttm"].notna()
            & (d["operating_revenue_ttm"] > 0)
        )
    if "net_profit_ttm" in d.columns and "operating_revenue_ttm" in d.columns:
        bad |= (
            d["net_profit_ttm"].notna()
            & d["operating_revenue_ttm"].notna()
            & (d["net_profit_ttm"] > d["operating_revenue_ttm"] * 2)
        )
    for c in [c for c in d.columns if "growth_rate" in c.lower()]:
        bad |= pd.to_numeric(d[c], errors="coerce").abs() > 100
    if "gross_profit_ttm" in d.columns and "operating_revenue_ttm" in d.columns:
        bad |= (
            (d["gross_profit_ttm"] == 0)
            & d["operating_revenue_ttm"].notna()
            & (d["operating_revenue_ttm"] > 0)
        )
    if bad.any():
        logger.info("Filtered %d bad commercial rows", bad.sum())
        d = d[~bad]
    return d


def run_factor_cleaning_verification(
    date: str = "2026-04-29", clean: bool = True
) -> dict:
    """Verify factor quality by comparing own-computed vs commercial data.

    Applies data cleaning to both sides, computes Pearson/Spearman correlation
    per factor, and groups results by category (TTM, growth, ratio, other).

    Parameters
    ----------
    date : str
        Date to verify (YYYY-MM-DD).
    clean : bool
        Apply commercial data cleaning.

    Returns
    -------
    dict with per-factor correlation results grouped by category.
    """
    own = _clean_own_factors(_load_own_raw(date).set_index("symbol").sort_index())
    comm_raw = _load_commercial_raw(date).set_index("symbol").sort_index()
    comm = _clean_commercial_factors(comm_raw) if clean else comm_raw

    common = own.index.intersection(comm.index)
    own = own.loc[common]
    comm = comm.loc[common]

    factor_cols = sorted(
        set(own.columns)
        & set(comm.columns)
        - {
            "symbol",
            "date",
            "instrument",
            "trade_date",
            "is_suspended",
            "is_st",
            "risk_flag",
            "is_limit",
        }
    )

    ttm_cols = [c for c in factor_cols if "_ttm" in c.lower()]
    growth_cols = [
        c for c in factor_cols if "growth" in c.lower() or "_yoy" in c.lower()
    ]
    ratio_cols = [
        c
        for c in factor_cols
        if any(k in c.lower() for k in ["_ratio", "_margin", "_per_share"])
        or c in ("eps_ttm",)
    ]
    other_cols = [
        c
        for c in factor_cols
        if c not in ttm_cols and c not in growth_cols and c not in ratio_cols
    ]

    def _compute_group(cols, group_name: str) -> list[dict]:
        results = []
        for col in sorted(cols):
            a = pd.to_numeric(own[col], errors="coerce")
            b = pd.to_numeric(comm[col], errors="coerce")
            m = a.notna() & b.notna()
            n = int(m.sum())
            if n < 5:
                continue
            pearson = float(a[m].corr(b[m]))
            spearman = float(a[m].rank().corr(b[m].rank()))
            status = (
                "PASS"
                if pearson > 0.99
                else "WARN"
                if pearson > 0.90
                else "FAIL"
                if pearson > 0.5
                else "BAD"
            )
            results.append(
                {
                    "factor": col,
                    "n": n,
                    "pearson": round(pearson, 4),
                    "spearman": round(spearman, 4),
                    "status": status,
                }
            )
        return results

    groups = {
        "ttm": _compute_group(ttm_cols, "TTM"),
        "growth": _compute_group(growth_cols, "Growth"),
        "ratio": _compute_group(ratio_cols, "Ratio"),
        "other": _compute_group(other_cols[:30], "Other"),
    }

    all_results = []
    for g in groups.values():
        all_results.extend(g)

    result = {
        "date": date,
        "cleaning_applied": clean,
        "n_common_stocks": len(common),
        "n_factors": len(factor_cols),
        "groups": groups,
        "summary": {
            "n_pass": sum(1 for r in all_results if r["status"] == "PASS"),
            "n_warn": sum(1 for r in all_results if r["status"] == "WARN"),
            "n_fail": sum(1 for r in all_results if r["status"] == "FAIL"),
            "n_bad": sum(1 for r in all_results if r["status"] == "BAD"),
        },
    }

    logger.info(
        "Factor cleaning verification for %s: %d factors, %d PASS / %d FAIL",
        date,
        len(all_results),
        result["summary"]["n_pass"],
        result["summary"]["n_fail"],
    )
    return result


