"""Factor cross-validation — compare own computed factors vs commercial (BigQuant) data.

Provides correlation analysis, match-rate grading, and detailed discrepancy reporting.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ANSI = {
    "GREEN": "\033[92m",
    "YELLOW": "\033[93m",
    "RED": "\033[91m",
    "CYAN": "\033[96m",
    "BOLD": "\033[1m",
    "GRAY": "\033[90m",
    "RESET": "\033[0m",
}

A_DIR = os.environ.get("ANALYSIS_COMPARE_A_DIR", "data_cache/factors/2026")
B_DIR = os.environ.get("ANALYSIS_COMPARE_B_DIR", "data_cache/ml_data/factors/2026")


def _color_corr(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return f"{ANSI['RED']}NaN{ANSI['RESET']}"
    absv = abs(val)
    if absv >= 0.95:
        return f"{ANSI['GREEN']}{val:+.4f}{ANSI['RESET']}"
    if absv >= 0.5:
        return f"{ANSI['YELLOW']}{val:+.4f}{ANSI['RESET']}"
    return f"{ANSI['RED']}{val:+.4f}{ANSI['RESET']}"


def _color_grade(grade):
    colors = {
        "A": ANSI["GREEN"],
        "B": ANSI["YELLOW"],
        "C": ANSI["YELLOW"],
        "D": ANSI["RED"],
    }
    return f"{colors.get(grade, '')}{grade}{ANSI['RESET']}"


def _normalize_ticker(s):
    s = str(s).strip().upper()
    s = s.replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
    return s


def _factor_signature(name):
    n = name.strip().lower().replace("_", "")
    m = re.match(r"^([a-z]+?)(\d*)$", n)
    if m:
        return m.group(1), m.group(2)
    return n, ""


def _clean_commercial(df: pd.DataFrame) -> pd.DataFrame:
    """Remove obviously bad data rows from commercial (BigQuant) data."""
    d = df.copy()
    bad = pd.Series(False, index=d.index)
    for c in d.columns:
        if c in ("date", "symbol", "instrument", "trade_date", "is_suspended", "is_st"):
            continue
        d[c] = pd.to_numeric(d[c], errors="coerce")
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


def _load_own(date_str: str) -> pd.DataFrame:
    path = os.path.join(A_DIR, date_str, "factors.parquet")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["_ticker"] = [_normalize_ticker(t) for t in df["symbol"]]
    factor_cols = [c for c in df.columns if c not in ("date", "symbol", "_ticker")]
    df = df.set_index("_ticker")[factor_cols]
    df = df[~df.index.duplicated(keep="first")]
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    return df


def _load_commercial(date_str: str, clean: bool = True) -> pd.DataFrame:
    ds = date_str.replace("-", "")
    path = os.path.join(B_DIR, f"factors_{ds}.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["_ticker"] = [_normalize_ticker(t) for t in df["instrument"]]
    drop = [
        "instrument",
        "trade_date",
        "is_suspended",
        "is_st",
        "risk_flag",
        "is_limit",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "_ticker",
    ]
    factor_cols = [c for c in df.columns if c not in drop]
    df = df.set_index("_ticker")[factor_cols]
    df = df[~df.index.duplicated(keep="first")]
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    if clean:
        df = _clean_commercial(df)
    return df


def _discover_common_dates() -> list[str]:
    dates_a = set(os.listdir(A_DIR))
    dates_b = set()
    for f in os.listdir(B_DIR):
        m = re.search(r"(\d{8})", f)
        if m:
            dt = datetime.strptime(m.group(1), "%Y%m%d").strftime("%Y-%m-%d")
            dates_b.add(dt)
    return sorted(dates_a & dates_b)


def _build_mapping_pairs():
    """Build A↔B factor name mapping pairs from factor_mapping.py + known aliases."""
    try:
        from analysis_factors.factor_mapping import ALL_MAPPINGS
    except ImportError:
        logger.warning(
            "analysis_factors.factor_mapping not available, using direct matching only"
        )
        return []

    commercial_alias_map = {
        "vol5": "vol_5",
        "vol10": "vol_10",
        "vol20": "vol_20",
        "vol60": "vol_60",
        "vol120": "vol_120",
        "vol240": "vol_240",
        "davol5": "davol_5",
        "davol10": "davol_10",
        "davol20": "davol_20",
        "vroc6": "vroc_6",
        "vroc12": "vroc_12",
        "vstd10": "vstd_10",
        "vstd20": "vstd_20",
        "vema5": "vema_5",
        "vema10": "vema_10",
        "vema12": "vema_12",
        "vema26": "vema_26",
        "vma5": "vema_5",
        "vma10": "vema_10",
        "vma12": "vema_12",
        "vma26": "vema_26",
        "tvma6": "tvma_6",
        "tvma20": "tvma_20",
        "tvstd6": "tvstd_6",
        "tvstd20": "tvstd_20",
        "trix5": "trix_5",
        "trix10": "trix_10",
        "variance20": "variance_20",
        "variance60": "variance_60",
        "variance120": "variance_120",
        "skewness20": "skewness_20",
        "skewness60": "skewness_60",
        "skewness120": "skewness_120",
        "kurtosis20": "kurtosis_20",
        "kurtosis60": "kurtosis_60",
        "kurtosis120": "kurtosis_120",
        "bias5": "bias_5",
        "bias10": "bias_10",
        "bias20": "bias_20",
        "bias60": "bias_60",
        "roc6": "roc_6",
        "roc12": "roc_12",
        "roc20": "roc_20",
        "roc60": "roc_60",
        "roc120": "roc_120",
        "cci10": "cci_10",
        "cci15": "cci_15",
        "cci20": "cci_20",
        "cci88": "cci_88",
        "atr6": "atr_6",
        "atr14": "atr_14",
        "emac10": "emac_10",
        "emac12": "emac_12",
        "emac20": "emac_20",
        "emac26": "emac_26",
        "emac60": "emac_60",
        "emac120": "emac_120",
        "ema5": "emac_5",
        "mac5": "ma_5",
        "mac10": "ma_10",
        "mac20": "ma_20",
        "mac60": "ma_60",
        "mac120": "ma_120",
        "rank1m": "rank_1m",
        "price1m": "price_1m",
        "price3m": "price_3m",
        "price1y": "price_1y",
        "volume1m": "volume_1m",
        "arron_up_25": "aroon_up_25",
        "arron_down_25": "aroon_down_25",
    }

    pairs = []
    for m in ALL_MAPPINGS:
        if m.match_type == "our_only":
            continue
        comm = m.comm_name.lower().strip()
        our = m.our_name.lower().strip() if m.our_name else None
        if our:
            pairs.append(
                ("mapping_our", our, comm, m.match_type, m.category, m.note or "")
            )
        if comm in commercial_alias_map:
            alias = commercial_alias_map[comm]
            pairs.append(
                (
                    "mapping_alias",
                    alias,
                    comm,
                    m.match_type,
                    m.category,
                    f"{m.note or ''} (via alias {comm})",
                )
            )
    return pairs


def _analyze_date(date_str: str, verbose: bool = True) -> tuple:
    """Compare own vs commercial factor data for a single date.

    Returns (results_list, summary_dict).
    """
    df_a = _load_own(date_str)
    df_b = _load_commercial(date_str)

    common = sorted(set(df_a.index) & set(df_b.index))
    if not common:
        return [], {
            "n_matched": 0,
            "n_good": 0,
            "n_bad": 0,
            "n_nan": 0,
            "n_a_factors": df_a.shape[1],
            "n_b_factors": df_b.shape[1],
            "n_common_stocks": 0,
            "grade": "D",
        }

    cols_a, cols_b = set(df_a.columns), set(df_b.columns)
    matched, used_a, used_b = [], set(), set()
    mapping_pairs = _build_mapping_pairs()

    def _register(ca, cb, mtype):
        if ca in used_a or cb in used_b:
            return False
        matched.append((ca, cb, mtype))
        used_a.add(ca)
        used_b.add(cb)
        return True

    for ca in sorted(cols_a):
        if ca in cols_b:
            _register(ca, ca, "exact")

    for _, a_name, b_name, mtype, _, _ in sorted(
        mapping_pairs, key=lambda x: x[3] == "exact", reverse=True
    ):
        if a_name in cols_a and b_name in cols_b:
            _register(a_name, b_name, f"map_{mtype}")

    for ca in sorted(cols_a):
        if ca not in used_a and ca.startswith("talib_"):
            stripped = ca[6:]
            if stripped in cols_b and stripped not in used_b:
                _register(ca, stripped, "talib_stripped")
            else:
                ss = _factor_signature(stripped)
                for cb in sorted(cols_b):
                    if cb not in used_b and ss == _factor_signature(cb):
                        _register(ca, cb, "talib_sig")
                        break

    A_TO_B_DIRECT = {
        "pe_ratio": "earnings_to_price_ratio",
        "pb_ratio": "book_to_price_ratio",
        "ps_ratio": "sales_to_price_ratio",
        "pcf_ratio": "cash_flow_to_price_ratio",
    }
    for ca in sorted(cols_a):
        if ca not in used_a and ca in A_TO_B_DIRECT:
            cb = A_TO_B_DIRECT[ca]
            if cb in cols_b and cb not in used_b:
                _register(ca, cb, "direct_alias")

    sig_a = [(ca, _factor_signature(ca)) for ca in sorted(cols_a) if ca not in used_a]
    sig_b_dict = {}
    for cb, sb in [
        (_factor_signature(cb)) for cb in sorted(cols_b) if cb not in used_b
    ]:
        sig_b_dict.setdefault(sb, []).append(cb)

    results = []
    for ca, cb, mtype in matched:
        sa = pd.to_numeric(df_a.loc[common, ca], errors="coerce")
        sb = pd.to_numeric(df_b.loc[common, cb], errors="coerce")
        mask = sa.notna() & sb.notna()
        n_pair = mask.sum()
        if n_pair >= 10:
            corr = sa[mask].corr(sb[mask])
            spearman = sa[mask].rank().corr(sb[mask].rank())
            abs_diff = (sa - sb).abs()[mask].mean()
            rel_diff = ((sa - sb).abs() / (sb.abs() + 1e-12))[mask].mean()
            exact = (np.abs(sa[mask] - sb[mask]) < 1e-8).mean()
        else:
            corr = spearman = abs_diff = rel_diff = exact = np.nan
        results.append(
            {
                "date": date_str,
                "col_a": ca,
                "col_b": cb,
                "match_type": mtype,
                "nan_rate_a": sa.isna().mean(),
                "nan_rate_b": sb.isna().mean(),
                "n_pairs": n_pair,
                "correlation": corr,
                "spearman": spearman,
                "abs_diff_mean": abs_diff,
                "rel_diff_mean": rel_diff,
                "exact_pct": exact,
            }
        )

    n_matched = len(matched)
    good = [
        r
        for r in results
        if r["correlation"] is not None
        and not np.isnan(r["correlation"])
        and abs(r["correlation"]) >= 0.95
    ]
    bad = [
        r
        for r in results
        if r["correlation"] is not None
        and not np.isnan(r["correlation"])
        and abs(r["correlation"]) < 0.95
    ]
    nan_corr = [
        r for r in results if r["correlation"] is None or np.isnan(r["correlation"])
    ]

    grade = (
        "A"
        if n_matched > 0 and len(good) / n_matched >= 0.95
        else "B"
        if n_matched > 0 and len(good) / n_matched >= 0.80
        else "C"
        if n_matched > 0 and len(good) / n_matched >= 0.60
        else "D"
    )

    summary = {
        "n_matched": n_matched,
        "n_good": len(good),
        "n_bad": len(bad),
        "n_nan": len(nan_corr),
        "n_a_factors": df_a.shape[1],
        "n_b_factors": df_b.shape[1],
        "n_common_stocks": len(common),
        "grade": grade,
    }

    if verbose:
        print(f"\n  {ANSI['BOLD']}{ANSI['CYAN']}=== {date_str} ==={ANSI['RESET']}")
        print(f"  A: {df_a.shape[0]} stocks x {df_a.shape[1]} factors")
        print(f"  B: {df_b.shape[0]} stocks x {df_b.shape[1]} factors")
        print(f"  Common stocks: {len(common)}, Matched factors: {n_matched}")
        print(f"  Grade: {_color_grade(grade)}")
        for r in bad[:10]:
            print(
                f"    LOW CORR: {r['col_a']:35s} <-> {r['col_b']:35s}  corr={_color_corr(r['correlation'])}"
            )

    return results, summary


def run_factor_comparison(
    dates: list[str] | None = None,
    output_path: str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compare own-computed factors against commercial (BigQuant) baseline.

    Parameters
    ----------
    dates : list of str, optional
        Specific dates to compare (YYYY-MM-DD). Defaults to first, middle, last.
    output_path : str, optional
        CSV output path for detailed results.
    verbose : bool
        Print detailed per-date analysis.

    Returns
    -------
    DataFrame with per-factor correlation results.
    """
    common_dates = _discover_common_dates()
    if not common_dates:
        logger.error("No common dates found between A and B")
        return pd.DataFrame()

    if dates is None:
        dates = [
            common_dates[0],
            common_dates[len(common_dates) // 2],
            common_dates[-1],
        ]
    else:
        invalid = [d for d in dates if d not in common_dates]
        if invalid:
            logger.error("Dates not found: %s", invalid)
            return pd.DataFrame()

    if output_path is None:
        cache_dir = Path("data_cache") / "temp" / "compare"
        cache_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(
            cache_dir / f"compare_report_{datetime.now().strftime('%Y-%m-%d')}.csv"
        )

    all_results = []
    grade_summary = []
    for date_str in dates:
        results, summary = _analyze_date(date_str, verbose=verbose)
        all_results.extend(results)
        grade_summary.append({"date": date_str, **summary})

    if all_results:
        df = pd.DataFrame(all_results)
        df["status"] = df["correlation"].apply(
            lambda c: "PASS"
            if (
                c is not None
                and not (isinstance(c, float) and np.isnan(c))
                and abs(c) >= 0.95
            )
            else "FAIL"
            if (c is not None and not np.isnan(c))
            else "NaN"
        )
        df = df.sort_values(
            ["date", "correlation"],
            key=lambda c: abs(c) if c.name == "correlation" else c,
            ascending=[True, True],
            na_position="last",
        )
        cols = [
            "date",
            "col_a",
            "col_b",
            "match_type",
            "nan_rate_a",
            "nan_rate_b",
            "n_pairs",
            "correlation",
            "abs_diff_mean",
            "rel_diff_mean",
            "exact_pct",
            "status",
        ]
        df[cols].to_csv(output_path, index=False, float_format="%.6f")
        logger.info(
            "Report saved to %s (%d rows, %d dates)", output_path, len(df), len(dates)
        )

    if verbose and grade_summary:
        print(f"\n  {ANSI['BOLD']}{ANSI['CYAN']}--- DATE GRADES ---{ANSI['RESET']}")
        for gs in grade_summary:
            pct = gs["n_good"] / max(gs["n_matched"], 1)
            print(
                f"  {gs['date']}  Grade: {_color_grade(gs['grade'])}  "
                f"Good: {gs['n_good']}/{gs['n_matched']} ({pct:.1%})  "
                f"Bad: {gs['n_bad']}  NaN: {gs['n_nan']}  "
                f"A-factors: {gs['n_a_factors']}  B-factors: {gs['n_b_factors']}  "
                f"Stocks: {gs['n_common_stocks']}"
            )

    return pd.DataFrame(all_results) if all_results else pd.DataFrame()
