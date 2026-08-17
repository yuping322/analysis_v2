"""因子聚类选股工具：通过因子值将股票聚类为隐含概念板块。

支持多日均值、可选PCA降维、可配置板块命名模式、股票池过滤。

Usage:
    uv run python -m analysis_v2.cli_commands.factor.stock_cluster [options]
    analysis-v2 factor cluster [options]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.console import err, out
from analysis_v2.data.stock_pools import get_stock_pool

logger = logging.getLogger(__name__)

# ═══ Paths ═══════════════════════════════════════════════════
_DATA_CACHE = Path(__file__).resolve().parents[3] / "data_cache"
FACTORS_ALL_DIR = _DATA_CACHE / "ml_data" / "factors_all"
OUTPUT_DIR = TEMP_EVALUATION_DIR / "stock_clusters"
PATTERNS_FILE = Path(__file__).parent / "cluster_patterns.json"

# ═══ Constants ═══════════════════════════════════════════════
DEFAULT_WINDOW = 20
MIN_STOCKS = 10

META_COLS: frozenset[str] = frozenset(
    {
        "instrument",
        "trade_date",
        "close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "is_suspended",
        "is_st",
        "risk_flag",
        "is_limit",
        "future_return_1d",
        "price_no_fq",
    }
)

FAMILY_REGEX: dict[str, list[str]] = {
    "momentum": [
        r"^ROC",
        r"^PLRC",
        r"^Rank",
        r"^Price\d",
        r"^Price[123][MY]",
        r"^fifty_two",
        r"^MAC\d",
        r"^EMAC\d",
        r"^EMA\d",
        r"^boll",
        r"momentum",
        r"relative_strength",
        r"^TRIX",
        r"^MAWVAD",
        r"^bull_power",
        r"^bear_power",
        r"^CCI",
        r"^BBIC",
        r"^arron",
        r"^MASS",
        r"^BIAS\d",
    ],
    "value": [
        r"book_to_price",
        r"earnings_to_price",
        r"to_price_ratio",
        r"^earnings_yield",
        r"predicted_earnings",
        r"cash_earnings",
        r"cfo_to_ev",
        r"sales_to_price",
        r"cash_flow_to_price",
    ],
    "growth": [
        r"growth",
        r"DEGM",
        r"^SGI$",
    ],
    "quality": [
        r"^roe",
        r"^roa",
        r"^ROA",
        r"^roic",
        r"^rnoa",
        r"profit_margin",
        r"profit_ratio",
        r"profit_to",
        r"turnover_rate",
        r"turnover_days",
        r"^asset_turnover",
        r"^operating_profit_",
        r"^gross_income",
        r"^net_profit_",
        r"^gross_profit",
        r"^GMI$",
        r"^DSRI$",
        r"^LVGI$",
        r"^ACCA$",
    ],
    "leverage": [
        r"leverage",
        r"debt_to",
        r"long_debt",
        r"equity_to_asset",
        r"equity_to_fixed",
        r"current_ratio",
        r"quick_ratio",
        r"^fixed_asset_ratio",
        r"non_current_asset",
        r"intangible_asset",
        r"^MLEV$",
    ],
    "size": [
        r"market_cap",
        r"^size$",
        r"natural_log_of_market",
        r"non_linear_size",
        r"cube_of_size",
    ],
    "volatility": [
        r"^beta$",
        r"^raw_beta$",
        r"historical_sigma",
        r"residual_volatility",
        r"^Variance\d",
        r"^Skewness\d",
        r"^Kurtosis\d",
        r"^ATR\d",
        r"^cumulative_range",
        r"daily_standard_deviation",
        r"^DAVOL\d",
    ],
    "volume": [
        r"^VOL\d",
        r"^VEMA\d",
        r"^VDEA$",
        r"^VDIFF$",
        r"^VMACD$",
        r"^VSTD\d",
        r"^TVMA\d",
        r"^TVSTD\d",
        r"^VR$",
        r"^VROC\d",
        r"^VOSC$",
        r"^WVAD",
        r"^MAWVAD",
        r"^MFI\d",
        r"^money_flow",
        r"^single_day_VPT",
        r"^Volume",
    ],
    "liquidity": [
        r"^liquidity$",
        r"share_turnover",
    ],
    "per_share": [
        r"per_share",
        r"^eps_",
    ],
    "cash_flow": [
        r"net_operate_cash_flow",
        r"net_operating_cash_flow",
        r"cashflow_per_share",
        r"cash_rate_of_sales",
        r"goods_service_cash_to_operating",
    ],
}


class ClusterInfo(TypedDict):
    """聚类板块信息"""

    name: str
    description: str
    n_stocks: int
    top_factors_high: list[str]
    top_factors_low: list[str]
    stock_codes: list[str]


# ═══ Date Helpers ═══════════════════════════════════════════


def _get_latest_factor_date() -> str:
    files = [
        f for f in FACTORS_ALL_DIR.glob("**/factors_*.csv") if "temp" not in f.parts
    ]
    if not files:
        msg = f"No factor files found in {FACTORS_ALL_DIR}"
        raise FileNotFoundError(msg)
    latest = sorted(files)[-1]
    date_str = latest.stem.split("_", 1)[1]
    if not date_str.isdigit():
        msg = f"Invalid factor date format: {date_str} (from {latest})"
        raise ValueError(msg)
    return date_str


def _resolve_dates(
    start_date: str | None = None,
    end_date: str | None = None,
    date: str | None = None,
    window: int = DEFAULT_WINDOW,
) -> tuple[str, str]:
    """Resolve start/end dates from various input forms.

    Priority: (start_date, end_date) > date > latest available.
    """
    if start_date and end_date:
        return start_date, end_date

    if end_date is None:
        end_date = date or _get_latest_factor_date()

    end_date = end_date.replace("-", "")
    end_dt = pd.Timestamp(end_date)

    if start_date is None:
        start_dt = end_dt - pd.offsets.BDay(max(0, window - 1))
        start_date = start_dt.strftime("%Y-%m-%d")

    return start_date, end_dt.strftime("%Y-%m-%d")


# ═══ Data Loading ═══════════════════════════════════════════


def load_factor_panel(
    start_date: str,
    end_date: str,
    pool_name: str | None = None,
) -> pd.DataFrame:
    """Load factors over date range, compute per-stock mean.

    Args:
        start_date: YYYY-MM-DD
        end_date: YYYY-MM-DD
        pool_name: Optional stock pool name (e.g. HS300)

    Returns:
        DataFrame with instrument column and factor columns (one row per stock).
    """
    dates = pd.bdate_range(start_date, end_date).strftime("%Y-%m-%d").tolist()

    pool_symbols: set[str] | None = None
    if pool_name:
        raw = set(get_stock_pool(pool_name, end_date))
        # Normalize .SH/.SZ → .XSHG/.XSHE to match CSV format
        _suffix_map = {"SH": "XSHG", "SZ": "XSHE"}
        pool_symbols = set()
        for s in raw:
            code, _, suffix = s.partition(".")
            if suffix in _suffix_map:
                pool_symbols.add(f"{code}.{_suffix_map[suffix]}")
            else:
                pool_symbols.add(s)
        logger.info("Stock pool %s: %d symbols", pool_name, len(pool_symbols))

    dfs: list[pd.DataFrame] = []
    loaded = 0
    for d in dates:
        date_str = d.replace("-", "")
        year = date_str[:4]

        csv_path = FACTORS_ALL_DIR / f"factors_{date_str}.csv"
        if not csv_path.exists():
            csv_path = FACTORS_ALL_DIR / year / f"factors_{date_str}.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        if pool_symbols:
            df = df[df["instrument"].isin(pool_symbols)]
        if not df.empty:
            dfs.append(df)
            loaded += 1

    if not dfs:
        msg = f"No factor data found from {start_date} to {end_date}"
        raise ValueError(msg)

    combined = pd.concat(dfs, ignore_index=True)

    numeric_cols = [
        c
        for c in combined.columns
        if combined[c].dtype in ("float64", "int64", "float32")
    ]
    factor_cols = [c for c in numeric_cols if c not in META_COLS]
    agg = combined.groupby("instrument")[factor_cols].mean().reset_index()

    logger.info(
        "Loaded %d stocks x %d factors (%d trading days)",
        len(agg),
        len(factor_cols),
        loaded,
    )
    return agg


# ═══ Factor Selection ═══════════════════════════════════════


def _build_family_predicates(family: str) -> list[re.Pattern]:
    """Build compiled regex predicates for a factor family name."""
    raw = FAMILY_REGEX.get(family.lower())
    if not raw:
        known = ", ".join(FAMILY_REGEX)
        msg = f"Unknown factor family '{family}'. Known: {known}"
        raise ValueError(msg)
    return [re.compile(p) for p in raw]


def select_factor_columns(
    df: pd.DataFrame,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    family: str | None = None,
) -> list[str]:
    """Select factor columns based on include/exclude/family filters.

    Default: all numeric columns except metadata.
    """
    candidates = [
        c
        for c in df.columns
        if c not in META_COLS
        and c != "cluster"
        and df[c].dtype in ("float64", "int64", "float32")
    ]

    if include:
        inc_set = set(include)
        candidates = [c for c in candidates if c in inc_set]

    if exclude:
        exc_set = set(exclude)
        candidates = [c for c in candidates if c not in exc_set]

    if family:
        predicates = _build_family_predicates(family)
        candidates = [c for c in candidates if any(p.search(c) for p in predicates)]

    return candidates


# ═══ Clustering ═════════════════════════════════════════════


def _maybe_pca(
    x: np.ndarray,
    use_pca: bool = False,
    variance_ratio: float = 0.95,
) -> tuple[np.ndarray, dict | None]:
    """Optional PCA dimensionality reduction."""
    if not use_pca or x.shape[1] <= 2:
        return x, None

    pca = PCA(n_components=variance_ratio)
    x_pca = pca.fit_transform(x)

    info = {
        "n_components": x_pca.shape[1],
        "explained_variance_ratio": [
            round(v, 6) for v in pca.explained_variance_ratio_
        ],
        "cumulative_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
        "original_dimension": x.shape[1],
    }
    logger.info(
        "PCA: %d -> %d dims (%.1f%% variance preserved)",
        x.shape[1],
        x_pca.shape[1],
        info["cumulative_variance"] * 100,
    )
    return x_pca, info


def _filter_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    max_factor_nan: float = 0.5,
) -> list[str]:
    """Drop factors with NaN ratio > max_factor_nan, return filtered list."""
    if max_factor_nan >= 1.0:
        return factor_cols

    nan_ratio = df[factor_cols].isna().mean()
    bad = nan_ratio[nan_ratio > max_factor_nan]
    if len(bad) > 0:
        logger.info(
            "Dropping %d factors with NaN > %.0f%%: %s",
            len(bad),
            max_factor_nan * 100,
            ", ".join(f"{k}({v:.0%})" for k, v in bad.items()),
        )
    return [c for c in factor_cols if c not in bad]


def _cluster_stocks(
    df: pd.DataFrame,
    factor_cols: list[str],
    n_clusters: int = 8,
    use_pca: bool = False,
    pca_variance_ratio: float = 0.95,
    max_factor_nan: float = 0.5,
) -> tuple[pd.DataFrame, dict | None]:
    """Run KMeans clustering on factor data.

    Steps:
        1. Drop factors with NaN ratio > max_factor_nan
        2. Drop rows with any remaining NaN
        3. Standardize → optionally PCA → KMeans

    Returns:
        (DataFrame with 'instrument' and 'cluster' columns, pca_info dict or None)
    """
    clean_cols = _filter_factors(df, factor_cols, max_factor_nan=max_factor_nan)
    if len(clean_cols) < 5:
        logger.warning(
            "Only %d factors after NaN filtering (< 5), results may be unstable",
            len(clean_cols),
        )
    logger.info(
        "Using %d factors (of %d) after NaN filtering",
        len(clean_cols),
        len(factor_cols),
    )

    data = df[["instrument", *clean_cols]].copy()

    # Impute remaining NaN with per-factor median (after bad factors already removed)
    nan_before = data[clean_cols].isna().sum().sum()
    if nan_before > 0:
        medians = data[clean_cols].median()
        data[clean_cols] = data[clean_cols].fillna(medians)
        logger.info("Imputed %d NaN values with per-factor median", nan_before)

    n_remaining = len(data)
    if n_remaining < n_clusters:
        msg = (
            f"Not enough stocks ({n_remaining}) for {n_clusters} clusters "
            f"(total stocks: {len(df)})"
        )
        raise ValueError(msg)

    logger.info("Clustering %d stocks with %d factors", n_remaining, len(clean_cols))

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(data[clean_cols])

    x_reduced, pca_info = _maybe_pca(
        x_scaled, use_pca=use_pca, variance_ratio=pca_variance_ratio
    )

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(x_reduced)

    data["cluster"] = clusters
    sizes = [int((clusters == i).sum()) for i in range(n_clusters)]
    logger.info("Cluster sizes: %s", sizes)

    return data, pca_info


# ═══ Naming ═════════════════════════════════════════════════


def load_patterns(file_path: str | Path | None = None) -> dict:
    """Load cluster naming patterns from JSON file."""
    path = Path(file_path) if file_path else PATTERNS_FILE
    if not path.exists():
        logger.warning("Patterns file not found: %s, auto-naming only", path)
        return {}

    data = json.loads(path.read_text(encoding="utf-8"))

    patterns = data.get("patterns", {})
    logger.info("Loaded %d naming patterns from %s", len(patterns), path)
    return patterns


def _try_match_name(
    means: pd.Series,
    global_means: pd.Series,
    name: str,
    cfg: dict,
) -> str | None:
    """Try to match a named pattern. Returns the formatted name or None."""
    factors = cfg.get("factors", [])
    direction = cfg.get("direction", "high")
    min_match = cfg.get("min_match", 1)
    threshold = cfg.get("threshold", 1.3 if direction == "high" else 0.8)

    score = 0
    for f in factors:
        if f not in means or f not in global_means:
            continue
        g = global_means[f]
        if g == 0:
            continue
        ratio_value = means[f] / g
        if direction == "high" and ratio_value > threshold:
            score += 1
        elif direction == "low" and ratio_value < threshold:
            score += 1

    if score >= min_match:
        return name
    return None


def _auto_name(
    means: pd.Series,
    global_means: pd.Series,
    cluster_size: int,
) -> str:
    """Auto-name a cluster from its distinguishing factors."""
    candidates = [f for f in means.index if f in global_means and global_means[f] != 0]
    if not candidates:
        return f"板块{cluster_size}只"

    ratios = {f: means[f] / global_means[f] for f in candidates}
    sorted_f = sorted(ratios, key=lambda f: abs(ratios[f] - 1.0), reverse=True)

    tags: list[str] = []
    for f in sorted_f[:3]:
        r = ratios[f]
        if r > 1.15:
            tags.append(f"高{f}")
        elif r < 0.87:
            tags.append(f"低{f}")

    if tags:
        return f"{'_'.join(tags)}({cluster_size}只)"
    return f"板块{cluster_size}只"


def _name_cluster(
    means: pd.Series,
    global_means: pd.Series,
    patterns: dict,
    cluster_size: int,
    no_auto_name: bool = False,
) -> str:
    """Name a cluster by matching patterns or auto-naming from distinguishing factors."""
    for pattern_name, cfg in patterns.items():
        matched = _try_match_name(means, global_means, pattern_name, cfg)
        if matched is not None:
            return f"{matched}({cluster_size}只)"

    if no_auto_name:
        return f"板块{cluster_size}只"

    return _auto_name(means, global_means, cluster_size)


def _analyze_cluster(
    df: pd.DataFrame,
    cluster_id: int,
    patterns: dict,
    no_auto_name: bool = False,
) -> ClusterInfo:
    """Analyze a single cluster."""
    stocks = df[df["cluster"] == cluster_id].copy()
    n = len(stocks)

    factor_cols = [c for c in df.columns if c not in ("instrument", "cluster")]
    means = stocks[factor_cols].mean()
    global_means = df[factor_cols].mean()

    high_factors: list[str] = []
    low_factors: list[str] = []
    for f in factor_cols:
        if f not in global_means or global_means[f] == 0:
            continue
        ratio_value = means[f] / global_means[f]
        if ratio_value > 1.2:
            high_factors.append(f"{f}({ratio_value:.2f}x)")
        elif ratio_value < 0.8:
            low_factors.append(f"{f}({ratio_value:.2f}x)")

    name = _name_cluster(means, global_means, patterns, n, no_auto_name=no_auto_name)

    return ClusterInfo(
        name=name,
        description=f"{n}只股票",
        n_stocks=n,
        top_factors_high=high_factors[:5],
        top_factors_low=low_factors[:5],
        stock_codes=stocks["instrument"].tolist(),
    )


# ═══ Output ═════════════════════════════════════════════════


def _save_results(
    clusters_info: list[ClusterInfo],
    output_dir: Path,
    start_date: str,
    end_date: str,
    factor_cols: list[str],
    pca_info: dict | None,
) -> Path:
    """Save all clustering results as flat files (no per-date subdirectory)."""
    sd = start_date.replace("-", "")
    ed = end_date.replace("-", "")
    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON summary
    result_file = output_dir / f"clusters_summary_{sd}_{ed}.json"
    result_file.write_text(
        json.dumps(clusters_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved summary to %s", result_file)

    # Per-cluster CSV (flat file: {name}_{n}_{start}_{end}.csv)
    for i, info in enumerate(clusters_info):
        safe_name = (
            info["name"]
            .replace("(", "_")
            .replace(")", "")
            .replace("/", "_")
            .replace(".", "_")
        )
        csv_file = output_dir / f"cluster_{safe_name}_{sd}_{ed}.csv"
        pd.DataFrame({"instrument": info["stock_codes"]}).to_csv(csv_file, index=False)

    # Factor profiles
    profiles = []
    for i, info in enumerate(clusters_info):
        row: dict = {"cluster": i, "name": info["name"], "n_stocks": info["n_stocks"]}
        for j, h in enumerate(info["top_factors_high"]):
            row[f"high_{j}"] = h
        for j, lv in enumerate(info["top_factors_low"]):
            row[f"low_{j}"] = lv
        profiles.append(row)
    pd.DataFrame(profiles).to_csv(
        output_dir / f"factor_profiles_{sd}_{ed}.csv", index=False
    )

    if pca_info:
        (output_dir / f"pca_info_{sd}_{ed}.json").write_text(
            json.dumps(pca_info, indent=2)
        )

    (output_dir / f"factor_columns_{sd}_{ed}.json").write_text(
        json.dumps(factor_cols, indent=2)
    )

    logger.info("All results saved to %s", output_dir)
    return output_dir


def print_clusters(clusters: list[ClusterInfo]) -> None:
    """Pretty-print cluster results to console."""
    out("\n" + "=" * 80)
    out("因子聚类选股板块")
    out("=" * 80)
    for i, c in enumerate(clusters):
        out(f"\n{i + 1}. {c['name']}")
        out(f"   股票数: {c['n_stocks']}")
        if c["top_factors_high"]:
            out(f"   特征高: {', '.join(c['top_factors_high'][:3])}")
        if c["top_factors_low"]:
            out(f"   特征低: {', '.join(c['top_factors_low'][:3])}")
        out(f"   示例股票: {', '.join(c['stock_codes'][:5])}")


# ═══ Main Pipeline ══════════════════════════════════════════


def run_clustering(
    n_clusters: int = 8,
    start_date: str | None = None,
    end_date: str | None = None,
    date: str | None = None,
    window: int = DEFAULT_WINDOW,
    pool_name: str | None = None,
    include_factors: list[str] | None = None,
    exclude_factors: list[str] | None = None,
    factor_family: str | None = None,
    use_pca: bool = False,
    pca_variance_ratio: float = 0.95,
    max_factor_nan: float = 0.5,
    patterns_file: str | Path | None = None,
    no_auto_name: bool = False,
    output_dir: str | Path | None = None,
) -> list[ClusterInfo]:
    """Run the full clustering pipeline.

    Returns list of ClusterInfo.
    """
    final_start, final_end = _resolve_dates(
        start_date=start_date,
        end_date=end_date,
        date=date,
        window=window,
    )
    logger.info("Date range: %s -> %s", final_start, final_end)

    df = load_factor_panel(
        start_date=final_start,
        end_date=final_end,
        pool_name=pool_name,
    )

    factor_cols = select_factor_columns(
        df,
        include=include_factors,
        exclude=exclude_factors,
        family=factor_family,
    )
    if not factor_cols:
        msg = "No valid factor columns found for clustering"
        raise ValueError(msg)
    if len(factor_cols) < 5:
        logger.warning(
            "Only %d factors selected (< 5), results may be unstable",
            len(factor_cols),
        )
    logger.info("Using %d factors: %s ...", len(factor_cols), factor_cols[:5])

    df_clustered, pca_info = _cluster_stocks(
        df,
        factor_cols=factor_cols,
        n_clusters=n_clusters,
        use_pca=use_pca,
        pca_variance_ratio=pca_variance_ratio,
        max_factor_nan=max_factor_nan,
    )

    patterns = load_patterns(patterns_file)

    clusters_info = []
    for c in range(n_clusters):
        info = _analyze_cluster(
            df_clustered,
            c,
            patterns,
            no_auto_name=no_auto_name,
        )
        clusters_info.append(info)
        logger.info("Cluster %d: %s - %d stocks", c, info["name"], info["n_stocks"])

    out_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    _save_results(
        clusters_info=clusters_info,
        output_dir=out_dir,
        start_date=final_start,
        end_date=final_end,
        factor_cols=factor_cols,
        pca_info=pca_info,
    )

    return clusters_info


# ═══ CLI Entry Points ═══════════════════════════════════════


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser (used when run as script)."""
    parser = argparse.ArgumentParser(description="因子聚类选股工具")

    parser.add_argument("--n-clusters", type=int, default=8, help="聚类数量（默认 8）")

    g_date = parser.add_argument_group("日期选项")
    g_date.add_argument(
        "--date", type=str, default=None, help="单日 YYYY-MM-DD（默认最新）"
    )
    g_date.add_argument(
        "--start-date", type=str, default=None, help="起始日期 YYYY-MM-DD"
    )
    g_date.add_argument(
        "--end-date", type=str, default=None, help="截止日期 YYYY-MM-DD"
    )
    g_date.add_argument(
        "--window", type=int, default=DEFAULT_WINDOW, help="最近N个交易日（默认 20）"
    )

    g_factor = parser.add_argument_group("因子选项")
    g_factor.add_argument(
        "--factors", type=str, default=None, help="逗号分隔的因子名（默认全部）"
    )
    g_factor.add_argument(
        "--exclude-factors", type=str, default=None, help="逗号分隔要排除的因子"
    )
    g_factor.add_argument(
        "--factor-family",
        type=str,
        default=None,
        help="因子家族: momentum/value/growth/quality/leverage/size/volatility/volume/cash_flow",
    )

    g_pca = parser.add_argument_group("PCA降维")
    g_pca.add_argument("--use-pca", action="store_true", help="启用PCA降维")
    g_pca.add_argument(
        "--pca-variance-ratio",
        type=float,
        default=0.95,
        help="PCA保留方差比例（默认 0.95）",
    )

    g_nan = parser.add_argument_group("NaN处理")
    g_nan.add_argument(
        "--max-factor-nan",
        type=float,
        default=0.5,
        help="因子NaN比例阈值，高于此值则剔除该因子（默认 0.5）",
    )

    parser.add_argument(
        "--stock-pool", type=str, default=None, help="股票池（HS300/ZZ500/ZZ1000等）"
    )
    parser.add_argument(
        "--patterns-file", type=str, default=None, help="自定义板块命名模式JSON"
    )
    parser.add_argument("--no-auto-name", action="store_true", help="禁用自动命名")
    parser.add_argument("--output", type=str, default=None, help="输出目录")

    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args (used when run as script)."""
    return build_parser().parse_args(argv)


def main() -> None:
    """Direct script entry point."""
    args = parse_args()

    clusters = run_clustering(
        n_clusters=args.n_clusters,
        date=args.date,
        start_date=args.start_date,
        end_date=args.end_date,
        window=args.window,
        pool_name=args.stock_pool,
        include_factors=args.factors.split(",") if args.factors else None,
        exclude_factors=args.exclude_factors.split(",")
        if args.exclude_factors
        else None,
        factor_family=args.factor_family,
        use_pca=args.use_pca,
        pca_variance_ratio=args.pca_variance_ratio,
        max_factor_nan=args.max_factor_nan,
        patterns_file=args.patterns_file,
        no_auto_name=args.no_auto_name,
        output_dir=args.output,
    )
    print_clusters(clusters)

    out_dir = Path(args.output) if args.output else OUTPUT_DIR
    out(f"\n输出目录: {out_dir}")


def register_cli(sub: argparse._SubParsersAction) -> None:
    """Register the 'factor cluster' subcommand for analysis-v2 CLI."""
    pe = sub.add_parser(
        "cluster",
        help="因子聚类选股：通过因子值将股票聚类为隐含概念板块",
    )

    pe.add_argument("--n-clusters", type=int, default=8, help="聚类数量（默认 8）")
    pe.add_argument(
        "--date", type=str, default=None, help="单日 YYYY-MM-DD（默认最新）"
    )
    pe.add_argument("--start-date", type=str, default=None, help="起始日期 YYYY-MM-DD")
    pe.add_argument("--end-date", type=str, default=None, help="截止日期 YYYY-MM-DD")
    pe.add_argument(
        "--window", type=int, default=DEFAULT_WINDOW, help="最近N个交易日（默认 20）"
    )
    pe.add_argument(
        "--factors", type=str, default=None, help="逗号分隔的因子名（默认全部）"
    )
    pe.add_argument(
        "--exclude-factors", type=str, default=None, help="逗号分隔要排除的因子"
    )
    pe.add_argument(
        "--factor-family",
        type=str,
        default=None,
        help="因子家族: momentum/value/growth/quality/leverage/size/volatility/volume/cash_flow",
    )
    pe.add_argument("--use-pca", action="store_true", help="启用PCA降维")
    pe.add_argument(
        "--pca-variance-ratio",
        type=float,
        default=0.95,
        help="PCA保留方差比例（默认 0.95）",
    )
    pe.add_argument(
        "--max-factor-nan",
        type=float,
        default=0.5,
        help="因子NaN比例阈值，高于此值则剔除该因子（默认 0.5）",
    )
    pe.add_argument(
        "--stock-pool", type=str, default=None, help="股票池（HS300/ZZ500/ZZ1000等）"
    )
    pe.add_argument(
        "--patterns-file", type=str, default=None, help="自定义板块命名模式JSON"
    )
    pe.add_argument("--no-auto-name", action="store_true", help="禁用自动命名")
    pe.add_argument("--output", type=str, default=None, help="输出目录")

    pe.set_defaults(handler=_cli_handler)


def _cli_handler(args: argparse.Namespace) -> int:
    """CLI command handler (returning exit code)."""
    try:
        clusters = run_clustering(
            n_clusters=args.n_clusters,
            date=args.date,
            start_date=args.start_date,
            end_date=args.end_date,
            window=args.window,
            pool_name=args.stock_pool,
            include_factors=args.factors.split(",") if args.factors else None,
            exclude_factors=args.exclude_factors.split(",")
            if args.exclude_factors
            else None,
            factor_family=args.factor_family,
            use_pca=args.use_pca,
            pca_variance_ratio=args.pca_variance_ratio,
            max_factor_nan=args.max_factor_nan,
            patterns_file=args.patterns_file,
            no_auto_name=args.no_auto_name,
            output_dir=args.output,
        )
        print_clusters(clusters)

        out_dir = Path(args.output) if args.output else OUTPUT_DIR
        out(f"\n输出目录: {out_dir}")

    except (FileNotFoundError, ValueError) as e:
        err(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    main()
