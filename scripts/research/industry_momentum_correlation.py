"""
Research: Industry ETF momentum ↔ constituent stock momentum correlation.

Computes 25-day momentum score (年化收益 × R²) for each ETF and its
top-weighted constituent stocks, then measures cross-sectional correlation,
lead/lag structure, and ETF↔constituent linkage strength.

Output: data_cache/temp/research/industry_momentum_correlation_<ts>/
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.core.config import MARKET_DATA_DIR, TEMP_REPORTS_DIR

START = "2018-01-01"
END = "2026-06-30"
MOM_WINDOW = 25

# ---------------------------------------------------------------------------
# Industry ETF config
# Only 6 of 11 ETFs have local price data. Each maps to a constituent universe.
# ---------------------------------------------------------------------------
INDUSTRIES = {
    "煤炭": "515220.SH",
    "军工": "512660.SH",
    "电力": "159611.SZ",
    "消费": "159928.SZ",
    "白酒": "512690.SH",
    "医药": "512170.SH",
    "信息": "512480.SH",
    "银行": "512800.SH",
    "证券": "159841.SZ",
    "新能源车": "515700.SH",
    "光伏": "515790.SH",
}

# Map by SW L1 industry (申万一级) or akshare concept_code (BK...)
ETF_INDUSTRY_MAP: dict[str, str] = {
    "515220.SH": "煤炭",  # 煤炭
    "512660.SH": "国防军工",  # 军工 → 国防军工
    "159611.SZ": "公用事业",  # 电力 → 公用事业
    "159928.SZ": "食品饮料",  # 食品饮料
    "512690.SH": "食品饮料",  # 白酒 → 食品饮料
    "512170.SH": "医药生物",  # 医药
    "512480.SH": "电子",  # 半导体 → 电子
    "512800.SH": "银行",  # 银行
    "159841.SZ": "非银金融",  # 证券 → 非银金融
    "515700.SH": "|汽车|电力设备|",  # 新能源车 → auto + battery
    "515790.SH": "|电力设备|",  # 光伏 → electrical equipment
}

# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
STOCK_DIR = MARKET_DATA_DIR / "daily" / "stock_daily"
ETF_DIR = MARKET_DATA_DIR / "daily" / "etf_hist"
META_INDUSTRY = (
    MARKET_DATA_DIR / "meta" / "industry" / "fetch_date=2026-07-04" / "data.parquet"
)
META_CONCEPT_LIST = MARKET_DATA_DIR / "meta" / "concept_list" / "concept_list.parquet"
META_CONCEPT_MEMBER = (
    MARKET_DATA_DIR / "meta" / "concept_member" / "concept_member.parquet"
)


def _read_partitioned(
    dir_: Path, symbol_col: str, start: str, end: str, symbols: list[str] | None = None
) -> pd.DataFrame:
    """Read Hive-partitioned parquet files, filtering by date range and symbols."""
    parts = []
    for sub in sorted(dir_.glob("date=*")):
        date_str = sub.name.split("=")[1]
        if date_str < start[:10] or date_str > end[:10]:
            continue
        pq = sub / "data.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        df["date"] = date_str
        if symbols is not None and symbol_col in df.columns:
            df = df[df[symbol_col].isin(symbols)]
        if len(df):
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def momentum_score(price: pd.Series) -> float:
    """年化收益 × R² over MOM_WINDOW days (simple linear trend score)."""
    if price.dropna().shape[0] < MOM_WINDOW * 0.5:
        return np.nan
    y = price.dropna().values[-MOM_WINDOW:]
    x = np.arange(len(y))
    slope, intercept, r_val, _p_val, _std_err = stats.linregress(x, y)
    ann_return = slope / intercept * 252 if intercept != 0 else 0.0
    return ann_return * r_val**2


def rolling_momentum(price_series: pd.Series, window: int = MOM_WINDOW) -> pd.Series:
    """Rolling momentum score applied to a single price series (index=date)."""
    result = pd.Series(index=price_series.index, dtype=float)
    for i in range(window, len(price_series) + 1):
        result.iloc[i - 1] = momentum_score(price_series.iloc[i - window : i])
    return result


def cross_corr_at_lags(
    series_a: pd.Series, series_b: pd.Series, max_lag: int = 5
) -> dict[str, float]:
    """Cross-correlation between two aligned time series at lags -max_lag..+max_lag."""
    common = pd.concat([series_a, series_b], axis=1, join="inner").dropna()
    if len(common) < 30:
        return {}
    a, b = common.iloc[:, 0], common.iloc[:, 1]
    result = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            s1, s2 = a.iloc[-lag:], b.iloc[:lag]
        elif lag > 0:
            s1, s2 = a.iloc[:-lag], b.iloc[lag:]
        else:
            s1, s2 = a, b
        min_len = min(len(s1), len(s2))
        if min_len < 30:
            continue
        r, _ = stats.pearsonr(s1.iloc[-min_len:], s2.iloc[-min_len:])
        result[f"lag_{lag:+d}"] = round(r, 4)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = TEMP_REPORTS_DIR / f"industry_momentum_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output → {out_dir}")

    # 1. Load industry membership
    industry_df = pd.read_parquet(META_INDUSTRY)
    print(f"Industry membership: {len(industry_df)} rows")

    # 2. Load concept membership (for 新能源车 & 光伏)
    concept_list = pd.read_parquet(META_CONCEPT_LIST)
    concept_member = pd.read_parquet(META_CONCEPT_MEMBER)
    concept_map = dict(zip(concept_list["concept_code"], concept_list["concept_name"], strict=False))

    # 3. Load ETF daily data
    etf_codes = list(INDUSTRIES.values())
    print(f"Loading ETF daily data for {len(etf_codes)} ETFs ...")
    etf_raw = _read_partitioned(ETF_DIR, "etf_code", START, END, etf_codes)
    # Map etf_code to industry name
    etf_code_to_industry = {v: k for k, v in INDUSTRIES.items()}
    etf_raw["industry"] = etf_raw["etf_code"].map(etf_code_to_industry)
    print(f"  ETF data: {len(etf_raw)} rows")

    # 4. For each industry, get constituent stocks and load price data
    results = {}

    for industry_name, etf_code in INDUSTRIES.items():
        print(f"\n{'=' * 60}")
        print(f"Industry: {industry_name} ({etf_code})")

        # 4a. Get constituent stocks (SW L1 industry OR concept mapping)
        mapper = ETF_INDUSTRY_MAP[etf_code]
        if mapper.startswith("BK"):
            # akshare concept-based
            members = concept_member[concept_member["concept_code"] == mapper]
            constituents = members["symbol"].unique().tolist()
            print(
                f"  Concept '{concept_map.get(mapper, mapper)}': {len(constituents)} stocks"
            )
        elif mapper.startswith("|"):
            # Tag-delimited union of SW L1 industries
            ind_names = [s for s in mapper.split("|") if s]
            combined = []
            for ind_name in ind_names:
                m = industry_df[industry_df["industry_l1"] == ind_name]
                combined.extend(m["symbol"].unique().tolist())
            constituents = sorted(set(s.upper() for s in combined))
            print(f"  SW L1 union '{'+'.join(ind_names)}': {len(constituents)} stocks")
        else:
            # SW industry L1 based
            ind_name = mapper
            members = industry_df[industry_df["industry_l1"] == ind_name]
            # Convert lowercase symbols (.sh/.sz) to uppercase (.SH/.SZ)
            constituents = [s.upper() for s in members["symbol"].unique().tolist()]
            print(f"  SW L1 '{ind_name}': {len(constituents)} stocks")

        if len(constituents) == 0:
            print("  WARNING: no constituents found, skipping")
            continue

        # 4b. Load ETF close price
        etf_series = etf_raw[etf_raw["etf_code"] == etf_code][
            ["date", "close"]
        ].dropna()
        etf_series = (
            etf_series.drop_duplicates("date")
            if "date" in etf_series.columns
            else etf_series
        )
        etf_series = etf_series.set_index("date").sort_index()["close"]
        etf_series.index = pd.to_datetime(etf_series.index)
        print(f"  ETF price data: {len(etf_series)} days")
        if len(etf_series) < 252:
            print(f"  SKIP: only {len(etf_series)} days (< 1 trading year)")
            continue

        # 4c. Load constituent stock daily data (limit to first batch to keep fast)
        # For efficiency, sample to ~200 stocks max
        const_sample = constituents
        if len(const_sample) > 300:
            const_sample = (
                np.random.RandomState(42)
                .choice(constituents, 300, replace=False)
                .tolist()
            )
        print(f"  Loading stock prices for {len(const_sample)} stocks ...")

        stock_df = _read_partitioned(STOCK_DIR, "symbol", START, END, const_sample)

        if len(stock_df) == 0:
            print("  WARNING: no stock data, skipping")
            continue

        # 4d. Compute rolling momentum for each stock → panel
        print(f"  Computing momentum scores (window={MOM_WINDOW}) ...")
        stock_df = stock_df.drop_duplicates(subset=["date", "symbol"])
        stock_pivot = stock_df.pivot_table(
            index="date", columns="symbol", values="close", aggfunc="last"
        )
        stock_pivot.index = pd.to_datetime(stock_pivot.index)

        # Compute ETF momentum
        etf_mom = rolling_momentum(etf_series)
        print(f"  ETF momentum days: {etf_mom.dropna().shape[0]}")

        # Compute stock-level momentum (parallel columns)
        stock_mom = stock_pivot.apply(rolling_momentum, axis=0)
        print(f"  Stock momentum panel: {stock_mom.shape}")

        # 4e. Align dates
        common_dates = etf_mom.dropna().index.intersection(
            stock_mom.dropna(how="all").index
        )
        etf_mom_aligned = etf_mom.loc[common_dates]
        stock_mom_aligned = stock_mom.loc[common_dates]

        print(f"  Aligned dates: {len(common_dates)}")

        if len(common_dates) < 20:
            print("  WARNING: too few aligned dates, skipping")
            continue

        # 4f. Time-series correlation: ETF momentum vs stats of stock momenta
        stock_mean = stock_mom_aligned.mean(axis=1)
        stock_median = stock_mom_aligned.median(axis=1)
        stock_top10 = stock_mom_aligned.apply(
            lambda r: r.dropna().quantile(0.9) if r.dropna().shape[0] > 5 else np.nan,
            axis=1,
        )
        stock_std = stock_mom_aligned.std(axis=1)

        valid_mean = pd.concat([etf_mom_aligned, stock_mean], axis=1).dropna()
        corr_mean = (
            stats.pearsonr(valid_mean.iloc[:, 0], valid_mean.iloc[:, 1])[0]
            if len(valid_mean) > 20
            else np.nan
        )
        valid_med = pd.concat([etf_mom_aligned, stock_median], axis=1).dropna()
        corr_median = (
            stats.pearsonr(valid_med.iloc[:, 0], valid_med.iloc[:, 1])[0]
            if len(valid_med) > 20
            else np.nan
        )
        valid_top = pd.concat([etf_mom_aligned, stock_top10], axis=1).dropna()
        corr_top10 = (
            stats.pearsonr(valid_top.iloc[:, 0], valid_top.iloc[:, 1])[0]
            if len(valid_top) > 20
            else np.nan
        )
        valid_std = pd.concat([etf_mom_aligned, stock_std], axis=1).dropna()
        corr_std = (
            stats.pearsonr(valid_std.iloc[:, 0], valid_std.iloc[:, 1])[0]
            if len(valid_std) > 20
            else np.nan
        )

        # 4g. Cross-sectional correlation at each date (ETF vs constituents)
        xs_cors = []
        for d in common_dates:
            etf_val = etf_mom_aligned.loc[d]
            stock_vals = stock_mom_aligned.loc[d].dropna()
            if len(stock_vals) < 10:
                continue
            # Correlation between single ETF value and stock values isn't meaningful
            # Instead: rank of ETF vs rank of each constituent
            xs_cors.append(stock_vals.values)  # distributions for later summary

        xs_mean = stock_mom_aligned.loc[common_dates].mean(axis=1)
        # Cross-sectional: at each date, what fraction of constituents have same sign as ETF?
        same_sign_frac = (stock_mom_aligned.loc[common_dates] > 0).sum(
            axis=1
        ) / stock_mom_aligned.loc[common_dates].notna().sum(axis=1)
        etf_sign = (etf_mom_aligned > 0).astype(int)
        sign_valid = pd.concat([etf_sign, same_sign_frac], axis=1).dropna()
        sign_corr = (
            stats.pearsonr(sign_valid.iloc[:, 0], sign_valid.iloc[:, 1])[0]
            if len(sign_valid) > 20
            else np.nan
        )

        # 4h. Lead-lag analysis
        lead_lag = cross_corr_at_lags(etf_mom_aligned, stock_mean)

        # 4i. Summary stats
        n_stocks_valid = stock_mom_aligned.dropna(how="all", axis=1).shape[1]

        industry_result = {
            "etf_code": etf_code,
            "n_constituents_total": len(constituents),
            "n_constituents_loaded": len(const_sample),
            "n_constituents_with_data": n_stocks_valid,
            "n_aligned_dates": len(common_dates),
            "etf_momentum_mean": float(etf_mom_aligned.mean()),
            "etf_momentum_std": float(etf_mom_aligned.std()),
            "corr_etf_vs_mean_of_constituents": round(corr_mean, 4),
            "corr_etf_vs_median_of_constituents": round(corr_median, 4),
            "corr_etf_vs_top10pct_of_constituents": round(corr_top10, 4)
            if not np.isnan(corr_top10)
            else None,
            "corr_etf_vs_std_of_constituents": round(corr_std, 4),
            "sign_agreement_corr": round(sign_corr, 4)
            if not np.isnan(sign_corr)
            else None,
            "lead_lag": lead_lag,
            "max_lead_lag": max(lead_lag.values()) if lead_lag else None,
            "best_lag": max(lead_lag, key=lead_lag.get) if lead_lag else None,
        }
        results[industry_name] = industry_result

        linkage = (
            "STRONG"
            if abs(corr_mean) > 0.5
            else "MODERATE"
            if abs(corr_mean) > 0.3
            else "WEAK"
        )
        print(f"  ETF↔Mean momentum corr: {corr_mean:.4f} ({linkage})")
        print(f"  ETF↔Median momentum corr: {corr_median:.4f}")
        print(
            f"  ETF↔Top10% momentum corr: {corr_top10:.4f}"
            if not np.isnan(corr_top10)
            else ""
        )
        print(
            f"  Sign agreement corr: {sign_corr:.4f}" if not np.isnan(sign_corr) else ""
        )
        print(
            f"  Best lead/lag: {max(lead_lag, key=lead_lag.get) if lead_lag else 'N/A'} ({max(lead_lag.values()) if lead_lag else 'N/A'})"
        )

    # 5. Generate report
    report_lines = [
        "# Industry ETF ↔ Constituent Momentum Correlation",
        "",
        f"- Period: {START} to {END}",
        f"- Momentum window: {MOM_WINDOW} days (年化收益 × R²)",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    # Summary table
    header = f"| {'Industry':<10} | {'ETF':<12} | {'N_const':>5} | {'ρ_mean':>7} | {'ρ_median':>7} | {'ρ_top10%':>7} | {'ρ_std':>7} | {'SignAgree':>8} | {'BestLag':>7} | {'Linkage':<10} |"
    sep = (
        "|"
        + "-" * 12
        + "|"
        + "-" * 14
        + "|"
        + "-" * 7
        + "|"
        + "-" * 9
        + "|"
        + "-" * 9
        + "|"
        + "-" * 9
        + "|"
        + "-" * 9
        + "|"
        + "-" * 10
        + "|"
        + "-" * 9
        + "|"
        + "-" * 12
        + "|"
    )
    report_lines.append(header)
    report_lines.append(sep)

    sorted_industries = sorted(
        results.items(),
        key=lambda x: abs(x[1]["corr_etf_vs_mean_of_constituents"]),
        reverse=True,
    )
    for name, r in sorted_industries:
        linkage = (
            "STRONG"
            if abs(r["corr_etf_vs_mean_of_constituents"]) > 0.5
            else "MODERATE"
            if abs(r["corr_etf_vs_mean_of_constituents"]) > 0.3
            else "WEAK"
        )
        r_mean = f"{r['corr_etf_vs_mean_of_constituents']:.4f}"
        r_med = f"{r['corr_etf_vs_median_of_constituents']:.4f}"
        r_top = (
            f"{r['corr_etf_vs_top10pct_of_constituents']:.4f}"
            if r["corr_etf_vs_top10pct_of_constituents"] is not None
            else "N/A"
        )
        r_std = f"{r['corr_etf_vs_std_of_constituents']:.4f}"
        sign = (
            f"{r['sign_agreement_corr']:.4f}"
            if r["sign_agreement_corr"] is not None
            else "N/A"
        )
        lag = f"{r['best_lag']}" if r["best_lag"] else "N/A"
        report_lines.append(
            f"| {name:<10} | {r['etf_code']:<12} | {r['n_constituents_with_data']:>5} | {r_mean:>7} | {r_med:>7} | {r_top:>7} | {r_std:>7} | {sign:>8} | {lag:>7} | {linkage:<10} |"
        )

    report_lines.extend(
        [
            "",
            "---",
            "",
            "## Detailed Results by Industry",
            "",
        ]
    )

    # Sort by correlation strength for commentary
    strong_linkage = []
    moderate_linkage = []
    weak_linkage = []
    for name, r in sorted_industries:
        corr = r["corr_etf_vs_mean_of_constituents"]
        if abs(corr) > 0.5:
            strong_linkage.append((name, corr))
        elif abs(corr) > 0.3:
            moderate_linkage.append((name, corr))
        else:
            weak_linkage.append((name, corr))

    report_lines.append("### Linkage Strength Summary")
    report_lines.append("")
    report_lines.append(
        "**Strong linkage (|ρ| > 0.5):** ETF momentum closely tracks constituent momentum"
    )
    if strong_linkage:
        for name, corr in strong_linkage:
            report_lines.append(f"- **{name}** (ρ = {corr:.4f})")
    else:
        report_lines.append("- *None*")

    report_lines.append("")
    report_lines.append(
        "**Moderate linkage (0.3 < |ρ| ≤ 0.5):** ETF and constituents share meaningful momentum"
    )
    if moderate_linkage:
        for name, corr in moderate_linkage:
            report_lines.append(f"- **{name}** (ρ = {corr:.4f})")
    else:
        report_lines.append("- *None*")

    report_lines.append("")
    report_lines.append(
        "**Weak linkage (|ρ| ≤ 0.3):** ETF momentum diverges from constituents — potential alpha source"
    )
    if weak_linkage:
        for name, corr in weak_linkage:
            report_lines.append(f"- **{name}** (ρ = {corr:.4f})")
    else:
        report_lines.append("- *None*")

    report_lines.append("")
    report_lines.append("### α-Source Analysis")
    report_lines.append("")
    report_lines.append(
        "Industries where ETF momentum ≠ constituent momentum suggest either:"
    )
    report_lines.append(
        "1. ETF is driven by non-constituent factors (leverage, flows, derivative arbitrage)"
    )
    report_lines.append(
        "2. Constituent momentum is diffuse / negative-sum — ETF represents a different exposure"
    )
    report_lines.append("")
    report_lines.append("**Most exploitable for α:**")
    for name, corr in weak_linkage:
        report_lines.append(
            f"- **{name}**: ρ = {corr:.4f} — stock-level selection may outperform ETF timing"
        )
    if not weak_linkage:
        report_lines.append("- None (all industries have moderate-to-strong linkage)")

    report_lines.append("")
    report_lines.append("### Lead/Lag Structure")
    report_lines.append("")
    report_lines.append("| Industry | Best Lag | Max |")
    report_lines.append("|----------|----------|-----|")
    for name, r in sorted_industries:
        lag = r["best_lag"] or "N/A"
        val = f"{r['max_lead_lag']:.4f}" if r["max_lead_lag"] is not None else "N/A"
        report_lines.append(f"| {name} | {lag} | {val} |")

    report_lines.append("")
    report_lines.append("### Recommendations for Factor Substitution")
    report_lines.append("")
    report_lines.append("| Scenario | Recommendation |")
    report_lines.append("|----------|---------------|")
    report_lines.append(
        "| Strong linkage (|ρ| > 0.5) | ETF momentum ≈ constituent momentum. OK to substitute. |"
    )
    report_lines.append(
        "| Moderate linkage (0.3 < |ρ| ≤ 0.5) | Partial substitution possible. Add constituent dispersion as alpha. |"
    )
    report_lines.append(
        "| Weak linkage (|ρ| ≤ 0.3) | Do NOT substitute. Build separate stock-level and ETF-level factors. |"
    )

    report = "\n".join(report_lines)

    # Write report
    report_path = out_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport written to {report_path}")

    # Write JSON
    json_path = out_dir / "result.json"
    json.dump(results, json_path.open("w"), ensure_ascii=False, indent=2, default=str)
    print(f"JSON written to {json_path}")

    # Print summary
    print(f"\n{'=' * 60}")
    print("SUMMARY TABLE")
    print(header)
    print(sep)
    for name, r in sorted_industries:
        linkage = (
            "STRONG"
            if abs(r["corr_etf_vs_mean_of_constituents"]) > 0.5
            else "MODERATE"
            if abs(r["corr_etf_vs_mean_of_constituents"]) > 0.3
            else "WEAK"
        )
        r_mean = f"{r['corr_etf_vs_mean_of_constituents']:.4f}"
        r_med = f"{r['corr_etf_vs_median_of_constituents']:.4f}"
        r_top = (
            f"{r['corr_etf_vs_top10pct_of_constituents']:.4f}"
            if r["corr_etf_vs_top10pct_of_constituents"] is not None
            else "N/A"
        )
        r_std = f"{r['corr_etf_vs_std_of_constituents']:.4f}"
        sign = (
            f"{r['sign_agreement_corr']:.4f}"
            if r["sign_agreement_corr"] is not None
            else "N/A"
        )
        lag = f"{r['best_lag']}" if r["best_lag"] else "N/A"
        print(
            f"| {name:<10} | {r['etf_code']:<12} | {r['n_constituents_with_data']:>5} | {r_mean:>7} | {r_med:>7} | {r_top:>7} | {r_std:>7} | {sign:>8} | {lag:>7} | {linkage:<10} |"
        )

    return results


if __name__ == "__main__":
    main()
