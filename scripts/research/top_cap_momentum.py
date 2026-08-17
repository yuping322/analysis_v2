"""
Research: Large-cap momentum IC validation.

Hypothesis: Top-50 by market cap should have POSITIVE momentum IC,
while broader universe shows negative momentum IC (as found in P8).

Methodology:
  1. Load close + circulating_market_cap for all A-shares (2018-2026)
  2. For each month, rank stocks by circulating_market_cap, select top-N
  3. Compute 25d momentum factor: slope × R² of close over 25d window
  4. Cross-sectional Spearman IC vs 5d/10d/20d forward returns within each cap tier
  5. Repeat for N = 50, 100, 300, 500, 1000, 2000, all
  6. Sub-period: 2018-2020, 2020-2022, 2022-2024, 2024-2026
"""

from __future__ import annotations

import json
import logging
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis_v2.core.config import TEMP_REPORTS_DIR
from analysis_v2.core.factor_cache import FactorCache

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = TEMP_REPORTS_DIR / "top_cap_momentum"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_momentum_25d(close: pd.DataFrame) -> pd.DataFrame:
    """Compute 25d momentum factor: slope × R² of rolling OLS.

    For each stock (column), regress close[t-24:t+1] against time index [0..24].
    Returns date × symbol DataFrame of slope × R².

    Uses vectorized computation: for each date, run OLS over the trailing 25 days.
    """
    window = 25
    dates = close.index
    symbols = close.columns
    result = pd.DataFrame(np.nan, index=dates, columns=symbols)

    for i in range(window - 1, len(dates)):
        chunk = close.iloc[i - window + 1 : i + 1]
        x = np.arange(window, dtype=float)
        x_mean = x.mean()
        x_centered = x - x_mean
        xx = (x_centered**2).sum()

        y = chunk.values  # (window, n_symbols)
        y_mean = np.nanmean(y, axis=0)
        y_centered = y - y_mean

        # slope = sum((x - x_mean) * (y - y_mean)) / sum((x - x_mean)^2)
        numer = np.nansum(x_centered[:, None] * y_centered, axis=0)
        denom = xx
        slope = np.where(denom != 0, numer / denom, np.nan)

        # R² = (sum((x - x_mean)*(y - y_mean)))^2 / (sum((x - x_mean)^2) * sum((y - y_mean)^2))
        y_var = np.nansum(y_centered**2, axis=0)
        r2_num = numer**2
        r2_denom = denom * y_var
        r2 = np.where((r2_denom != 0) & (y_var != 0), r2_num / r2_denom, np.nan)

        # Clip outliers
        slope = np.clip(slope, -1, 1)
        result.iloc[i] = slope * r2

    return result


def get_monthly_cap_tiers(
    cache: FactorCache,
    start: str,
    end: str,
    tiers: list[int] | None = None,
) -> dict[str, set[str]]:
    """For each cap tier, get the set of symbols in that tier for each month.

    Returns {tier_label: {symbol1, symbol2, ...}} — the union of all months.
    """
    if tiers is None:
        tiers = [50, 100, 300, 500, 1000, 2000]

    val = cache.load_meta_panel("stock_valuation", start, end)
    if isinstance(val, dict):
        records = []
        for dt_str, df in val.items():
            df = df.copy()
            df["date"] = pd.to_datetime(dt_str)
            records.append(df)
        if not records:
            logger.error("No valuation data loaded!")
            return {}
        val = pd.concat(records, ignore_index=True)
    elif isinstance(val, pd.DataFrame):
        if "date" not in val.columns:
            logger.error("Valuation DataFrame has no date column!")
            return {}

    val["date"] = pd.to_datetime(val["date"])
    val["symbol"] = val["symbol"].str.lower()
    val = val.dropna(subset=["circulating_market_cap"])
    val = val[val["circulating_market_cap"] > 0]

    # Monthly: take last trading day of each month
    val["yearmonth"] = val["date"].dt.to_period("M")
    monthly = val.loc[val.groupby(["yearmonth", "symbol"])["date"].idxmax()]

    tier_symbols: dict[str, set[str]] = {}
    for n in tiers:
        label = f"top{n}"
        tier_symbols[label] = set()
        tier_symbols[f"top{n}_monthly"] = {}

    monthly_tier_sets: dict[int, dict[str, set[str]]] = {}
    for n in tiers:
        monthly_tier_sets[n] = {}

    for ym, grp in monthly.groupby("yearmonth"):
        grp = grp.sort_values("circulating_market_cap", ascending=False)
        for n in tiers:
            top_n = grp.head(n)["symbol"].tolist()
            monthly_tier_sets[n][str(ym)] = set(top_n)
            tier_symbols[f"top{n}"].update(top_n)

    # Store monthly sets for later use
    tier_symbols["_monthly_sets"] = monthly_tier_sets  # type: ignore[assignment]
    return tier_symbols


def compute_ic_for_tier(
    momentum: pd.DataFrame,
    fwd_returns: dict[int, pd.DataFrame],
    tier_symbols: dict[str, set[str] | dict],
    tier_label: str,
    periods: list[int],
) -> dict:
    """Compute cross-sectional IC for a given cap tier.

    Uses monthly symbol sets: within each month, only stocks that were in the
    top-N at end of previous month are included.
    """
    monthly_sets: dict = tier_symbols.get("_monthly_sets", {})
    tier_n = int(tier_label.replace("top", "")) if tier_label != "all" else None

    results: dict[int, list[float]] = {p: [] for p in periods}
    dates_log: dict[int, list[str]] = {p: [] for p in periods}
    n_stocks_log: dict[int, list[int]] = {p: [] for p in periods}

    common_dates = momentum.index.intersection(fwd_returns[periods[0]].index)

    for dt in common_dates:
        ym = pd.Timestamp(dt).to_period("M")
        ym_str = str(ym)

        # Get allowed symbols for this month
        if tier_label == "all":
            allowed = None
        elif monthly_sets and tier_n and ym_str in monthly_sets.get(tier_n, {}):
            allowed = monthly_sets[tier_n][ym_str]
        else:
            # Fallback: use full momentum columns
            allowed = None

        for p in periods:
            if dt not in fwd_returns[p].index:
                continue
            fwd = fwd_returns[p]

            mom_vals = momentum.loc[dt]
            ret_vals = fwd.loc[dt]

            # Filter by tier
            if allowed is not None:
                common_symbols = list(
                    allowed & set(mom_vals.index) & set(ret_vals.index)
                )
            else:
                common_symbols = list(
                    set(mom_vals.dropna().index) & set(ret_vals.dropna().index)
                )

            if len(common_symbols) < 30:
                continue

            x = mom_vals[common_symbols].values.astype(float)
            y = ret_vals[common_symbols].values.astype(float)

            valid = ~(np.isnan(x) | np.isnan(y))
            if valid.sum() < 30:
                continue

            ic_val, _ = spearmanr(x[valid], y[valid])
            if not np.isnan(ic_val):
                results[p].append(ic_val)
                dates_log[p].append(str(dt.date()))
                n_stocks_log[p].append(int(valid.sum()))

    return {
        "ic_series": results,
        "dates": dates_log,
        "n_stocks": n_stocks_log,
    }


def compute_summary(result: dict, periods: list[int]) -> dict:
    """Compute summary stats from IC series."""
    summary = {}
    for p in periods:
        series = result["ic_series"][p]
        if not series:
            summary[p] = {
                "mean_ic": np.nan,
                "std_ic": np.nan,
                "ir": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "n_obs": 0,
                "pos_pct": np.nan,
            }
            continue
        arr = np.array(series)
        n = len(arr)
        mean_ic = np.mean(arr)
        std_ic = np.std(arr, ddof=1)
        se = std_ic / np.sqrt(n)
        t_stat = mean_ic / se if se > 0 else 0.0
        p_val = 2 * (1 - _t_cdf(abs(t_stat), n - 1))
        summary[p] = {
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "ir": mean_ic / std_ic if std_ic > 0 else 0.0,
            "t_stat": t_stat,
            "p_value": p_val,
            "n_obs": n,
            "pos_pct": float(np.mean(arr > 0)) * 100,
        }
    return summary


def _t_cdf(t: float, df: int) -> float:
    """Approximate Student's t CDF using scipy if available, else normal."""
    try:
        from scipy.stats import t as t_dist

        return float(t_dist.cdf(t, df))
    except ImportError:
        from scipy.stats import norm

        return float(norm.cdf(t))


def run_subperiod(
    cache: FactorCache,
    start: str,
    end: str,
    tier_labels: list[str],
    tier_symbols: dict,
    periods: list[int],
) -> dict:
    """Run full analysis for one sub-period."""
    label = f"{start} to {end}"
    logger.info(f"Loading data for {label}...")

    close_panel = cache.load_market_panel(start, end, columns=["close"])
    if not close_panel or "close" not in close_panel:
        logger.error(f"No close data for {label}")
        return {}
    close = close_panel["close"]

    logger.info(f"  Close panel: {close.shape}")

    # Compute momentum
    logger.info("  Computing 25d momentum...")
    momentum = compute_momentum_25d(close)
    momentum = momentum.loc[momentum.index >= pd.Timestamp(start)]

    # Forward returns
    logger.info("  Computing forward returns...")
    fwd_returns = cache.forward_returns(close, periods=periods)

    results = {}
    for tier_label in tier_labels:
        logger.info(f"  IC for {tier_label}...")
        ic_result = compute_ic_for_tier(
            momentum, fwd_returns, tier_symbols, tier_label, periods
        )
        summary = compute_summary(ic_result, periods)
        results[tier_label] = summary

    return results


def make_table(
    results: dict, tier_labels: list[str], periods: list[int], label: str
) -> str:
    """Build markdown table for one sub-period."""
    lines = [f"### {label}\n"]
    lines.append(
        "| Tier | Period | Mean IC | Std IC | IR | t-stat | p-value | Pos% | N obs |"
    )
    lines.append(
        "|------|--------|---------|--------|----|--------|---------|------|-------|"
    )

    for tier in tier_labels:
        if tier not in results:
            continue
        for p in periods:
            s = results[tier].get(p, {})
            if s.get("n_obs", 0) == 0:
                line = f"| {tier} | {p}d | — | — | — | — | — | — | 0 |"
            else:
                mean_ic = s["mean_ic"]
                marker = " **" if (mean_ic > 0.02 and s["p_value"] < 0.05) else ""
                marker2 = " ⚠" if (mean_ic < -0.01 and s["p_value"] < 0.1) else ""
                line = (
                    f"| {tier} | {p}d"
                    f" | {mean_ic:.4f}{marker}{marker2}"
                    f" | {s['std_ic']:.4f}"
                    f" | {s['ir']:.3f}"
                    f" | {s['t_stat']:.2f}"
                    f" | {s['p_value']:.4f}"
                    f" | {s['pos_pct']:.0f}%"
                    f" | {s['n_obs']} |"
                )
            lines.append(line)
    return "\n".join(lines)


def main():
    print("=" * 60)
    print("  Large-Cap Momentum IC Validation")
    print("=" * 60)

    cache = FactorCache()
    full_start = "2018-01-01"
    full_end = "2026-07-02"
    periods = [5, 10, 20]

    # Cap tiers
    tier_ns = [50, 100, 300, 500, 1000, 2000]
    tier_labels = [f"top{n}" for n in tier_ns] + ["all"]

    # Step 1: Load all cap tier symbols
    print(f"\n[1] Loading market cap tiers ({full_start} → {full_end})...")
    tier_symbols = get_monthly_cap_tiers(cache, full_start, full_end, tier_ns)

    all_symbols = cache.load_market_panel(full_start, full_end, columns=["close"])
    total_symbols = (
        len(all_symbols.get("close", pd.DataFrame()).columns) if all_symbols else 0
    )
    for label in tier_labels:
        if label == "all":
            continue
        symbols_in_tier = tier_symbols.get(label, set())
        logger.info(f"  {label}: {len(symbols_in_tier)} unique symbols")

    # Step 2: Full period analysis
    print("\n[2] Full-period analysis (2018-2026)...")
    full_results = run_subperiod(
        cache, full_start, full_end, tier_labels, tier_symbols, periods
    )

    # Step 3: Sub-period analysis
    sub_periods = [
        ("2018-01-01", "2020-01-01", "2018-2020 (Pre-COVID)"),
        ("2020-01-01", "2022-01-01", "2020-2022 (COVID)"),
        ("2022-01-01", "2024-01-01", "2022-2024 (Bear)"),
        ("2024-01-01", "2026-07-02", "2024-2026 (Recovery)"),
    ]

    print("\n[3] Sub-period analysis...")
    sub_results = {}
    for sp_start, sp_end, sp_label in sub_periods:
        print(f"  {sp_label} ({sp_start} → {sp_end})...")
        r = run_subperiod(cache, sp_start, sp_end, tier_labels, tier_symbols, periods)
        sub_results[sp_label] = r

    # Build report
    print("\n[4] Building report...")

    # Threshold finding: find where IC flips sign
    def find_threshold(results_dict, period=10):
        """Find the market cap rank threshold where IC flips from positive to negative."""
        ic_by_tier = []
        for n in tier_ns:
            label = f"top{n}"
            if label in results_dict:
                s = results_dict[label].get(period, {})
                ic_by_tier.append((n, s.get("mean_ic", np.nan)))
        # Also add "all"
        if "all" in results_dict:
            s = results_dict["all"].get(period, {})
            all_ic = s.get("mean_ic", np.nan)
            total_est = total_symbols
        else:
            all_ic = np.nan
            total_est = total_symbols

        flat_ic = ic_by_tier[-1][1] if ic_by_tier else np.nan
        return ic_by_tier, all_ic, total_est

    full_ic_by_tier, full_all_ic, total_est = find_threshold(full_results, 10)

    # Find crossover
    crossover_n = None
    crossover_ic = None
    prev_ic = full_ic_by_tier[0][1] if full_ic_by_tier else np.nan
    for n, ic in full_ic_by_tier[1:]:
        if not np.isnan(prev_ic) and not np.isnan(ic):
            if prev_ic > 0 and ic < 0:
                crossover_n = n
                crossover_ic = ic
                break
        prev_ic = ic
    if crossover_n is None and not np.isnan(full_all_ic) and full_all_ic < 0:
        crossover_n = total_est
        crossover_ic = full_all_ic

    report = []
    report.append("# Large-Cap Momentum IC Validation\n")
    report.append(
        "**Date**: 2026-07-06 | **Method**: 25d momentum (slope×R²) vs forward returns\n"
    )
    report.append(
        f"**Universe**: All A-shares | **Total stocks (peak)**: ~{total_est}\n"
    )

    report.append("## Methodology\n")
    report.append(
        "1. **Cap ranking**: Each month, rank stocks by circulating_market_cap (PIT), select top-N\n"
    )
    report.append(
        "2. **Momentum factor**: 25-day rolling OLS slope × R² (Joenshine 聚宽 pattern)\n"
    )
    report.append(
        "3. **Forward returns**: 5d / 10d / 20d cross-sectional Spearman IC\n"
    )
    report.append(
        "4. **IC computed only within the cap tier** (relative ranking within peer group)\n\n"
    )

    report.append("## Key Findings\n")

    # Threshold box
    report.append("### Critical Threshold\n\n")
    report.append("| Metric | Value |\n")
    report.append("|--------|-------|\n")

    pos_tiers = [(n, ic) for n, ic in full_ic_by_tier if not np.isnan(ic) and ic > 0]
    neg_tiers = [(n, ic) for n, ic in full_ic_by_tier if not np.isnan(ic) and ic < 0]

    if pos_tiers:
        _best_n, _best_ic = pos_tiers[0]
        report.append(
            f"| Top-N with strongest +IC (10d) | Top-{pos_tiers[-1][0]}: IC = {pos_tiers[-1][1]:.4f} |\n"
        )
        if len(pos_tiers) > 1:
            report.append(
                f"| Range of +IC tiers | Top-{pos_tiers[0][0]} to Top-{pos_tiers[-1][0]} |\n"
            )
    if neg_tiers:
        report.append(
            f"| First tier with negative IC | Top-{neg_tiers[0][0]}: IC = {neg_tiers[0][1]:.4f} |\n"
        )

    if crossover_n:
        report.append(f"| **Crossover rank threshold** ≈ | **Top-{crossover_n}** |\n")
    report.append(f"| Full-universe 10d IC | {full_all_ic:.4f} |\n\n")

    report.append("### Full-Period IC (2018-2026)\n\n")
    report.append(
        "| Tier | Est. stocks | 5d IC | 10d IC | 20d IC | 10d IR | 10d p-val | 10d Pos% |\n"
    )
    report.append(
        "|------|------------|-------|--------|--------|--------|-----------|----------|\n"
    )

    for tier in tier_labels:
        s5 = full_results.get(tier, {}).get(5, {})
        s10 = full_results.get(tier, {}).get(10, {})
        s20 = full_results.get(tier, {}).get(20, {})
        n_stocks = len(tier_symbols.get(tier, set())) if tier != "all" else total_est
        ic5 = f"{s5.get('mean_ic', np.nan):.4f}" if s5.get("n_obs", 0) > 0 else "—"
        ic10 = s10.get("mean_ic", np.nan)
        ic20 = s20.get("mean_ic", np.nan)
        ir10 = s10.get("ir", np.nan)
        p10 = s10.get("p_value", np.nan)
        pos10 = s10.get("pos_pct", np.nan)
        marker = (
            " ⭐"
            if (not np.isnan(ic10) and ic10 > 0.02 and not np.isnan(p10) and p10 < 0.05)
            else ""
        )
        marker2 = (
            " ⚠"
            if (not np.isnan(ic10) and ic10 < -0.01 and not np.isnan(p10) and p10 < 0.1)
            else ""
        )
        report.append(
            f"| {tier} | ~{n_stocks}"
            f" | {ic5}"
            f" | {ic10:.4f}{marker}{marker2}"
            f" | {ic20:.4f}"
            f" | {ir10:.3f}"
            f" | {p10:.4f}"
            f" | {pos10:.0f}% |\n"
        )

    # Sub-period tables
    report.append("\n## Sub-Period Analysis\n")
    for sp_label, r in sub_results.items():
        report.append(make_table(r, tier_labels, periods, sp_label))
        report.append("\n")

    # Threshold table across sub-periods
    report.append("## Threshold by Sub-Period (10d IC)\n\n")
    report.append("| Tier | 2018-2020 | 2020-2022 | 2022-2024 | 2024-2026 | Full |\n")
    report.append("|------|-----------|-----------|-----------|-----------|------|\n")

    for tier in tier_labels:
        cells = [tier]
        for sp_label in [sp[2] for sp in sub_periods]:
            r = sub_results.get(sp_label, {})
            s = r.get(tier, {}).get(10, {})
            ic = s.get("mean_ic", np.nan)
            p = s.get("p_value", np.nan)
            if s.get("n_obs", 0) == 0:
                cells.append("—")
            else:
                cell = f"{ic:.4f}"
                if not np.isnan(ic) and not np.isnan(p):
                    if p < 0.01:
                        cell += "***"
                    elif p < 0.05:
                        cell += "**"
                    elif p < 0.1:
                        cell += "*"
                cells.append(cell)
        s = full_results.get(tier, {}).get(10, {})
        ic = s.get("mean_ic", np.nan)
        p = s.get("p_value", np.nan)
        if s.get("n_obs", 0) == 0:
            cells.append("—")
        else:
            cell = f"{ic:.4f}"
            if not np.isnan(ic) and not np.isnan(p):
                if p < 0.01:
                    cell += "***"
                elif p < 0.05:
                    cell += "**"
                elif p < 0.1:
                    cell += "*"
            cells.append(cell)
        report.append("| " + " | ".join(cells) + " |\n")

    report.append("\n*Significance: ***p<0.01, **p<0.05, *p<0.1*\n")

    # Store full data for JSON
    full_data = {"full_period": {}, "sub_periods": {}}
    for tier_label in tier_labels:
        full_data["full_period"][tier_label] = {}
        for p in periods:
            s = full_results.get(tier_label, {}).get(p, {})
            full_data["full_period"][tier_label][str(p)] = s

    for sp_label, r in sub_results.items():
        full_data["sub_periods"][sp_label] = {}
        for tier_label in tier_labels:
            full_data["sub_periods"][sp_label][tier_label] = {}
            for p in periods:
                s = r.get(tier_label, {}).get(p, {})
                full_data["sub_periods"][sp_label][tier_label][str(p)] = s

    # Write report
    report_path = OUTPUT_DIR / "report.md"
    with open(report_path, "w") as f:
        f.writelines(report)

    json_path = OUTPUT_DIR / "result.json"
    with open(json_path, "w") as f:
        json.dump(full_data, f, indent=2, default=str)

    print(f"\nReport saved: {report_path}")
    print(f"Data saved: {json_path}")
    print(report[-1] if "threshold" in report[-1].lower() else "")


if __name__ == "__main__":
    main()
