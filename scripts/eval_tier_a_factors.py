#!/usr/bin/env python3
"""Tier A factor evaluation with real financial data (GP/A, EBIT/EV, sector reversal)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger("eval_tier_a")

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

eval_ = FactorEval()
MARKET_DATA_DIR = Path("data_cache/market_data")
QUARTERLY_DIR = MARKET_DATA_DIR / "quarterly"


def load_latest_quarterly(data_type, report_dates, columns):
    base = QUARTERLY_DIR / data_type
    for rd in report_dates:
        rd_dir = base / f"report_date={rd}"
        files = list(rd_dir.glob("*.parquet"))
        if files:
            df = pd.read_parquet(files[0], columns=columns)
            df = df.drop_duplicates(subset=["symbol"]).set_index("symbol")
            df.index = df.index.str.lower()  # match market panel format (000001.sz)
            logger.info(
                f"  Loaded {data_type} ({rd}): {len(df)} symbols, {len(columns)} cols"
            )
            return df
    return pd.DataFrame()


def load_financial_data():
    recent_dates = [
        "2026-03-31",
        "2025-12-31",
        "2025-09-30",
        "2025-06-30",
        "2025-03-31",
        "2024-12-31",
        "2024-09-30",
        "2024-06-30",
        "2024-03-31",
    ]
    logger.info("Loading financial data...")
    return {
        "income": load_latest_quarterly(
            "financial_income",
            recent_dates,
            [
                "symbol",
                "operating_revenue",
                "operating_cost",
                "net_profit",
                "net_profit_parent",
                "financial_expense",
                "interest_expense",
                "income_tax_expense",
                "operating_profit",
            ],
        ),
        "balance": load_latest_quarterly(
            "financial_balance",
            recent_dates,
            [
                "symbol",
                "total_assets",
                "total_liabilities",
                "total_equity",
                "long_term_debt",
                "short_term_loan",
                "cash_equivalents",
            ],
        ),
        "indicators": load_latest_quarterly(
            "finance_indicators",
            recent_dates,
            [
                "symbol",
                "roe",
                "roa",
                "gross_profit_margin",
                "net_profit_margin",
                "debt_to_asset",
                "eps",
                "revenue",
                "net_profit",
            ],
        ),
    }


def _to_panel(series, dates, symbols):
    """Convert cross-sectional Series to date x symbol panel."""
    vals = series.reindex(symbols).values.reshape(1, -1)
    panel = pd.DataFrame(
        np.repeat(vals, len(dates), axis=0), index=dates, columns=symbols
    )
    return panel.shift(1)  # avoid look-ahead


def compute_gpa(fin_data, market_data):
    """GP/A = (operating_revenue - operating_cost) / total_assets (Novy-Marx 2013)."""
    income = fin_data.get("income")
    balance = fin_data.get("balance")
    if income is None or balance is None:
        return {}

    close = market_data["close"]
    dates = close.index
    symbols = close.columns

    gross_profit = income["operating_revenue"] - income["operating_cost"]
    total_assets = balance["total_assets"]
    gpa = (gross_profit / total_assets.replace(0, np.nan)).clip(-5, 5)

    factors = {"tier_a_gpa": _to_panel(gpa, dates, symbols)}

    # EBIT/EV
    try:
        logger.info("Computing EBIT/EV...")
        cache = FactorCache()
        val_data = cache.load_meta_panel("stock_valuation", "2025-01-01", "2025-01-02")
        if val_data:
            sample_date = list(val_data.keys())[0]
            val_df = val_data[sample_date].set_index("symbol")
            if "market_cap" in val_df.columns:
                mc = val_df["market_cap"]
                net_profit = income["net_profit_parent"].fillna(0)
                interest = income["interest_expense"].fillna(0) + income[
                    "financial_expense"
                ].fillna(0)
                tax = income["income_tax_expense"].fillna(0)
                ebit = net_profit + interest + tax
                ev = (
                    mc
                    + balance["total_liabilities"]
                    - balance["cash_equivalents"].fillna(0)
                )
                ebit_ev = (ebit / ev.replace(0, np.nan)).clip(-5, 5)
                factors["tier_a_ebit_ev"] = _to_panel(ebit_ev, dates, symbols)

                # Also simple EBIT / market_cap
                ebit_mc = (ebit / mc.replace(0, np.nan)).clip(-5, 5)
                factors["tier_a_ebit_mc"] = _to_panel(ebit_mc, dates, symbols)
    except Exception as e:
        logger.warning(f"EBIT/EV computation failed: {e}")

    return factors


def compute_sector_reversal(market_data):
    """Sector reversal: stocks deviating from industry mean revert."""
    close = market_data["close"]
    ret = close.pct_change()

    try:
        cache = FactorCache()
        ind = cache.load_meta_panel("industry")
        if isinstance(ind, pd.DataFrame):
            col = (
                "industry_l1"
                if "industry_l1" in ind.columns
                else (
                    "industry"
                    if "industry" in ind.columns
                    else ("industry_code" if "industry_code" in ind.columns else None)
                )
            )
            if col is None:
                return {}
            ind_map = ind.set_index("symbol")[col].to_dict()
            symbols = close.columns

            # Group symbols by industry
            groups = {}
            for sym in symbols:
                industry = ind_map.get(sym, "unknown")
                groups.setdefault(industry, []).append(sym)

            logger.info(
                f"Sector reversal: {len(groups)} groups, {len(symbols)} symbols"
            )
            ind_mean_ret = pd.DataFrame(index=ret.index, columns=symbols, dtype=float)

            for industry, group_syms in groups.items():
                if len(group_syms) < 3:
                    continue
                group_ret = ret[group_syms]
                n = len(group_syms)
                for i, sym in enumerate(group_syms):
                    others = group_syms[:i] + group_syms[i + 1 :]
                    ind_mean_ret[sym] = (
                        ret[others].mean(axis=1) if others else group_ret.mean(axis=1)
                    )

            sector_rev = -(
                ret - ind_mean_ret
            )  # negative: stocks above industry ret should revert
            sector_mom = ind_mean_ret.shift(1)  # follow industry trend

            return {
                "tier_a_sector_reversal": sector_rev.shift(1),
                "tier_a_sector_momentum": sector_mom,
            }
    except Exception as e:
        logger.warning(f"Sector reversal failed: {e}")

    return {}


def evaluate_group(factors_dict, fwd_ret, name):
    results = {}
    logger.info("\n" + "=" * 60)
    logger.info("Evaluating: " + name)
    logger.info("=" * 60)
    common_dates = fwd_ret.index

    for factor_name, factor_panel in factors_dict.items():
        aligned = common_dates.intersection(factor_panel.index)
        f = factor_panel.loc[aligned]
        r = fwd_ret.loc[aligned]
        f_std = f.rank(axis=1, pct=True)

        ic_series = eval_.ic(f_std, r, method="rank")
        ic_sum = eval_.ic_summary(ic_series)
        try:
            ls = eval_.long_short(f_std, r)
            sig = eval_.significance(ls)
        except:
            sig = {"t_stat": 0, "p_value": 1}

        results[factor_name] = {
            "ic_mean": ic_sum["mean_ic"],
            "ic_std": ic_sum["std_ic"],
            "ir": ic_sum["ir"],
            "t_stat": ic_sum["t_stat"],
            "p_value": ic_sum["p_value"],
            "pos_pct": ic_sum["pos_pct"],
            "n_days": ic_sum["n_days"],
        }
        logger.info(
            "  {:<40s}  IC={:+.6f}  IR={:+.2f}  pos={:.1%}  p={:.4f}".format(
                factor_name,
                ic_sum["mean_ic"],
                ic_sum["ir"],
                ic_sum["pos_pct"],
                ic_sum["p_value"],
            )
        )

    return results


def main():
    logger.info("=" * 60)
    logger.info("Tier A Factor Evaluation — Real Financial Data")
    logger.info("=" * 60)

    cache = FactorCache()
    market = cache.load_market_panel("2025-01-01", "2026-07-01")
    close = market["close"]
    fwd_ret = close.pct_change(-1).iloc[:-1]
    logger.info(f"Market: {len(close)} dates x {close.shape[1]} stocks")

    mkt_data = {
        "close": close,
        "open": market["open"],
        "volume": market["volume"],
        "amount": market["amount"],
    }
    fin_data = load_financial_data()

    all_results = {}

    # GP/A + EBIT/EV
    gpa_results = evaluate_group(
        compute_gpa(fin_data, mkt_data), fwd_ret, "GP/A + EBIT/EV"
    )
    all_results.update(gpa_results)

    # Sector reversal
    sec_results = evaluate_group(
        compute_sector_reversal(mkt_data), fwd_ret, "Sector Reversal"
    )
    all_results.update(sec_results)

    # ==== NaN guard: abort if no valid results ====
    if not all_results:
        logger.error("No factors produced valid results — aborting output")
        sys.exit(1)

    import numpy as np

    valid_results = {
        k: v
        for k, v in all_results.items()
        if v.get("n_days", 0) > 0 and not np.isnan(v.get("ic_mean", float("nan")))
    }
    if not valid_results:
        logger.error("All factors produced NaN IC — aborting output")
        sys.exit(1)
    # ==== guard end ====

    # Report
    logger.info("\n" + "=" * 60)
    logger.info("Tier A Summary")
    logger.info("=" * 60)

    sorted_results = sorted(
        all_results.items(), key=lambda x: abs(x[1].get("ic_mean", 0)), reverse=True
    )
    lines = [
        "# Tier A Factor Evaluation — {}".format(
            datetime.now().strftime("%Y-%m-%d %H:%M")
        ),
        "",
        "| # | Factor | IC | IR | Pos% | p-value | Days |",
        "|---|--------|----|----|------|---------|------|",
    ]
    for i, (name, r) in enumerate(sorted_results):
        lines.append(
            "| {} | {} | {:+.6f} | {:+.2f} | {:.1%} | {:.4f} | {} |".format(
                i + 1,
                name,
                r.get("ic_mean", 0),
                r.get("ir", 0),
                r.get("pos_pct", 0),
                r.get("p_value", 1),
                r.get("n_days", 0),
            )
        )

    # Orthogonality candidates
    pos = [(n, r) for n, r in sorted_results if r.get("ic_mean", 0) > 0]
    neg = [(n, r) for n, r in sorted_results if r.get("ic_mean", 0) < 0]
    lines.append("")
    lines.append("## Orthogonality Analysis")
    pos_str = "; ".join(["{} (IC={:+.4f})".format(n, r["ic_mean"]) for n, r in pos[:5]])
    neg_str = "; ".join(["{} (IC={:+.4f})".format(n, r["ic_mean"]) for n, r in neg[:5]])
    lines.append("- Positive IC factors: " + pos_str)
    lines.append("- Negative IC factors: " + neg_str)

    report = "\n".join(lines)
    print(report)

    out_dir = Path("data_cache/temp/mining/tier_a_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = out_dir / f"tier_a_eval_{ts}.md"
    with open(report_path, "w") as f:
        f.write(report)
    logger.info(f"Report -> {report_path}")

    json_path = out_dir / f"tier_a_eval_{ts}.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"JSON -> {json_path}")


if __name__ == "__main__":
    main()
