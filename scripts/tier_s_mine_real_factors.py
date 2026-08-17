#!/usr/bin/env python3
"""Tier S/A 真因子挖掘管线."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified.evaluator import FactorEval

from analysis_v2.core.factor_cache import FactorCache

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data_cache")
TEMP_DIR = CACHE_DIR / "temp"
MARKET_DATA_DIR = CACHE_DIR / "market_data" / "daily"

EVAL_START = "2024-01-01"
EVAL_END = "2025-12-31"

RUN_ID = "tier_s_mine_" + datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = TEMP_DIR / "mining" / RUN_ID


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_market_data(start: str, end: str):
    logger.info("Loading market data %s -> %s ...", start, end)
    daily_dir = MARKET_DATA_DIR / "stock_daily"
    val_dir = MARKET_DATA_DIR / "stock_valuation"
    dates = pd.date_range(start, end)
    dates_str = [d.strftime("%Y-%m-%d") for d in dates]

    ohlcv_dfs, val_dfs = [], []
    for ds in dates_str:
        fname = f"date={ds}"
        fpath = daily_dir / fname
        if fpath.exists():
            df = pd.read_parquet(fpath)
            df["date"] = ds
            ohlcv_dfs.append(df)
        vpath = val_dir / fname
        if vpath.exists():
            dfv = pd.read_parquet(vpath)
            dfv["date"] = ds
            val_dfs.append(dfv)

    logger.info("  Loaded %d daily + %d valuation files", len(ohlcv_dfs), len(val_dfs))
    if not ohlcv_dfs:
        return {}

    ohlcv = pd.concat(ohlcv_dfs, ignore_index=True)
    val = pd.concat(val_dfs, ignore_index=True) if val_dfs else pd.DataFrame()

    panels = {}
    for col in [
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "turnover_rate",
    ]:
        if col in ohlcv.columns:
            panels[col] = ohlcv.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
    for col in ["market_cap", "pe_ratio", "pb_ratio", "turnover_ratio"]:
        if col in val.columns:
            panels[col] = val.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )

    logger.info("  Panels: %s", {k: tuple(v.shape) for k, v in panels.items()})
    return panels


def load_returns(panels):
    if "close" not in panels:
        return pd.DataFrame()
    close = panels["close"]
    returns = close.pct_change().shift(-1).dropna(how="all")
    logger.info("  Returns panel: %s", returns.shape)
    return returns


def load_financial_data():
    logger.info("Loading financial data ...")
    qdir = MARKET_DATA_DIR.parent / "quarterly"
    result = {}
    for name in ["financial_income", "financial_balance", "finance_indicators"]:
        fdir = qdir / name
        if not fdir.exists():
            continue
        files = sorted(fdir.iterdir())
        dfs = [pd.read_parquet(f) for f in files]
        if dfs:
            result[name] = pd.concat(dfs, ignore_index=True)
            logger.info("  %s: %d rows", name, len(result[name]))
    return result


def compute_alpha191_ic_summary(cache):
    logger.info("Evaluating Alpha191 factors ...")
    try:
        returns = cache.get("log_return_1", EVAL_START, EVAL_END)
    except Exception:
        returns = pd.DataFrame()
    if returns.empty:
        panels = load_market_data(EVAL_START, EVAL_END)
        returns = load_returns(panels)

    results = {}
    for i in range(1, 192):
        name = f"alpha191_{i:03d}"
        try:
            factor = cache.get(name, EVAL_START, EVAL_END, ffill_days=3)
            if factor.empty or factor.shape[1] < 30:
                continue
            ic_series = FactorEval.ic(factor, returns, min_stocks=50)
            summary = FactorEval.ic_summary(ic_series)
            if summary["n_days"] >= 50:
                results[name] = {**summary, "n_symbols": int(factor.shape[1])}
        except Exception:
            continue

    logger.info("  Evaluated %d / 191 Alpha191 factors", len(results))
    return results


def compute_cpv_proxy(panels, returns):
    logger.info("Computing CPV proxy ...")
    results = {}
    close = panels.get("close")
    turnover = panels.get("turnover_rate", panels.get("turnover_ratio"))
    if close is None or turnover is None:
        logger.warning("  Cannot compute CPV: missing data")
        return results

    idx = close.index.intersection(turnover.index)
    cols = close.columns.intersection(turnover.columns)
    c = close.loc[idx, cols]
    t = turnover.loc[idx, cols]

    cpv_raw = c.rolling(20, min_periods=10).corr(t).dropna(how="all", axis=0)
    for name, panel in [("cpv_raw", cpv_raw), ("cpv_inv", -cpv_raw)]:
        if panel.empty:
            continue
        ic_series = FactorEval.ic(panel, returns, min_stocks=50)
        results[name] = FactorEval.ic_summary(ic_series)
        results[name]["n_symbols"] = int(panel.shape[1])

    # CPV enhanced: vol correlation
    cv = c.pct_change().rolling(20, min_periods=10).std()
    tv = t.rolling(20, min_periods=10).std()
    cpv_enh = cv.rolling(20, min_periods=10).corr(tv).dropna(how="all", axis=0)
    if not cpv_enh.empty:
        ic_series = FactorEval.ic(cpv_enh, returns, min_stocks=50)
        results["cpv_enhanced"] = FactorEval.ic_summary(ic_series)
        results["cpv_enhanced"]["n_symbols"] = int(cpv_enh.shape[1])

    logger.info("  CPV: %s", {k: v.get("mean_ic") for k, v in results.items()})
    return results


def compute_momentum_decomposition(panels, returns):
    logger.info("Computing Momentum Decomposition ...")
    results = {}
    close = panels.get("close")
    open_p = panels.get("open")
    pre_close = panels.get("pre_close")
    if close is None or open_p is None or pre_close is None:
        return results

    ir = close / open_p - 1
    onr = open_p / pre_close - 1

    mom_i = ir.rolling(20, min_periods=10).sum()
    mom_o = onr.rolling(20, min_periods=10).sum()
    mom_t = close.pct_change(20)

    # volatility z-score for conditioning
    vol_60 = close.pct_change().rolling(60, min_periods=30).std()
    vol_m = vol_60.rolling(60, min_periods=30).mean()
    vol_s = vol_60.rolling(60, min_periods=30).std().replace(0, np.nan)
    vol_z = (vol_60 - vol_m) / vol_s
    high_vol = (vol_z > 0).astype(float)
    cond_mom = mom_i * high_vol

    def pos_ratio(s):
        return s.rolling(20, min_periods=10).apply(lambda x: (x > 0).mean(), raw=True)

    stable_mom = pos_ratio(ir)

    for name, panel in [
        ("mom_20d_intraday", mom_i),
        ("mom_20d_overnight", mom_o),
        ("mom_20d_total", mom_t),
        ("cond_mom_intra_highvol", cond_mom),
        ("stable_mom_ratio", stable_mom),
    ]:
        pc = panel.dropna(how="all", axis=0)
        if pc.empty:
            continue
        ic_series = FactorEval.ic(pc, returns, min_stocks=50)
        results[name] = FactorEval.ic_summary(ic_series)
        results[name]["n_symbols"] = int(pc.shape[1])

    logger.info("  Momentum: %s", {k: v.get("mean_ic") for k, v in results.items()})
    return results


def compute_cgo_factor(panels, returns):
    logger.info("Computing CGO ...")
    results = {}
    close = panels.get("close")
    if close is None:
        return results

    amount = panels.get("amount")
    volume = panels.get("volume")
    if amount is not None and volume is not None:
        vwap = amount.rolling(250, min_periods=60).sum() / volume.rolling(
            250, min_periods=60
        ).sum().replace(0, np.nan)
    else:
        vwap = close.rolling(250, min_periods=60).mean()

    cgo = (close - vwap) / vwap.replace(0, np.nan)
    cgo_neg = -cgo

    for name, panel in [("cgo_raw", cgo), ("cgo_neg", cgo_neg)]:
        pc = panel.dropna(how="all", axis=0)
        if pc.empty:
            continue
        ic_series = FactorEval.ic(pc, returns, min_stocks=50)
        results[name] = FactorEval.ic_summary(ic_series)
        results[name]["n_symbols"] = int(pc.shape[1])

    logger.info("  CGO: %s", {k: v.get("mean_ic") for k, v in results.items()})
    return results


def compute_industry_reversal(panels, returns):
    logger.info("Computing Industry Reversal ...")
    results = {}
    close = panels.get("close")
    if close is None:
        return results

    r5 = close.pct_change(5).shift(-5)
    ir = -r5
    ic_series = FactorEval.ic(ir, returns, min_stocks=50)
    results["industry_reversal_5d"] = FactorEval.ic_summary(ic_series)
    results["industry_reversal_5d"]["n_symbols"] = int(ir.shape[1])

    logger.info("  Industry Rev: %s", {k: v.get("mean_ic") for k, v in results.items()})
    return results


def run():
    t0 = time.time()
    out_dir = ensure_dir(OUT_DIR)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    logger.info("=" * 60)
    logger.info("Tier S/A Real Factor Mining Pipeline")
    logger.info("Run ID: %s", RUN_ID)
    logger.info("=" * 60)

    all_results = {}
    cache = FactorCache()

    panels = load_market_data(EVAL_START, EVAL_END)
    returns = load_returns(panels)
    if returns.empty:
        logger.error("No returns data available")
        return
    fin_data = load_financial_data()

    # Alpha191
    logger.info("")
    logger.info("[2a] Alpha191 IC Scan ...")
    alpha191_results = compute_alpha191_ic_summary(cache)
    if alpha191_results:
        sa = sorted(
            alpha191_results.items(), key=lambda x: x[1].get("mean_ic", 0), reverse=True
        )
        all_results["alpha191_top20"] = [{"factor": n, **s} for n, s in sa[:20]]
        all_results["alpha191_negative20"] = [{"factor": n, **s} for n, s in sa[-20:]]
        all_results["alpha191_n_evaluated"] = len(alpha191_results)

    all_results["cpv"] = compute_cpv_proxy(panels, returns)
    all_results["momentum_decomposition"] = compute_momentum_decomposition(
        panels, returns
    )
    all_results["cgo"] = compute_cgo_factor(panels, returns)
    all_results["industry_reversal"] = compute_industry_reversal(panels, returns)

    # GP/A (cross-sectional)
    logger.info("")
    logger.info("[2e] GP/A (cross-sectional) ...")
    inc = fin_data.get("financial_income")
    bal = fin_data.get("financial_balance")
    if inc is not None and bal is not None:
        inc_l = inc.groupby("symbol").last().reset_index()
        bal_l = bal.groupby("symbol").last().reset_index()
        m = inc_l.merge(bal_l[["symbol", "total_assets"]], on="symbol", how="inner")
        m["gp_a"] = (m["operating_revenue"] - m["operating_cost"]) / m[
            "total_assets"
        ].replace(0, np.nan)
        gp_df = m[["symbol", "gp_a"]].dropna()
        ret_last = returns.iloc[-20:].mean()
        common = gp_df["symbol"].values
        ret_s = ret_last[ret_last.index.isin(common)]
        gp_s = gp_df.set_index("symbol").loc[ret_s.index, "gp_a"]
        ic_val = gp_s.corr(ret_s, method="spearman") if len(gp_s) > 30 else None
        all_results["gpa"] = {
            "gp_a_cs": {
                "mean_ic": round(float(ic_val), 6) if ic_val is not None else None,
                "n_symbols": len(gp_s),
            }
        }

    # EBIT/EV (cross-sectional)
    logger.info("")
    logger.info("[2f] EBIT/EV (cross-sectional) ...")
    indics = fin_data.get("finance_indicators")
    if indics is not None and bal is not None:
        ind_l = indics.groupby("symbol").last().reset_index()
        bal_l2 = bal.groupby("symbol").last().reset_index()
        mcap = panels.get("market_cap")
        if mcap is not None:
            mcap_l = mcap.iloc[-5:].mean()
            m2 = ind_l.merge(
                bal_l2[["symbol", "total_liabilities", "cash_equivalents"]],
                on="symbol",
                how="inner",
            )
            m2["ev"] = (
                m2["symbol"].map(mcap_l).fillna(0)
                + m2["total_liabilities"].fillna(0)
                - m2["cash_equivalents"].fillna(0)
            )
            m2["ebit_ev"] = m2["ebit"] / m2["ev"].replace(0, np.nan)
            ebv_df = m2[["symbol", "ebit_ev"]].dropna()
            common = ebv_df["symbol"].values
            ret_s = ret_last[ret_last.index.isin(common)]
            ev_s = ebv_df.set_index("symbol").loc[ret_s.index, "ebit_ev"]
            ic2 = ev_s.corr(ret_s, method="spearman") if len(ev_s) > 30 else None
            all_results["ebit_ev"] = {
                "ebit_ev_cs": {
                    "mean_ic": round(float(ic2), 6) if ic2 is not None else None,
                    "n_symbols": len(ev_s),
                }
            }

    # Ranking
    ranked = []
    for domain, factors in all_results.items():
        if isinstance(factors, list):
            for item in factors:
                ranked.append((domain, item.get("factor", ""), item.get("mean_ic", 0)))
        elif isinstance(factors, dict):
            for name, stats in factors.items():
                if isinstance(stats, dict) and "mean_ic" in stats:
                    ranked.append((domain, name, stats.get("mean_ic", 0)))
    ranked.sort(key=lambda x: -(x[2] if x[2] is not None else 0))

    # Save results
    import subprocess as sp

    git_sha = sp.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    result_data = {
        "run_id": RUN_ID,
        "eval_start": EVAL_START,
        "eval_end": EVAL_END,
        "timestamp": datetime.now().isoformat(),
        "all_results": all_results,
        "ranked_factors": [
            {
                "domain": d,
                "factor": f,
                "mean_ic": round(ic, 6) if ic is not None else None,
            }
            for d, f, ic in ranked
        ],
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(
            {
                "run_id": RUN_ID,
                "command": "python scripts/tier_s_mine_real_factors.py",
                "start_time": datetime.now().isoformat(),
                "exit_code": 0,
                "git_sha": git_sha,
            },
            f,
            indent=2,
        )

    # Report
    lines = [
        "# Tier S/A 真因子挖掘报告",
        "",
        f"**Run ID**: {RUN_ID}",
        "**Eval**: " + EVAL_START + " -> " + EVAL_END,
        "",
        "---",
        "",
        "## Ranking (mean_IC descending)",
        "",
        "| Rank | Domain | Factor | mean_IC |",
        "|---|---|---|---|",
    ]
    for i, (d, f, ic) in enumerate(ranked[:30], 1):
        lines.append(f"| {i} | {d} | {f} | {ic if ic is not None else 'N/A'} |")

    lines += [
        "",
        "---",
        "",
        "## Alpha191 (" + str(all_results.get("alpha191_n_evaluated", 0)) + "/191)",
        "",
        "### Top 20",
        "| Factor | mean_IC | IR | t_stat | p_value | pos_pct | n_days |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in all_results.get("alpha191_top20", []):
        lines.append(
            f"| {item['factor']} | {item.get('mean_ic', 'N/A')} | {item.get('ir', 'N/A')} | {item.get('t_stat', 'N/A')} | {item.get('p_value', 'N/A')} | {item.get('pos_pct', 'N/A')} | {item.get('n_days', 'N/A')} |"
        )

    lines += [
        "",
        "### Negative 20 (IC < 0)",
        "| Factor | mean_IC | IR | n_days |",
        "|---|---|---|---|",
    ]
    for item in all_results.get("alpha191_negative20", []):
        lines.append(
            f"| {item['factor']} | {item.get('mean_ic', 'N/A')} | {item.get('ir', 'N/A')} | {item.get('n_days', 'N/A')} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Novel Factors",
        "",
    ]

    for domain_key, domain_label in [
        ("cpv", "CPV Price-Volume Correlation"),
        ("momentum_decomposition", "Momentum Decomposition"),
        ("cgo", "CGO Disposition Effect"),
        ("industry_reversal", "Industry Reversal"),
        ("gpa", "GP/A Gross Profitability"),
        ("ebit_ev", "EBIT/EV Enterprise Multiple"),
    ]:
        res = all_results.get(domain_key, {})
        if res:
            lines += [
                f"### {domain_label}",
                "",
                "| Factor | mean_IC | IR | n_days/symbols |",
                "|---|---|---|---|",
            ]
            for name, stats in res.items():
                nd = stats.get("n_days", stats.get("n_symbols", "N/A"))
                lines.append(
                    f"| {name} | {stats.get('mean_ic', 'N/A')} | {stats.get('ir', 'N/A')} | {nd} |"
                )
            lines.append("")

    with open(out_dir / "report.md", "w") as f:
        f.write("\n".join(lines))

    elapsed = time.time() - t0
    logger.info("Done in %.1fs -> %s", elapsed, out_dir)
    print()
    print("Done -> " + str(out_dir))
    print("  report.md, result.json, manifest.json")


if __name__ == "__main__":
    run()
