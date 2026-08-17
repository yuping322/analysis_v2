#!/usr/bin/env python3
"""
CPV Factor IC Evaluation using project daily data.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "docs" / "research" / "cpv_ic_report.md"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("eval_cpv_ic")
warnings.filterwarnings("ignore")


def get_csi500_symbols() -> list[str]:
    sys.path.insert(0, str(PROJECT_ROOT / "analysis_v2"))
    from analysis_v2.core.symbols import get_stock_pool

    syms = get_stock_pool("ZZ500")
    if syms:
        logger.info("Got %d CSI 500 constituents", len(syms))
        return syms
    msg = "Failed to get CSI 500 symbols"
    raise RuntimeError(msg)


def load_daily_data(symbols: list[str], start: str, end: str) -> dict:
    sys.path.insert(0, str(PROJECT_ROOT / "analysis_v2"))
    from analysis_v2.data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()
    data = {}
    for sym in tqdm(symbols, desc="Loading daily data", unit="stock"):
        try:
            df = ds.get_stock_daily(sym, start_date=start, end_date=end, adjust="qfq")
            if (
                df is not None
                and not df.empty
                and {"close", "volume"}.issubset(df.columns)
            ):
                df = df[["close", "volume"]].copy()
                df.index = pd.to_datetime(df.index)
                data[sym] = df
        except Exception as e:
            logger.debug("Failed %s: %s", sym, e)
    return data


def compute_cpv_factors(data: dict) -> dict:
    logger.info("Computing CPV factors ...")
    panels = {
        "pv_corr_5d": {},
        "pv_corr_10d": {},
        "pv_corr_ret_20d": {},
        "cpv_composite": {},
    }
    for sym, df in tqdm(data.items(), desc="Computing CPV", unit="stock"):
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        corr_5d = close.rolling(5, min_periods=5).corr(volume)
        corr_10d = close.rolling(10, min_periods=10).corr(volume)
        p_ret = close.pct_change(fill_method=None)
        v_ret = volume.pct_change(fill_method=None)
        corr_ret_20d = p_ret.rolling(20, min_periods=20).corr(v_ret)
        composite = pd.concat([corr_5d, corr_10d, corr_ret_20d], axis=1).mean(axis=1)
        panels["pv_corr_5d"][sym] = corr_5d
        panels["pv_corr_10d"][sym] = corr_10d
        panels["pv_corr_ret_20d"][sym] = corr_ret_20d
        panels["cpv_composite"][sym] = composite
    result = {}
    for name, sdict in panels.items():
        df = pd.DataFrame(sdict).sort_index().dropna(how="all")
        logger.info("  %s: %s", name, df.shape)
        result[name] = df
    return result


def compute_forward_returns(data: dict, horizon: int = 5) -> pd.DataFrame:
    all_rets = {}
    for sym, df in data.items():
        close = df["close"].astype(float)
        fwd = close.shift(-horizon) / close - 1
        all_rets[sym] = fwd.dropna()
    panel = pd.DataFrame(all_rets).sort_index()
    logger.info("Forward %dd returns: %s", horizon, panel.shape)
    return panel


def compute_spearman_ic(
    fp: pd.DataFrame, rp: pd.DataFrame, min_stocks: int = 20
) -> pd.Series:
    cd = fp.index.intersection(rp.index)
    cs = fp.columns.intersection(rp.columns).unique()
    if len(cd) < 10 or len(cs) < min_stocks:
        return pd.Series(dtype=float)
    f = fp.loc[cd, cs]
    r = rp.loc[cd, cs]
    ics = []
    for d in cd:
        fv = f.loc[d].dropna()
        rv = r.loc[d].reindex(fv.index).dropna()
        ci = fv.index.intersection(rv.index)
        if len(ci) < min_stocks:
            ics.append(np.nan)
        else:
            ic, _ = stats.spearmanr(fv[ci], rv[ci])
            ics.append(ic if not np.isnan(ic) else 0.0)
    return pd.Series(ics, index=cd, name="IC")


def evaluate(panels: dict, ret_panel: pd.DataFrame, start: str, end: str) -> dict:
    ret_in = ret_panel.loc[start:end]
    results = {}
    for name, panel in panels.items():
        panel_in = panel.loc[start:end]
        if panel_in.empty:
            results[name] = {"mean_ic": 0, "ic_ir": 0, "n_dates": 0}
            continue
        ic = compute_spearman_ic(panel_in, ret_in)
        valid = ic.dropna()
        if len(valid) < 10:
            results[name] = {"mean_ic": 0, "ic_ir": 0, "n_dates": len(valid)}
            continue
        mi = float(valid.mean())
        sd = float(valid.std())
        ir = mi / sd if sd > 1e-10 else 0.0
        hr = float((valid > 0).mean())
        r60 = valid.rolling(60, min_periods=20).mean()
        results[name] = {
            "mean_ic": round(mi, 5),
            "ic_std": round(sd, 5),
            "ic_ir": round(ir, 3),
            "hit_rate": round(hr, 4),
            "n_dates": len(valid),
            "n_symbols_avg": int(panel_in.notna().sum(axis=1).mean()),
            "max_roll_60": round(float(r60.max()), 5),
            "min_roll_60": round(float(r60.min()), 5),
        }
    return results


def generate_report(
    results: dict, n_total: int, start: str, end: str, note: str
) -> str:
    cpv = results.get("cpv_composite", {})
    mi = cpv.get("mean_ic", 0)
    ir = cpv.get("ic_ir", 0)

    fl = {
        "pv_corr_5d": "PV Corr 5d (level)",
        "pv_corr_10d": "PV Corr 10d (level)",
        "pv_corr_ret_20d": "PV Corr Ret 20d (return-return)",
        "cpv_composite": "**CPV Composite**",
    }

    lines = [
        "# CPV Factor IC Evaluation Report",
        "",
        f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d')}",
        "**Analyst**: Codex AI",
        "**Factor**: CPV Composite (Huatai High-Frequency Price-Volume Correlation)",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
    ]

    if abs(mi) > 0.03:
        lines.append(
            f"**|IC| = {abs(mi):.4f} > 0.03**: The CPV factor demonstrates statistically meaningful predictive power. Recommend CacheTable registration."
        )
    elif abs(mi) > 0.015:
        lines.append(
            f"**|IC| = {abs(mi):.4f} (0.015-0.03)**: Moderate predictive power. CacheTable optional."
        )
    else:
        lines.append(
            f"**|IC| = {abs(mi):.4f} < 0.015**: Limited predictive power on daily data. Minute data may yield stronger signal."
        )

    lines += [
        "",
        "## 2. Data Summary",
        "",
        "| Item | Value |",
        "|------|-------|",
        "| Factor family | CPV (Price-Volume Correlation) |",
        "| Data granularity | **Daily** (1-min needed for Huatai paper) |",
        "| Universe | CSI 500 constituents |",
        f"| Sample period | {start} ~ {end} |",
        "| Rebalance horizon | 5-day forward return |",
        "| IC method | Cross-sectional Spearman rank |",
        f"| Total symbols | {n_total} |",
        f"| Avg symbols/date | {cpv.get('n_symbols_avg', 'N/A')} |",
        f"| Evaluation dates | {cpv.get('n_dates', 0)} |",
        "",
        f"> **Note**: {note}",
        "",
        "## 3. IC Results",
        "",
        "| Factor | Mean IC | IC Std | IC IR | Hit Rate | 60d Max | 60d Min | Dates |",
        "|--------|---------|--------|-------|----------|---------|---------|-------|",
    ]

    for name, label in fl.items():
        r = results.get(name, {})
        lines.append(
            f"| {label} | {r.get('mean_ic', 0):.4f} | {r.get('ic_std', 0):.4f} | "
            f"{r.get('ic_ir', 0):.3f} | {r.get('hit_rate', 0):.2%} | "
            f"{r.get('max_roll_60', 0):.4f} | {r.get('min_roll_60', 0):.4f} | "
            f"{r.get('n_dates', 0):.0f} |"
        )

    lines += [
        "",
        "## 4. Interpretation",
        "",
        f"- **Mean IC**: {mi:+.4f} ({'positive' if mi > 0 else 'negative'} correlation with future returns)",
        f"- **IC IR**: {ir:.3f} ({'good' if ir > 0.3 else 'moderate' if ir > 0.15 else 'low'} stability)",
        f"- **Hit Rate**: {cpv.get('hit_rate', 0):.1%}",
        "",
        "## 5. Minimum Data Granularity: 1-minute bars",
        "",
        "The Huatai paper computes intraday PV correlation using 1-min bars.",
        "The current `analysis_v2/factors/cpv.py` uses daily data as simplification.",
        "",
        "For full paper methodology:",
        "1. Each stock-day: Pearson corr(1-min close ret, 1-min vol change)",
        "2. Aggregate daily with 5d/10d/20d rolling means",
        "3. CPV composite = mean of three rolling averages",
        "",
        "Minute data pipeline: `scripts/dl_cpv_minute_data.py` + `scripts/eval_cpv_minute.py`",
        "(requires working akshare API; currently blocked by connection errors)",
        "",
        "## 6. CacheTable Recommendation",
        "",
    ]

    if abs(mi) > 0.03:
        lines += [
            "**RECOMMEND registration**:",
            "```python",
            "from analysis_v2.data.cache_table import CacheTable",
            "CacheTable.register(",
            '    name="cpv_minute_1min",',
            '    path="data_cache/cpv_minute/",',
            '    description="CSI 500 1-min bar data for CPV factor",',
            ")",
            "```",
        ]
    else:
        lines.append(
            f"**NOT recommended** yet: |IC| = {abs(mi):.4f} <= 0.03. Defer until minute data available."
        )

    lines += [
        "",
        "## 7. Next Steps",
        "",
        "1. Restore akshare minute API access",
        "2. `python scripts/dl_cpv_minute_data.py --limit 500`",
        "3. `python scripts/eval_cpv_minute.py` for intraday evaluation",
        "4. Compare daily vs intraday CPV IC",
        "5. Register CacheTable if intraday |IC| > 0.03",
    ]

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-07-01")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--symbols", type=int, default=0)
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  CPV Factor IC Evaluation")
    print(f"  CSI 500 | {args.start} ~ {args.end} | {args.horizon}d forward")
    print("=" * 60)

    symbols = get_csi500_symbols()
    if args.symbols > 0:
        symbols = symbols[: args.symbols]
    print(f"\n  Symbols: {len(symbols)}")

    data = load_daily_data(symbols, args.start, args.end)
    print(f"  Loaded: {len(data)}/{len(symbols)} stocks")

    if len(data) < 30:
        logger.error("Need >= 30 stocks, got %d", len(data))
        sys.exit(1)

    panels = compute_cpv_factors(data)
    fwd_ret = compute_forward_returns(data, horizon=args.horizon)

    print("\n  Evaluating IC ...")
    results = evaluate(panels, fwd_ret, args.start, args.end)

    print("\n  --- IC Results ---")
    for name, r in results.items():
        print(
            f"  {name:25s}: IC={r.get('mean_ic', 0):+.4f}  IR={r.get('ic_ir', 0):.3f}  hit={r.get('hit_rate', 0):.2%}  n={r.get('n_dates', 0)}"
        )

    note = (
        "This eval uses the project's daily OHLCV data. "
        "Huatai paper requires 1-min intraday bars. "
        "akshare.stock_zh_a_hist_min_em returned connection errors. "
        "Minute pipeline scripts ready for when API recovers."
    )

    report = generate_report(results, len(symbols), args.start, args.end, note)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\n  Report: {REPORT_PATH}")

    mi = results.get("cpv_composite", {}).get("mean_ic", 0)
    print(
        f"\n  >>> |IC| = {abs(mi):.4f} -> {'REGISTER CacheTable' if abs(mi) > 0.03 else 'NOT recommended yet'}"
    )


if __name__ == "__main__":
    main()
