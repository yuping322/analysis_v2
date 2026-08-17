"""
News V2 因子 IC 快速评估
"""

import os
import sys
import warnings

os.environ["ANALYSIS_LOG_LEVEL"] = "ERROR"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

import importlib as _il

# Direct import to bypass broken lazy loader (financials module has syntax error)
_factor_mod = _il.import_module(".news_v2_factors", "analysis_v2.factors")
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.data import get_stock_daily
from analysis_v2.factors.base import FactorRegistry

FACTOR_NAMES = [
    "evt_earnings_signal",
    "evt_restructuring_signal",
    "evt_dividend_signal",
    "evt_contract_signal",
    "evt_rating_signal",
    "evt_insider_signal",
    "evt_regulatory_signal",
    "evt_policy_signal",
    "evt_capital_raising_signal",
    "evt_negative_composite",
    "announce_pos_trend",
    "announce_neg_burst",
    "announce_good_bad_ratio",
    "analyst_target_upside",
    "analyst_target_disp",
    "analyst_target_rev",
    "policy_ind_benefit",
    "policy_ind_momentum",
    "policy_first_mention",
    "ind_leading",
    "ind_heat_rank_change",
    "ind_concept_cross",
    "ind_pos_heat",
    "news_dispersion",
    "news_consensus",
    "news_acceleration",
    "news_reversal_5d",
    "news_extreme",
    "news_vol_decay",
    "news_vol_accel",
    "news_src_cnt_trend",
    "news_skew_proxy",
    "np_sent_divergence",
    "np_vol_mismatch",
    "np_heat_mismatch",
    "np_good_priced",
    "np_bad_priced",
    "evt_drift_5d",
    "evt_drift_20d",
    "evt_decay",
    "trail_evt_30d",
    "trail_evt_60d",
    "mcomposite_score",
]

SYMBOLS = [
    "000001.SZ",
    "000002.SZ",
    "000858.SZ",
    "600519.SH",
    "601318.SH",
    "000333.SZ",
    "002594.SZ",
    "300750.SZ",
    "000300.SH",
    "000905.SH",
    "600036.SH",
    "601166.SH",
    "000725.SZ",
    "002714.SZ",
    "300059.SZ",
    "600900.SH",
    "600276.SH",
    "002352.SZ",
    "000651.SZ",
    "601012.SH",
]

END = "2026-07-05"
START = "2026-01-01"

print("Loading close data...", flush=True)
close_panel = pd.DataFrame()
for sym in SYMBOLS:
    df = get_stock_daily(sym, end_date=END, count=400, adjust="qfq")
    if df is not None and not df.empty:
        if "date" in df.columns:
            df = df.set_index("date")
        close_panel[sym] = df["close"]
close_panel = close_panel.sort_index()
ret_5d = close_panel.pct_change(5)

eval = FactorEval()
results = []

for fn in FACTOR_NAMES:
    try:
        f = FactorRegistry.get(fn)
    except ValueError:
        continue

    print(f"  {fn} ...", end=" ", flush=True)
    try:
        r = f.compute_batch(
            SYMBOLS, end_date=END, start_date=START, include_broadcast=True
        )
    except Exception as e:
        print(f"ERR: {e}")
        continue

    if r is None or r.empty:
        print("empty")
        continue

    dates = sorted(set(r.index) & set(ret_5d.index))
    if len(dates) < 5:
        print("<5d")
        continue

    ic_vals = []
    for d in dates:
        fv = r.loc[d]
        rv = ret_5d.loc[d]
        mask = fv.notna().values & rv.notna().values
        if mask.sum() >= 5:
            ic = fv[mask].corr(rv[mask], method="spearman")
            if not np.isnan(ic):
                ic_vals.append(ic)

    if len(ic_vals) >= 3:
        mean_ic = np.mean(ic_vals)
        std_ic = np.std(ic_vals)
        ir = mean_ic / std_ic if std_ic > 0 else 0.0
        pos = sum(1 for x in ic_vals if x > 0)
        results.append((fn, mean_ic, std_ic, ir, pos / len(ic_vals), len(ic_vals)))
        print(f"IC={mean_ic:.4f} IR={ir:.2f} n={len(ic_vals)}")
    else:
        print("<3IC")

print(f"\n{'=' * 60}")
print("News V2 因子 IC 评估结果")
print(f"{'=' * 60}")
print(f"期: {START} ~ {END}, 股票: {len(SYMBOLS)}")
print(f"\n{'因子':30s} {'MeanIC':>8s} {'Std':>8s} {'IR':>8s} {'Pos%':>6s} {'N':>4s}")
print("-" * 66)
results.sort(key=lambda x: x[1], reverse=True)
for fn, mic, sic, ir, pp, n in results:
    print(f"{fn:30s} {mic:>8.4f} {sic:>8.4f} {ir:>8.2f} {pp * 100:>5.1f}% {n:>4d}")
print(f"\n正 IC: {sum(1 for x in results if x[1] > 0)}/{len(results)}")
if results:
    print(f"Top 5: {', '.join(x[0] for x in results[:5])}")
    print(f"Bottom 5: {', '.join(x[0] for x in results[-5:])}")
