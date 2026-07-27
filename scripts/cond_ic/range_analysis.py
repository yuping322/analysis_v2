"""57 因子 10 分位分组收益分析 (单调性 + spread)。

合并自原 cond_ic/range_analysis.py，monotonicity 已抽到 _common。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from _common import monotonicity

from analysis_v2.api import group_returns, load_market_data
from analysis_v2.core import FactorCache

FINANCIAL_FACTORS = [
    "roa1",
    "roa2",
    "grossprofit",
    "gross_profitability",
    "delta_margin",
    "yoy_eps",
    "yoy_roe",
    "yoy_bps",
    "yoy_ocfps",
    "yoy_op",
    "yoy_np_q",
    "yoy_or_q",
    "yoy_op_q",
    "yoy_orps",
    "yoy_tot_equity",
    "yoy_total_assets",
    "total_asset_growth_rate",
    "net_asset_growth_rate",
    "pbratio",
    "pb_ratio",
    "pe_ratio",
    "market_cap",
    "circulating_market_cap",
    "current_ratio",
    "super_quick_ratio",
    "quick_ratio",
    "debt_to_equity_ratio",
    "debt_to_asset_ratio",
    "debt_asset_ratio",
    "equity_ratio",
    "lt_debt_to_working_capital_ratio",
    "leverage",
    "fixed_asset_ratio",
    "intangible_asset_ratio",
    "operating_assets",
    "financial_liability_ratio",
    "long_term_debt_ratio",
    "long_term_debt_to_asset_ratio",
    "cash_to_current_liability",
    "moneycap_assets",
    "accrual",
    "delta_roe",
    "delta_roa1",
    "delta_roa2",
    "delta_lever",
    "dlta_liquid",
    "delta_turn",
    "f_score",
    "m_score",
    "sue",
    "altman_z",
    "rfscore7",
    "maximum_margin",
    "bps",
    "net_asset_per_share",
    "retained_earnings",
    "net_debt",
]


def main() -> None:
    t0 = time.time()
    cache = FactorCache()
    start, end = "2024-01-01", "2026-07-01"

    avail = set(cache.list_available(start, end))
    factors = [f for f in FINANCIAL_FACTORS if f in avail]
    print(f"可用因子: {len(factors)}/{len(FINANCIAL_FACTORS)}")

    md = load_market_data(start, end)
    close = md.get("close", pd.DataFrame())
    returns = close.pct_change().shift(-1)

    results = []
    for fi, fname in enumerate(factors):
        try:
            gr = group_returns(fname, returns, start, end, n_groups=10)
            if not isinstance(gr, pd.DataFrame) or len(gr) == 0:
                continue
            means = gr["mean"].values
            mono = monotonicity(means)
            best_group = int(np.argmax(np.abs(means)))
            best_mean = means[best_group]
            direction = "positive" if best_mean > 0 else "negative"
            results.append(
                {
                    "factor": fname,
                    "monotonicity": mono,
                    "optimal_group": best_group,
                    "optimal_return": f"{best_mean * 100:.3f}%",
                    "direction": direction,
                    "group_0_return": f"{means[0] * 100:.3f}%",
                    "group_9_return": f"{means[-1] * 100:.3f}%",
                    "spread": f"{(means[-1] - means[0]) * 100:.3f}%",
                    "cum_ret_g0": f"{gr['cum_return'].iloc[0] * 100:.1f}%"
                    if "cum_return" in gr.columns
                    else "",
                    "cum_ret_g9": f"{gr['cum_return'].iloc[-1] * 100:.1f}%"
                    if "cum_return" in gr.columns
                    else "",
                }
            )
        except Exception as e:
            results.append(
                {
                    "factor": fname,
                    "monotonicity": f"ERROR: {e}",
                    "optimal_group": -1,
                    "optimal_return": "",
                    "direction": "",
                    "group_0_return": "",
                    "group_9_return": "",
                    "spread": "",
                    "cum_ret_g0": "",
                    "cum_ret_g9": "",
                }
            )

        if (fi + 1) % 10 == 0:
            print(f"  [{fi + 1}/{len(factors)}] {fname} ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(results)
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "factor_range_analysis.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] {csv_path} ({len(df)} rows, {time.time() - t0:.0f}s)")

    if df.empty:
        return
    print("\n===== 单调递减因子 (高值=低收益) =====")
    for _, r in df[df["monotonicity"] == "mono_decreasing"].iterrows():
        print(
            f"  {str(r['factor'])[:22]:<22} spread={r['spread']} best={r['optimal_group']} dir={r['direction']}"
        )
    print("\n===== 单调递增因子 (高值=高收益) =====")
    for _, r in df[df["monotonicity"] == "mono_increasing"].iterrows():
        print(
            f"  {str(r['factor'])[:22]:<22} spread={r['spread']} best={r['optimal_group']} dir={r['direction']}"
        )
    print("\n===== 凸/凹形 (中间最佳) =====")
    for _, r in df[df["monotonicity"].isin(["convex", "concave"])].iterrows():
        print(
            f"  {str(r['factor'])[:22]:<22} {r['monotonicity']} best={r['optimal_group']} spread={r['spread']}"
        )


if __name__ == "__main__":
    main()
