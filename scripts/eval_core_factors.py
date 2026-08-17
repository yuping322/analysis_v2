#!/usr/bin/env python3
"""验证 A 股核心因子有效性 — 最少代码做 IC 评估

用法:
  uv run python3 scripts/eval_core_factors.py
"""

from __future__ import annotations

import time
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

START = "2024-01-01"
END = "2026-07-06"


def main():
    t0 = time.time()
    cache = FactorCache()

    avail = set(cache.list_available(START, END))
    print(f"可用因子: {len(avail)} 个")

    candidate_groups = {
        "动量": [
            f
            for f in avail
            if any(x in f for x in ["mom_", "factor_momentum", "reversal"])
        ],
        "波动率": [
            f
            for f in avail
            if any(x in f for x in ["hist_vol_", "atr_", "volatility_", "vol_ratio"])
        ],
        "量价": [
            f
            for f in avail
            if any(
                x in f for x in ["pv_corr", "vwap_", "corr_", "volume_std", "price_vol"]
            )
        ],
        "价值": [
            f
            for f in avail
            if any(
                x in f
                for x in [
                    "pb_ratio",
                    "pe_ratio",
                    "pe_ttm",
                    "pb_ttm",
                    "dv_ratio",
                    "ps_ratio",
                ]
            )
        ],
        "质量": [
            f
            for f in avail
            if any(
                x in f
                for x in [
                    "quality_",
                    "f_score",
                    "dim_quality",
                    "defense_quality",
                    "liq_score",
                ]
            )
        ],
        "资金流": [
            f
            for f in avail
            if any(
                x in f for x in ["fund_flow", "funds_inflow", "north_", "smart_money"]
            )
        ],
        "换手": [
            f
            for f in avail
            if any(x in f for x in ["turnover", "liquidity_amihud", "davol_", "cmf_"])
        ],
        "AI Gen": [f for f in avail if f.startswith("ai_")],
        "截面": [
            f
            for f in avail
            if any(x in f for x in ["beta", "barra_", "size_", "bk2p_"])
        ],
        "alpha101": [f for f in avail if f.startswith("alpha101_")],
        "alpha191": [f for f in avail if f.startswith("alpha191_")],
    }

    for gname, factors in candidate_groups.items():
        if not factors:
            continue
        print(f"\n\n{'=' * 70}")
        print(f"  {gname} ({len(factors)} 因子)")
        print(f"{'=' * 70}")

        ohlcv = cache.load_market_panel(START, END)
        close = ohlcv["close"]
        returns = close.pct_change(fill_method=None).shift(-1)
        ev = FactorEval()

        results = []
        for name in factors:
            try:
                panel = cache.get(name, START, END)
                if panel is None or panel.empty:
                    continue
                ic_series = ev.ic(panel, returns)
                ic = ic_series.dropna()
                if ic.empty:
                    continue
                s = ev.ic_summary(ic)
                results.append(
                    {
                        "factor": name,
                        "ic_mean": round(s["mean_ic"], 4),
                        "ic_ir": round(s["ir"], 2),
                        "pos_pct": round(s["pos_pct"], 2),
                        "p_val": round(s["p_value"], 4),
                        "n": len(ic),
                    }
                )
            except Exception as e:
                continue

        if results:
            df = pd.DataFrame(results).sort_values("ic_mean", ascending=False)
            print("\n  Top:")
            print(df.head(5).to_string(index=False))
            print("  Bottom:")
            print(df.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
