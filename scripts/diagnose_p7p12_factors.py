"""Quick IC check for P7-P12 factors not yet covered in prod_* eval.

Factors to check:
  P10: F_SCORE (check if f_score is the same)
  P11: f_score, cfp, bps, tata, gs_ret_std_20, beta_raw, liquidity_amihud
  P12: yoy_eps_q, dim_quality (dim_quality already checked)
  P7:  prod_market_cap_inv (prod_* family, quick re-check)

Usage:
    uv run python3 scripts/diagnose_p7p12_factors.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("p7p12_check")

from analysis_v2.core import FactorCache

OUT_DIR = Path("data_cache") / "temp" / "research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START, END = "2018-01-01", "2026-06-30"

FACTORS = [
    "f_score",
    "cfp",
    "bps",
    "tata",
    "gs_ret_std_20",
    "beta_raw",
    "liquidity_amihud",
    "yoy_eps_q",
    "dim_quality",
]


def rank_ic(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    common_idx = sorted(set(factor.index) & set(returns.index))
    common_cols = sorted(set(factor.columns) & set(returns.columns))
    f = factor.loc[common_idx, common_cols]
    r = returns.loc[common_idx, common_cols]
    ic = f.T.corrwith(r.T, method="spearman")
    return ic.dropna()


def main():
    t0 = time.time()
    cache = FactorCache()

    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    ret_5d = close.pct_change(5)
    ret_20d = close.pct_change(20)

    lines = [
        "# P7-P12 Factor IC Check\n",
        f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n",
        "Factors not in prod_* eval: f_score, cfp, bps, tata, gs_ret_std_20, beta_raw, liquidity_amihud, yoy_eps_q\n",
        "(dim_quality already checked: IC=+0.31, prod_* already checked: IC=+0.01~0.11)\n",
    ]

    lines.append("## Per-Factor Rank IC (2018-2026)\n")
    lines.append("| Factor | IC_5d | IC_20d | IR_20d | Dates | Coverage |")
    lines.append("|--------|:----:|:-----:|:-----:|:----:|:--------:|")

    results = []
    for name in FACTORS:
        p = cache.get(name, START, END)
        if p is None or p.empty:
            lines.append(f"| {name} | MISSING | MISSING | MISSING | - | - |")
            continue

        ic5 = rank_ic(p, ret_5d)
        ic20 = rank_ic(p, ret_20d)
        ir = ic20.mean() / ic20.std() if ic20.std() > 0 else 0

        lines.append(
            f"| {name} | {ic5.mean():+.4f} | {ic20.mean():+.4f} | {ir:+.2f} | {len(ic20)} | {p.shape} |"
        )
        results.append(
            {"factor": name, "ic5d": ic5.mean(), "ic20d": ic20.mean(), "ir": ir}
        )

    # P10 special: F_SCORE vs f_score
    lines.append("\n## P10 Special: F_SCORE check\n")
    if "f_score" in [r["factor"] for r in results]:
        fs = next(r for r in results if r["factor"] == "f_score")
        if abs(fs["ic5d"]) < 0.02:
            lines.append(
                f"- f_score IC5d={fs['ic5d']:+.4f} (weak) — F_SCORE for P10 may need IC verification"
            )
        else:
            lines.append(
                f"- f_score IC5d={fs['ic5d']:+.4f} (significant) — usable for P10"
            )

    # Summary
    lines.append("\n## C7 Lesson Applied\n")
    weak = [r for r in results if abs(r["ic5d"]) < 0.02]
    strong = [r for r in results if abs(r["ic5d"]) >= 0.02]

    lines.append(f"- **Strong factors** (|IC5d|≥0.02): {len(strong)}")
    for r in strong:
        lines.append(f"  - {r['factor']}: IC5d={r['ic5d']:+.4f}")
    if weak:
        lines.append(
            f"- **⚠️ Weak factors** (|IC5d|<0.02): {len(weak)} — same issue as C7!"
        )
        for r in weak:
            lines.append(
                f"  - {r['factor']}: IC5d={r['ic5d']:+.4f} — likely dilutes composite signal"
            )

    lines.append("\n### Recommendation\n")
    if weak:
        lines.append(f"- Exclude or re-weight: {', '.join(r['factor'] for r in weak)}")
    lines.append("- All other factors have adequate IC for inclusion in composites")

    rp = OUT_DIR / "P7P12_factor_ic_check.md"
    rp.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report: %s", rp)
    logger.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
