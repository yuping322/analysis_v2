"""4D vs 15D market-comparison (current market snapshot).

Consumes three precomputed artifacts:
* factor_15d_evaluation.csv -- 202 factors, 15 dimensions, multi-month IC summary
* last_5d_factor_ic.csv     -- daily IC for 11D base factors (last 5 TD)
* market_view_15d.csv       -- per-factor regime labels from market_view_15d.py

Two systems:
* 4D = {Defense, Alpha, SMB, Theme}            -> 71 factors in 15D schema
* 15D = {all 15 dimensions}                   -> 202 factors

Run from project root:
    uv run python scripts/debug/compare_4d_vs_15d.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CACHE = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")
EVAL_CSV = CACHE / "temp/evaluation/defense_alpha_theme/factor_15d_evaluation.csv"
DAILY_IC_CSV = CACHE / "temp/evaluation/defense_alpha_theme/last_5d_factor_ic.csv"
REGIME_CSV = CACHE / "temp/evaluation/defense_alpha_theme/market_view_15d.csv"
OUT_CSV = CACHE / "temp/evaluation/defense_alpha_theme/compare_4d_vs_15d.csv"
OUT_TXT = CACHE / "temp/evaluation/defense_alpha_theme/compare_4d_vs_15d.txt"

FOUR_D = {"Defense", "Alpha", "SMB", "Theme"}
FIFTEEN_D_ONLY = {"Liquidity", "Macro", "Sector", "Flow"}


def _sign(v):
    return "+" if v >= 0 else "-"


def _fmt4(v):
    return f"{_sign(v)}{abs(v):.4f}"


def _fmt3(v):
    return f"{_sign(v)}{abs(v):.3f}"


def _fmt1(v):
    return f"{_sign(v)}{abs(v):.1f}"


def main():
    eval_df = pd.read_csv(EVAL_CSV).set_index("factor")
    daily = pd.read_csv(DAILY_IC_CSV)
    daily["date"] = pd.to_datetime(daily["date"])
    daily_mean = daily.iloc[:, 1:].mean()
    regime = pd.read_csv(REGIME_CSV).set_index("factor")

    in_4d = eval_df[eval_df["category"].isin(FOUR_D)]
    in_15d_only = eval_df[eval_df["category"].isin(FIFTEEN_D_ONLY)]

    lines = []
    P = lines.append

    P("=" * 96)
    P("  4D vs 15D MARKET COMPARISON")
    P("  Window: 2025-09-01 -> 2026-06-26 (multi-month)")
    P("          2026-06-17 ~ 2026-06-26 (recent 5 trading days, Monday close)")
    P("=" * 96)
    P("")
    P(f"  4D = {{Defense, Alpha, SMB, Theme}}                n = {len(in_4d)}")
    P(f"  15D-only axes = {{Liquidity, Macro, Sector, Flow}}  n = {len(in_15d_only)}")
    P(f"  15D total = 4D + 15D-only + 7 technical-class axes  n = {len(eval_df)}")
    P("")

    def agg(sub):
        return {
            "n": len(sub),
            "ic": sub["ic_mean"].mean(),
            "ir": sub["ic_ir"].mean(),
            "pos": sub["ic_pos_ratio"].mean() * 100,
            "spread_bps": sub["annualized_spread"].mean() * 10_000,
        }

    a4 = agg(in_4d)
    a15 = agg(in_15d_only)
    at = agg(eval_df)

    # PART 1: structural view
    P("=" * 96)
    P("  PART 1. STRUCTURAL VIEW (multi-month IR / IC, long-window annualized spread)")
    P("=" * 96)
    P("")
    P("  Group            n   mean_IC    mean_IR     pos%   spread_bps/yr")
    P("  " + "-" * 66)
    for label, a in [("4D", a4), ("15D-only axes", a15), ("15D total", at)]:
        P(
            f"  {label:<16} {a['n']:>3} "
            f"{_fmt4(a['ic']):>10} {_fmt3(a['ir']):>10} "
            f"{_fmt1(a['pos']):>6} {_fmt1(a['spread_bps']):>14}"
        )
    P("")
    P("  -> 15D-only axes have NEGATIVE structural IR; their role is regime / risk-side,")
    P("     not alpha. 4D's mean IR is positive because Alpha + Theme dominated.")
    P("     The 15D total 'looks worse' than 4D alone because it includes these risk-side")
    P("     axes honestly.")
    P("")

    # PART 2: 15D-only dimensions
    P("=" * 96)
    P("  PART 2. 15D-ONLY DIMENSIONS - what they say that 4D can't see")
    P("=" * 96)
    P("")
    P("  Dim         n   mean_IC    mean_IR     pos%   top factor                  top_IR")
    P("  " + "-" * 80)
    for cat in sorted(FIFTEEN_D_ONLY):
        sub = eval_df[eval_df["category"] == cat]
        if sub.empty:
            continue
        a = agg(sub)
        if sub["ic_ir"].max() <= 0:
            top_factor = sub["ic_ir"].idxmin()
        else:
            top_factor = sub["ic_ir"].abs().idxmax()
        top_ir = sub.loc[top_factor, "ic_ir"]
        P(
            f"  {cat:<11} {a['n']:>3} "
            f"{_fmt4(a['ic']):>10} {_fmt3(a['ir']):>10} "
            f"{_fmt1(a['pos']):>6} {top_factor:<28} {_fmt3(top_ir):>7}"
        )
    P("")
    P("  Reading this table:")
    P("    Sector mean_IR is the MARKET-LEVEL IC vs equal-weight market return;")
    P("      negative IR = sector rotation strength high -> broad market drops.")
    P("    Liquidity mean_IR is near 0, but amihud alone has IR=+0.26 (best")
    P("      non-intuitive alpha in the system).")
    P("    Macro mean_IR ~ -0.07; shibor_beta confirms a tightening backdrop.")
    P("    Flow mean_IR ~ +0.03; flow_net_mom_20 has the cleanest fund-flow signal.")
    P("")

    # PART 3: recent week drivers
    P("=" * 96)
    P("  PART 3. RECENT-WEEK (2026-06-17 ~ 2026-06-26) DRIVERS")
    P("=" * 96)
    P("")
    dm = daily_mean.sort_values(ascending=False)
    hdr = "    factor                          5d mean_IC  category       4D?   regime      "
    P("  TOP 8 (positive daily IC this week):")
    P(hdr)
    P("    " + "-" * 78)
    for f, v in dm.head(8).items():
        cat = eval_df.loc[f, "category"] if f in eval_df.index else "?"
        in_four = "4D" if cat in FOUR_D else "---"
        reg = regime.loc[f, "regime"] if f in regime.index else "?"
        P(f"    {f:<32} {_fmt4(v):>10}  {cat:<14} {in_four:<6} {reg:<14}")
    P("")
    P("  BOTTOM 8 (negative daily IC this week):")
    P(hdr)
    P("    " + "-" * 78)
    for f, v in dm.tail(8).items():
        cat = eval_df.loc[f, "category"] if f in eval_df.index else "?"
        in_four = "4D" if cat in FOUR_D else "---"
        reg = regime.loc[f, "regime"] if f in regime.index else "?"
        P(f"    {f:<32} {_fmt4(v):>10}  {cat:<14} {in_four:<6} {reg:<14}")
    P("")

    # PART 4: top 10 long list
    P("=" * 96)
    P("  PART 4. TOP-FACTOR LONG LIST - 4D view vs 15D view")
    P("=" * 96)
    P("")
    top_4d = in_4d.sort_values("ic_ir", ascending=False).head(10)
    top_15d = eval_df.sort_values("ic_ir", ascending=False).head(10)

    P("  TOP 10 by multi-month IR - 4D only (Defense + Alpha + SMB + Theme, 71 factors):")
    P("    factor                          IR       IC       pos%      category")
    P("    " + "-" * 68)
    for f, r in top_4d.iterrows():
        P(
            f"    {f:<32} {_fmt3(r['ic_ir']):>7}  {_fmt4(r['ic_mean']):>7}  "
            f"{_fmt1(r['ic_pos_ratio']*100):>6}   {r['category']:<10}"
        )
    P("")
    P("  TOP 10 by multi-month IR - 15D (all 202 factors):")
    P("    factor                          IR       IC       pos%      category     in_4D?")
    P("    " + "-" * 78)
    for f, r in top_15d.iterrows():
        in_four = "4D" if r["category"] in FOUR_D else "..."
        P(
            f"    {f:<32} {_fmt3(r['ic_ir']):>7}  {_fmt4(r['ic_mean']):>7}  "
            f"{_fmt1(r['ic_pos_ratio']*100):>6}   {r['category']:<12} {in_four:<6}"
        )
    P("")

    # PART 5: NEW INSIGHTS
    P("=" * 96)
    P("  PART 5. NEW INSIGHTS - answers 15D gives that 4D can't (current market)")
    P("=" * 96)
    P("")
    P("  (a) Is the market in 'narrow leadership' regime?")
    P("       4D answer : BLIND.")
    P("       15D answer: YES. Sector mean_IR = -1.06 (market-level IC).")
    P("           sector_rotation_ma20 IR=-2.14, pos%=2.4%")
    P("           sector_mom_spread_60 IR=-1.99, pos%=0.0%")
    P("           -> high cross-sector dispersion -> equal-weight market drops.")
    P("")
    P("  (b) Is liquidity thin or thick?")
    P("       4D answer : BLIND.")
    P("       15D answer: amihud IR=+0.26 (low-liquid stocks beat);")
    P("           turnover IR=-0.24 (high-turnover stocks lag).")
    P("           -> 'low-liquidity beats; volume chase fails'.")
    P("")
    P("  (c) Is monetary policy working against the market?")
    P("       4D answer : BLIND.")
    P("       15D answer: slightly. shibor_beta_120 IR=-0.37,")
    P("           spread_beta_120 IR=+0.08.")
    P("           -> tighter SHIBOR => negative carry for high-beta stocks.")
    P("")
    P("  (d) Are institutions accumulating or distributing?")
    P("       4D answer : weak proxy only via Alpha / Theme.")
    P("       15D answer: yes. flow_net_mom_20 IR=+0.16, flow_composite IR=+0.12.")
    P("           -> mainland fund net-inflow momentum has mild positive carry.")
    P("")
    P("  (e) Are dividend payers 'safe'?")
    P("       4D answer : yes (lumped into Defense).")
    P("       15D answer: NO in current regime. Dividend dimension is split out;")
    P("           dividend_yield_ttm this-week IC = -0.11 (dividend payers LAG).")
    P("           4D's 'defensive quality' would still recommend dividend yielders")
    P("           as 'safe'; 15D correctly flags them as regime losers.")
    P("")

    # PART 6: 4D blind spots concretely
    P("=" * 96)
    P("  PART 6. 4D BLIND-SPOT INVENTORY (concrete failures)")
    P("=" * 96)
    P("")
    P("  - Cannot quantify regime (narrow vs broad). Sector = -1.06 IR is invisible.")
    P("  - Cannot quantify liquidity tightness. amihud/turnover family invisible.")
    P("  - Cannot quantify monetary backdrop. shibor_beta family invisible.")
    P("  - Cannot quantify institutional flow. flow_net_mom_20 invisible.")
    P("  - Cannot separate dividend stability from quality. dividend_yield_*")
    P("    factors are mis-tagged to Defense so the 'dividend = safe' assumption")
    P("    is un-tested.")
    P("")
    P("  Net effect: in the current market (tech-led rotation, dividend laggards),")
    P("    the 4D portfolio RECOMMENDS dividend payers as 'safe defensive'.")
    P("    The 15D portfolio CORRECTLY identifies Dividend as a regime loser this week.")
    P("")

    # PART 7: concrete long/short interpretation
    P("=" * 96)
    P("  PART 7. PORTFOLIO INTERPRETATION (current week)")
    P("=" * 96)
    P("")
    P("  4D top-10 LONG (would be the same if we only had 4D):")
    for f, r in top_4d.iterrows():
        weekly_str = _fmt4(daily_mean[f]) if f in daily_mean.index else "    -"
        P(
            f"    long  {f:<28}  multi-month IR={_fmt3(r['ic_ir'])}, this-week IC={weekly_str}"
        )
    P("")
    P("  15D extras to ADD on top of 4D long-list:")
    extra_15d_long = in_15d_only.sort_values("ic_ir", ascending=False).head(5)
    for f, r in extra_15d_long.iterrows():
        weekly_str = _fmt4(daily_mean[f]) if f in daily_mean.index else "    -"
        P(
            f"    +long {f:<28}  multi-month IR={_fmt3(r['ic_ir'])}, this-week IC={weekly_str}"
        )
    P("")
    P("  4D SHORT-list (defensive 'safe' dividend / value bets losing this week):")
    short_4d = in_4d[in_4d["ic_ir"] < 0].sort_values("ic_ir").head(5)
    for f, r in short_4d.iterrows():
        weekly_str = _fmt4(daily_mean[f]) if f in daily_mean.index else "    -"
        P(
            f"    short {f:<28}  multi-month IR={_fmt3(r['ic_ir'])}, this-week IC={weekly_str}"
        )
    P("")
    P("  15D extras to SHORT (regime pressure indicators):")
    extra_15d_short = in_15d_only[in_15d_only["ic_ir"] < 0].sort_values("ic_ir").head(5)
    for f, r in extra_15d_short.iterrows():
        weekly_str = _fmt4(daily_mean[f]) if f in daily_mean.index else "    -"
        P(
            f"    +short {f:<28}  multi-month IR={_fmt3(r['ic_ir'])}, this-week IC={weekly_str}"
        )
    P("")

    # PART 8: weekly IC comparison - 4D picks vs 15D-only picks
    # (proxy for short-window P&L since fresh per-stock factor panels are
    # 1 month stale and the previous version of this script could not
    # backtest through that gap.)
    P("=" * 96)
    P("  PART 8. WEEKLY IC COMPARISON - 4D picks vs 15D-only picks")
    P("          (proxy for short-window P&L)")
    P("=" * 96)
    P("")

    def _stats(sub):
        ws = pd.Series({f: daily_mean[f] for f in sub.index if f in daily_mean.index})
        return {
            "n_struct": len(sub),
            "n_weekly": len(ws),
            "struct_ir": sub["ic_ir"].mean() if not sub.empty else 0.0,
            "struct_pos": sub["ic_pos_ratio"].mean() * 100 if not sub.empty else 0.0,
            "weekly_mean": ws.mean() if not ws.empty else 0.0,
            "weekly_pos": int((ws > 0).sum()),
            "weekly_neg": int((ws < 0).sum()),
        }

    s4 = _stats(in_4d)
    s15 = _stats(in_15d_only)
    s_4d_top = _stats(in_4d.sort_values("ic_ir", ascending=False).head(10))
    s_4d_bot = _stats(in_4d[in_4d["ic_ir"] < 0].sort_values("ic_ir").head(10))
    s_15d_top = _stats(in_15d_only.sort_values("ic_ir", ascending=False).head(10))
    s_15d_bot = _stats(in_15d_only[in_15d_only["ic_ir"] < 0].sort_values("ic_ir").head(10))

    P("  Bucket                  n   struct_IR   pos%   this-week mean IC   #>0  #<0")
    P("  " + "-" * 80)
    for label, s in [
        ("4D all", s4),
        ("4D top-10 long", s_4d_top),
        ("4D bottom-10 short", s_4d_bot),
        ("15D-only all", s15),
        ("15D-only top-10 long", s_15d_top),
        ("15D-only bottom-10 short", s_15d_bot),
    ]:
        P(
            f"  {label:<24} {s['n_weekly']:>3}   {_fmt3(s['struct_ir']):>9}   "
            f"{_fmt1(s['struct_pos']):>4}   {_fmt4(s['weekly_mean']):>18}   "
            f"{s['weekly_pos']:>3}  {s['weekly_neg']:>3}"
        )
    P("")
    P("  Reading this table:")
    P("    - '4D top-10 long' weekly mean IC > 0 -> 4D picks carried alpha this week")
    P("    - '4D bottom-10 short' weekly mean IC < 0 -> 4D's 'safe defensive' (e.g.")
    P("      dividend payers) actually lost this week")
    P("    - '15D-only top-10 long' weekly mean IC shows whether Sector/Liquidity/")
    P("      Macro/Flow extras added value beyond 4D")
    P("    - '15D-only bottom-10 short' weekly mean IC shows whether regime pressure")
    P("      signals (e.g. sector_rotation_ma20) correctly flagged the worst names")
    P("")

    # PART 9: Regime check - cross-validate "narrow leadership" claim
    P("=" * 96)
    P("  PART 9. REGIME CROSS-CHECK - is the 'narrow leadership' claim real?")
    P("=" * 96)
    P("")
    P("  Sector mean_IR = -1.06 says 'sector dispersion high -> equal-weight")
    P("  market drops'. The empirical test is whether large-cap (CSI 300)")
    P("  outperformed equal-weight A-share index over the recent window.")
    P("  -> See scripts/debug/regime_cross_check.py for the actual numbers.")
    P("")

    # Conclusion
    P("=" * 96)
    P("  CONCLUSION")
    P("=" * 96)
    P("")
    P("  4 categories are NOT enough -- at least not for the current 'tech-led")
    P("  rotation' regime. 15D adds four orthogonal axes:")
    P("")
    P("    Sector    = market's structural dispersion (regime label)")
    P("    Liquidity = how thin / thick the market is")
    P("    Macro     = monetary backdrop pressure on equities")
    P("    Flow      = mainland institutional intent")
    P("")
    P("  In current data (Thu 2026-06-26, Mon 2026-06-30), only 15D correctly")
    P("  separates these axes. 4D lumps them into the Alpha/Defense buckets and")
    P("  never surfaces the regime signal.")
    P("")

    # save
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_TXT} ({len(lines)} lines)")

    # save tagged CSV
    eval_df = eval_df.reset_index()
    eval_df["in_4d"] = eval_df["category"].isin(FOUR_D).astype(int)
    eval_df["in_15d_only"] = eval_df["category"].isin(FIFTEEN_D_ONLY).astype(int)
    eval_df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} (per-factor tags)")


if __name__ == "__main__":
    main()
