#!/usr/bin/env python3
"""Phase 1 IC 评估: 对所有 ETF 择时因子跑 IC 分析。

评估口径:
  - D1/D2: 横截面 ETF IC (per ETF, factor[t] vs next-N-day ETF return[t+1:t+H])
  - D3-D10: 时序 IC (market-level factor[t] vs benchmark ETF HS300 next-N-day return)

产出: data_cache/temp/research/etf_timing_p1/ic_report.csv + report.md
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "etf_timing_p1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2020-01-01"
END = "2026-07-22"
HORIZONS = (5, 10, 20)  # 多 horizon IC

DEFAULT_ETF_POOL = [
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
    "512880.SH",
    "512800.SH",
    "512200.SH",
    "512690.SH",
    "159928.SZ",
    "512010.SH",
    "512170.SH",
    "512760.SH",
    "512480.SH",
    "515700.SH",
    "515030.SH",
    "515050.SH",
    "159980.SZ",
    "518880.SH",
    "513100.SH",
    "513500.SH",
    "513050.SH",
    "513180.SH",
    "511010.SH",
    "511220.SH",
    "511880.SH",
]

CACHE_ROOT = PROJECT_ROOT / "data_cache" / "market_data" / "daily"


def _load_etf_panel(cache_root: Path, start: str, end: str) -> pd.DataFrame:
    """读 ETF close 转宽表 (date × symbol)。"""
    import pyarrow.parquet as pq

    base = cache_root / "etf_hist"
    dates = sorted(
        d.name.split("=")[1]
        for d in base.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pq.read_table(
                base / f"date={d}" / "data.parquet",
                columns=[
                    "etf_code",
                    "close",
                    "open",
                    "high",
                    "low",
                    "volume",
                    "_source",
                ],
            )
            df = t.to_pandas()
            df = df[df["etf_code"].isin(DEFAULT_ETF_POOL)]
            if df.empty:
                continue
            # 优先 tushare (去除 tushare_backfill 重复)
            df = df.sort_values("_source", ascending=False).drop_duplicates(
                "etf_code", keep="first"
            )
            for col in ["close", "open", "high", "low"]:
                rows.setdefault(col, {})[d] = df.set_index("etf_code")[col]
        except Exception:
            continue
    out = {}
    for col, dd in rows.items():
        wide = pd.DataFrame(dd).T
        wide.index = pd.to_datetime(wide.index)
        out[col] = wide.sort_index()
    return out  # dict: close/open/high/low/volume -> DataFrame


def _load_index_panel(cache_root: Path, start: str, end: str) -> pd.DataFrame:
    """读 HS300 (000300.SH) close/high/low/volume。"""
    base = cache_root / "index_daily"
    dates = sorted(
        d.name.split("=")[1]
        for d in base.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            df = pd.read_parquet(
                base / f"date={d}" / "data.parquet",
                columns=["index_code", "close", "high", "low"],
            )
            sub = df[df["index_code"] == "000300.SH"]
            if not sub.empty:
                for col in ["close", "high", "low"]:
                    rows.setdefault(col, {})[d] = float(sub[col].iloc[0])
        except Exception:
            continue
    out = {}
    for col, dd in rows.items():
        s = pd.Series(dd).sort_index()
        s.index = pd.to_datetime(s.index)
        out[col] = s
    return out


def cross_section_ic(factor: pd.DataFrame, fwd_ret: pd.DataFrame) -> dict:
    """横截面 IC: 每日 Spearman corr(factor, fwd_ret) 然后平均。"""
    common_idx = factor.index.intersection(fwd_ret.index)
    common_cols = factor.columns.intersection(fwd_ret.columns)
    f = factor.loc[common_idx, common_cols]
    r = fwd_ret.loc[common_idx, common_cols]
    daily_ic = []
    for d in common_idx:
        f_d = f.loc[d].dropna()
        r_d = r.loc[d].dropna()
        idx = f_d.index.intersection(r_d.index)
        if len(idx) < 5:
            continue
        if f_d.loc[idx].std() == 0 or r_d.loc[idx].std() == 0:
            continue
        ic = f_d.loc[idx].rank().corr(r_d.loc[idx].rank())
        daily_ic.append((d, ic))
    if not daily_ic:
        return {"mean": np.nan, "std": np.nan, "ir": np.nan, "n": 0}
    s = pd.Series([v for _, v in daily_ic])
    return {
        "mean": float(s.mean()),
        "std": float(s.std()),
        "ir": float(s.mean() / s.std()) if s.std() > 0 else 0.0,
        "n": len(s),
    }


def time_series_ic(factor: pd.Series, fwd_ret: pd.Series) -> dict:
    """时序 IC: Spearman corr(factor[t], fwd_ret[t])。"""
    idx = factor.index.intersection(fwd_ret.index)
    f = factor.loc[idx].dropna()
    r = fwd_ret.loc[idx].dropna()
    idx2 = f.index.intersection(r.index)
    if len(idx2) < 10:
        return {"mean": np.nan, "std": np.nan, "ir": np.nan, "n": 0}
    ic = f.loc[idx2].rank().corr(r.loc[idx2].rank())
    return {"mean": float(ic), "std": 0.0, "ir": float(ic), "n": len(idx2)}


def main() -> int:
    print("[load] ETF panel...", flush=True)
    t0 = time.time()
    etf = _load_etf_panel(CACHE_ROOT, START, END)
    print(f"        {time.time() - t0:.1f}s, close={etf['close'].shape}")
    print("[load] HS300 index...", flush=True)
    idx = _load_index_panel(CACHE_ROOT, START, END)

    # Forward returns
    fwd_rets = {}
    for h in HORIZONS:
        # close[t+h] / close[t] - 1
        fwd = etf["close"].shift(-h) / etf["close"] - 1
        fwd_rets[f"fwd{h}d"] = fwd
    idx_fwd_rets = {}
    for h in HORIZONS:
        idx_fwd_rets[f"fwd{h}d"] = (idx["close"].shift(-h) / idx["close"] - 1).dropna()

    # HS300 as benchmark for market-level IC
    bench_ret = idx_fwd_rets["fwd20d"]  # 20d forward for market level
    bench_ret_short = idx_fwd_rets["fwd5d"]

    rows = []

    # ── D1 trend (cross-sectional per-ETF) ──
    print("\n[eval] D1 trend...", flush=True)
    from analysis_v2.factors.etf_timing.trend import (
        compute_adx,
        compute_donchian_breakout,
        compute_ma_alignment,
        compute_macd_cross_signal,
        compute_trend_r2_score,
    )

    d1_factors = {
        "D1_ma_align": compute_ma_alignment(etf["close"]),
        "D1_adx": compute_adx(etf["high"], etf["low"], etf["close"]),
        "D1_donchian": compute_donchian_breakout(etf["close"]),
        "D1_trend_r2": compute_trend_r2_score(etf["close"], window=60),
        "D1_macd": compute_macd_cross_signal(etf["close"]),
    }
    for name, fac in d1_factors.items():
        for h_name, fwd in fwd_rets.items():
            ic = cross_section_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "cross_section",
                    **ic,
                }
            )

    # ── D2 vol (cross-sectional) ──
    print("[eval] D2 vol...", flush=True)
    from analysis_v2.factors.etf_timing.volatility import (
        compute_realized_vol_percentile,
        compute_vol_target_weight,
    )

    d2_factors = {
        "D2_realized_vol_pct": compute_realized_vol_percentile(etf["close"]),
        "D2_vol_target_w": compute_vol_target_weight(etf["close"]),
    }
    for name, fac in d2_factors.items():
        for h_name, fwd in fwd_rets.items():
            ic = cross_section_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "cross_section",
                    **ic,
                }
            )

    # ── D2 RSRS (market-level, uses HS300) ──
    from analysis_v2.factors.etf_timing.volatility import compute_rsrs_zscore

    rsrs = compute_rsrs_zscore(idx["high"], idx["low"])
    for h_name, fwd in idx_fwd_rets.items():
        ic = time_series_ic(rsrs, fwd)
        rows.append(
            {
                "dim": "D2",
                "factor": "D2_rsrs_zscore",
                "target": h_name,
                "kind": "time_series",
                **ic,
            }
        )

    # ── D3 breadth (market-level) ──
    print("[eval] D3 breadth...", flush=True)
    from analysis_v2.factors.etf_timing.breadth import (
        compute_ad_line,
        compute_advance_ratio,
        compute_industry_breadth,
        compute_new_high_low_diff,
    )

    breadth = {
        "D3_advance_ratio": compute_advance_ratio(START, END, ma_window=5),
        "D3_new_high_low": compute_new_high_low_diff(START, END, window=20),
        "D3_ad_line_z": compute_ad_line(START, END, z_window=252),
        "D3_industry_breadth": compute_industry_breadth(START, END, threshold=0.0),
    }
    for name, fac in breadth.items():
        for h_name, fwd in idx_fwd_rets.items():
            ic = time_series_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "time_series",
                    **ic,
                }
            )

    # ── D4 money flow (market-level) ──
    print("[eval] D4 money flow...", flush=True)
    from analysis_v2.factors.etf_timing.money_flow import (
        compute_margin_balance_change,
        compute_north_money_signal,
        compute_super_large_inflow_ratio,
    )

    money = {
        "D4_north_z": compute_north_money_signal(START, END),
        "D4_super_large_z": compute_super_large_inflow_ratio(START, END),
        "D4_margin_chg_z": compute_margin_balance_change(START, END),
    }
    for name, fac in money.items():
        for h_name, fwd in idx_fwd_rets.items():
            ic = time_series_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "time_series",
                    **ic,
                }
            )

    # ── D5 industry rotation (market-level) ──
    print("[eval] D5 industry rotation...", flush=True)
    from analysis_v2.factors.etf_timing.industry_rotation import (
        compute_industry_crowding,
        compute_industry_mansfield_rs,
        compute_industry_mom_12m1m,
        compute_large_small_rotation,
    )

    ind_rot = {
        "D5_ind_mom_12m1m": compute_industry_mom_12m1m(START, END),
        "D5_ind_mansfield": compute_industry_mansfield_rs(START, END),
        "D5_ind_crowding": compute_industry_crowding(START, END),
        "D5_large_small": compute_large_small_rotation(START, END),
    }
    for name, fac in ind_rot.items():
        for h_name, fwd in idx_fwd_rets.items():
            ic = time_series_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "time_series",
                    **ic,
                }
            )

    # ── D6 sentiment (market-level) ──
    print("[eval] D6 sentiment...", flush=True)
    from analysis_v2.factors.etf_timing.sentiment import (
        compute_dragon_tiger_activity,
        compute_limit_up_ratio,
    )

    sent = {
        "D6_limit_up_ratio": compute_limit_up_ratio(START, END),
        "D6_dragon_tiger": compute_dragon_tiger_activity(START, END),
    }
    for name, fac in sent.items():
        for h_name, fwd in idx_fwd_rets.items():
            ic = time_series_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "time_series",
                    **ic,
                }
            )

    # ── D7 valuation (market-level) ──
    print("[eval] D7 valuation...", flush=True)
    from analysis_v2.factors.etf_timing.valuation import (
        compute_div_yield_premium,
        compute_eyby,
        compute_index_pe_percentile,
    )

    val = {
        "D7_pe_pct": compute_index_pe_percentile(START, END),
        "D7_eyby": compute_eyby(START, END),
        "D7_div_premium": compute_div_yield_premium(START, END),
    }
    for name, fac in val.items():
        for h_name, fwd in idx_fwd_rets.items():
            ic = time_series_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "time_series",
                    **ic,
                }
            )

    # ── D8 macro (market-level) ──
    print("[eval] D8 macro...", flush=True)
    from analysis_v2.factors.etf_timing.macro import (
        compute_m2_social_financing_gap,
        compute_pmi_signal,
        compute_usd_index_trend,
        compute_yield_term_spread,
    )

    macro = {
        "D8_term_spread": compute_yield_term_spread(START, END),
        "D8_usd_trend": compute_usd_index_trend(START, END),
        "D8_m2_sf_gap": compute_m2_social_financing_gap(START, END),
        "D8_pmi": compute_pmi_signal(START, END),
    }
    for name, fac in macro.items():
        for h_name, fwd in idx_fwd_rets.items():
            ic = time_series_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "time_series",
                    **ic,
                }
            )

    # ── D10 ETF specific ──
    print("[eval] D10 ETF specific...", flush=True)
    from analysis_v2.factors.etf_timing.etf_specific import (
        compute_ah_premium_signal,
        compute_etf_dispersion,
    )

    etf_spec = {
        "D10_ah_premium": compute_ah_premium_signal(START, END),
        "D10_etf_dispersion": compute_etf_dispersion(START, END),
    }
    for name, fac in etf_spec.items():
        for h_name, fwd in idx_fwd_rets.items():
            ic = time_series_ic(fac, fwd)
            rows.append(
                {
                    "dim": name.split("_")[0],
                    "factor": name,
                    "target": h_name,
                    "kind": "time_series",
                    **ic,
                }
            )

    # ── Save ──
    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "ic_report.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] Wrote {out_csv} ({len(df)} rows)")

    # Aggregate: best target per factor
    best = df.sort_values("ir", ascending=False).groupby("factor").first().reset_index()
    best = best.sort_values("ir", ascending=False)
    best.to_csv(OUT_DIR / "ic_best_per_factor.csv", index=False)

    # Print summary
    print("\n=== Top 15 IC (by IR) ===")
    print(
        best[["factor", "dim", "target", "mean", "ir", "n"]]
        .head(15)
        .to_string(index=False)
    )

    print("\n=== Bottom 5 IC ===")
    print(
        best[["factor", "dim", "target", "mean", "ir", "n"]]
        .tail(5)
        .to_string(index=False)
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
