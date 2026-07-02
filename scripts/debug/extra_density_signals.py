#!/usr/bin/env python3
"""Round 2: 扩展信号 — 在已有形态检测基础上新增 3 类事件密度信号。

信号 A: volatility_expansion_density — 个股 vol_5/vol_60 > 1.5 计数
信号 B: volume_surge_density — 个股 volume/MA(volume,20) > 1.5 计数
信号 C: support_bounce_density — 个股 close/LLV(low,60)-1<5% 且 close>close[-1] 计数

输出:
  data_cache/temp/reports/v2_validation/extra_signals/
    extra_density_signals.parquet  每日各类密度序列
    correlation_with_wpattern.csv  与 W 底密度的交叉分析
    report.md                     报告
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT_DIR = Path("data_cache/temp/reports/v2_validation/extra_signals")


def init_ds():
    from analysis_v2.data import DataSourceContext
    from analysis_v2.data.storage import StorageDataSource
    DataSourceContext.set_data_source(StorageDataSource())
    return DataSourceContext.get_data_source()


def resolve_pool(ds, pool="csi500", date="2026-06-22"):
    codes = {"hs300": "000300.SH", "csi500": "000905.SH", "csi1000": "000852.SH"}
    syms = ds.get_index_components(codes.get(pool, "000905.SH"), date)
    return [s.lower() for s in syms]


def compute_extra_densities(df_dict):
    """对每只股票计算 3 类信号，聚合为每日密度。"""
    n_total = len(df_dict)
    result_rows = []  # list of (date, signal_type)
    print(f"  Processing {n_total} stocks...", file=sys.stderr)

    from analysis_v2.indicators.indicators import volatility as vol_fn, atr_norm

    for k, (sym, df) in enumerate(df_dict.items()):
        if df is None or df.empty or len(df) < 100:
            continue
        df = df.sort_index()
        close = df["close"]
        high = df["high"]
        low = df["low"]
        volume = df.get("volume", pd.Series(0, index=df.index))
        n = len(df)

        # === Signal A: volatility_expansion ===
        ret = close.pct_change()
        vol_s = ret.rolling(5).std()
        vol_l = ret.rolling(60).std()
        vol_ratio = vol_s / vol_l.replace(0, np.nan)
        vol_expand = vol_ratio > 1.5

        # === Signal B: volume_surge ===
        vol_ma20 = volume.rolling(20).mean()
        vol_surge = (volume / vol_ma20.replace(0, np.nan)) > 1.5

        # === Signal C: support_bounce ===
        llv_60 = low.rolling(60).min()
        pct_from_low = close / llv_60.replace(0, np.nan) - 1
        support_near = pct_from_low < 0.05
        support_bounce = support_near & (close > close.shift(1))

        # Append
        for i in range(60, n):
            dt = df.index[i]
            if vol_expand.iat[i]:
                result_rows.append((dt, "vol_expand"))
            if vol_surge.iat[i]:
                result_rows.append((dt, "vol_surge"))
            if support_bounce.iat[i]:
                result_rows.append((dt, "support_bounce"))

        if (k + 1) % 50 == 0:
            print(f"    {k+1}/{n_total} done", file=sys.stderr)

    if not result_rows:
        return pd.DataFrame()

    results = pd.DataFrame(result_rows, columns=["date", "signal_type"])
    results["date"] = pd.to_datetime(results["date"])
    results = results.sort_values("date")

    # Aggregate to daily density per signal type
    daily = results.groupby(["date", "signal_type"]).size().reset_index(name="n_signals")
    daily = daily.set_index("date")

    # Pivot to wide
    wide = daily.pivot(columns="signal_type", values="n_signals").fillna(0)
    for col in ["vol_expand", "vol_surge", "support_bounce"]:
        if col not in wide.columns:
            wide[col] = 0.0

    # Rolling windows
    for col in ["vol_expand", "vol_surge", "support_bounce"]:
        wide[f"{col}_5d"] = wide[col].rolling(5).sum()
        wide[f"{col}_10d"] = wide[col].rolling(10).sum()
        wide[f"{col}_20d"] = wide[col].rolling(20).sum()

    return wide


def main():
    t0 = time.time()
    ds = init_ds()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  Round 2: 扩展密度信号 — vol_expand / vol_surge / support_bounce")
    print("=" * 65)

    # --- Fetch CSI500 data ---
    print("\n[1] Fetching CSI500 data...")
    syms = resolve_pool(ds, "csi500")
    df_dict = ds.get_stock_daily(syms, start_date="2018-01-01", end_date="2026-06-30")
    print(f"    {len(df_dict)} stocks fetched")

    # --- Compute extra densities ---
    print("\n[2] Computing extra densities...")
    extra = compute_extra_densities(df_dict)
    if extra.empty:
        print("    No extra signals found!")
        return 1

    print(f"\n    Summary stats:")
    for col in ["vol_expand", "vol_surge", "support_bounce"]:
        if col in extra.columns:
            print(f"      {col}: total={int(extra[col].sum())}, "
                  f"mean={extra[col].mean():.1f}/d, max={int(extra[col].max())}")

    # --- Load W-pattern density ---
    print("\n[3] Loading W-pattern density for comparison...")
    from analysis_v2.indicators.pattern_detection import WPatternParams, detect_w_pattern

    params = WPatternParams(
        consolidation_window=60, range_pct=0.20, no_vol_expand=True,
        entry_mode="pullback", wave2_low_tolerance=0.010, min_listing_days=60,
    )
    all_sigs_w = []
    for sym in syms:
        df = df_dict.get(sym)
        if df is None or df.empty or len(df) < 150:
            continue
        df2 = df.sort_index()
        df2.attrs["symbol"] = sym
        sigs = detect_w_pattern(df2, params)
        if sigs is not None and not sigs.empty:
            sigs["symbol"] = sym
            all_sigs_w.append(sigs[["date", "symbol"]])
    sigs_w = pd.concat(all_sigs_w, ignore_index=True)
    sigs_w["date"] = pd.to_datetime(sigs_w["date"])
    daily_w = sigs_w.groupby("date").size()
    daily_w.name = "wpattern"
    daily_w = daily_w.to_frame()
    daily_w["wpattern_5d"] = daily_w["wpattern"].rolling(5).sum()
    daily_w["wpattern_surge"] = daily_w["wpattern_5d"].pct_change(5)
    print(f"    W-pattern: total={int(daily_w['wpattern'].sum())}, "
          f"max_5d={int(daily_w['wpattern_5d'].max())}")

    # --- Merge ---
    print("\n[4] Merging and analyzing...")
    merged = daily_w.join(extra, how="outer").fillna(0)
    daily_idx = extra.index if extra.index.name == "date" else pd.to_datetime(extra.index)
    merged = merged.loc[merged.index.isin(daily_idx) | merged.index.isin(daily_w.index)]
    merged = merged.fillna(0)

    # Load index
    base = Path("data_cache/market_data/daily/index_daily")
    parts = sorted(base.iterdir())
    dfs = []
    for p in parts:
        try:
            df = pd.read_parquet(p, filters=[("index_code", "=", "000905.SH")])
            if not df.empty:
                dfs.append(df)
        except Exception:
            continue
    idx = pd.concat(dfs, ignore_index=True)
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.sort_values("date").set_index("date")
    close = idx["close"]
    for p in [5, 10, 20, 60]:
        idx[f"fwd_{p}d"] = close.pct_change(p).shift(-p)
    idx["ret_10d"] = close.pct_change(10)

    df_all = merged.join(idx[["fwd_5d", "fwd_10d", "fwd_20d", "fwd_60d", "ret_10d"]], how="inner")
    df_all = df_all.loc["2020-01-01":"2026-06-30"]
    print(f"    Merged: {len(df_all)} days")

    # --- Correlation with W-pattern ---
    from scipy.stats import pearsonr
    print("\n[5] Correlation with W-pattern density:")
    corr_rows = []
    for col in ["vol_expand_5d", "vol_surge_5d", "support_bounce_5d"]:
        if col not in df_all.columns:
            continue
        v = df_all[[col, "wpattern_5d"]].dropna()
        if len(v) < 30:
            continue
        r, p_val = pearsonr(v[col], v["wpattern_5d"])
        corr_rows.append({"signal": col, "corr_wpattern": r, "p_value": p_val, "n": len(v)})
        print(f"    {col} vs wpattern_5d: r={r:+.4f}, p={p_val:.4f}, n={len(v)}")

    # --- Lead-lag analysis: does vol_expand come before wpattern? ---
    print("\n[6] Lead-lag: does vol_expand come before W-pattern?")
    for col in ["vol_expand_5d", "vol_surge_5d"]:
        if col not in df_all.columns:
            continue
        for shift_d in [3, 5, 10]:
            shifted = df_all[col].shift(shift_d)
            v = pd.concat([shifted, df_all["wpattern_5d"]], axis=1).dropna()
            if len(v) < 30:
                continue
            r, _ = pearsonr(v.iloc[:, 0], v.iloc[:, 1])
            print(f"    {col}(t-{shift_d}) vs wpattern_5d(t): r={r:+.4f}")

    # --- Extra signal forward return by quantile ---
    print("\n[7] Extra signal regime vs forward returns:")
    for col in ["vol_expand_5d", "vol_surge_5d", "support_bounce_5d"]:
        if col not in df_all.columns:
            continue
        for fwd in ["fwd_10d", "fwd_20d", "fwd_60d"]:
            v = df_all[[col, fwd]].dropna()
            if len(v) < 30:
                continue
            r, p_val = pearsonr(v[col], v[fwd])
            print(f"    {col} vs {fwd}: r={r:+.4f}, p={p_val:.4f}")

    # --- Combined signal: vol_expand + wpattern double confirmation ---
    print("\n[8] Combined signal (vol_expand_5d > p90 AND wpattern_5d > p90):")
    p90_vol = df_all["vol_expand_5d"].quantile(0.90)
    p90_w = df_all["wpattern_5d"].quantile(0.90)
    double = df_all[(df_all["vol_expand_5d"] >= p90_vol) & (df_all["wpattern_5d"] >= p90_w)]
    if len(double) >= 3:
        print(f"    threshold: vol_expand >= {p90_vol:.0f}, wpattern >= {p90_w:.0f}")
        print(f"    days: {len(double)}")
        for fwd in ["fwd_10d", "fwd_20d", "fwd_60d"]:
            s = double[fwd].dropna()
            print(f"    {fwd}: mean={s.mean():+.2%}, wr={(s>0).mean():.0%}")
        # By year
        y = double.groupby(double.index.year)["fwd_20d"].agg(lambda x: f"{x.mean():+.1%}({len(x)})")
        for yr, s in y.items():
            print(f"    {yr}: {s}")
    else:
        print("    too few days for combined signal")

    # --- Sub-pool: industry aggregation ---
    print("\n[9] Industry-level W-pattern density (top 5 sectors)...")
    try:
        ind = ds.get_industry_classification(syms, level="sw_l1")
        ind_map = {}
        if ind is not None and not ind.empty:
            code_col = "code" if "code" in ind.columns else ind.columns[0]
            name_col = None
            for col in ind.columns:
                if col.lower() in ("industryname", "industry", "name", "sw_l1"):
                    name_col = col
                    break
            if name_col:
                for _, row in ind.iterrows():
                    c = str(row[code_col]).lower()
                    ind_map[c] = str(row[name_col])
    except Exception:
        ind_map = {}

    if ind_map:
        # Tag each signal with its industry
        all_sigs_w["industry"] = all_sigs_w["symbol"].map(ind_map).fillna("未分类")
        ind_daily = all_sigs_w.groupby(["date", "industry"]).size().reset_index(name="n")
        ind_daily["date"] = pd.to_datetime(ind_daily["date"])
        ind_wide = ind_daily.pivot(index="date", columns="industry", values="n").fillna(0)
        top_industries = ind_wide.sum().sort_values(ascending=False).head(5).index.tolist()
        print(f"    Top signal industries: {top_industries}")
        for ind_name in top_industries:
            ind_wide[f"{ind_name}_5d"] = ind_wide[ind_name].rolling(5).sum()
            v = ind_wide[[f"{ind_name}_5d"]].join(idx[["fwd_20d"]], how="inner")
            v = v.dropna()
            if len(v) > 30:
                r, pv = pearsonr(v[f"{ind_name}_5d"], v["fwd_20d"])
                print(f"    {ind_name} density vs fwd20: r={r:+.4f}, p={pv:.4f}")
    else:
        print("    No industry data available")

    # --- Save ---
    print(f"\n[*] Saving...")
    df_all.to_parquet(OUT_DIR / "extra_density_signals.parquet")
    
    # Save ALL results to individual CSVs
    df_all.to_csv(OUT_DIR / "density_wide.csv")
    
    if corr_rows:
        pd.DataFrame(corr_rows).to_csv(OUT_DIR / "correlation_with_wpattern.csv", index=False)

    # Generate report
    lines = [
        "# 扩展密度信号 — 研究报告",
        "",
        f"- **信号类型**: vol_expand (波动率扩张), vol_surge (放量), support_bounce (支撑反弹)",
        f"- **股票池**: CSI500",
        f"- **时间区间**: 2020-01-01 ~ 2026-06-30",
        "",
        "## 1. 信号频率对比",
        "",
    ]
    for col in ["vol_expand", "vol_surge", "support_bounce", "wpattern"]:
        if col in df_all.columns:
            s = df_all[col]
            lines.append(f"- **{col}**: 总信号={int(s.sum())}, 日均={s.mean():.1f}, 最大={int(s.max())}")
    lines.append("")

    # Corr with wpattern
    if corr_rows:
        lines.append("## 2. 与 W 底密度的相关性")
        lines.append("| 信号 | Pearson r | p | n |")
        lines.append("|---|---|---|---|")
        for r in corr_rows:
            lines.append(f"| {r['signal']} | {r['corr_wpattern']:+.4f} | {r['p_value']:.4f} | {r['n']} |")
        lines.append("")

    # Forward return correlation
    lines.append("## 3. 各信号的前向收益相关系数")
    lines.append("| 信号 | fwd_10d | fwd_20d | fwd_60d |")
    lines.append("|---|---|---|---|")
    for col in ["vol_expand_5d", "vol_surge_5d", "support_bounce_5d"]:
        if col not in df_all.columns:
            continue
        vals = []
        for fwd in ["fwd_10d", "fwd_20d", "fwd_60d"]:
            v = df_all[[col, fwd]].dropna()
            if len(v) > 30:
                r, pv = pearsonr(v[col], v[fwd])
                vals.append(f"{r:+.4f}(p={pv:.4f})")
            else:
                vals.append("N/A")
        if vals:
            lines.append(f"| {col} | {' | '.join(vals)} |")
    lines.append("")

    # Combined
    if len(double) >= 3:
        lines.append("## 4. 双重确认信号（vol_expand + wpattern 同时超 90% 分位数）")
        lines.append(f"| 指标 | 值 |")
        lines.append(f"|---|---|")
        for fwd in ["fwd_10d", "fwd_20d", "fwd_60d"]:
            s = double[fwd].dropna()
            lines.append(f"| {fwd} | mean={s.mean():+.2%}, wr={(s>0).mean():.0%}, n={len(s)} |")
        lines.append("")

    with open(OUT_DIR / "report.md", "w") as f:
        f.write("\n".join(lines))

    print(f"\n[✓] Saved to {OUT_DIR.resolve()}")
    print(f"    Time: {time.time()-t0:.0f}s")
    return 0

if __name__ == "__main__":
    sys.exit(main())
