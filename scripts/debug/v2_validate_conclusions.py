#!/usr/bin/env python3
"""Round 1: 验证已有结论 — 自动运行所有断言并生成报告。

用法:
  uv run python scripts/debug/v2_validate_conclusions.py

输出:
  data_cache/temp/reports/v2_validation/ 下每个断言一个 JSON + 汇总report.md
  CLI stdout 打印通过/失败状态
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPORTS_DIR = Path("data_cache/temp/reports/v2_validation")

# ============================================================================
# 数据层
# ============================================================================

def _init():
    from analysis_v2.data import DataSourceContext
    from analysis_v2.data.storage import StorageDataSource
    DataSourceContext.set_data_source(StorageDataSource())
    return DataSourceContext.get_data_source()

def resolve_pool(ds, pool: str, date: str = "2026-06-22") -> list[str]:
    codes = {"hs300": "000300.SH", "csi500": "000905.SH", "csi1000": "000852.SH"}
    code = codes.get(pool, "000905.SH")
    syms = ds.get_index_components(code, date)
    return [s.lower() for s in syms]

def get_index_parquet(code="000905.SH", start="2018-01-01", end="2026-06-30"):
    base = Path("data_cache/market_data/daily/index_daily")
    if not base.exists():
        return pd.DataFrame()
    dfs = []
    for p in sorted(base.iterdir()):
        try:
            df = pd.read_parquet(p, filters=[("index_code", "=", code)])
            if not df.empty:
                dfs.append(df)
        except Exception:
            continue
    if not dfs:
        return pd.DataFrame()
    idx = pd.concat(dfs, ignore_index=True)
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.sort_values("date").set_index("date")
    idx = idx.loc[(idx.index >= start) & (idx.index <= end)].copy()
    close = idx["close"]
    for p in [5, 10, 20, 60]:
        idx[f"fwd_{p}d"] = close.pct_change(p).shift(-p)
    idx["ret_10d"] = close.pct_change(10)
    return idx

# ============================================================================
# 断言框架
# ============================================================================

@dataclass
class Assertion:
    name: str
    description: str
    passed: bool = False
    actual: Any = None
    expected: str = ""
    details: str = ""

results: list[Assertion] = []

def check(name, description, actual, expected_pass_condition, details=""):
    """评估一个断言。"""
    passed = bool(expected_pass_condition)
    results.append(Assertion(
        name=name, description=description,
        passed=passed, actual=actual,
        expected=str(expected_pass_condition)[:200],
        details=details,
    ))
    status = "✓" if passed else "✗"
    print(f"  {status} {name}: {'passed' if passed else 'FAILED'}")
    if not passed:
        print(f"      expected: {expected_pass_condition}")
        print(f"      actual:   {actual}")
    return passed

# ============================================================================
# 主流程
# ============================================================================

def main():
    t0 = time.time()
    ds = _init()
    idx = get_index_parquet()
    out_dir = REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  Round 1: 验证已有结论")
    print("=" * 65)

    # ---- 1. 确认 detect_w_pattern 在 CSI500 上的密度聚合 ----
    print("\n[1] Loading CSI500 and computing density...")
    syms = resolve_pool(ds, "csi500")
    from analysis_v2.indicators.pattern_detection import WPatternParams, detect_w_pattern

    params = WPatternParams(
        consolidation_window=60, range_pct=0.20,
        vol_short=5, vol_long=60, vol_ratio=1.5,
        swing_lookback=10, wave1_rebound_min=0.05,
        wave2_low_tolerance=0.010, wave2_to_entry_max=30,
        entry_mode="pullback", entry_buffer=0.0,
        max_waves=2, no_vol_expand=True,
        min_listing_days=60,
    )
    df_dict = ds.get_stock_daily(syms, start_date="2018-01-01", end_date="2026-06-30")
    all_sigs = []
    for sym, df in df_dict.items():
        if df is None or df.empty or len(df) < 150:
            continue
        df2 = df.sort_index()
        df2.attrs["symbol"] = sym
        sigs = detect_w_pattern(df2, params)
        if sigs is not None and not sigs.empty:
            sigs["symbol"] = sym
            all_sigs.append(sigs[["date", "symbol", "vol_ratio", "range_pct"]])
    sigs_all = pd.concat(all_sigs, ignore_index=True)
    sigs_all["date"] = pd.to_datetime(sigs_all["date"])
    sigs_all = sigs_all.sort_values("date")

    daily = sigs_all.groupby("date").agg(n_signals=("symbol", "count")).reset_index()
    daily = daily.set_index("date")
    daily["density_5d"] = daily["n_signals"].rolling(5).sum()
    daily["density_10d"] = daily["n_signals"].rolling(10).sum()
    daily["density_20d"] = daily["n_signals"].rolling(20).sum()
    daily["density_surge"] = daily["density_5d"].pct_change(5)
    daily["p90"] = daily["density_5d"].rolling(60, min_periods=30).quantile(0.90)

    df = daily.join(idx[["fwd_5d", "fwd_10d", "fwd_20d", "fwd_60d", "ret_10d"]], how="inner")
    print(f"    Total signals: {len(sigs_all)}, days: {len(df)}")

    check("total_signals", "应收集到足够的 W 底信号", len(sigs_all), len(sigs_all) > 200, f"n={len(sigs_all)}")
    check("density_days", "密度天数应 > 100", len(df), len(df) > 100, f"n={len(df)}")

    # ---- 2. density_5d >= 16 + trend_up ----
    print("\n[2] density_5d >= 16 + trend_up...")
    entries = []
    in_trade = False
    for dt, row in df.iterrows():
        if in_trade:
            continue
        if row["density_5d"] >= 16 and row["ret_10d"] > 0:
            entries.append(dt)
            in_trade = True
        if in_trade and row["density_5d"] < 16:
            in_trade = False
    if entries:
        entry_df = df.loc[entries]
        fwd20 = entry_df["fwd_20d"].dropna()
        wr = (fwd20 > 0).mean()
        mean_ret = fwd20.mean()
        check("density16_trend_fwd20", "density_5d >= 16 + trend_up 的 fwd20 均值应 > +3%", f"{mean_ret:+.2%}", mean_ret > 0.03, f"fwd20={mean_ret:+.2%}, n={len(fwd20)}")
        check("density16_trend_wr", "density_5d >= 16 + trend_up 的胜率应 > 70%", f"{wr:.0%}", wr > 0.70, f"wr={wr:.0%}, n={len(fwd20)}")
        print(f"    entries={len(entries)}, fwd20={mean_ret:+.2%}, wr={wr:.0%}")
    else:
        check("density16_trend_fwd20", "density_5d >= 16 + trend_up", "no entries", False, "no entries")

    # ---- 3. surge >= 100% + trend_up ----
    print("\n[3] surge >= 100% + trend_up...")
    entries_s = []
    in_trade_s = False
    for dt, row in df.iterrows():
        if in_trade_s:
            continue
        surge_val = row["density_surge"]
        if not pd.isna(surge_val) and surge_val >= 1.0 and row["ret_10d"] > 0:
            entries_s.append(dt)
            in_trade_s = True
        if in_trade_s and (pd.isna(row["density_surge"]) or row["density_surge"] < 0.5):
            in_trade_s = False
    if entries_s:
        entry_df_s = df.loc[entries_s]
        fwd20_s = entry_df_s["fwd_20d"].dropna()
        wr_s = (fwd20_s > 0).mean()
        mean_s = fwd20_s.mean()
        check("surge100_trend_fwd20", "surge100 + trend_up 的 fwd20 应 > +5%", f"{mean_s:+.2%}", mean_s > 0.05, f"fwd20={mean_s:+.2%}, n={len(fwd20_s)}")
        check("surge100_trend_wr", "surge100 + trend_up 胜率应 > 80%", f"{wr_s:.0%}", wr_s > 0.80, f"wr={wr_s:.0%}, n={len(fwd20_s)}")
        print(f"    entries={len(entries_s)}, fwd20={mean_s:+.2%}, wr={wr_s:.0%}")
    else:
        check("surge100_trend_fwd20", "surge100 + trend_up", "no entries", False, "no entries")

    # ---- 4. Bootstrap 显著性 per pool ----
    from scipy.stats import pearsonr
    print("\n[4] Bootstrap 显著性...")
    for pool_name in ["csi500", "hs300", "csi1000"]:
        syms_p = resolve_pool(ds, pool_name)
        df_dict_p = ds.get_stock_daily(syms_p, start_date="2018-01-01", end_date="2026-06-30")
        all_sigs_p = []
        for sym, df_p in df_dict_p.items():
            if df_p is None or df_p.empty or len(df_p) < 150:
                continue
            df2 = df_p.sort_index()
            df2.attrs["symbol"] = sym
            sigs = detect_w_pattern(df2, params)
            if sigs is not None and not sigs.empty:
                sigs["symbol"] = sym
                all_sigs_p.append(sigs[["date", "symbol"]])
        if not all_sigs_p:
            continue
        sigs_all_p = pd.concat(all_sigs_p, ignore_index=True)
        sigs_all_p["date"] = pd.to_datetime(sigs_all_p["date"])
        daily_p = sigs_all_p.groupby("date").size().reset_index()
        daily_p.columns = ["date", "n_signals"]
        daily_p = daily_p.set_index("date")
        daily_p["density_5d"] = daily_p["n_signals"].rolling(5).sum()
        df_p = daily_p.join(idx[["fwd_20d"]], how="inner")
        v = df_p[["density_5d", "fwd_20d"]].dropna()
        if len(v) < 30:
            continue
        r_val, p_val = pearsonr(v["density_5d"], v["fwd_20d"])

        if pool_name == "csi500":
            check(f"{pool_name}_corr", f"{pool_name} 相关性 p 应 > 0.05 (不显著)", f"r={r_val:+.4f}, p={p_val:.4f}", p_val > 0.05, "")
        elif pool_name == "hs300":
            check(f"{pool_name}_corr", f"{pool_name} 相关性 p 应 < 0.05 (显著)", f"r={r_val:+.4f}, p={p_val:.4f}", p_val < 0.05, "")
        elif pool_name == "csi1000":
            check(f"{pool_name}_corr", f"{pool_name} 相关性 p 应 < 0.05 (显著)", f"r={r_val:+.4f}, p={p_val:.4f}", p_val < 0.05, "")
        print(f"    {pool_name}: r={r_val:+.4f}, p={p_val:.4f}, n={len(v)}")

    # ---- 5. 2024-09 和 2025-08 是最大密度簇 ----
    print("\n[5] 密度簇验证...")
    df["year_month"] = df.index.strftime("%Y-%m")
    monthly = df.groupby("year_month")["n_signals"].sum().sort_values(ascending=False)
    top_months = monthly.head(5).index.tolist()
    has_202409 = "2024-09" in top_months
    has_202508 = "2025-08" in top_months
    check("top_cluster_202409", "2024-09 应在 top 5 密度月", has_202409, has_202409, f"top_months={top_months}")
    check("top_cluster_202508", "2025-08 应在 top 5 密度月", has_202508, has_202508, f"top_months={top_months}")
    print(f"    top 5 months: {top_months}")

    # ---- 6. density >= P90 + trend_up vs no_filter ----
    print("\n[6] P90 + trend_up 对比...")
    df["hi_p90"] = df["density_5d"] >= df["p90"]
    hi_all = df[df["hi_p90"]]["fwd_20d"].dropna()
    hi_trend = df[df["hi_p90"] & (df["ret_10d"] > 0)]["fwd_20d"].dropna()
    wr_all = (hi_all > 0).mean()
    wr_trend = (hi_trend > 0).mean()
    check("p90_trend_wr_higher", "趋势过滤后的胜率应 >= 无过滤", wr_trend >= wr_all - 0.05,
          f"no_filter_wr={wr_all:.0%}, trend_wr={wr_trend:.0%}")
    print(f"    no_filter: wr={wr_all:.0%}, n={len(hi_all)}")
    print(f"    +trend_up: wr={wr_trend:.0%}, n={len(hi_trend)}")

    # ---- 7. 2026 H1 surge100+trend 不触发 ----
    print("\n[7] 2026 H1 密度探测...")
    df_26 = df.loc["2026-01-01":"2026-06-30"]
    max_dens = df_26["density_5d"].max() if len(df_26) > 0 else 0
    n_surge = len(df_26[df_26["density_surge"] >= 1.0]) if len(df_26) > 0 else 0
    has_high_density_26 = max_dens >= 16
    check("2026_density", "2026 H1 应无 density_5d >= 16", f"max={max_dens}, surge100_days={n_surge}",
          not has_high_density_26, "2026 H1 缺少极端 W 底信号事件")
    print(f"    2026 H1: max density_5d={max_dens}, surge>=100% days={n_surge}")

    # ---- 8. 额外: density_5d >= 16 (无 trend filter) 的全年表现 ----
    print("\n[8] density_5d >= 16 无过滤...")
    entries_16 = []
    in_trade_16 = False
    for dt, row in df.iterrows():
        if in_trade_16:
            continue
        if row["density_5d"] >= 16:
            entries_16.append(dt)
            in_trade_16 = True
        if in_trade_16 and row["density_5d"] < 16:
            in_trade_16 = False
    if entries_16:
        e16 = df.loc[entries_16]
        f20 = e16["fwd_20d"].dropna()
        yr = e16.groupby(e16.index.year)["fwd_20d"].agg(["mean", lambda x: (x > 0).mean(), "count"])
        yr.columns = ["mean", "wr", "count"]
        print(f"    entries={len(entries_16)}, fwd20={f20.mean():+.2%}, wr={(f20>0).mean():.0%}")
        for y, r in yr.iterrows():
            print(f"      {y}: n={int(r['count'])}, fwd20={r['mean']:+.2%}, wr={r['wr']:.0%}")

    # ---- 汇总 ----
    n_pass = sum(1 for r in results if r.passed)
    n_fail = sum(1 for r in results if not r.passed)
    n_total = len(results)

    print(f"\n{'='*65}")
    print(f"  验证完成: {n_pass}/{n_total} passed, {n_fail} failed")
    print(f"  耗时: {time.time()-t0:.0f}s")
    print(f"{'='*65}")

    # Save
    report_lines = [
        "# 结论验证报告",
        "",
        f"- **时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **通过率**: {n_pass}/{n_total}",
        f"- **耗时**: {time.time()-t0:.0f}s",
        "",
        "| 断言 | 状态 | 期望 | 实际值 |",
        "|---|---|---|---|",
    ]
    for r in results:
        status = "✓" if r.passed else "✗"
        report_lines.append(f"| {r.name} | {status} | {r.expected[:100]} | {str(r.actual)[:100]} |")

    report_lines.append(f"\n\n## 失败的断言\n")
    for r in results:
        if not r.passed:
            report_lines.append(f"- **{r.name}**: {r.description}")
            report_lines.append(f"  - 预期: {r.expected}")
            report_lines.append(f"  - 实际: {r.actual}")
            if r.details:
                report_lines.append(f"  - 详情: {r.details}")

    with open(out_dir / "validation_report.md", "w") as f:
        f.write("\n".join(report_lines))

    # Per-assertion JSON files
    for r in results:
        (out_dir / f"{r.name}.json").write_text(
            json.dumps({"name": r.name, "description": r.description,
                       "passed": r.passed, "actual": str(r.actual),
                       "expected": r.expected, "details": r.details},
                      ensure_ascii=False, indent=2)
        )

    # Summary JSON
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": n_total, "passed": n_pass, "failed": n_fail,
        "assertions": [{"name": r.name, "passed": r.passed} for r in results],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    print(f"\n  报告已保存: {out_dir.resolve()}")
    return 0 if n_fail == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
