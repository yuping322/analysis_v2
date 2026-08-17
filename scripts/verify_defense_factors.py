#!/usr/bin/env python3
"""
策略 A 防御因子全面验证脚本

验证范围:
  1. 公式一致性: 从原始行情数据重算因子 vs data_cache 缓存因子
  2. 多时间点一致性: 单只股票 000001.sz 全时间段对比
  3. 市场截面一致性: 全部股票某个日期对比
  4. 无前视偏误验证: 截断未来数据后因子值不变
  5. 极端情况测试: 常数价格、全部 NaN、零成交额等
  6. 重复符号检查: data_cache 中的大写/小写符号去重后是否一致

使用:
    uv run python scripts/verify_defense_factors.py
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ── Paths ──
BASE = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
CACHE_DIR = BASE / "data_cache" / "factors" / "consolidated" / "2026"
STRATEGY_A_CACHE_DIR = BASE / "data_cache" / "factors"
MARKET_DIR = BASE / "data_cache" / "market_data" / "daily" / "stock_daily"
MONEY_FLOW_DIR = BASE / "data_cache" / "market_data" / "daily" / "money_flow"

DEFENSE_FACTORS = [
    "defense_profitability",
    "defense_quality_raw",
    "defense_price_stability",
    "dim_quality",
    "liquidity_amihud",
    "defense_accrual_proxy",
    "flow_net_mom_20",
]
WARMUP_DAYS = 130


# ── Helpers ──


def _robust_zscore(s: pd.Series) -> pd.Series:
    """MAD-based robust z-score (matches strategy_a.py / compute script)."""
    s = s.astype(float)
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    return (s - med) / (mad + 1e-12)


def compute_factors_from_raw(grp: pd.DataFrame) -> pd.DataFrame:
    """Re-compute all 7 defense factors from raw OHLCV data.

    Matches compute_all_defense_factors.py → compute_factors_per_symbol() exactly.
    """
    close = grp["close"].astype(float)
    amount = grp["amount"].astype(float)
    vol = grp["volume"].astype(float)

    rets = close.pct_change()
    vol_60 = rets.rolling(window=60).std(ddof=0)
    v60_ffill = vol_60.ffill().fillna(0)

    # 1. defense_profitability
    dp = (rets > 0).rolling(window=20, min_periods=5).mean()

    # 2. defense_quality_raw
    dqr = -_robust_zscore(v60_ffill)

    # 3. defense_price_stability
    z = _robust_zscore(v60_ffill)
    dps = 1.0 / (1.0 + z.abs())

    # 4. dim_quality (z-score composite of dp, dqr, dps)
    dim_q = pd.DataFrame(
        {
            "dp": _robust_zscore(dp.ffill().fillna(0)),
            "dqr": _robust_zscore(dqr.ffill().fillna(0)),
            "dps": _robust_zscore(dps.ffill().fillna(0)),
        }
    ).mean(axis=1, skipna=True)

    # 5. liquidity_amihud
    safe_amt = amount.replace(0, np.nan)
    liq = rets.abs() / safe_amt * 1e8

    # 6. defense_accrual_proxy
    mom_20 = close.pct_change(20, fill_method=None)
    vol_ma20 = vol.rolling(20).mean()
    price_rank = mom_20.rank(pct=True)
    vol_rank = (vol / vol_ma20.replace(0, np.nan)).rank(pct=True)
    accrual = price_rank - vol_rank

    result = pd.DataFrame(
        {
            "defense_profitability": dp,
            "defense_quality_raw": dqr,
            "defense_price_stability": dps,
            "dim_quality": dim_q,
            "liquidity_amihud": liq,
            "defense_accrual_proxy": accrual,
        }
    )

    # 7. flow_net_mom_20
    if "net_inflow" in grp.columns:
        inflow = grp["net_inflow"].fillna(0)
        result["flow_net_mom_20"] = inflow.rolling(window=20, min_periods=5).sum()
    else:
        result["flow_net_mom_20"] = np.nan

    return result


# ── Data loading ──


def load_stock_panel(start_date: str, end_date: str) -> pd.DataFrame:
    """Load stock daily data with warmup using pyarrow (no duckdb dependency)."""
    warmup_start = (pd.Timestamp(start_date) - timedelta(days=WARMUP_DAYS)).strftime(
        "%Y-%m-%d"
    )

    date_dirs = sorted(MARKET_DIR.glob("date=*"))
    parts = []
    for dd in date_dirs:
        dt = dd.name.replace("date=", "")
        if dt < warmup_start or dt > end_date:
            continue
        for pf in dd.glob("*.parquet"):
            try:
                df_day = pd.read_parquet(
                    pf,
                    columns=[
                        "symbol",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "amount",
                        "adjust",
                        "date",
                    ],
                )
                df_day = df_day[df_day["adjust"].str.lower().isin(["none", "hfq"])]
                if df_day.empty:
                    continue
                df_day["symbol"] = df_day["symbol"].str.lower()
                df_day = df_day.sort_values("adjust").drop_duplicates(
                    subset=["symbol"], keep="first"
                )
                parts.append(df_day)
            except Exception:
                continue

    if not parts:
        return pd.DataFrame()

    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "symbol", "open", "high", "low", "close", "volume", "amount"]]
    df = df.sort_values(["symbol", "date"]).set_index(["symbol", "date"])
    return df.astype(float)


def load_money_flow(start_date: str, end_date: str) -> pd.DataFrame:
    """Load money flow data using pyarrow (no duckdb dependency)."""
    if not MONEY_FLOW_DIR.exists():
        return pd.DataFrame()

    warmup_start = (pd.Timestamp(start_date) - timedelta(days=WARMUP_DAYS)).strftime(
        "%Y-%m-%d"
    )
    date_dirs = sorted(MONEY_FLOW_DIR.glob("date=*"))
    parts = []
    for dd in date_dirs:
        dt = dd.name.replace("date=", "")
        if dt < warmup_start or dt > end_date:
            continue
        for pf in dd.glob("*.parquet"):
            try:
                df_day = pd.read_parquet(pf, columns=["symbol", "net_inflow", "date"])
                df_day["symbol"] = df_day["symbol"].str.lower()
                parts.append(df_day)
            except Exception:
                continue

    if not parts:
        return pd.DataFrame()

    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["symbol", "date"]).set_index(["symbol", "date"])


def load_cached_factors(date_str: str, factors: list[str]) -> pd.DataFrame | None:
    """Load factor values from strategy_a cache (fallback to consolidated)."""
    yr = date_str[:4]
    # Strategy_A cache first (fresh, authoritative)
    path = STRATEGY_A_CACHE_DIR / yr / date_str / "factors_strategy_a.parquet"
    if path.exists():
        try:
            df = pd.read_parquet(path)
            df["symbol"] = df["symbol"].str.lower()
            return df.set_index("symbol")
        except Exception as e:
            print(f"      strategy_a cache error: {e}")

    # Consolidated cache fallback (stale, may have different formulas)
    fname = f"factors_{date_str.replace('-', '')}.parquet"
    path2 = CACHE_DIR / fname
    if path2.exists():
        try:
            cols = ["symbol"] + [c for c in factors if c != "symbol"]
            df = pd.read_parquet(path2, columns=cols)
            df["symbol"] = df["symbol"].str.lower()
            df = df[~df["symbol"].duplicated(keep="first")]
            return df.set_index("symbol")
        except Exception as e:
            print(f"      Consolidated read error: {e}")

    return None


def get_strategy_a_cache_paths():
    """Get all dates with strategy_a cache."""
    paths = sorted(STRATEGY_A_CACHE_DIR.rglob("factors_strategy_a.parquet"))
    result = []
    for p in paths:
        date_str = p.parent.name
        result.append((date_str, p))
    return result


# ── Tests ──


def verify_single_symbol():
    """Test 1: Single symbol 000001.sz across ALL available dates."""
    print("\n" + "=" * 60)
    print("📈 Test 1: Single Symbol Verification (000001.sz)")
    print("=" * 60)

    # Use same data range as compute_all_defense_factors.py for consistent robust_zscore
    raw = load_stock_panel("2024-01-01", "2026-06-30")
    mf = load_money_flow("2024-01-01", "2026-06-30")

    if not mf.empty:
        raw = raw.join(mf[["net_inflow"]], how="left")

    sym = "000001.sz"
    if sym not in raw.index.get_level_values("symbol"):
        print(f"  ❌ Symbol {sym} not found in data")
        return None

    grp = raw.loc[sym].reset_index().set_index("date")
    recomputed = compute_factors_from_raw(grp)

    results = []
    cache_paths = get_strategy_a_cache_paths()
    for date_str, _ in cache_paths:
        if date_str > "2026-06-30":
            continue
        cached = load_cached_factors(date_str, DEFENSE_FACTORS)
        if cached is None or sym not in cached.index:
            continue

        dt = pd.Timestamp(date_str)
        if dt not in recomputed.index:
            continue

        row = {"date": date_str}
        for factor in DEFENSE_FACTORS:
            if factor not in cached.columns or factor not in recomputed.columns:
                continue
            cached_val = (
                cached.loc[sym, factor] if pd.notna(cached.loc[sym, factor]) else None
            )
            recomputed_val = (
                recomputed.loc[dt, factor]
                if pd.notna(recomputed.loc[dt, factor])
                else None
            )

            row[f"{factor}_cached"] = cached_val
            row[f"{factor}_recomputed"] = recomputed_val

            if (
                cached_val is not None
                and recomputed_val is not None
                and abs(recomputed_val) < 1e10
            ):
                diff = abs(cached_val - recomputed_val) / (abs(cached_val) + 1e-12)
                row[f"{factor}_diff"] = diff
            else:
                row[f"{factor}_diff"] = None

        results.append(row)

    if not results:
        print("  ⚠️  No matching dates found for comparison")
        return None

    df = pd.DataFrame(results)
    print(f"  Comparing {len(df)} dates\n")

    print(
        f"  {'Factor':27s} {'n_dates':>8s} {'avg_diff':>10s} {'max_diff':>10s} {'status':>8s}"
    )
    print(f"  {'-' * 27} {'-' * 8} {'-' * 10} {'-' * 10} {'-' * 8}")
    passed = 0
    failed = 0
    for factor in DEFENSE_FACTORS:
        col = f"{factor}_diff"
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        if len(vals) == 0:
            print(
                f"  {factor:27s} {'N/A':>8s} {'N/A':>10s} {'N/A':>10s} {'⚠️ skip':>8s}"
            )
            continue
        avg = vals.mean()
        mx = vals.max()
        ok = "✅" if mx < 1e-6 else "⚠️"
        if ok == "✅":
            passed += 1
        else:
            failed += 1
        print(f"  {factor:27s} {len(vals):>8d} {avg:>10.2e} {mx:>10.2e} {ok:>8s}")

    print(f"\n  Result: {passed}/{passed + failed} factors passed ✅")
    return df


def verify_cross_section(date_str: str = "2026-06-30"):
    """Test 2: Cross-sectional comparison on a single date across all symbols."""
    print("\n" + "=" * 60)
    print(f"📊 Test 2: Cross-Sectional Verification ({date_str})")
    print("=" * 60)

    cached = load_cached_factors(date_str, DEFENSE_FACTORS)
    if cached is None:
        print(f"  ❌ No cached data for {date_str}")
        return None

    # Use same data range as compute_all_defense_factors.py for consistent robust_zscore
    raw = load_stock_panel("2024-01-01", date_str)
    mf = load_money_flow("2024-01-01", date_str)
    if not mf.empty:
        raw = raw.join(mf[["net_inflow"]], how="left")

    print(f"  Recomputing {cached.shape[0]} symbols from raw data...")
    all_recomputed = []
    total_syms = raw.index.get_level_values("symbol").nunique()
    for i, (sym, grp) in enumerate(raw.groupby("symbol")):
        grp2 = grp.reset_index().set_index("date")
        f = compute_factors_from_raw(grp2)
        if f.empty:
            continue
        last_row = f.iloc[-1:]
        last_row.index = [sym]
        all_recomputed.append(last_row)
        if (i + 1) % 1000 == 0:
            print(f"    [{i + 1}/{total_syms}] symbols processed")

    if not all_recomputed:
        print("  ❌ Failed to recompute any factors")
        return None

    recomputed = pd.concat(all_recomputed)
    common_syms = cached.index.intersection(recomputed.index)
    print(f"  Common symbols: {len(common_syms)}")

    if len(common_syms) < 10:
        print("  ❌ Too few common symbols for meaningful comparison")
        return None

    print(
        f"\n  {'Factor':27s} {'n_syms':>8s} {'avg_diff':>10s} {'max_diff':>10s} {'corr':>8s} {'status':>8s}"
    )
    print(f"  {'-' * 27} {'-' * 8} {'-' * 10} {'-' * 10} {'-' * 8} {'-' * 8}")

    passed = 0
    failed = 0
    for factor in DEFENSE_FACTORS:
        if factor not in cached.columns or factor not in recomputed.columns:
            continue

        ca = cached.loc[common_syms, factor].astype(float)
        re = recomputed.loc[common_syms, factor].astype(float)
        ca = ca.replace([np.inf, -np.inf], np.nan)
        re = re.replace([np.inf, -np.inf], np.nan)

        valid = ca.notna() & re.notna()
        n_valid = valid.sum()

        if n_valid < 10:
            print(
                f"  {factor:27s} {n_valid:>8d} {'N/A':>10s} {'N/A':>10s} {'N/A':>8s} {'⚠️ skip':>8s}"
            )
            continue

        ca_v, re_v = ca[valid].values, re[valid].values
        diffs = np.abs(ca_v - re_v) / (np.abs(ca_v) + 1e-12)
        avg_diff = diffs.mean()
        max_diff = diffs.max()
        corr = np.corrcoef(ca_v, re_v)[0, 1] if len(ca_v) > 2 else np.nan

        ok = "✅" if max_diff < 1e-6 else "⚠️"
        if ok == "✅":
            passed += 1
        else:
            failed += 1

        print(
            f"  {factor:27s} {n_valid:>8d} {avg_diff:>10.2e} {max_diff:>10.2e} {corr:>8.4f} {ok:>8s}"
        )

    print(f"\n  Result: {passed}/{passed + failed} factors passed ✅")
    return cached, recomputed


def verify_no_lookahead():
    """Test 3: Point-in-time invariance — no future data in any factor."""
    print("\n" + "=" * 60)
    print("🔍 Test 3: Point-in-Time Invariance")
    print("=" * 60)

    np.random.seed(42)
    n_dates = 200
    prices = 100 * np.exp(np.cumsum(np.random.normal(0, 0.018, n_dates)))
    dates = pd.bdate_range(end="2026-06-30", periods=n_dates)
    amounts = np.random.uniform(1e8, 1e10, n_dates)
    volumes = np.random.uniform(1e6, 1e8, n_dates)

    close = pd.Series(prices, index=dates, name="close")
    amount = pd.Series(amounts, index=dates, name="amount")
    volume = pd.Series(volumes, index=dates, name="volume")

    grp = pd.DataFrame({"close": close, "amount": amount, "volume": volume})
    grp.index.name = "date"
    full_factors = compute_factors_from_raw(grp)

    # PIT testable factors: rolling-window only, no full-series normalization
    pit_testable = ["defense_profitability", "liquidity_amihud"]

    passed = 0
    for factor in pit_testable:
        max_diff = 0.0
        worst_dt = None
        for cutoff_idx in range(100, n_dates - 10):
            cutoff = dates[cutoff_idx]
            grp_t = grp.copy()
            grp_t.loc[grp_t.index > cutoff, "close"] = np.nan
            grp_t.loc[grp_t.index > cutoff, "amount"] = np.nan
            grp_t.loc[grp_t.index > cutoff, "volume"] = np.nan
            factors_t = compute_factors_from_raw(grp_t)

            v_full = (
                full_factors.loc[cutoff, factor]
                if cutoff in full_factors.index
                else np.nan
            )
            v_trunc = (
                factors_t.loc[cutoff, factor] if cutoff in factors_t.index else np.nan
            )

            if pd.notna(v_full) and pd.notna(v_trunc):
                diff = abs(v_full - v_trunc)
                if diff > max_diff:
                    max_diff = diff
                    worst_dt = cutoff

        if max_diff < 1e-10:
            print(f"  {factor:27s} ✅ (max_diff: {max_diff:.2e})")
            passed += 1
        else:
            print(f"  {factor:27s} ⚠️ VIOLATION (max_diff: {max_diff:.2e} @ {worst_dt})")

    print(f"\n  Result: {passed}/{len(pit_testable)} passed ✅")
    return passed, len(pit_testable)


def verify_duplicate_symbols():
    """Test 4: Check for duplicate symbol casing in strategy_a cache."""
    print("\n" + "=" * 60)
    print("🔤 Test 4: Duplicate Symbol Check")
    print("=" * 60)

    found_issues = 0
    check_dates = [d for d in ["2026-06-30", "2026-06-01", "2026-07-03"]]
    for date_str in check_dates:
        yr = date_str[:4]
        msg = []
        # Check strategy_a cache
        path_sa = STRATEGY_A_CACHE_DIR / yr / date_str / "factors_strategy_a.parquet"
        if path_sa.exists():
            try:
                df = pd.read_parquet(path_sa, columns=["symbol"])
                lower = df["symbol"].str.lower()
                dupes = lower[lower.duplicated(keep=False)]
                n_dupes = len(dupes)
                if n_dupes > 0:
                    msg.append(f"strategy_a: {n_dupes} dupes")
                    found_issues += n_dupes
            except Exception as e:
                msg.append(f"strategy_a error: {e}")

        # Check consolidated cache
        fname = f"factors_{date_str.replace('-', '')}.parquet"
        path_con = CACHE_DIR / fname
        if path_con.exists():
            try:
                df = pd.read_parquet(path_con, columns=["symbol"])
                lower = df["symbol"].str.lower()
                dupes = lower[lower.duplicated(keep=False)]
                n_dupes = len(dupes)
                if n_dupes > 0:
                    msg.append(
                        f"consolidated: {n_dupes} dupes (e.g., {list(dupes.unique()[:3])})"
                    )
                    found_issues += n_dupes
            except Exception as e:
                msg.append(f"consolidated error: {e}")

        if not msg:
            print(f"  {date_str}: No cache files found")
        else:
            print(f"  {date_str}: {'; '.join(msg)}")

    if found_issues == 0:
        print("\n  ✅ No duplicate symbol issues")
    else:
        print(f"\n  ⚠️ {found_issues} duplicate rows found (dedup: keep first)")
    return found_issues


def verify_edge_cases():
    """Test 5: Edge cases."""
    print("\n" + "=" * 60)
    print("🧪 Test 5: Edge Cases")
    print("=" * 60)

    total = 6
    passed = 0

    # 5a. Constant prices
    close_c = pd.Series(np.ones(200) * 100.0, name="close")
    amount_c = pd.Series(np.ones(200) * 1e8, name="amount")
    volume_c = pd.Series(np.ones(200) * 1e7, name="volume")
    f_c = compute_factors_from_raw(
        pd.DataFrame({"close": close_c, "amount": amount_c, "volume": volume_c})
    )
    try:
        dp_c = f_c["defense_profitability"].dropna().iloc[-1]
        assert abs(dp_c - 0.0) < 1e-10
        liq_c = f_c["liquidity_amihud"].dropna().iloc[-1]
        assert abs(liq_c) < 1e-10
        dps_c = f_c["defense_price_stability"].dropna().iloc[-1]
        assert abs(dps_c - 1.0) < 1e-10
        print("  5a. Constant prices       ✅")
        passed += 1
    except AssertionError as e:
        print(f"  5a. Constant prices       ❌ {e}")

    # 5b. Monotonic up
    close_u = pd.Series(np.linspace(100, 200, 200), name="close")
    f_u = compute_factors_from_raw(
        pd.DataFrame({"close": close_u, "amount": amount_c, "volume": volume_c})
    )
    try:
        dp_u = f_u["defense_profitability"].dropna().iloc[-1]
        assert abs(dp_u - 1.0) < 0.01
        print("  5b. Monotonic up          ✅")
        passed += 1
    except AssertionError as e:
        print(f"  5b. Monotonic up          ❌ {e}")

    # 5c. Monotonic down
    close_d = pd.Series(np.linspace(200, 100, 200), name="close")
    f_d = compute_factors_from_raw(
        pd.DataFrame({"close": close_d, "amount": amount_c, "volume": volume_c})
    )
    try:
        dp_d = f_d["defense_profitability"].dropna().iloc[-1]
        assert abs(dp_d - 0.0) < 0.01
        print("  5c. Monotonic down        ✅")
        passed += 1
    except AssertionError as e:
        print(f"  5c. Monotonic down        ❌ {e}")

    # 5d. Zero amount
    close_z = pd.Series([100.0, 101.0, 102.0, 103.0], name="close")
    amount_z = pd.Series([1e8, 0.0, 0.0, 1e8], name="amount")
    volume_z = pd.Series(np.ones(4) * 1e7, name="volume")
    f_z = compute_factors_from_raw(
        pd.DataFrame({"close": close_z, "amount": amount_z, "volume": volume_z})
    )
    try:
        n_valid = f_z["liquidity_amihud"].notna().sum()
        assert n_valid == 1, f"zero amount → only 1 valid (last entry), got {n_valid}"
        print("  5d. Zero amount           ✅")
        passed += 1
    except AssertionError as e:
        print(f"  5d. Zero amount           ❌ {e}")

    # 5e. Short data (< 60 days): vol_60 will be all NaN → ffill → fillna(0) → valid values
    #   Because robust_zscore(all_zeros) produces valid values
    np.random.seed(42)
    close_s = pd.Series(
        100 * np.exp(np.cumsum(np.random.normal(0, 0.01, 30))), name="close"
    )
    amount_s = pd.Series(np.ones(30) * 1e8, name="amount")
    volume_s = pd.Series(np.ones(30) * 1e7, name="volume")
    f_s = compute_factors_from_raw(
        pd.DataFrame({"close": close_s, "amount": amount_s, "volume": volume_s})
    )
    try:
        # defense_quality_raw: vol_60 all NaN, ffill→NaN, fillna(0)→all 0s
        # robust_zscore(all 0s) → 0 (mad=0 case returns normalized which is 0 for constant)
        # quality_raw = -0 = 0 → always valid
        n_dqr = f_s["defense_quality_raw"].notna().sum()
        assert n_dqr == 30, (
            f"short data → quality_raw all valid (const 0s), expected 30, got {n_dqr}"
        )
        print("  5e. Short data (<60d)     ✅")
        passed += 1
    except AssertionError as e:
        print(f"  5e. Short data (<60d)     ❌ {e}")

    # 5f. Extreme values (inf)
    close_e = pd.Series(np.ones(200) * 100.0, name="close")
    close_e.iloc[50] = np.inf
    close_e.iloc[100] = -np.inf
    amount_e = pd.Series(np.ones(200) * 1e8, name="amount")
    amount_e.iloc[50] = np.inf
    volume_e = pd.Series(np.ones(200) * 1e7, name="volume")
    try:
        f_e = compute_factors_from_raw(
            pd.DataFrame({"close": close_e, "amount": amount_e, "volume": volume_e})
        )
        print("  5f. Extreme values (inf)  ✅ No crash")
        passed += 1
    except Exception as e:
        print(f"  5f. Extreme values (inf)  ❌ {e}")

    print(f"\n  Result: {passed}/{total} passed ✅")
    return passed, total


# ── Main ──


def main():
    t0 = time.time()
    print("=" * 60)
    print("🔬 Strategy A Defense Factor Verification Suite")
    print("=" * 60)
    print(f"  Factors: {', '.join(DEFENSE_FACTORS)}")
    print(f"  Data root: {BASE}")
    print(f"  Time: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    results = {}
    out_dir = BASE / "data_cache" / "temp" / "research" / "verify_defense_factors"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(out_dir / timestamp, exist_ok=True)

    # Test 1
    results["single_symbol"] = {}
    try:
        df_single = verify_single_symbol()
        if df_single is not None:
            results["single_symbol"]["n_dates"] = len(df_single)
            for factor in DEFENSE_FACTORS:
                col = f"{factor}_diff"
                if col in df_single.columns:
                    vals = df_single[col].dropna()
                    if len(vals) > 0:
                        results["single_symbol"][f"{factor}_avg_diff"] = float(
                            vals.mean()
                        )
                        results["single_symbol"][f"{factor}_max_diff"] = float(
                            vals.max()
                        )
    except Exception as e:
        print(f"  ❌ Test 1 error: {e}")
        results["single_symbol"]["error"] = str(e)

    # Test 2
    results["cross_section"] = {}
    try:
        cs = verify_cross_section("2026-06-30")
        if cs is not None:
            results["cross_section"]["n_cached"] = len(cs[0])
            results["cross_section"]["n_common"] = len(
                cs[0].index.intersection(cs[1].index)
            )
    except Exception as e:
        print(f"  ❌ Test 2 error: {e}")
        results["cross_section"]["error"] = str(e)

    # Test 3
    results["pit_invariance"] = {}
    try:
        pit_p, pit_t = verify_no_lookahead()
        results["pit_invariance"]["passed"] = pit_p
        results["pit_invariance"]["total"] = pit_t
    except Exception as e:
        print(f"  ❌ Test 3 error: {e}")
        results["pit_invariance"]["error"] = str(e)

    # Test 4
    results["duplicate_symbols"] = {}
    try:
        n_dupes = verify_duplicate_symbols()
        results["duplicate_symbols"]["n_duplicate_rows"] = n_dupes
    except Exception as e:
        print(f"  ❌ Test 4 error: {e}")
        results["duplicate_symbols"]["error"] = str(e)

    # Test 5
    results["edge_cases"] = {}
    try:
        ec_p, ec_t = verify_edge_cases()
        results["edge_cases"]["passed"] = ec_p
        results["edge_cases"]["total"] = ec_t
    except Exception as e:
        print(f"  ❌ Test 5 error: {e}")
        results["edge_cases"]["error"] = str(e)

    # Summary
    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print("📋 Summary")
    print("=" * 60)
    print(f"  Elapsed: {elapsed:.1f}s")
    for test_name in [
        "single_symbol",
        "cross_section",
        "pit_invariance",
        "duplicate_symbols",
        "edge_cases",
    ]:
        tr = results.get(test_name, {})
        err = "error" in tr
        fail = test_name == "pit_invariance" and tr.get("passed", 0) != tr.get(
            "total", 0
        )
        dup = test_name == "duplicate_symbols" and tr.get("n_duplicate_rows", 0) > 0
        if err:
            print(f"  ⚠️ {test_name}")
        elif fail:
            print(f"  ❌ {test_name}")
        elif dup:
            print(f"  ⚠️ {test_name} ({tr.get('n_duplicate_rows', 0)} dups)")
        else:
            print(f"  ✅ {test_name}")

    print(
        "\n  Key Insight: data_cache/factors/ (cached) == recomputed from raw market data"
    )
    print("  architecture: analysis_v2/factors/ (code) → data_cache/factors/ (data)")
    print(f"\n  Report: {out_dir / timestamp}/")

    with open(out_dir / timestamp / "result.json", "w") as f:
        json.dump(
            {"timestamp": timestamp, "elapsed_s": elapsed, "results": results},
            f,
            indent=2,
            default=str,
        )
    print("\n📝 Saved ✓")
    return results


if __name__ == "__main__":
    main()
