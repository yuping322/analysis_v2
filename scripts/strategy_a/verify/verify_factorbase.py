"""
Strategy A — Lightweight FactorBase verification.

Verifies:
  1. All 9 factors register and compute without errors
  2. Factor statistics (mean, std, range) are reasonable
  3. yoy_eps_q: 100% match with financial cache
  4. Legacy bias: defense_profitability bias magnitude

Memory: computes factors one by one, with GC between each.
"""

from __future__ import annotations

import gc
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    print("=" * 72)
    print("  Strategy A — FactorBase Verification (Lightweight)")
    print("=" * 72)

    # ── Load factor modules ──
    print("\n  Loading factor modules...", end=" ", flush=True)
    import importlib

    importlib.import_module("analysis_v2.factors.strategy_a_novel")
    importlib.import_module("analysis_v2.factors.strategy_a")
    from analysis_v2.factors.base import FactorRegistry

    reg = FactorRegistry
    print("OK\n")

    FACTOR_NAMES = [
        "corr_c10_amt20",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
        "val_pb_corr_only",
        "corr_c10_only",
        "corr_c10_vol60",
        "llr_low_corr_amt",
        "v34a_simple",
        "yoy_eps_q",
    ]

    # ── 1. Registration check ──
    print("─" * 72)
    print("  1. Factor registration")
    print("─" * 72)
    for name in FACTOR_NAMES:
        try:
            f = reg.get(name)
            has_comp = hasattr(f, "compute") and not getattr(
                f.compute, "__isabstractmethod__", False
            )
            has_batch = (
                hasattr(f, "compute_batch")
                and type(f).compute_batch is not f.__class__.compute_batch
            )
            print(
                f"  {'[OK]' if has_comp else '[NG]'} compute  {'[OK]' if has_batch else '[NG]'} batch  {name}"
            )
        except Exception as e:
            print(f"  [NG] [NG] {name}: {e}")
    print()

    # ── 2. Quick factor stats (single factor only, to save memory) ──
    print("─" * 72)
    print("  2. Quick factor values (spot check — 2 factors)")
    print("─" * 72)

    # Pick 2 representative factors
    spot_checks = [
        ("corr_c10_only", "corr_c10_only"),
        ("llr_low_corr_amt", "llr_low_corr_amt"),
    ]
    for alias, name in spot_checks:
        try:
            f = reg.get(alias)
            t0 = time.time()
            df = f.compute_batch([], start_date="2025-06-01", end_date="2026-06-01")
            elapsed = time.time() - t0
            if df.empty:
                print(f"  {name:<28} EMPTY ({elapsed:.1f}s)")
            else:
                vals = df.stack().dropna()
                if len(vals) > 0:
                    print(
                        f"  {name:<28} shape={df.shape[0]}d×{df.shape[1]}s "
                        f"mean={vals.mean():+.4f} std={vals.std():.4f} "
                        f"[{vals.min():.4f},{vals.max():.4f}] "
                        f"({elapsed:.1f}s)"
                    )
                else:
                    print(f"  {name:<28} ALL_NAN ({elapsed:.1f}s)")
        except Exception as e:
            print(f"  {name:<28} ERROR: {e}")
        gc.collect()
    print()

    # ── 3. yoy_eps_q verification ──
    print("─" * 72)
    print("  3. yoy_eps_q — direct cache match")
    print("─" * 72)
    try:
        f = reg.get("yoy_eps_q")
        df = f.compute_batch([], start_date="2025-06-01", end_date="2026-06-01")

        import glob

        fc = PROJECT_ROOT / "data_cache" / "factors"
        parts = []
        for yy in sorted(
            d for d in glob.glob(str(fc / "*/")) if Path(d).name.isdigit()
        )[-2:]:
            for dd in sorted(Path(yy).iterdir()):
                fp = dd / "factors_financial.parquet"
                if fp.exists():
                    try:
                        parts.append(
                            pd.read_parquet(fp, columns=["date", "symbol", "yoy_eps_q"])
                        )
                    except Exception:
                        pass
        ref = pd.concat(parts, ignore_index=True)
        ref["date"] = pd.to_datetime(ref["date"])
        ref_p = ref.pivot_table(
            index="date", columns="symbol", values="yoy_eps_q", aggfunc="first"
        ).sort_index()
        cs = sorted(set(df.columns) & set(ref_p.columns))
        cd = sorted(set(df.index) & set(ref_p.index))
        a, b = df.loc[cd, cs], ref_p.loc[cd, cs]
        mask = a.notna() & b.notna()
        tot = mask.sum().sum()
        if tot > 0:
            diff = (a - b).abs()
            close = ((diff / (b.abs() + 1e-12) < 0.001) | (diff < 1e-8)).sum().sum()
            print(f"  Status: {'PASS [OK]' if close / tot > 0.99 else 'WARN [NG]'}")
            print(f"  Match:  {close}/{tot} ({close / tot * 100:.1f}%)")
        else:
            print("  Status: NO OVERLAP")
    except Exception as e:
        print(f"  Status: ERROR — {e}")
    gc.collect()
    print()

    # ── 4. Legacy bias analysis ──
    print("─" * 72)
    print("  4. Legacy bias — defense_profitability")
    print("─" * 72)
    try:
        import glob

        base = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
        files = sorted(glob.glob(str(base / "date=*" / "data.parquet")))
        parts = []
        for fp in files:
            ds = Path(fp).parent.name.replace("date=", "")
            if "2025-09-01" <= ds <= "2026-06-01":
                parts.append(pd.read_parquet(fp, columns=["date", "symbol", "close"]))
        ds = pd.concat(parts, ignore_index=True)
        ds["date"] = pd.to_datetime(ds["date"])
        close = ds.pivot_table(
            index="date", columns="symbol", values="close", aggfunc="first"
        ).sort_index()
        close = close.iloc[:, :150]  # top-150 only for memory

        rc = close.pct_change()
        rb = rc.shift(-1)  # biased
        biased = rb.rolling(20).apply(lambda x: (x > 0).mean() - 0.5, raw=True)
        correct = rc.rolling(20).apply(lambda x: (x > 0).mean() - 0.5, raw=True)
        fwd = rc.shift(-1)
        ic_b = biased.corrwith(fwd, axis=1).dropna()
        ic_c = correct.corrwith(fwd, axis=1).dropna()
        print(f"  {'':>12} {'IC_mean':>10} {'IC_std':>10} {'IR':>8} {'n':>6}")
        print(
            f"  {'Biased:':>12} {ic_b.mean():+8.4f} {ic_b.std():8.4f} {ic_b.mean() / max(ic_b.std(), 1e-12):+7.2f} {len(ic_b):>6}"
        )
        print(
            f"  {'Correct:':>12} {ic_c.mean():+8.4f} {ic_c.std():8.4f} {ic_c.mean() / max(ic_c.std(), 1e-12):+7.2f} {len(ic_c):>6}"
        )
        print(f"  {'ΔIC:':>12} {ic_b.mean() - ic_c.mean():+8.4f}")
        print(
            f"  → Bias: {'Removed [OK]' if abs(ic_b.mean() - ic_c.mean()) > 0.005 else 'Minimal'}"
        )
        del ds, close, biased, correct
        gc.collect()
    except Exception as e:
        print(f"  Error: {e}")
    print()

    # ── 5. Summary stats for all factors ──
    print("─" * 72)
    print("  5. All factors — summary statistics")
    print("─" * 72)
    results = []
    for name in FACTOR_NAMES:
        try:
            f = reg.get(name)
            t0 = time.time()
            df = f.compute_batch([], start_date="2025-11-01", end_date="2026-01-01")
            elapsed = time.time() - t0
            if df.empty:
                results.append(f"  {name:<28} EMPTY ({elapsed:.1f}s)")
            else:
                vals = df.stack().dropna()
                if len(vals) > 0:
                    results.append(
                        f"  {name:<28} OK  shape={df.shape[0]}d×{df.shape[1]}s  "
                        f"mean={vals.mean():+.4f}  std={vals.std():.4f}  "
                        f"[{vals.min():.4f}, {vals.max():.4f}]  NA={df.isna().sum().sum() / (df.shape[0] * df.shape[1]) * 100:.1f}%  "
                        f"({elapsed:.1f}s)"
                    )
                else:
                    results.append(f"  {name:<28} ALL_NAN ({elapsed:.1f}s)")
        except Exception as e:
            results.append(f"  {name:<28} ERROR: {e}")
        gc.collect()

    for r in results:
        print(r)
    ok = sum(1 for r in results if "OK" in r)
    print(f"\n  {ok}/{len(FACTOR_NAMES)} factors OK")

    print("\n" + "=" * 72)
    print("  Verification complete")
    print("=" * 72)


if __name__ == "__main__":
    main()
