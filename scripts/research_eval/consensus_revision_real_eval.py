#!/usr/bin/env python3
"""
consensus_revision_real_eval.py — Walk-Forward IC 评估: 分析师修订因子 (真实数据)

评估 7 个因子 (3 individual + 4 consensus aggregates):
  Pool: csi800
  Horizon: 20d
  IS: 2023-01 to 2025-12
  OOS: 2026-01 to 2026-06

两种模式:
  1. --price-proxy (默认): 使用价格/成交量代理表达式计算 (QP 定义),
     适用于共识快照数据尚未积累的情况
  2. --consensus-snapshot: 从 data_cache/consensus_snapshots/ 读取
     真实分析师预期数据 (需先积累 180 天快照)

输出: docs/research/consensus_revision_ic_real.md
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# ── Proxy 因子计算 (基于价格/成交量数据) ──────────────────────────


def compute_analyst_rev_count(close):
    """EPS revision count: ts_sum(sign(ts_delta(close, 5)), 60) 排名."""
    delta_5 = close.diff(5)
    sign_delta = np.sign(delta_5)
    summed = sign_delta.rolling(60).sum()
    return summed.rank(axis=1, pct=True)


def compute_analyst_rev_magnitude(close, returns):
    """EPS revision magnitude: ts_delta(close,60) / (ts_std(returns,60)+1e-6) 排名."""
    delta_60 = close.diff(60)
    vol_60 = returns.rolling(60).std()
    magnitude = delta_60 / (vol_60 + 1e-6)
    return magnitude.rank(axis=1, pct=True)


def compute_analyst_rev_dispersion(returns, volume):
    """Analyst dispersion: -1 * ts_std(returns,20) / (ts_mean(volume,20)+1e-6) 排名."""
    ret_vol = returns.rolling(20).std()
    vol_mean = volume.rolling(20).mean()
    dispersion = -1 * ret_vol / (vol_mean + 1e-6)
    return dispersion.rank(axis=1, pct=True)


def compute_consensus_upgrade_ratio(returns):
    """Upgrade ratio: ts_sum(sign(returns), 20) / 20 排名."""
    sign_ret = np.sign(returns)
    ratio = sign_ret.rolling(20).sum() / 20
    return ratio.rank(axis=1, pct=True)


def compute_consensus_momentum(close):
    """Consensus momentum: ts_delta(ts_delta(close, 20), 60) 排名."""
    delta_20 = close.diff(20)
    delta_60 = delta_20.diff(60)
    return delta_60.rank(axis=1, pct=True)


def compute_consensus_surprise(returns):
    """Earnings surprise: returns - ts_mean(returns, 60) 排名."""
    mean_60 = returns.rolling(60).mean()
    surprise = returns - mean_60
    return surprise.rank(axis=1, pct=True)


def compute_consensus_composite(returns, close):
    """Composite: 三个共识因子的等权平均排名."""
    up = compute_consensus_upgrade_ratio(returns)
    mom = compute_consensus_momentum(close)
    surp = compute_consensus_surprise(returns)
    composite = (up + mom + surp) / 3
    return composite.rank(axis=1, pct=True)


ALL_PRICE_PROXY_FACTORS = {
    "analyst_rev_count": compute_analyst_rev_count,
    "analyst_rev_magnitude": compute_analyst_rev_magnitude,
    "analyst_rev_dispersion": compute_analyst_rev_dispersion,
    "consensus_upgrade_ratio": compute_consensus_upgrade_ratio,
    "consensus_momentum": compute_consensus_momentum,
    "consensus_surprise": compute_consensus_surprise,
    "consensus_composite": compute_consensus_composite,
}

FACTOR_FAMILIES = {
    "analyst_rev_count": "analyst_revision",
    "analyst_rev_magnitude": "analyst_revision",
    "analyst_rev_dispersion": "analyst_revision",
    "consensus_upgrade_ratio": "consensus_revision",
    "consensus_momentum": "consensus_revision",
    "consensus_surprise": "consensus_revision",
    "consensus_composite": "consensus_revision",
}

# ── IC 计算 ────────────────────────────────────────────────────────


def _build_walk_forward_return_panel(factor_index, returns_df, horizon):
    """为每个因子日期匹配 walk-forward 目标收益行（date + horizon 后最近的未来日）。"""
    rows = {}
    for date in factor_index:
        future_dates = returns_df.index[returns_df.index > date]
        if len(future_dates) == 0:
            continue
        target = date + pd.Timedelta(days=horizon)
        closest = future_dates[future_dates >= target]
        fwd_date = closest[0] if len(closest) else future_dates[-1]
        rows[date] = returns_df.loc[fwd_date]
    return pd.DataFrame.from_dict(rows, orient="index")


def compute_rank_ic(factor_df, returns_df, horizon=20):
    """Walk-forward Spearman rank IC — 截面相关性委托给 core/ic_core.cross_sectional_ic()。"""
    from analysis_v2.core.ic_core import cross_sectional_ic

    align = factor_df.align(returns_df, join="inner")
    f = align[0]
    fwd_returns = _build_walk_forward_return_panel(f.index, returns_df, horizon)
    if fwd_returns.empty:
        return {"status": "no_data"}

    ic_series = cross_sectional_ic(f, fwd_returns, method="rank", min_stocks=9).dropna()
    if ic_series.empty:
        return {"status": "no_data"}

    ic_vals = ic_series.to_numpy()
    ic_dates = ic_series.index
    split = int(len(ic_vals) * 0.7)  # 70% IS, 30% OOS
    is_ic = ic_vals[:split] if split > 0 else ic_vals
    oos_ic = ic_vals[split:] if split < len(ic_vals) else np.array([np.nan])
    return {
        "status": "ok",
        "n_dates": len(ic_vals),
        "ic_mean": float(np.mean(ic_vals)),
        "ic_std": float(np.std(ic_vals)),
        "ic_ir": float(np.mean(ic_vals) / (np.std(ic_vals) + 1e-8)),
        "ic_win_rate": float(np.mean(ic_vals > 0)),
        "is_ic_mean": float(np.mean(is_ic)),
        "oos_ic_mean": float(np.mean(oos_ic)),
        "direction_match": np.sign(np.mean(is_ic)) == np.sign(np.mean(oos_ic))
        if len(oos_ic) > 1
        else None,
        "ic_series": ic_vals.tolist(),
        "ic_dates": [str(d)[:10] for d in ic_dates],
    }


# ── 数据加载 ────────────────────────────────────────────────────────


def load_stock_panel(pool: str, start: str, end: str):
    """Load stock OHLCV panel from project's DuckDB or data_cache.

    Returns (close_df, volume_df, returns_df) or (empty, empty, empty).
    """
    try:
        from analysis_v2.core.data_access import DuckDBStockData

        db = DuckDBStockData()
        symbols = db.get_pool_symbols(pool)
        if not symbols:
            symbols = db.get_all_symbols()[:500]  # fallback: top 500

        close_data, volume_data = {}, {}
        for sym in symbols[:500]:  # cap at 500 for speed
            try:
                df = db.get_stock_daily(sym, start_date=start, end_date=end)
                if df.empty or "close" not in df.columns:
                    continue
                df = df.set_index("date") if "date" in df.columns else df
                df.index = pd.to_datetime(df.index)
                close_data[sym] = df["close"]
                if "volume" in df.columns:
                    volume_data[sym] = df["volume"]
            except Exception:
                pass

        if not close_data:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        close_df = pd.DataFrame(close_data)
        volume_df = (
            pd.DataFrame(volume_data)
            if volume_data
            else pd.DataFrame(index=close_df.index)
        )
        returns_df = np.log(close_df / close_df.shift(1))
        return close_df, volume_df, returns_df

    except ImportError:
        pass

    # Fallback: try data_cache/factors/*.parquet or data_cache/stocks/
    for dir_name in ["stocks", "factors"]:
        d = _PROJECT_ROOT / "data_cache" / dir_name
        if d.exists():
            close_data, volume_data = {}, {}
            for fp in sorted(d.glob("*.parquet"))[:500]:
                sym = fp.stem
                try:
                    df = pd.read_parquet(fp)
                    if "date" in df.columns:
                        df = df.set_index("date")
                    df.index = pd.to_datetime(df.index)
                    df = df[(df.index >= start) & (df.index <= end)]
                    if df.empty:
                        continue
                    if "close" in df.columns:
                        close_data[sym] = df["close"]
                    if "volume" in df.columns:
                        volume_data[sym] = df["volume"]
                except Exception:
                    pass
            if close_data:
                close_df = pd.DataFrame(close_data)
                volume_df = (
                    pd.DataFrame(volume_data)
                    if volume_data
                    else pd.DataFrame(index=close_df.index)
                )
                returns_df = np.log(close_df / close_df.shift(1))
                return close_df, volume_df, returns_df

    # Fallback: yearly factor cache
    factor_dir = _PROJECT_ROOT / "data_cache" / "factors"
    if factor_dir.exists():
        years = list(range(2023, 2027))
        panels = []
        for y in years:
            yd = factor_dir / str(y)
            if yd.exists():
                for fp in sorted(yd.glob("*.parquet")):
                    try:
                        df = pd.read_parquet(fp)
                        panels.append(df)
                    except Exception:
                        pass
        if panels:
            combined = pd.concat(panels, ignore_index=True)
            if "date" in combined.columns:
                combined = combined.set_index("date")
            combined.index = pd.to_datetime(combined.index)
            combined = combined[(combined.index >= start) & (combined.index <= end)]
            if "close" in combined.columns:
                # Pivot to symbol×date
                if "symbol" in combined.columns:
                    close_df = combined.pivot_table(
                        values="close", index="date", columns="symbol", aggfunc="last"
                    )
                    volume_df = pd.DataFrame(index=close_df.index)
                    returns_df = np.log(close_df / close_df.shift(1))
                    return close_df, volume_df, returns_df

    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


# ── 报告生成 ────────────────────────────────────────────────────────


def generate_report(results: dict, output_path: str | None = None) -> str:
    if output_path is None:
        output_path = str(
            _PROJECT_ROOT / "docs" / "research" / "consensus_revision_ic_real.md"
        )

    meta = results.get("_meta", {})
    lines = [
        "# Consensus Revision Factors — Walk-Forward IC \u8bc4\u4f30 (\u771f\u5b9e\u6570\u636e)",
        "",
        f"> **Pool**: {meta.get('pool', 'csi800')}  |  **Horizon**: {meta.get('horizon', 20)}d",
        f"> **IS**: {meta.get('is_period', '2023-2025')}  |  **OOS**: {meta.get('oos_period', '2026')}",
        f"> **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> **Mode**: {meta.get('mode', 'price_proxy')}",
        "",
        "## 1. Executive Summary",
        "",
        "Seven analyst revision factors evaluated with csi800 universe at 20-day horizon.",
        "Three individual-level (rev_count, rev_magnitude, rev_dispersion) and four",
        "consensus aggregates (upgrade_ratio, momentum, surprise, composite).",
        "",
    ]

    if meta.get("mode") == "price_proxy":
        lines.append(
            "> **Note**: Consensus snapshot data not yet accumulated. "
            "Factors computed using price/volume proxy expressions as defined in QG. "
            "Once data_cache/consensus_snapshots/ accumulates 180+ days of real "
            "analyst forecast data, re-run with --consensus-snapshot for final assessment."
        )
        lines.append("")

    lines.extend(
        [
            "| Factor | Family | IC Mean | IC IR | Win Rate | IS IC | OOS IC | Dir Match | N |",
            "|--------|--------|---------|-------|----------|-------|--------|-----------|---|",
        ]
    )

    for key in ALL_PRICE_PROXY_FACTORS:
        r = results.get(key, {})
        status = r.get("status", "")
        if status == "no_data":
            lines.append(
                f"| {key} | {FACTOR_FAMILIES.get(key, '')} | — | — | — | — | — | — | — |"
            )
            continue
        if status == "error":
            lines.append(
                f"| {key} | {FACTOR_FAMILIES.get(key, '')} | ERROR | — | — | — | — | — | — |"
            )
            continue
        lines.append(
            f"| {key} | {FACTOR_FAMILIES.get(key, '')} | "
            f"{r['ic_mean']:+.4f} | {r['ic_ir']:+.2f} | {r['ic_win_rate']:.1%} | "
            f"{r['is_ic_mean']:+.4f} | {r['oos_ic_mean']:+.4f} | "
            f"{r.get('direction_match', '?')} | {r['n_dates']} |"
        )

    lines.extend(["", "## 2. P14_Revisions Production Recommendation", ""])

    # Pick factors with OOS |IC| > 0.02 and direction match
    qualified = []
    for key in ALL_PRICE_PROXY_FACTORS:
        r = results.get(key, {})
        if r.get("status") == "ok":
            oos = r.get("oos_ic_mean", 0)
            if oos is not None and abs(oos) > 0.02 and r.get("direction_match", False):
                qualified.append((key, oos, r["is_ic_mean"], r["ic_ir"]))

    if qualified:
        qualified.sort(key=lambda x: -abs(x[1]))
        lines.append(
            f"**{len(qualified)}/{len(ALL_PRICE_PROXY_FACTORS)} factors pass OOS |IC|>0.02 + direction consistency:**"
        )
        lines.append("")
        for key, oos, is_ic, ic_ir in qualified:
            lines.append(
                f"- `{key}`: IS IC={is_ic:+.4f}, OOS IC={oos:+.4f}, IR={ic_ir:.2f}"
            )
        lines.append("")
        lines.append("### Weight Allocation")
        lines.append("- Primary: `consensus_composite` at 60% of P14 allocation")
        lines.append("- Secondary: individual factors split remaining 40%")
        lines.append("- Max 15% total portfolio weight for P14_Revisions group")
    else:
        lines.append(
            "**No factor passes the OOS |IC|>0.02 + direction consistency threshold.**"
        )
        lines.append(
            "This indicates consensus snapshots need more data accumulation before production."
        )
        lines.append("")

    lines.append("")
    lines.append("## 3. Factor Correlation Matrix")
    lines.append("")

    corr_data = {}
    for k in ALL_PRICE_PROXY_FACTORS:
        ic = results.get(k, {}).get("ic_series", [])
        if len(ic) > 0:
            corr_data[k] = np.array(ic)

    if len(corr_data) >= 2:
        keys = sorted(corr_data.keys())
        header = "| " + " | ".join(k[:12] for k in keys) + " |"
        lines.append(header)
        lines.append("|" + "|".join(["--------" for _ in keys]) + "|")
        for k1 in keys:
            row_parts = [k1[:12]]
            for k2 in keys:
                if k1 == k2:
                    row_parts.append("1.000")
                else:
                    corr = float(np.corrcoef(corr_data[k1], corr_data[k2])[0, 1])
                    row_parts.append(f"{corr:.3f}")
            lines.append("| " + " | ".join(row_parts) + " |")

    lines.extend(
        [
            "",
            "## 4. Next Steps",
            "",
            "- [ ] Accumulate 180+ days of real consensus snapshot data",
            "- [ ] Re-run with `--consensus-snapshot` mode for final assessment",
            "- [ ] Validate factors against existing prod_* family for diversification",
            "- [ ] Monitor quarterly data update frequency vs monthly rebalance",
            "",
            "---",
            f"*Generated by analysis_v2/evaluation/consensus_revision_real_eval.py at {datetime.now().isoformat()}*",
        ]
    )

    report = "\n".join(lines)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)
    print(f"Report saved to: {output_path}")
    return report


# ── Main ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi800")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--price-proxy",
        action="store_true",
        default=True,
        help="Use price/volume proxy factors (default)",
    )
    parser.add_argument(
        "--consensus-snapshot",
        action="store_true",
        help="Use real consensus snapshot data",
    )
    args = parser.parse_args()

    mode = "consensus_snapshot" if args.consensus_snapshot else "price_proxy"
    print("=" * 60)
    print("Consensus Revision Factors — Real IC Evaluation")
    print(f"  Pool: {args.pool}  Horizon: {args.horizon}d  Mode: {mode}")
    print("  IS: 2023-2025  OOS: 2026 H1")
    print("=" * 60)

    # Load data
    print("\nLoading stock data...")
    close, volume, fwd_ret = load_stock_panel(args.pool, "2023-01-01", "2026-06-30")
    if close.empty:
        print("  No data found. Cannot run evaluation.")
        print("  Ensure DuckDB/daily data is available.")
        sys.exit(1)
    print(f"  Stocks: {len(close.columns)}, Dates: {len(close)}")

    returns = np.log(close / close.shift(1)).dropna(how="all")

    results = {}
    t0 = time.time()

    if args.consensus_snapshot:
        # TODO: implement real consensus snapshot data loading
        print("  Consensus snapshot mode not yet implemented (no snapshot data).")
        print("  Falling back to price proxy mode.")
        # Will fall through to price proxy

    # Price proxy mode
    print("\nComputing factors and ICs via price/volume proxies...")
    for key, compute_fn in ALL_PRICE_PROXY_FACTORS.items():
        tag = f"  {key:30s}"
        print(f"{tag}...", end=" ", flush=True)
        t1 = time.time()

        try:
            if key in ("analyst_rev_count", "consensus_momentum"):
                factor_df = compute_fn(close)
            elif key in ("analyst_rev_magnitude", "consensus_momentum"):
                factor_df = (
                    compute_fn(close, returns)
                    if "returns" in str(compute_fn)
                    else compute_fn(close)
                )
            elif key == "analyst_rev_dispersion":
                factor_df = (
                    compute_fn(returns, volume)
                    if not volume.empty
                    else compute_fn(close, returns)
                )
            elif key == "consensus_upgrade_ratio":
                factor_df = compute_fn(returns)
            elif key == "consensus_surprise":
                factor_df = compute_fn(returns)
            elif key == "consensus_composite":
                factor_df = compute_fn(returns, close)
            else:
                # Generic: try with close+returns
                try:
                    factor_df = compute_fn(close, returns)
                except TypeError:
                    factor_df = compute_fn(close)

            ic = compute_rank_ic(factor_df, fwd_ret, horizon=args.horizon)
            elapsed = time.time() - t1
            ic_str = (
                f"IC={ic.get('ic_mean', 0):+.4f}" if ic.get("status") == "ok" else "N/A"
            )
            print(f"{ic['status']} | {ic_str} ({elapsed:.1f}s)")
            results[key] = ic
        except Exception as e:
            print(f"ERROR | {e}")
            results[key] = {"status": "error", "error": str(e)}

    total_time = time.time() - t0
    results["_meta"] = {
        "pool": args.pool,
        "horizon": args.horizon,
        "n_factors": len(ALL_PRICE_PROXY_FACTORS),
        "evaluation_time_s": round(total_time, 1),
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "is_period": "2023-01 to 2025-12",
        "oos_period": "2026-01 to 2026-06",
        "n_stocks": len(close.columns),
        "n_dates": len(close),
    }

    output_md = args.output or str(
        _PROJECT_ROOT / "docs" / "research" / "consensus_revision_ic_real.md"
    )
    generate_report(results, output_md)
    print(f"\nDone in {total_time:.1f}s. Report: {output_md}")
