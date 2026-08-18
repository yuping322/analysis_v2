#!/usr/bin/env python3
"""Phase 1: Multi-factor Industry Rotation IC Evaluation.

Builds industry rotation factors at SW L1 (31 industries) level, evaluates IC
using FactorEval.ic_decay, and compares multi-factor composite vs single momentum.

Factors:
  - momentum_60d:     60d Sharpe ratio of industry index returns
  - crowding_davol20: DAVOL20 (volume / 20d mean - 1), high = crowded
  - prosperity_yoy:   median netprofit_yoy of constituent stocks (quarterly, ffill)
  - composite_3f:     z-score weighted (mom - crowd + 0.5*prosperity)

Baselines:
  - cs_20d:       R10-style 20d log-slope*R^2 momentum + vol stability
  - mom_20d_ret:  simple 20d return
  - mom_60d_ret:  simple 60d return

Data note: north_holdings A-share data too sparse (1-7 stocks/day pre-2023),
so foreign capital factor is dropped. See report for details.

H1: Multi-factor composite > single momentum for industry selection.

Output: data_cache/temp/research/industry_multi_factor_<run_id>/
"""

from __future__ import annotations

import json
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics import FactorEval

warnings.filterwarnings("ignore")

START = "2020-01-01"
END = "2026-06-30"
MAX_LAG = 60
N_GROUPS = 5
MOM_WINDOW = 60
CROWD_WINDOW = 20
CS_WINDOW = 20
VPW = 0.3

MANUAL_L2_L1: dict[str, str] = {
    "公路铁路运输": "交通运输",
    "其他社会服务": "社会服务",
    "军工装备": "国防军工",
    "塑料制品": "基础化工",
    "建筑材料": "建筑材料",
    "建筑装饰": "建筑装饰",
    "房地产": "房地产",
    "文化传媒": "传媒",
    "旅游及酒店": "社会服务",
    "机场航运": "交通运输",
    "橡胶制品": "基础化工",
    "汽车整车": "汽车",
    "汽车服务及其他": "汽车",
    "油气开采及服务": "石油石化",
    "港口航运": "交通运输",
    "煤炭开采加工": "煤炭",
    "石油加工贸易": "石油石化",
    "种植业与林业": "农林牧渔",
    "美容护理": "美容护理",
    "钢铁": "钢铁",
    "银行": "银行",
    "零售": "商贸零售",
    "食品加工制造": "食品饮料",
    "饮料制造": "食品饮料",
}


def build_l2_to_l1_mapping() -> dict[str, str]:
    """Build L2 industry name -> L1 industry name mapping."""
    mapping = pd.read_parquet(
        "data_cache/market_data/meta/industry/fetch_date=2026-07-04/"
    )
    mapping["l2_clean"] = (
        mapping["industry_l2"].str.replace("Ⅱ", "").str.replace(" ", "").str.strip()
    )
    l2_to_l1 = (
        mapping[["l2_clean", "industry_l1"]]
        .drop_duplicates()
        .set_index("l2_clean")["industry_l1"]
        .to_dict()
    )
    return {**l2_to_l1, **MANUAL_L2_L1}


def load_industry_daily_l1(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Load industry_daily, aggregate L2 to L1, return L1 panels."""
    l2_to_l1 = build_l2_to_l1_mapping()

    df = con.execute(
        f"""
        SELECT industry_name, date, close, volume, amount, change_pct
        FROM read_parquet('data_cache/market_data/daily/industry_daily/**/*.parquet',
                          union_by_name=true)
        WHERE date >= '{START}' AND date <= '{END}'
        """
    ).fetchdf()

    df["date"] = pd.to_datetime(df["date"])
    df["l1"] = df["industry_name"].map(l2_to_l1)
    unmapped = df[df["l1"].isna()]["industry_name"].unique()
    if len(unmapped) > 0:
        print(f"  WARN: {len(unmapped)} unmapped L2: {list(unmapped)}")
    df = df.dropna(subset=["l1"])

    panels: dict[str, pd.DataFrame] = {}
    for col in ["close", "volume", "amount", "change_pct"]:
        if col in ("volume", "amount"):
            agg_df = df.groupby(["date", "l1"])[col].sum().reset_index()
        else:
            wdf = df.copy()
            wdf["wv"] = wdf[col] * wdf["volume"]
            agg_df = (
                wdf.groupby(["date", "l1"])
                .apply(
                    lambda g: (
                        g["wv"].sum() / g["volume"].sum()
                        if g["volume"].sum() > 0
                        else np.nan
                    )
                )
                .reset_index()
            )
            agg_df.columns = ["date", "l1", col]

        panel = agg_df.pivot(index="date", columns="l1", values=col).sort_index()
        panels[col] = panel

    return panels


def load_prosperity_l1(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load fina_indicator, aggregate netprofit_yoy to L1 industry level."""
    mapping = pd.read_parquet(
        "data_cache/market_data/meta/industry/fetch_date=2026-07-04/"
    )
    mapping["symbol"] = mapping["symbol"].str.upper()
    stock_to_l1 = mapping.set_index("symbol")["industry_l1"].to_dict()

    df = con.execute(
        """
        SELECT symbol, report_date, netprofit_yoy
        FROM read_parquet('data_cache/market_data/quarterly/fina_indicator/**/*.parquet',
                          union_by_name=true)
        WHERE netprofit_yoy IS NOT NULL
        """
    ).fetchdf()

    df["symbol"] = df["symbol"].str.upper()
    df["l1"] = df["symbol"].map(stock_to_l1)
    df = df.dropna(subset=["l1", "netprofit_yoy"])
    df["report_date"] = pd.to_datetime(df["report_date"])
    df["announce_date"] = df["report_date"] + pd.Timedelta(days=90)

    quarterly = (
        df.groupby(["announce_date", "l1"])["netprofit_yoy"].median().reset_index()
    )

    quarterly_panel = quarterly.pivot(
        index="announce_date", columns="l1", values="netprofit_yoy"
    ).sort_index()

    daily_idx = pd.date_range(START, END, freq="B")
    return quarterly_panel.reindex(daily_idx).ffill()


def compute_momentum_sharpe(
    close: pd.DataFrame, window: int = MOM_WINDOW
) -> pd.DataFrame:
    """Rolling Sharpe ratio = mean(ret) / std(ret) * sqrt(250)."""
    rets = close.pct_change()
    return (
        rets.rolling(window).mean() / rets.rolling(window).std().replace(0, np.nan)
    ) * np.sqrt(250)


def compute_davol(volume: pd.DataFrame, window: int = CROWD_WINDOW) -> pd.DataFrame:
    """DAVOL = volume / rolling_mean(volume, window) - 1. High = crowded."""
    return volume / volume.rolling(window).mean().replace(0, np.nan) - 1


def compute_cs_momentum(close: pd.DataFrame, window: int = CS_WINDOW) -> pd.DataFrame:
    """R10-style composite momentum: 70% log-slope*R^2 + 30% vol, ranked."""

    def _rm(arr: np.ndarray) -> float:
        arr = arr.values if hasattr(arr, "values") else arr
        if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
            return np.nan
        y = np.log(arr)
        x = np.arange(len(y))
        s, intercept = np.polyfit(x, y, 1)
        pred = s * x + intercept
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / max(ss_tot, 1e-10)
        return (np.exp(s * 250) - 1) * r2

    m = close.rolling(window).apply(_rm, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(window).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * m + VPW * v


def compute_simple_mom(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """Simple return momentum: close / close.shift(window) - 1."""
    return close.pct_change(window)


def zscore_cross_section(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score for each date."""
    return panel.sub(panel.mean(axis=1), axis=0).div(
        panel.std(axis=1).replace(0, np.nan), axis=0
    )


def main() -> None:
    t0 = time.time()
    print("=" * 60)
    print("  Phase 1: Multi-factor Industry Rotation IC Evaluation")
    print("=" * 60)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"data_cache/temp/research/industry_multi_factor_{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    print("\n[1/6] Loading industry_daily and aggregating L2 -> L1...")
    panels = load_industry_daily_l1(con)
    close_l1 = panels["close"]
    volume_l1 = panels["volume"]
    print(f"  L1 industries: {close_l1.shape[1]}")
    print(f"  Date range: {close_l1.index[0].date()} ~ {close_l1.index[-1].date()}")
    print(f"  Trading days: {len(close_l1)}")

    print("\n[2/6] Loading fina_indicator -> prosperity factor...")
    prosperity = load_prosperity_l1(con)
    prosperity = prosperity.reindex(close_l1.index).ffill()
    print(
        f"  Prosperity non-null dates: {prosperity.notna().any(axis=1).sum()}/{len(prosperity)}"
    )

    con.close()

    print("\n[3/6] Computing factors...")
    momentum_60d = compute_momentum_sharpe(close_l1, window=MOM_WINDOW)
    crowding_davol = compute_davol(volume_l1, window=CROWD_WINDOW)
    prosperity_yoy = prosperity

    mom_z = zscore_cross_section(momentum_60d)
    crowd_z = zscore_cross_section(crowding_davol)
    pros_z = zscore_cross_section(prosperity_yoy)
    composite_3f = mom_z - crowd_z + 0.5 * pros_z

    cs_20d = compute_cs_momentum(close_l1, window=CS_WINDOW)
    mom_20d = compute_simple_mom(close_l1, window=20)
    mom_60d = compute_simple_mom(close_l1, window=60)

    factors = {
        "momentum_60d": momentum_60d,
        "crowding_davol20": crowding_davol,
        "prosperity_yoy": prosperity_yoy,
        "composite_3f": composite_3f,
        "cs_20d": cs_20d,
        "mom_20d": mom_20d,
        "mom_60d": mom_60d,
    }

    print("\n[4/6] Evaluating IC (ic_decay, max_lag=60)...")
    fe = FactorEval()
    ic_results: dict[str, pd.DataFrame] = {}
    ic_summary_results: dict[str, dict] = {}

    for name, factor in factors.items():
        print(f"  {name}...", end=" ")
        common_dates = factor.index.intersection(close_l1.index)
        common_cols = factor.columns.intersection(close_l1.columns).unique()
        f_aligned = factor.loc[common_dates, common_cols]
        c_aligned = close_l1.loc[common_dates, common_cols]

        decay = fe.ic_decay(f_aligned, c_aligned, max_lag=MAX_LAG, min_stocks=10)
        ic_results[name] = decay

        fwd_ret_20 = c_aligned.shift(-20) / c_aligned - 1
        ic_20 = fe.ic(f_aligned, fwd_ret_20, min_stocks=10)
        ic_summary_results[name] = fe.ic_summary(ic_20)
        print(f"IC@20d: {ic_summary_results[name]['mean_ic']:+.4f}")

    print("\n[5/6] Computing group returns (n_groups=5)...")
    group_results: dict[str, pd.DataFrame] = {}
    fwd_ret_20 = close_l1.shift(-20) / close_l1 - 1

    for name, factor in factors.items():
        print(f"  {name}...", end=" ")
        common_dates = factor.index.intersection(fwd_ret_20.index)
        common_cols = factor.columns.intersection(fwd_ret_20.columns).unique()
        f_aligned = factor.loc[common_dates, common_cols]
        r_aligned = fwd_ret_20.loc[common_dates, common_cols]

        grp = fe.group_returns(f_aligned, r_aligned, n_groups=N_GROUPS)
        group_results[name] = grp

        if not grp.empty:
            spread = grp.iloc[-1]["mean"] - grp.iloc[0]["mean"]
            mono = (
                grp["monotonicity"].iloc[0] if "monotonicity" in grp.columns else "N/A"
            )
            print(f"Q5-Q1: {spread:.4f}, mono: {mono}")
        else:
            print("empty")

    print("\n[6/6] Generating report...")

    result: dict = {
        "run_id": run_id,
        "start": START,
        "end": END,
        "n_industries": int(close_l1.shape[1]),
        "n_dates": len(close_l1),
        "factors": {},
    }

    for name in factors:
        decay = ic_results[name]
        summary_20 = ic_summary_results[name]
        grp = group_results[name]

        ic_at_lags = {}
        for lag in [1, 5, 10, 20, 40, 60]:
            if lag <= len(decay):
                ic_at_lags[f"ic_{lag}d"] = round(
                    float(decay.iloc[lag - 1]["ic_mean"]), 6
                )

        result["factors"][name] = {
            "ic_decay": ic_at_lags,
            "ic_20d_summary": summary_20,
            "group_returns": grp.to_dict(orient="records") if not grp.empty else [],
        }

    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str)
    )

    lines: list[str] = []
    lines.append("# Phase 1: Multi-factor Industry Rotation IC Evaluation")
    lines.append("")
    lines.append(
        f"**Date**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    lines.append(f"**Period**: {START} ~ {END}")
    lines.append(f"**Industries**: {close_l1.shape[1]} SW L1")
    lines.append(f"**Trading days**: {len(close_l1)}")
    lines.append("")

    lines.append("## IC Decay (Forward Return IC at Different Horizons)")
    lines.append("")
    key_lags = [1, 5, 10, 20, 40, 60]
    lines.append("| Factor | " + " | ".join(f"IC@{l}d" for l in key_lags) + " |")
    lines.append("|--------|" + "|".join("------" for _ in key_lags) + "|")
    for name in factors:
        decay = ic_results[name]
        vals = []
        for lag in key_lags:
            if lag <= len(decay):
                v = decay.iloc[lag - 1]["ic_mean"]
                vals.append(f"{v:+.4f}" if pd.notna(v) else "  N/A")
            else:
                vals.append("  N/A")
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## IC Summary (20-day Forward Return)")
    lines.append("")
    lines.append(
        "| Factor | Mean IC | Std IC | IR | t-stat | p-value | Pos% | N Days |"
    )
    lines.append(
        "|--------|--------:|-------:|---:|-------:|--------:|-----:|-------:|"
    )
    for name in factors:
        s = ic_summary_results[name]
        lines.append(
            f"| {name} | {s['mean_ic']:+.4f} | {s['std_ic']:.4f} | {s['ir']:.3f} | "
            f"{s['t_stat']:.3f} | {s['p_value']:.4f} | {s['pos_pct']:.1%} | {s['n_days']} |"
        )
    lines.append("")

    lines.append("## Group Returns (5-quantile, 20d Forward Return)")
    lines.append("")
    for name in factors:
        grp = group_results[name]
        if grp.empty:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Group | Mean Return | Std | Sharpe | N Dates | Cum Return |")
        lines.append("|------:|----------:|----:|-------:|--------:|----------:|")
        for _, row in grp.iterrows():
            lines.append(
                f"| {int(row['group'])} | {row['mean']:.4f} | {row['std']:.4f} | "
                f"{row['sharpe']:.3f} | {int(row['n_dates'])} | {row['cum_return']:.4f} |"
            )
        spread = grp.iloc[-1]["mean"] - grp.iloc[0]["mean"]
        mono = grp["monotonicity"].iloc[0] if "monotonicity" in grp.columns else "N/A"
        lines.append(f"\n**Q5-Q1 Spread**: {spread:.4f} | **Monotonic**: {mono}\n")

    lines.append("## H1 Verdict: Multi-factor vs Single Momentum")
    lines.append("")
    comp = ic_summary_results["composite_3f"]["mean_ic"]
    cs_v = ic_summary_results["cs_20d"]["mean_ic"]
    m60 = ic_summary_results["mom_60d"]["mean_ic"]
    lines.append("| Comparison | Composite IC@20d | Baseline IC@20d | Delta |")
    lines.append("|-----------|----------------:|----------------:|------:|")
    lines.append(
        f"| composite_3f vs cs_20d | {comp:+.4f} | {cs_v:+.4f} | {comp - cs_v:+.4f} |"
    )
    lines.append(
        f"| composite_3f vs mom_60d | {comp:+.4f} | {m60:+.4f} | {comp - m60:+.4f} |"
    )
    lines.append("")

    lines.append("## Per-Factor Analysis")
    lines.append("")
    for name in ["momentum_60d", "crowding_davol20", "prosperity_yoy"]:
        s = ic_summary_results[name]
        direction = "positive" if s["mean_ic"] > 0 else "negative"
        sig = "significant" if s["p_value"] < 0.05 else "not significant"
        lines.append(
            f"- **{name}**: IC@20d={s['mean_ic']:+.4f} ({direction}, {sig}, p={s['p_value']:.4f})"
        )
    lines.append("")

    lines.append("## Data Gap: Foreign Capital Factor")
    lines.append("")
    lines.append("north_holdings A-share data too sparse (1-7 stocks/day pre-2023,")
    lines.append("~662 stocks 2023-2024 but incomplete). Composite uses 3 factors.")
    lines.append("")

    lines.append("## IC Decay Detail")
    lines.append("")
    for name in factors:
        decay = ic_results[name]
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Lag | IC Mean | IC Std | IC Pos% | N Days |")
        lines.append("|----:|--------:|-------:|--------:|-------:|")
        for lag in range(1, min(MAX_LAG + 1, len(decay) + 1)):
            row = decay.iloc[lag - 1]
            lines.append(
                f"| {lag} | {row['ic_mean']:+.4f} | {row['ic_std']:.4f} | "
                f"{row['ic_pos_pct']:.1%} | {int(row['n_days'])} |"
            )
        lines.append("")

    lines.append("\n---\n*Generated by scripts/research/industry_multi_factor_ic.py")
    lines.append(f"*Run ID: {run_id}*")

    (out_dir / "report.md").write_text("\n".join(lines))

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass

    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_multi_factor_ic.py",
        "start": START,
        "end": END,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Output: {out_dir}")
    print()
    print("  IC@20d:")
    for name in [
        "composite_3f",
        "cs_20d",
        "mom_20d",
        "mom_60d",
        "momentum_60d",
        "crowding_davol20",
        "prosperity_yoy",
    ]:
        s = ic_summary_results[name]
        print(
            f"    {name:25s}: IC={s['mean_ic']:+.4f}  IR={s['ir']:.3f}  p={s['p_value']:.4f}"
        )
    print(f"\n  Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
