"""P0 - Data health scan for the 6 candidate gate signals.

Per plan section 6:
    P0 (1 day) - For each candidate signal:
      - Series length, gaps, known_at (publish lag)
      - Kill: <300 valid observations -> 淘汰

Outputs:
    p0_health.json - per-signal health table + verdicts
    p0_health_report.md - human-readable report
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DEFAULT_END,
    DEFAULT_START,
    Manifest,
    ensure_run_dir,
    git_sha,
    load_daily_series,
    load_daily_table,
    load_market_panel,
    make_run_id,
    write_json,
    write_text,
)

logger = logging.getLogger(__name__)

MIN_OBS = 300  # hard kill per plan section 6 P0


# Signal builders - each returns a pandas Series indexed by trading date.
# All values are scalars (one per day); directionality matches the plan.


def _ts_momentum(price: pd.Series, lookback: int) -> pd.Series:
    """Moskowitz-Ooi-Pedersen 2012: cum_ret / ex_ante_vol normalized to [-1, 1]."""
    if price.empty or len(price) < lookback + 10:
        return pd.Series(dtype=float)
    ret = price.pct_change(fill_method=None)
    vol = ret.rolling(lookback).std() * np.sqrt(252)
    cum_ret = ret.rolling(lookback).sum()
    sig = cum_ret / (vol + 1e-12)
    return (sig.clip(-3, 3) / 3.0).dropna()


def build_gold_ts_momentum(start: str, end: str) -> pd.Series:
    price = load_daily_series("gold_price", "gold_price_usd", start, end)
    return _ts_momentum(price, 252)


def build_shibor_ts_momentum(start: str, end: str) -> pd.Series:
    df = load_daily_table("shibor_rate", start, end, columns=["shibor_1w", "date"])
    if df.empty or "shibor_1w" not in df.columns:
        return pd.Series(dtype=float)
    s = df.groupby("date")["shibor_1w"].last().sort_index()
    s.index = pd.to_datetime(s.index)
    return _ts_momentum(s, 126)


def build_oil_ts_momentum(start: str, end: str) -> pd.Series:
    df = load_daily_table("crude_oil", start, end, columns=["close", "date"])
    if df.empty or "close" not in df.columns:
        return pd.Series(dtype=float)
    s = df.groupby("date")["close"].last().sort_index()
    s.index = pd.to_datetime(s.index)
    return _ts_momentum(s, 252)


def build_bond_yield_momentum(start: str, end: str) -> pd.Series:
    df = load_daily_table("bond_yield", start, end, columns=["yield_10y", "date"])
    if df.empty or "yield_10y" not in df.columns:
        return pd.Series(dtype=float)
    s = df.groupby("date")["yield_10y"].last().sort_index()
    s.index = pd.to_datetime(s.index)
    return _ts_momentum(s, 252)


def build_fx_ts_momentum(start: str, end: str) -> pd.Series:
    df = load_daily_table(
        "currency_exchange_rate", start, end, columns=["usd_cny", "date"]
    )
    if df.empty or "usd_cny" not in df.columns:
        return pd.Series(dtype=float)
    s = df.groupby("date")["usd_cny"].last().sort_index()
    s.index = pd.to_datetime(s.index)
    return _ts_momentum(s, 252)


def build_cross_asset_composite(start: str, end: str) -> pd.Series:
    """Equal-weight z-score composite of 5 sub-signals."""
    parts = {
        "gold": build_gold_ts_momentum(start, end),
        "oil": build_oil_ts_momentum(start, end),
        "bond": build_bond_yield_momentum(start, end),
        "fx": build_fx_ts_momentum(start, end),
        "shibor": build_shibor_ts_momentum(start, end),
    }
    parts = {k: v for k, v in parts.items() if not v.empty}
    if len(parts) < 3:
        return pd.Series(dtype=float)
    df = pd.concat(parts, axis=1).dropna()
    if df.empty:
        return pd.Series(dtype=float)
    z = (df - df.mean()) / df.std(ddof=0)
    return z.mean(axis=1, skipna=True)


def build_market_breadth(start: str, end: str) -> pd.Series:
    """Advance/decline ratio (advancers / decliners). T+0 known."""
    panel = load_market_panel(
        start, end, columns=["close", "pre_close"], min_symbols=500
    )
    if "close" not in panel or "pre_close" not in panel:
        return pd.Series(dtype=float)
    close = panel["close"]
    pre = panel["pre_close"]
    ret = (close / pre - 1).where(pre > 0)
    adv = (ret > 0).sum(axis=1)
    dec = (ret < 0).sum(axis=1)
    ratio = (adv / dec.replace(0, np.nan)).rename("ad_ratio")
    return ratio.dropna()


def build_industry_crowding(start: str, end: str) -> pd.Series:
    """Industry crowding: HHI of turnover-weighted industry exposures.
    Industry_daily has two schemas over time:
      old: industry_code / industry_name / change_pct
      new: ts_code / name / pct_change
    We unify to {date, industry_name, amount, change_pct}.
    """
    df = load_daily_table("industry_daily", start, end)
    if df.empty:
        return pd.Series(dtype=float)
    if "industry_name" in df.columns:
        df["industry_name"] = df["industry_name"]
    elif "name" in df.columns:
        df["industry_name"] = df["name"]
    else:
        return pd.Series(dtype=float)
    if "change_pct" in df.columns:
        df["change_pct"] = df["change_pct"]
    elif "pct_change" in df.columns:
        df["change_pct"] = df["pct_change"]
    else:
        df["change_pct"] = np.nan
    df = df.dropna(subset=["amount", "industry_name"])
    if (df["amount"] <= 0).all():
        return pd.Series(dtype=float)
    out = {}
    for d, grp in df.groupby("date"):
        amt = grp["amount"].values
        if amt.sum() <= 0:
            continue
        w = amt / amt.sum()
        out[pd.Timestamp(d)] = float(np.sum(w**2))
    return pd.Series(out).sort_index()


def build_limit_up_count(start: str, end: str) -> pd.Series:
    """Daily count of limit-up stocks."""
    df = load_daily_table(
        "limit_data",
        start,
        end,
        columns=["date", "symbol", "limit_type"],
    )
    if df.empty:
        return pd.Series(dtype=float)
    df = df.dropna(subset=["limit_type"])
    df["date"] = pd.to_datetime(df["date"])
    counts = (
        df[df["limit_type"].astype(str).str.contains("涨停", na=False)]
        .groupby("date")
        .size()
    )
    return counts.sort_index().rename("limit_up_count")


def assess_series(name: str, s: pd.Series, known_at_lag: int) -> dict:
    if s is None or s.empty:
        return {
            "name": name,
            "valid_obs": 0,
            "first_date": None,
            "last_date": None,
            "span_years": 0.0,
            "max_gap_days": None,
            "nan_ratio": 1.0,
            "known_at_lag": known_at_lag,
            "verdict": "FAIL",
            "reason": "empty series",
        }
    idx = s.dropna().index
    first = idx.min()
    last = idx.max()
    span_years = (last - first).days / 365.25
    n = len(idx)
    gaps = idx.to_series().diff().dt.days.dropna()
    max_gap = int(gaps.max()) if not gaps.empty else None
    nan_ratio = float(s.isna().mean())
    verdict = "PASS" if n >= MIN_OBS else "FAIL"
    reason = "ok" if verdict == "PASS" else f"only {n} valid obs (<{MIN_OBS})"
    return {
        "name": name,
        "valid_obs": int(n),
        "first_date": str(first.date()),
        "last_date": str(last.date()),
        "span_years": round(span_years, 2),
        "max_gap_days": max_gap,
        "nan_ratio": round(nan_ratio, 4),
        "known_at_lag": known_at_lag,
        "verdict": verdict,
        "reason": reason,
    }


SIGNALS = [
    # (name, builder, known_at_lag_days, economic_justification)
    (
        "gold_ts_momentum",
        build_gold_ts_momentum,
        0,
        "COMEX gold 12M trend; safe-haven demand proxy",
    ),
    (
        "shibor_ts_momentum",
        build_shibor_ts_momentum,
        1,
        "Shibor 1W 6M momentum; rate tightening proxy",
    ),
    (
        "cross_asset_composite",
        build_cross_asset_composite,
        1,
        "5-asset equal-weight z-score of trend signals",
    ),
    (
        "market_breadth",
        build_market_breadth,
        0,
        "Advancers/decliners ratio; broad participation proxy",
    ),
    (
        "industry_crowding",
        build_industry_crowding,
        0,
        "Turnover HHI across Shenwan industries; rotation crowding",
    ),
    (
        "limit_up_count",
        build_limit_up_count,
        0,
        "Daily count of stocks hitting upper limit; sentiment thermometer",
    ),
]


def main(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    run_id: str | None = None,
    write_outputs: bool = True,
) -> dict:
    run_id = run_id or make_run_id("p0")
    run_dir = ensure_run_dir(run_id) if write_outputs else None
    manifest = Manifest(
        run_id=run_id,
        command="p0_health_scan",
        phase="P0",
        start_date=start,
        end_date=end,
        git_sha=git_sha(),
    )

    results = {"signals": {}, "series_cache": {}}
    survivors = []
    for name, builder, lag, _ in SIGNALS:
        logger.info("[P0] building %s ...", name)
        try:
            s = builder(start, end)
        except Exception as exc:
            logger.warning("[P0] %s build error: %s", name, exc)
            s = pd.Series(dtype=float)
        verdict = assess_series(name, s, lag)
        verdict["economic_justification"] = next(
            (e for n, _, _, e in SIGNALS if n == name), ""
        )
        results["signals"][name] = verdict
        if run_dir and not s.empty:
            series_path = run_dir / f"p0_series_{name}.parquet"
            try:
                s.to_frame(name).to_parquet(series_path)
            except Exception as exc:
                logger.warning("[P0] save series %s failed: %s", name, exc)
            results["series_cache"][name] = str(series_path)
        if verdict["verdict"] == "PASS":
            survivors.append(name)
        manifest.notes.append(
            f"{name}: {verdict['verdict']} ({verdict['valid_obs']} obs, "
            f"{verdict['first_date']}->{verdict['last_date']})"
        )

    results["survivors"] = survivors
    results["n_signals_total"] = len(SIGNALS)
    results["n_signals_passed"] = len(survivors)

    if write_outputs and run_dir:
        write_json(run_dir / "p0_health.json", results)
        write_text(run_dir / "p0_health_report.md", render_md(results))
        manifest.finish(exit_code=0)
        write_json(run_dir / "manifest.json", manifest.to_dict())
        logger.info(
            "[P0] %d/%d signals PASS -> %s",
            len(survivors),
            len(SIGNALS),
            run_dir,
        )
    return results


def render_md(results: dict) -> str:
    sigs = results["signals"]
    n_pass = results["n_signals_passed"]
    n_total = results["n_signals_total"]
    lines = [
        "# P0 - Data Health Scan",
        "",
        f"Survivors: **{n_pass}/{n_total}** (kill threshold: <{MIN_OBS} obs)",
        "",
        "| Signal | Verdict | Obs | Span (yr) | First | Last | Max gap (d) | NaN% | Lag (d) | Justification |",
        "|--------|---------|-----|-----------|-------|------|-------------|------|---------|----------------|",
    ]
    for name, v in sigs.items():
        lines.append(
            f"| {name} | **{v['verdict']}** | {v['valid_obs']} | "
            f"{v['span_years']} | {v['first_date']} | {v['last_date']} | "
            f"{v['max_gap_days']} | {round(v['nan_ratio'] * 100, 1)} | "
            f"{v['known_at_lag']} | {v.get('economic_justification', '')} |"
        )
    lines.append("")
    lines.append("## Survivors")
    lines.append("")
    if results["survivors"]:
        for s in results["survivors"]:
            lines.append(f"- {s}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("## Kill rules applied")
    lines.append(f"- valid_obs < {MIN_OBS} -> FAIL")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=DEFAULT_START)
    p.add_argument("--end", default=DEFAULT_END)
    p.add_argument("--run-id", default=None)
    args = p.parse_args()
    main(start=args.start, end=args.end, run_id=args.run_id)
