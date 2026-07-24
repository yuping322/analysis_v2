"""P2 - Gate review table generation.

Per plan sections 3 + 4:
    Per signal x proxy portfolio:
      - gate_on_days / gate_off_days
      - on_return / off_return / on_minus_off
      - hit_rate / false_positive_rate / false_negative_rate
      - yearly_on_minus_off

    3 proxy portfolios:
      1. csi1000_eq - bottom 80% by amount (small-cap beta proxy)
      2. high_vol_decile - top 10% by volatility_20 (offensive style)
      3. short_rev_top - top 10% by computed_rev5 (short reversal)

Inputs:
    P1 frozen signal definitions (p1_signals.json or import)
    P0 cached signal series (p0_series_<name>.parquet)

Outputs (per run dir):
    p2_gate_review_summary.json - aggregated verdict
    p2_gate_review_summary.md   - human-readable summary
    p2_gate_<signal>_<proxy>.csv - per-cell detail
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_END,
    DEFAULT_START,
    DATA_CACHE,
    FACTORS_DIR,
    Manifest,
    ensure_run_dir,
    git_sha,
    load_factor_panel,
    load_market_panel,
    make_run_id,
    write_csv,
    write_json,
    write_text,
)
from p0_health_scan import (  # noqa: E402
    build_cross_asset_composite,
    build_gold_ts_momentum,
    build_industry_crowding,
    build_market_breadth,
    build_shibor_ts_momentum,
)
from p1_signal_freeze import SIGNAL_DEFS, apply_rule  # noqa: E402

logger = logging.getLogger(__name__)

HORIZON_DAYS = 5
PROXIES = ("csi1000_eq", "high_vol_decile", "short_rev_top")


# ── Proxy portfolio construction ──────────────────────────────────


def _build_amount_mask(panel: dict, bottom_frac: float = 0.80) -> dict:
    """Per-day universe mask: stocks in the bottom `bottom_frac` by amount.
    Used as a CSI1000-style proxy (drops the most-liquid large caps)."""
    amount = panel["amount"]
    universe = {}
    for d in amount.index:
        s = amount.loc[d].dropna()
        if s.empty:
            universe[d] = set()
            continue
        thr = s.quantile(bottom_frac)
        universe[d] = set(s[s <= thr].index)
    return universe


def _build_factor_mask(
    panel: pd.DataFrame,
    name_to_panel: dict,
    pct: float = 0.10,
    direction: str = "top",
) -> dict:
    """Per-day universe mask from a factor panel (top pct or bottom pct)."""
    universe = {}
    for d in panel.index:
        col = name_to_panel.get(d)
        if col is None:
            universe[d] = set()
            continue
        s = pd.Series(col).dropna()
        if s.empty:
            universe[d] = set()
            continue
        if len(s) < 50:
            universe[d] = set()
            continue
        if direction == "top":
            thr = s.quantile(1 - pct)
            universe[d] = set(s[s >= thr].index)
        else:
            thr = s.quantile(pct)
            universe[d] = set(s[s <= thr].index)
    return universe


def _daily_proxy_returns(
    close: pd.DataFrame,
    pre_close: pd.DataFrame,
    universe_mask: dict,
) -> pd.Series:
    """Daily equal-weight return for a daily-rebalanced proxy portfolio."""
    daily_ret = (close / pre_close - 1).where(pre_close > 0)
    out = []
    for d in daily_ret.index:
        members = universe_mask.get(d, set())
        if not members:
            out.append(0.0)
            continue
        valid = [c for c in members if c in daily_ret.columns]
        if not valid:
            out.append(0.0)
            continue
        vals = daily_ret.loc[d, valid].dropna()
        out.append(float(vals.mean()) if len(vals) > 0 else 0.0)
    return pd.Series(out, index=daily_ret.index, name="proxy_daily_ret")


def _forward_sum(returns: pd.Series, horizon: int) -> pd.Series:
    """Forward sum of `horizon` consecutive daily returns from D+1 to D+horizon.
    At the last `horizon` dates the value is NaN."""
    shifted = returns.shift(-1)  # D+1
    out = pd.Series(index=returns.index, dtype=float)
    for i in range(horizon):
        out = out.add(shifted.shift(-i), fill_value=0.0)
    # NaN at the last horizon dates
    out.iloc[-horizon:] = np.nan
    return out


# ── Gate review metrics ──────────────────────────────────────────


def gate_review_table(
    gate: pd.Series,
    fwd_ret: pd.Series,
) -> dict:
    """Compute §3 gate review metrics."""
    df = pd.concat({"gate": gate, "fwd": fwd_ret}, axis=1).dropna()
    on_mask = df["gate"] == True  # noqa: E712
    off_mask = df["gate"] == False  # noqa: E712
    on_ret = df.loc[on_mask, "fwd"]
    off_ret = df.loc[off_mask, "fwd"]

    on_n = int(on_mask.sum())
    off_n = int(off_mask.sum())
    on_mean = float(on_ret.mean()) if on_n else float("nan")
    off_mean = float(off_ret.mean()) if off_n else float("nan")
    diff = on_mean - off_mean if on_n and off_n else float("nan")

    # Welch's t-test
    if on_n >= 5 and off_n >= 5 and len(on_ret) >= 2 and len(off_ret) >= 2:
        try:
            t_stat, p_val = stats.ttest_ind(on_ret, off_ret, equal_var=False)
        except Exception:
            t_stat, p_val = float("nan"), float("nan")
    else:
        t_stat, p_val = float("nan"), float("nan")

    hit_rate = float((on_ret > 0).mean()) if on_n else float("nan")
    fn_rate = float((on_ret < 0).mean()) if on_n else float("nan")  # false negative
    fp_rate = float((off_ret > 0).mean()) if off_n else float("nan")  # false positive

    # Yearly breakdown
    yearly = []
    by_year = df.groupby(df.index.year)
    for yr, grp in by_year:
        on_mask_y = grp["gate"] == True  # noqa: E712
        off_mask_y = grp["gate"] == False  # noqa: E712
        on_y = grp.loc[on_mask_y, "fwd"]
        off_y = grp.loc[off_mask_y, "fwd"]
        if len(on_y) >= 3 and len(off_y) >= 3:
            y_diff = float(on_y.mean() - off_y.mean())
        else:
            y_diff = float("nan")
        yearly.append({
            "year": int(yr),
            "on_days": int(on_mask_y.sum()),
            "off_days": int(off_mask_y.sum()),
            "on_minus_off": round(y_diff, 4) if not math.isnan(y_diff) else None,
        })

    return {
        "gate_on_days": on_n,
        "gate_off_days": off_n,
        "on_return": round(on_mean, 6) if not math.isnan(on_mean) else None,
        "off_return": round(off_mean, 6) if not math.isnan(off_mean) else None,
        "on_minus_off": round(diff, 6) if not math.isnan(diff) else None,
        "t_stat": round(t_stat, 3) if not math.isnan(t_stat) else None,
        "p_value": round(p_val, 4) if not math.isnan(p_val) else None,
        "hit_rate": round(hit_rate, 4) if not math.isnan(hit_rate) else None,
        "false_positive_rate": round(fp_rate, 4) if not math.isnan(fp_rate) else None,
        "false_negative_rate": round(fn_rate, 4) if not math.isnan(fn_rate) else None,
        "yearly": yearly,
    }


# ── Driver ────────────────────────────────────────────────────────


def build_proxy_returns(start: str, end: str) -> dict:
    """Pre-compute the 3 proxy daily-return series (forward 5-day precomputed)."""
    logger.info("[P2] loading market panel %s -> %s", start, end)
    panel = load_market_panel(start, end, columns=["close", "pre_close", "amount"], min_symbols=500)
    if not panel:
        logger.warning("[P2] market panel empty")
        return {}

    close = panel["close"]
    pre_close = panel["pre_close"]
    amount = panel["amount"]
    daily_index = close.index

    # 1. CSI1000-style proxy: bottom 80% by amount
    logger.info("[P2] computing csi1000_eq universe mask ...")
    csi_universe = _build_amount_mask(panel, bottom_frac=0.80)
    csi_proxy = _daily_proxy_returns(close, pre_close, csi_universe)

    # 2. high_vol_decile: top 10% by 20-day realized vol (computed on-the-fly)
    logger.info("[P2] computing 20d realized vol inline ...")
    daily_ret = (close / pre_close - 1).where(pre_close > 0)
    vol_20 = daily_ret.rolling(20, min_periods=15).std() * (252 ** 0.5)
    vol_dict = {d: vol_20.loc[d].dropna() for d in daily_index if d in vol_20.index}
    vol_universe = _build_factor_mask(vol_20, vol_dict, pct=0.10, direction="top")
    vol_proxy = _daily_proxy_returns(close, pre_close, vol_universe)

    # 3. short_rev_top: top 10% by 5-day reversal (lower price = top reversal).
    #    We compute short-term return: close.shift(5)/close - 1. Stocks with
    #    smallest (most negative) values are top reversal candidates.
    logger.info("[P2] computing 5d reversal inline ...")
    rev_5 = close.shift(5) / close - 1  # positive = went up, negative = went down
    rev_dict = {d: rev_5.loc[d].dropna() for d in daily_index if d in rev_5.index}
    rev_universe = _build_factor_mask(rev_5, rev_dict, pct=0.10, direction="bottom")
    rev_proxy = _daily_proxy_returns(close, pre_close, rev_universe)

    return {
        "csi1000_eq": _forward_sum(csi_proxy, HORIZON_DAYS).rename("fwd_5d"),
        "high_vol_decile": _forward_sum(vol_proxy, HORIZON_DAYS).rename("fwd_5d"),
        "short_rev_top": _forward_sum(rev_proxy, HORIZON_DAYS).rename("fwd_5d"),
    }


SIGNAL_BUILDERS = {
    "gold_ts_momentum": build_gold_ts_momentum,
    "shibor_ts_momentum": build_shibor_ts_momentum,
    "cross_asset_composite": build_cross_asset_composite,
    "market_breadth": build_market_breadth,
    "industry_crowding": build_industry_crowding,
}


def main(start: str = DEFAULT_START, end: str = DEFAULT_END,
         run_id: str | None = None, write_outputs: bool = True) -> dict:
    run_id = run_id or make_run_id("p2")
    run_dir = ensure_run_dir(run_id) if write_outputs else None
    manifest = Manifest(
        run_id=run_id,
        command="p2_gate_review",
        phase="P2",
        start_date=start,
        end_date=end,
        git_sha=git_sha(),
    )

    # 1. Pre-compute proxy forward returns
    proxy_fwd = build_proxy_returns(start, end)
    if not proxy_fwd:
        logger.warning("[P2] no proxy returns")
        if write_outputs and run_dir:
            manifest.finish(exit_code=1)
            write_json(run_dir / "manifest.json", manifest.to_dict())
        return {"signals": {}}

    # 2. For each surviving signal, build series, apply frozen gate, evaluate
    per_signal: dict = {}
    for name, spec in SIGNAL_DEFS.items():
        logger.info("[P2] evaluating signal %s ...", name)
        try:
            series = SIGNAL_BUILDERS[name](start, end)
        except Exception as exc:
            logger.warning("[P2] %s build error: %s", name, exc)
            continue
        if series is None or series.empty:
            continue
        gate = apply_rule(name, series)
        per_proxy = {}
        for proxy_name in PROXIES:
            fwd = proxy_fwd[proxy_name]
            metrics = gate_review_table(gate, fwd)
            per_proxy[proxy_name] = metrics
            if write_outputs and run_dir:
                # Per-cell CSV (signal x proxy)
                df = pd.concat({"gate": gate, "fwd_5d": fwd}, axis=1).dropna()
                df["year"] = df.index.year
                df_path = run_dir / f"p2_gate_{name}_{proxy_name}.csv"
                write_csv(df_path, df)
        per_signal[name] = {
            "version": spec["version"],
            "rule": spec["rule_formula"],
            "direction": spec["direction"],
            "threshold": spec["threshold"],
            "proxies": per_proxy,
        }

    # 3. Aggregate verdicts
    verdicts = {}
    for sig_name, sig_data in per_signal.items():
        votes = []
        for proxy_name, m in sig_data["proxies"].items():
            omo = m.get("on_minus_off")
            p = m.get("p_value")
            vote = "?"
            if omo is None:
                vote = "n/a"
            elif p is None:
                vote = "n/a"
            else:
                # pass = positive diff and p < 0.10
                # For direction=higher_is_off, we WANT on_minus_off > 0 (gate correctly blocks)
                # Actually direction only tells us which side is risky; gate_on = risky bet allowed
                # So on_minus_off > 0 means gate_on days had higher returns = good for the gate
                if omo > 0 and p < 0.10:
                    vote = "PASS"
                elif omo > 0 and p < 0.20:
                    vote = "WEAK"
                elif omo < 0:
                    vote = "FAIL"
                else:
                    vote = "MARGINAL"
            votes.append(vote)
            verdicts[f"{sig_name}|{proxy_name}"] = {
                "on_minus_off": omo,
                "p_value": p,
                "vote": vote,
            }
        # Aggregate: signal passes if at least 2/3 proxies agree PASS/WEAK
        pass_count = sum(1 for v in votes if v in ("PASS", "WEAK"))
        fail_count = sum(1 for v in votes if v == "FAIL")
        if fail_count >= 2:
            agg = "FAIL"
        elif pass_count >= 2:
            agg = "PASS"
        else:
            agg = "MIXED"
        per_signal[sig_name]["aggregate"] = agg
        per_signal[sig_name]["per_proxy_votes"] = dict(zip(PROXIES, votes))

    summary = {
        "horizon_days": HORIZON_DAYS,
        "proxies": list(PROXIES),
        "n_signals": len(per_signal),
        "n_pass": sum(1 for v in per_signal.values() if v.get("aggregate") == "PASS"),
        "n_fail": sum(1 for v in per_signal.values() if v.get("aggregate") == "FAIL"),
        "verdicts": verdicts,
        "signals": per_signal,
    }

    if write_outputs and run_dir:
        write_json(run_dir / "p2_gate_review_summary.json", summary)
        write_text(run_dir / "p2_gate_review_summary.md", render_md(summary))
        manifest.finish(exit_code=0)
        write_json(run_dir / "manifest.json", manifest.to_dict())
        logger.info(
            "[P2] %d signals evaluated -> %s",
            len(per_signal), run_dir,
        )
    return summary


def render_md(summary: dict) -> str:
    lines = [
        "# P2 - Gate Review Table",
        "",
        f"Forward horizon: {summary['horizon_days']} trading days",
        "",
        f"Survivors: {summary['n_signals']}  |  "
        f"Pass (>=2/3 proxies): {summary['n_pass']}  |  "
        f"Fail (>=2/3 proxies): {summary['n_fail']}",
        "",
        "| Signal | Aggregate | csi1000 | high_vol | short_rev |",
        "|--------|-----------|---------|----------|-----------|",
    ]
    for name, s in summary["signals"].items():
        votes = s.get("per_proxy_votes", {})
        csi = votes.get("csi1000_eq", "?")
        hv = votes.get("high_vol_decile", "?")
        rev = votes.get("short_rev_top", "?")
        agg = s.get("aggregate", "?")
        lines.append(f"| {name} | **{agg}** | {csi} | {hv} | {rev} |")
    lines.append("")
    lines.append("## Per-cell detail")
    lines.append("")
    for name, s in summary["signals"].items():
        lines.append(f"### {name} ({s.get('rule')})")
        lines.append("")
        lines.append("| Proxy | on_days | off_days | on_ret | off_ret | diff | t_stat | p_value | hit_rate | fn_rate | fp_rate |")
        lines.append("|-------|---------|----------|--------|---------|------|--------|---------|----------|---------|---------|")
        for proxy_name, m in s["proxies"].items():
            lines.append(
                f"| {proxy_name} | {m['gate_on_days']} | {m['gate_off_days']} | "
                f"{m['on_return']} | {m['off_return']} | {m['on_minus_off']} | "
                f"{m['t_stat']} | {m['p_value']} | {m['hit_rate']} | "
                f"{m['false_negative_rate']} | {m['false_positive_rate']} |"
            )
        lines.append("")
        lines.append("**Yearly breakdown (on_minus_off):**")
        for y in s["proxies"][PROXIES[0]]["yearly"]:
            yr = y["year"]
            row = {"year": yr}
            for pn in PROXIES:
                yr_data = next((y2 for y2 in s["proxies"][pn]["yearly"] if y2["year"] == yr), None)
                row[pn] = yr_data["on_minus_off"] if yr_data else None
            lines.append(
                f"- {yr}: csi={row['csi1000_eq']}, "
                f"hv={row['high_vol_decile']}, rev={row['short_rev_top']}"
            )
        lines.append("")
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
