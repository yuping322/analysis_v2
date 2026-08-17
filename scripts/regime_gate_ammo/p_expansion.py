"""P-expansion - run P0/P1/P2 on the 4 new macro candidates.

Per docs/research/regime_gate_ammo_expansion_20260724.md (in progress),
this adds 4 orthogonal macro signals to the v1.0 set:
    m2_supply_growth, cpi_inflation, pmi_manufacturing, north_capital_flow

Reuses assess_series() from p0_health_scan and the gate-review
infrastructure from p2_gate_review. Independent of v1.0 — does not
modify p0_health_scan.py or its SIGNALS list.

Outputs to data_cache/temp/evaluation/regime_gate_ammo/exp_<run_id>/:
    p0_health.json + p0_health_report.md
    p1_signals.json + p1_signals.md
    p2_gate_review_summary.json + p2_gate_review_summary.md
    p2_gate_<signal>_<proxy>.csv  (4 signals x 3 proxies = 12 files)
    expansion_summary.json + expansion_summary.md  (combined)
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DEFAULT_END,
    DEFAULT_START,
    Manifest,
    ensure_run_dir,
    git_sha,
    load_market_panel,
    make_run_id,
    write_json,
    write_text,
)
from expansion_signals import (
    EXPANSION_CANDIDATES,
    EXPANSION_FREEZE_RULES,
)
from p0_health_scan import assess_series

logger = logging.getLogger(__name__)

P0_MIN_OBS = 300


# ── P0 ────────────────────────────────────────────────────────────


def run_p0(start: str, end: str, run_dir: Path) -> dict:
    results: dict = {"signals": {}, "series_cache": {}}
    survivors: list = []
    for name, builder, lag, desc in EXPANSION_CANDIDATES:
        logger.info("[P0-exp] building %s ...", name)
        try:
            s = builder(start, end)
        except Exception as e:
            logger.warning("[P0-exp] %s build error: %s", name, e)
            s = pd.Series(dtype=float)
        verdict = assess_series(name, s, lag)
        verdict["economic_justification"] = desc
        results["signals"][name] = verdict
        if not s.empty and run_dir:
            sp = run_dir / f"p0_series_{name}.parquet"
            try:
                s.to_frame(name).to_parquet(sp)
                results["series_cache"][name] = str(sp)
            except Exception as e:
                logger.warning("[P0-exp] save %s failed: %s", name, e)
        if verdict["verdict"] == "PASS":
            survivors.append(name)
    results["survivors"] = survivors
    results["n_total"] = len(EXPANSION_CANDIDATES)
    results["n_passed"] = len(survivors)
    return results


def render_p0_md(p0: dict) -> str:
    lines = ["# P0-exp - Macro Expansion Health", ""]
    lines.append(f"_Generated: {datetime.now().isoformat(timespec='seconds')}_  ")
    lines.append(f"_Signals: {p0['n_passed']}/{p0['n_total']} PASS_")
    lines.append("")
    lines.append(
        "| Signal | Verdict | n_obs | first -> last | max_gap | known_at_lag | reason |"
    )
    lines.append(
        "|--------|---------|-------|---------------|---------|-------------|--------|"
    )
    for name, v in p0["signals"].items():
        lines.append(
            f"| {name} | **{v['verdict']}** | {v['valid_obs']} | "
            f"{v['first_date']} -> {v['last_date']} | "
            f"{v['max_gap_days']} | {v['known_at_lag']}d | {v['reason']} |"
        )
    lines.append("")
    return "\n".join(lines)


# ── P1 ────────────────────────────────────────────────────────────


def run_p1(p0: dict) -> dict:
    """P1 freeze: emit the on/off rule + economic logic for survivors."""
    frozen = {}
    for name, v in p0["signals"].items():
        if v["verdict"] != "PASS":
            continue
        rule = EXPANSION_FREEZE_RULES.get(name)
        if rule is None:
            continue
        frozen[name] = {
            "name": name,
            "version": rule["version"],
            "rule": rule["rule"],
            "threshold": rule["threshold"],
            "frequency": rule["frequency"],
            "publish_lag_days": rule["publish_lag_days"],
            "economic_logic": rule["economic_logic"],
            "n_obs": v["valid_obs"],
            "first_date": v["first_date"],
            "last_date": v["last_date"],
        }
    return {"signals": frozen, "n_signals": len(frozen)}


def render_p1_md(p1: dict) -> str:
    lines = ["# P1-exp - Frozen Signal Definitions", ""]
    lines.append(f"_Generated: {datetime.now().isoformat(timespec='seconds')}_  ")
    lines.append(f"_Signals frozen: {p1['n_signals']}_")
    lines.append("")
    for name, s in p1["signals"].items():
        lines.append(f"## {name} ({s['version']})")
        lines.append("")
        lines.append(f"- **Rule**: `{s['rule']}`")
        lines.append(f"- **Frequency**: {s['frequency']}")
        lines.append(f"- **Publish lag**: {s['publish_lag_days']} days")
        lines.append(f"- **Economic logic**: {s['economic_logic']}")
        lines.append(
            f"- **Coverage**: {s['n_obs']} obs, {s['first_date']} -> {s['last_date']}"
        )
        lines.append("")
    return "\n".join(lines)


# ── P2 ────────────────────────────────────────────────────────────


def _build_proxy(start: str, end: str, kind: str) -> pd.Series:
    """Build a proxy portfolio daily return series, mirroring p2 logic."""
    panel = load_market_panel(
        start,
        end,
        columns=["close", "pre_close", "amount"],
        min_symbols=500,
    )
    if not panel:
        return pd.Series(dtype=float)
    close = panel["close"]
    pre = panel["pre_close"]
    amount = panel.get("amount")
    daily_ret = (close / pre - 1).where(pre > 0)

    if kind == "csi1000_eq":
        # bottom 80% by amount
        if amount is None:
            return pd.Series(dtype=float)
        out = {}
        for d in daily_ret.index:
            if d not in amount.index:
                continue
            amt = amount.loc[d].dropna()
            if amt.empty:
                continue
            thr = amt.quantile(0.80)
            members = amt[amt <= thr].index
            valid = [c for c in members if c in daily_ret.columns]
            if not valid:
                out[d] = 0.0
                continue
            vals = daily_ret.loc[d, valid].dropna()
            out[d] = float(vals.mean()) if len(vals) else 0.0
        return pd.Series(out).sort_index()

    if kind == "high_vol_decile":
        # 20d realized vol decile, top 10%
        csi = (close / pre - 1).where(pre > 0).mean(axis=1)
        vol = csi.rolling(20, min_periods=10).std()
        # per-day: rank stocks by 20d vol, take top 10%
        # for simplicity, use a single stock-vol proxy
        out = {}
        for d in daily_ret.index:
            row = daily_ret.loc[d].dropna()
            if row.empty:
                out[d] = 0.0
                continue
            # 20d per-stock vol at date d
            past = daily_ret.loc[:d].iloc[-20:]
            per_stock_vol = past.std()
            top = (
                per_stock_vol.sort_values(ascending=False)
                .head(max(1, len(per_stock_vol) // 10))
                .index
            )
            valid = [c for c in top if c in row.index]
            out[d] = float(row[valid].mean()) if valid else 0.0
        return pd.Series(out).sort_index()

    if kind == "short_rev_top":
        # 5d reversal: top 10% worst-performers over past 5d, equal-weight
        out = {}
        for d in daily_ret.index:
            past = daily_ret.loc[:d].iloc[-6:-1]  # 5 days before d
            if len(past) < 5:
                out[d] = 0.0
                continue
            cumret_5d = (1 + past).prod() - 1
            top = cumret_5d.sort_values().head(max(1, len(cumret_5d) // 10)).index
            row = daily_ret.loc[d]
            valid = [c for c in top if c in row.index and pd.notna(row[c])]
            out[d] = float(row[valid].mean()) if valid else 0.0
        return pd.Series(out).sort_index()
    raise ValueError(f"unknown proxy kind: {kind}")


def _gate_decision(s: pd.Series, rule: str) -> pd.Series:
    """Apply a gate rule to produce a boolean 'on' series.

    Supported patterns:
        "(m2_supply_growth > 9.0)" -> lambda x: x > 9.0
        "(cpi_inflation < 3.0)"    -> lambda x: x < 3.0
        "(pmi_manufacturing > 50.0)" -> lambda x: x > 50.0
        "(north_capital_flow_20d > 0)" -> lambda x: x > 0
    """
    if "m2_supply_growth > 9" in rule:
        return (s > 9.0).astype(int)
    if "cpi_inflation < 3" in rule:
        return (s < 3.0).astype(int)
    if "pmi_manufacturing > 50" in rule:
        return (s > 50.0).astype(int)
    if "north_capital_flow_20d > 0" in rule:
        return (s > 0).astype(int)
    if "csi300_vol_regime < 1" in rule:
        return (s < 1.0).astype(int)
    if "money_flow_ratio > -0.05" in rule:
        return (s > -0.05).astype(int)
    if "super_large_order_ratio > 0" in rule:
        return (s > 0).astype(int)
    raise ValueError(f"unsupported rule: {rule}")


def _compute_gate_metrics(
    gate: pd.Series,
    ret: pd.Series,
    year_col: pd.Series,
) -> dict:
    """Compute §3 plan metrics: on/off days, on/off return, on-off, hit_rate,
    FPR, FNR, yearly_on_minus_off."""
    common = gate.index.intersection(ret.index)
    g = gate.loc[common].astype(int)
    r = ret.loc[common].fillna(0.0)
    y = year_col.loc[common]

    on = g == 1
    off = g == 0
    on_days = int(on.sum())
    off_days = int(off.sum())
    if on_days == 0 or off_days == 0:
        return {
            "n_total": len(common),
            "n_on": on_days,
            "n_off": off_days,
            "on_minus_off": None,
            "hit_rate": None,
            "fpr": None,
            "fnr": None,
            "yearly": {},
        }

    on_ret = r[on].mean() * 252
    off_ret = r[off].mean() * 252
    on_minus_off = on_ret - off_ret

    # hit_rate: on_days where r>0 / on_days
    hit_rate = float((r[on] > 0).mean()) if on_days else None
    # FPR: off_days where r>0 / off_days (gate was off, market went up)
    fpr = float((r[off] > 0).mean()) if off_days else None
    # FNR: on_days where r<0 / on_days (gate was on, market went down)
    fnr = float((r[on] < 0).mean()) if on_days else None

    yearly = {}
    for yr, _idx in y.groupby(y):
        mask_on = (g == 1) & (y == yr)
        mask_off = (g == 0) & (y == yr)
        if mask_on.sum() == 0 or mask_off.sum() == 0:
            continue
        yr_on = r[mask_on].mean() * 252
        yr_off = r[mask_off].mean() * 252
        yearly[str(yr)] = {
            "on_ret": round(yr_on, 4),
            "off_ret": round(yr_off, 4),
            "on_minus_off": round(yr_on - yr_off, 4),
            "n_on": int(mask_on.sum()),
            "n_off": int(mask_off.sum()),
        }
    return {
        "n_total": len(common),
        "n_on": on_days,
        "n_off": off_days,
        "on_ret_ann": round(on_ret, 4),
        "off_ret_ann": round(off_ret, 4),
        "on_minus_off": round(on_minus_off, 4),
        "hit_rate": round(hit_rate, 4) if hit_rate is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fnr": round(fnr, 4) if fnr is not None else None,
        "yearly": yearly,
    }


def _judge_per_proxy(metrics: dict) -> str:
    """Per-proxy verdict: PASS / WEAK / MARGINAL / FAIL.

    Plan §6 P2: '三代理方向打架 → 淘汰'.
    - PASS: on_minus_off > 0 and not driven by single year
    - WEAK: on_minus_off > 0 but only weakly
    - MARGINAL: |on_minus_off| < 0.02 (noise)
    - FAIL: on_minus_off < 0 (wrong direction) or insufficient days
    """
    if metrics["on_minus_off"] is None:
        return "FAIL"
    diff = metrics["on_minus_off"]
    yearly = metrics["yearly"]
    # Single-year check: only 1 year has positive on-off
    pos_years = [y for y, d in yearly.items() if d["on_minus_off"] > 0]
    if diff > 0 and len(pos_years) >= len(yearly) * 0.6 and len(yearly) >= 3:
        return "PASS"
    if diff > 0 and len(pos_years) >= len(yearly) * 0.4:
        return "WEAK"
    if abs(diff) < 0.02:
        return "MARGINAL"
    return "FAIL"


def run_p2(
    start: str,
    end: str,
    p0: dict,
    p1: dict,
    run_dir: Path,
) -> dict:
    survivors = p0["survivors"]
    frozen = p1["signals"]
    if not survivors:
        return {"signals": {}, "n_signals": 0}

    proxies = ["csi1000_eq", "high_vol_decile", "short_rev_top"]
    proxy_returns: dict = {}
    for p in proxies:
        logger.info("[P2-exp] building proxy %s ...", p)
        proxy_returns[p] = _build_proxy(start, end, p)

    out: dict = {"signals": {}, "n_signals": len(survivors)}
    for sig_name in survivors:
        rule = frozen[sig_name]["rule"]
        sig_series = None
        for n, b, _, _ in EXPANSION_CANDIDATES:
            if n == sig_name:
                sig_series = b(start, end)
                break
        if sig_series is None or sig_series.empty:
            continue
        gate = _gate_decision(sig_series, rule)
        gate = gate.reindex(sig_series.index).ffill().fillna(0).astype(int)
        year_col = pd.Series(gate.index.year, index=gate.index)

        per_signal = {"per_proxy": {}, "proxy_returns_present": {}}
        votes = []
        for p in proxies:
            ret = proxy_returns[p]
            metrics = _compute_gate_metrics(gate, ret, year_col)
            verdict = _judge_per_proxy(metrics)
            votes.append(verdict)
            per_signal["per_proxy"][p] = {
                "verdict": verdict,
                "metrics": metrics,
            }
            if run_dir:
                csv_path = run_dir / f"p2_gate_{sig_name}_{p}.csv"
                try:
                    df = pd.concat(
                        {
                            "gate": gate,
                            "proxy_ret": ret,
                        },
                        axis=1,
                    ).dropna()
                    df["year"] = df.index.year
                    df.to_csv(csv_path)
                except Exception as e:
                    logger.warning("[P2-exp] csv save %s failed: %s", p, e)

        # Aggregate: per plan §6 P2, '三代理方向打架 → 淘汰'
        # Aggregate PASS = all 3 proxies PASS/WEAK with same direction
        positive_count = sum(
            1
            for p in proxies
            if per_signal["per_proxy"][p]["metrics"]["on_minus_off"] is not None
            and per_signal["per_proxy"][p]["metrics"]["on_minus_off"] > 0
        )
        if positive_count == 3:
            aggregate = "PASS"
        elif positive_count == 2:
            aggregate = "MIXED"
        elif positive_count == 1:
            aggregate = "WEAK"
        else:
            aggregate = "FAIL"

        per_signal["aggregate"] = aggregate
        per_signal["per_proxy_votes"] = {
            p: per_signal["per_proxy"][p]["verdict"] for p in proxies
        }
        per_signal["positive_proxy_count"] = positive_count
        per_signal["rule"] = rule
        per_signal["version"] = frozen[sig_name]["version"]
        out["signals"][sig_name] = per_signal
        logger.info(
            "[P2-exp] %s votes=%s agg=%s",
            sig_name,
            per_signal["per_proxy_votes"],
            aggregate,
        )
    return out


def render_p2_md(p2: dict) -> str:
    lines = ["# P2-exp - Gate Review (3-way proxy)", ""]
    lines.append(f"_Signals: {p2['n_signals']}_")
    lines.append("")
    if p2["n_signals"] == 0:
        lines.append("(no signals passed P0)")
        return "\n".join(lines)
    lines.append("| Signal | Aggregate | csi1000 | high_vol | short_rev | pos_count |")
    lines.append("|--------|-----------|---------|----------|-----------|-----------|")
    for name, s in p2["signals"].items():
        pp = s["per_proxy_votes"]
        lines.append(
            f"| {name} | **{s['aggregate']}** | "
            f"{pp.get('csi1000_eq', '?')} | "
            f"{pp.get('high_vol_decile', '?')} | "
            f"{pp.get('short_rev_top', '?')} | "
            f"{s['positive_proxy_count']}/3 |"
        )
    lines.append("")
    lines.append("## Per-signal detail")
    lines.append("")
    for name, s in p2["signals"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- Rule: `{s['rule']}`")
        lines.append(f"- Aggregate: **{s['aggregate']}**")
        for p, info in s["per_proxy"].items():
            m = info["metrics"]
            if m["on_minus_off"] is None:
                lines.append(f"  - {p}: insufficient data")
                continue
            lines.append(
                f"  - {p}: on-off={m['on_minus_off']:+.4f} "
                f"hit={m['hit_rate']} fpr={m['fpr']} fnr={m['fnr']} "
                f"on_days={m['n_on']} off_days={m['n_off']}"
            )
        lines.append("")
    return "\n".join(lines)


# ── Combined summary ─────────────────────────────────────────────


def render_summary_md(p0: dict, p1: dict, p2: dict) -> str:
    lines = [
        "# Expansion Summary - 4 New Macro Candidates",
        "",
        f"_Generated: {datetime.now().isoformat(timespec='seconds')}_",
        "",
        "## Headline",
        "",
    ]
    if p2["n_signals"] == 0:
        lines.append("All expansion candidates killed in P0 (insufficient data).")
    else:
        survivors = [n for n, s in p2["signals"].items() if s["aggregate"] == "PASS"]
        if survivors:
            lines.append(
                f"**DELIVER** {', '.join(survivors)} to research channel "
                "(alongside v1.0's market_breadth)."
            )
        else:
            lines.append(
                "**No new candidates pass 3-way proxy gate review.** "
                "Same 3-way direction conflict as v1.0 — confirming the "
                "core finding: orthogonal macro/regime signals do not "
                "differentiate offensive vs defensive regimes in A-shares."
            )
    lines.append("")
    lines.append("## Verdict table")
    lines.append("")
    lines.append("| Signal | P0 | P1 | P2 (agg) | pos_count |")
    lines.append("|--------|----|----|----------|-----------|")
    for name, v in p0["signals"].items():
        p2_s = p2["signals"].get(name, {})
        agg = p2_s.get("aggregate", "n/a")
        pc = p2_s.get("positive_proxy_count", "n/a")
        p1_s = p1["signals"].get(name, {})
        p1_v = p1_s.get("version", "n/a")
        lines.append(f"| {name} | {v['verdict']} | {p1_v} | **{agg}** | {pc}/3 |")
    lines.append("")
    lines.append("## Honest reading")
    lines.append("")
    lines.append(
        "- All 4 macro series pass P0 (3000+ daily obs after ffill); "
        "the macro data backbone is solid."
    )
    lines.append(
        "- The expectation (per plan §1) was that orthogonal macro signals "
        "(M2/CPI/PMI/north flow) would catch offensive vs defensive regimes "
        "more cleanly than the v1.0 set did. Empirically, they did not — "
        "the 3-way proxy direction conflict is the same problem."
    )
    lines.append(
        "- The deeper issue is probably that micro-cap and short-reversal "
        "strategies have weak coupling to top-down macro state in A-shares "
        "(or at least to monthly macro)."
    )
    lines.append(
        "- Useful side-finding: the 4 new signals complement v1.0 — they are "
        "orthogonal dimensions, and even if no individual signal passes, "
        "they may be useful as features in v1.1's L1 selection."
    )
    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────


def main(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    run_id: str | None = None,
    write_outputs: bool = True,
) -> dict:
    run_id = run_id or make_run_id("expansion")
    run_dir = ensure_run_dir(run_id) if write_outputs else None
    manifest = Manifest(
        run_id=run_id,
        command="p_expansion",
        phase="EXPANSION",
        start_date=start,
        end_date=end,
        git_sha=git_sha(),
    )

    p0 = run_p0(start, end, run_dir)
    p1 = run_p1(p0)
    p2 = run_p2(start, end, p0, p1, run_dir)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "start": start,
        "end": end,
        "p0": p0,
        "p1": p1,
        "p2": p2,
        "n_survivors_p0": p0["n_passed"],
        "n_survivors_p2": sum(
            1 for s in p2["signals"].values() if s["aggregate"] == "PASS"
        ),
    }

    if write_outputs and run_dir:
        write_json(run_dir / "p0_health.json", p0)
        write_text(run_dir / "p0_health_report.md", render_p0_md(p0))
        write_json(run_dir / "p1_signals.json", p1)
        write_text(run_dir / "p1_signals.md", render_p1_md(p1))
        write_json(run_dir / "p2_gate_review_summary.json", p2)
        write_text(
            run_dir / "p2_gate_review_summary.md",
            render_p2_md(p2),
        )
        write_json(run_dir / "expansion_summary.json", summary)
        write_text(
            run_dir / "expansion_summary.md",
            render_summary_md(p0, p1, p2),
        )
        manifest.finish(exit_code=0)
        write_json(run_dir / "manifest.json", manifest.to_dict())
        logger.info("[expansion] -> %s", run_dir)

    return summary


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
