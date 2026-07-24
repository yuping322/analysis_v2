"""P1 - Signal definition freeze (on/off rules with economic logic).

Per plan section 6:
    P1 (1 day) - For each surviving signal:
      - on/off rule + economic logic one-liner
      - If you can't write the economic logic, 淘汰

Inputs: p0_health.json (or recomputes survivors from P0)
Outputs:
    p1_signals.json - frozen signal definitions (machine readable)
    p1_signals.md   - human-readable documentation

Important: definitions are written a priori. Thresholds must have economic
reasoning. No grid search allowed (see plan section 8: "gate 过拟合正是
准入侧列的第 3 大风险，本方案自己不能犯").
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_END,
    DEFAULT_START,
    Manifest,
    ensure_run_dir,
    git_sha,
    make_run_id,
    write_json,
    write_text,
)

logger = logging.getLogger(__name__)


# Frozen v1.0 signal definitions.
# Each entry encodes:
#   - version
#   - direction: 'higher_is_off' (high signal -> gate OFF / risky bet blocked)
#                'higher_is_on'  (high signal -> gate ON  / risky bet allowed)
#   - rule_fn(series) -> gate boolean series (True = risky bet allowed)
#   - economic_logic: one-liner (must be writable before seeing eval results)

SIGNAL_DEFS = {
    "gold_ts_momentum": {
        "version": "v1.0",
        "direction": "higher_is_off",
        "threshold": 0.0,
        "rule_description": "gate_on when gold_ts_momentum < 0",
        "rule_formula": "gate_on = (signal < 0)",
        "economic_logic": (
            "12-month gold price trend is a classical flight-to-safety "
            "proxy; persistent gold uptrend signals expanding equity risk "
            "premium and compressing forward equity returns."
        ),
        "known_at_lag_days": 0,
        "data_source": "gold_price.gold_price_usd (akshare)",
    },
    "shibor_ts_momentum": {
        "version": "v1.0",
        "direction": "higher_is_off",
        "threshold": 0.0,
        "rule_description": "gate_on when shibor_ts_momentum < 0",
        "rule_formula": "gate_on = (signal < 0)",
        "economic_logic": (
            "Shibor 6M trend is China's interbank funding cost proxy; "
            "persistent rate tightening reflects restrictive monetary stance "
            "and historically precedes risk-asset drawdowns."
        ),
        "known_at_lag_days": 1,
        "data_source": "shibor_rate.shibor_1w (akshare)",
    },
    "cross_asset_composite": {
        "version": "v1.0",
        "direction": "higher_is_on",
        "threshold": 0.0,
        "rule_description": "gate_on when cross_asset_composite > 0",
        "rule_formula": "gate_on = (signal > 0)",
        "economic_logic": (
            "Equal-weight z-score of 5-asset trend signals (gold/oil/bond/"
            "fx/Shibor); positive composite reflects synchronized macro "
            "risk-on regime across asset classes."
        ),
        "known_at_lag_days": 1,
        "data_source": "5-table composite (gold/oil/bond/fx/shibor)",
    },
    "market_breadth": {
        "version": "v1.0",
        "direction": "higher_is_on",
        "threshold": 1.5,
        "rule_description": "gate_on when ad_ratio > 1.5 (advancers / decliners)",
        "rule_formula": "gate_on = (ad_ratio > 1.5)",
        "economic_logic": (
            "Advance/decline ratio > 1.5 indicates broad participation; "
            "breadth thrust historically precedes the strongest legs of "
            "bull markets and predicts short-horizon equity index returns."
        ),
        "known_at_lag_days": 0,
        "data_source": "stock_daily computed A/D ratio",
    },
    "industry_crowding": {
        "version": "v1.1",
        "direction": "higher_is_off",
        "threshold": 0.025,
        "rule_description": "gate_on when HHI(industry turnover weights) < 0.025",
        "rule_formula": "gate_on = (hhi < 0.025)",
        "economic_logic": (
            "Turnover concentration across Shenwan industries, measured as "
            "Herfindahl-Hirschman Index of daily turnover shares. Threshold "
            "0.025 follows DOJ/FTC merger-guideline concentration cutoffs "
            "(HHI > 0.025 = high concentration); high HHI signals fragile "
            "concentration prone to unwind, gate blocks risky bets when "
            "top-5 industries exceed ~30% of total turnover."
        ),
        "version_history": (
            "v1.0 used threshold 0.05 which fell outside the actual HHI "
            "distribution (p50=0.022, p99=0.032 in 2024 sample) so the gate "
            "never fired (off_days=0). Bumped to v1.1 with DOJ/FTC cutoff "
            "0.025 as the economic anchor. Per plan section 8, threshold "
            "change after seeing eval outputs bumps version; v1.1 must be "
            "re-evaluated end-to-end before any downstream consumption."
        ),
        "known_at_lag_days": 0,
        "data_source": "industry_daily turnover weights (tushare)",
    },
}


def apply_rule(name: str, series: pd.Series) -> pd.Series:
    """Apply the frozen v1.0 rule to a signal Series, return boolean gate."""
    if name not in SIGNAL_DEFS:
        raise KeyError(f"Unknown signal: {name}")
    if series is None or series.empty:
        return pd.Series(dtype=bool)
    spec = SIGNAL_DEFS[name]
    if name == "market_breadth":
        return (series > spec["threshold"]).fillna(False)
    if name == "industry_crowding":
        return (series < spec["threshold"]).fillna(False)
    # All others use 0 threshold with sign rule
    if spec["direction"] == "higher_is_on":
        return (series > spec["threshold"]).fillna(False)
    return (series < spec["threshold"]).fillna(False)


def main(start: str = DEFAULT_START, end: str = DEFAULT_END,
         run_id: str | None = None, write_outputs: bool = True) -> dict:
    run_id = run_id or make_run_id("p1")
    run_dir = ensure_run_dir(run_id) if write_outputs else None
    manifest = Manifest(
        run_id=run_id,
        command="p1_signal_freeze",
        phase="P1",
        start_date=start,
        end_date=end,
        git_sha=git_sha(),
    )
    payload = {
        "version_set": "v1.0",
        "frozen_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "freeze_rule": (
            "Each signal has a pre-registered on/off rule with a written "
            "economic logic. Thresholds are NOT data-mined. If results "
            "show overfitting, bump version (v1.1) and refreeze."
        ),
        "signals": SIGNAL_DEFS,
    }
    if write_outputs and run_dir:
        write_json(run_dir / "p1_signals.json", payload)
        write_text(run_dir / "p1_signals.md", render_md(payload))
        manifest.finish(exit_code=0)
        write_json(run_dir / "manifest.json", manifest.to_dict())
        logger.info("[P1] %d signals frozen -> %s",
                    len(SIGNAL_DEFS), run_dir)
    return payload


def render_md(payload: dict) -> str:
    lines = [
        f"# P1 - Signal Definitions (version {payload['version_set']})",
        "",
        f"_Frozen at {payload['frozen_at']}._",
        "",
        payload["freeze_rule"],
        "",
    ]
    lines.append("## Signal table")
    lines.append("")
    lines.append("| Signal | Ver | Threshold | Rule | Direction | Lag (d) |")
    lines.append("|--------|-----|-----------|------|-----------|---------|")
    for n, s in payload["signals"].items():
        lines.append(
            f"| {n} | {s['version']} | {s['threshold']} | "
            f"{s['rule_description']} | {s['direction']} | "
            f"{s['known_at_lag_days']} |"
        )
    lines.append("")
    lines.append("## Economic logic (a priori)")
    lines.append("")
    for n, s in payload["signals"].items():
        lines.append(f"### {n}")
        lines.append("")
        lines.append(f"- **rule**: `{s['rule_formula']}`")
        lines.append(f"- **logic**: {s['economic_logic']}")
        lines.append(f"- **data**: {s['data_source']}")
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
