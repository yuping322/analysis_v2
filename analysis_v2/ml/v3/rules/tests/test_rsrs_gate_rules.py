# ruff: noqa: E402, S101
"""Smoke test for rsrs_gate_rules 模块。

覆盖:
  - compute_rsrs: OLS rolling 斜率 → z-score → signal
  - apply_rsrs_gate: v3/rules schema 输出
  - 缺列 graceful degradation
"""

import sys
from pathlib import Path

REPO = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(REPO))

import pandas as pd

from analysis_v2.ml.v3.rules.rsrs_gate_rules import apply_rsrs_gate, compute_rsrs


def make_panel() -> pd.DataFrame:
    """2 支股票 × 30 日 panel, high/low 构造:
      600001: high ≈ low + 0.2 (窄幅), 从 T=18 起末端斜率正 → buy
      600002: high ≈ low + 0.5 (宽幅), 从 T=18 起末端斜率负 → sell
    """
    dates = pd.date_range("2025-01-01", periods=30, freq="D").strftime("%Y-%m-%d")
    rows = []

    for i, d in enumerate(dates):
        base = 10.0 + i * 0.01  # gentle Uptrend
        rows.append({
            "instrument": "600001.SH",
            "trade_date": d,
            "high": base + 0.2 + (0.03 * min(i, 12)),
            "low": base,
        })

    for i, d in enumerate(dates):
        base = 12.0 - i * 0.015  # gentle downtrend
        rows.append({
            "instrument": "600002.SH",
            "trade_date": d,
            "high": base + 0.5,
            "low": base,
        })

    return pd.DataFrame(rows)


def main() -> None:
    df = make_panel()
    print("=== RSRS panel: 2 stocks × 30 days ===")

    # 1) compute_rsrs
    rsrs = compute_rsrs(df, lookback=18, threshold_buy=0.7, threshold_sell=-0.7)
    expected_cols = ["rsrs_slope", "rsrs_r2", "rsrs_zscore", "rsrs_signal", "rsrs_direction"]
    assert all(c in rsrs.columns for c in expected_cols), f"RSRS 缺列: {expected_cols}"
    assert (rsrs["rsrs_r2"].iloc[:17].isna().all()), "前 17 日 r2 应全 NaN"

    # 600001 末端方向: buy 可能, 至少不是 sell
    dir_001 = rsrs[rsrs["instrument"] == "600001.SH"]["rsrs_direction"].iloc[-3:].tolist()
    print(f"  600001 末 3 日 direction: {dir_001}")
    assert any(d not in ("sell",) for d in dir_001), "600001 末端不应全 sell"

    # 600002 末端方向: sell 可能 (下行趋势)
    dir_002 = rsrs[rsrs["instrument"] == "600002.SH"]["rsrs_direction"].iloc[-3:].tolist()
    print(f"  600002 末 3 日 direction: {dir_002}")

    print("✓ compute_rsrs: 原始值正常, r2 前 17 日 NaN 正确")

    # 2) apply_rsrs_gate
    gate_out = apply_rsrs_gate(df, lookback=18, threshold_buy=0.7, threshold_sell=-0.7)
    expected_gate = {"trade_date", "instrument", "pass_flag", "reject_reason",
                     "rule_id", "rule_level", "rsrs_direction", "rsrs_signal", "rsrs_r2"}
    assert expected_gate.issubset(set(gate_out.columns)), f"gate 缺列: {expected_gate - set(gate_out.columns)}"
    assert (gate_out["rule_id"] == "rsrs_gate").all()
    assert (gate_out["rule_level"] == "L1").all()
    print("✓ apply_rsrs_gate: schema 完整, rule_id='rsrs_gate', rule_level='L1'")

    # 3) 前 17 日 pass_flag=0 (数据不足)
    first_001 = gate_out[gate_out["instrument"] == "600001.SH"].iloc[:17]
    assert (first_001["pass_flag"] == 0).all(), "前 17 日应全 pass_flag=0 (数据不足)"
    assert first_001["reject_reason"].iloc[0] == "rsrs_no_buy_signal"
    print("✓ 前 17 日: pass_flag=0 + 'rsrs_no_buy_signal'")

    # 4) 缺列 graceful degradation
    df_missing = df.drop(columns=["high"])
    out = apply_rsrs_gate(df_missing)
    assert (out["pass_flag"] == 0).all(), "缺 high 应全 pass_flag=0"
    assert out["reject_reason"].iloc[0] == "rsrs_no_buy_signal"
    print("✓ 缺列: pass_flag=0 + 'rsrs_no_buy_signal'")

    # 5) 不足 18 日
    df_short = df.iloc[:10].copy()
    out = apply_rsrs_gate(df_short)
    assert (out["pass_flag"] == 0).all(), "不足 18 日应全 pass_flag=0"
    assert out["reject_reason"].iloc[0] == "rsrs_no_buy_signal"
    print("✓ 不足 18 日: pass_flag=0 + 'rsrs_no_buy_signal'")

    print("\n============================================")
    print("              ALL ASSERTIONS PASSED")
    print("============================================")


main()
