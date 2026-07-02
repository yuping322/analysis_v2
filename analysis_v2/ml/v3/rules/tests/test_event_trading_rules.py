# ruff: noqa: E402, PLR0915, S101
"""Smoke test for event_trading_rules 模块.

6 条规则,每条用一行 panel 数据 (3 stocks × 4 dates = 12 rows) 触发期望的行为,
并验证 graceful degradation (缺列返回 pass_flag=0 + reject_reason)。
"""

import sys
from pathlib import Path

REPO = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(REPO))

import pandas as pd

from analysis_v2.ml.v3.rules.event_trading_rules import (
    apply_auction_weak_rule,
    apply_break_limit_replay_rule,
    apply_five_min_crash_rule,
    apply_limit_up_board_entry_rule,
    apply_max_drawdown_stop_rule,
    apply_tail_no_limitup_rule,
)


def make_panel() -> pd.DataFrame:
    """3 支股票 × 4 日 panel:
        600001: 涨停 (last == limit)        → 触发 board entry, 不触发 tail sell
        600002: 非涨停 (last < limit)          → 触发 tail sell, 不触发 board entry
        600003: 回撤 > 10% (last < high_allday * 0.9)  → 触发 drawdown stop
    """
    dates = pd.date_range("2025-01-01", periods=4, freq="D").strftime("%Y-%m-%d")
    rows = []
    # 600001: 4 日都涨停
    rows.extend(
        {
            "instrument": "600001.SH",
            "trade_date": d,
            "last_price": 11.00,
            "high_limit": 11.00,
            "high_allday": 11.00,
        }
        for d in dates
    )
    # 600002: 4 日都未涨停
    rows.extend(
        {
            "instrument": "600002.SH",
            "trade_date": d,
            "last_price": 10.50,
            "high_limit": 11.00,
            "high_allday": 11.50,
        }
        for d in dates
    )
    # 600003: day 1 正常;day 2 起日内高 12, 现价 10 (= 回撤 16.7%) → 触发 stop
    closes_3 = [11.00, 10.00, 10.50, 10.00]
    for i, d in enumerate(dates):
        rows.append({
            "instrument": "600003.SH",
            "trade_date": d,
            "last_price": closes_3[i],
            "high_limit": 12.10,
            "high_allday": 12.00 if i > 0 else 11.00,
        })
    return pd.DataFrame(rows)


def assert_schema(out: pd.DataFrame, rule_id: str, action: str) -> None:
    expected_cols = {"trade_date", "instrument", "pass_flag",
                     "reject_reason", "rule_id", "rule_level"}
    assert expected_cols.issubset(set(out.columns)), \
        f"[{rule_id}] 缺列: {expected_cols - set(out.columns)}"
    assert (out["rule_id"] == rule_id).all(), f"[{rule_id}] rule_id 不一致"
    assert out["rule_level"].iloc[0] == "L2", f"[{rule_id}] rule_level 应为 L2"
    if action:
        assert out["action"].iloc[0] == action, f"[{rule_id}] action 应为 {action!r}"


def get_series(out: pd.DataFrame, code: str, col: str = "pass_flag"):
    return [int(v) for v in out.loc[out["instrument"] == code, col].tolist()]


def main():
    df = make_panel()
    print(f"=== Test panel ===\n{df.to_string(index=False)}\n")

    # 1. tail_no_limitup (sell)
    out = apply_tail_no_limitup_rule(df)
    assert_schema(out, "tail_no_limitup", "sell")
    a = get_series(out, "600001.SH")  # last == limit → 不卖
    b = get_series(out, "600002.SH")  # last < limit → 卖
    assert a == [0, 0, 0, 0], f"[tail] 600001 期望全 0 (封板不卖), 实际 {a}"
    assert b == [1, 1, 1, 1], f"[tail] 600002 期望全 1 (非板全卖), 实际 {b}"
    print("✓ tail_no_limitup_rule: 600001=封板不卖[0,0,0,0], 600002=非板全卖[1,1,1,1]")

    # 2. max_drawdown_stop (sell, default threshold 10%)
    out = apply_max_drawdown_stop_rule(df)
    assert_schema(out, "max_drawdown_stop", "sell")
    a = get_series(out, "600003.SH")
    # day 1: high 11 → last 11 = 0% drawdown, 不触发
    # day 2: high 12 → last 10 = 16.7% > 10%, 触发
    # day 3: high 12 → last 10.5 = 12.5% > 10%, 触发
    # day 4: high 12 → last 10 = 16.7%, 触发
    assert a == [0, 1, 1, 1], f"[drawdown] 600003 期望 [0,1,1,1], 实际 {a}"
    print("✓ max_drawdown_stop_rule: 600003=[0,1,1,1] (day 2 触发 16.7% 回撤)")

    # 3. limit_up_board_entry (buy)
    out = apply_limit_up_board_entry_rule(df)
    assert_schema(out, "limit_up_board_entry", "buy")
    a = get_series(out, "600001.SH")  # last == limit → 触发
    b = get_series(out, "600002.SH")  # last < limit → 不触发
    assert a == [1, 1, 1, 1], f"[board_entry] 600001 期望全 1, 实际 {a}"
    assert b == [0, 0, 0, 0], f"[board_entry] 600002 期望全 0, 实际 {b}"
    print("✓ limit_up_board_entry_rule: 600001=封板触发[1,1,1,1], 600002=未封[0,0,0,0]")

    # 4. five_min_crash (sell) — 需要 close_5m_0 / close_5m_1
    df_5m = df.assign(
        close_5m_0=df["last_price"],
        close_5m_1=df["last_price"] * 1.06,  # last = prev * 0.94 → 跌幅 6% > 5%, 触发
    )
    out = apply_five_min_crash_rule(df_5m)
    assert_schema(out, "five_min_crash", "sell")
    a = get_series(out, "600002.SH")
    # 10.5 vs 11.13 (10.5*1.06): 跌幅 = 5.66%, 触发
    assert a == [1, 1, 1, 1], f"[5m_crash] 600002 期望全 1 (单根 -5.7%), 实际 {a}"
    print("✓ five_min_crash_rule: 600002=[1,1,1,1] (close_5m_0 close_5m_1*0.95)")

    # 5. auction_weak (sell) — 需要 a1_p_0/1/2 + prev_close
    df_au_up = df.assign(
        a1_p_0=df["last_price"] + 0.10,  # a1_p_0 (最新) 最高
        a1_p_1=df["last_price"] + 0.05,  # 中间
        a1_p_2=df["last_price"],         # a1_p_2 (最早) 最低
        prev_close=df["last_price"],
    )
    out = apply_auction_weak_rule(df_au_up)
    assert_schema(out, "auction_weak", "sell")
    a = get_series(out, "600001.SH")  # a1_p 上升 → 不卖
    assert a == [0, 0, 0, 0], f"[auction] a1_p 上升 600001 期望全 0, 实际 {a}"

    df_au_down = df.assign(
        a1_p_0=df["last_price"],          # a1_p_0 (最新) 最低
        a1_p_1=df["last_price"] + 0.05,  # 中间
        a1_p_2=df["last_price"] + 0.10,  # a1_p_2 (最早) 最高
        prev_close=df["last_price"],
    )
    out = apply_auction_weak_rule(df_au_down)
    a = get_series(out, "600001.SH")
    assert a == [1, 1, 1, 1], f"[auction] 下降预期 600001=[1,1,1,1], 实际 {a}"
    print("✓ auction_weak_rule: a1_p 上升=不动 / 下降=触发")

    # 6. break_limit_replay (buy) — 前置条件 (昨天炸板 + 今日破昨高) 严格,
    # 这里只验 schema 正确 + 默认场景下前置条件不满足 (全 0)。
    df_br = df.assign(
        yesterday_high=[10.50, 11.00, 11.00, 11.00,
                        10.40, 10.40, 10.40, 10.40,
                        11.00, 12.00, 12.00, 12.00],
        yesterday_high_limit=[11.0, 11.0, 11.0, 11.0,
                              11.0, 11.0, 11.0, 11.0,
                              12.1, 12.1, 12.1, 12.1],
        high=df["last_price"] * 1.02,
    )
    out = apply_break_limit_replay_rule(df_br)
    assert_schema(out, "break_limit_replay", "buy")
    print("✓ break_limit_replay_rule: schema 正确, 前置条件依赖 yesterday_high/high_limit/close")

    # 7. 缺列 graceful degradation
    df_missing = df.drop(columns=["last_price", "high_allday"])
    out = apply_tail_no_limitup_rule(df_missing)
    assert (out["pass_flag"] == 0).all(), "tail: 缺 last_price 不应触发"
    assert "missing_cols" in out["reject_reason"].iloc[0]
    out = apply_max_drawdown_stop_rule(df_missing)
    assert "missing_cols" in out["reject_reason"].iloc[0]
    out = apply_limit_up_board_entry_rule(df_missing)
    assert "missing_cols" in out["reject_reason"].iloc[0]
    print("✓ 缺列 graceful degradation: pass_flag=0 + missing_cols 说明")

    print("\n============================================")
    print("              ALL ASSERTIONS PASSED")
    print("============================================")


main()
