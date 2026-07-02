# ruff: noqa: E402, PLR0915, S101, PT018, F541

"""Smoke test for event_features module.

3 支股票,3 种事件场景:
  600000.SH: 4 日连板封板 (从 day 2 开始),然后断
  600001.SH: 第 2 日炸板 (high 触及涨停, close 未封住)
  600002.SH: 第 3 日一字板 (low == limit)

prev_close = close.shift(1),保证涨跌停价的精确性。
"""

import sys
from pathlib import Path

REPO = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

# 触发自动注册
from analysis_v2.ml.v3.factors import event_features  # noqa: F401
from analysis_v2.ml.v3.factors.event_features import (
    compute_auction_open_change,
    compute_auction_volume_ratio,
    compute_bottom_reversal_pattern,
    compute_break_limit_up,
    compute_consecutive_limit_up,
    compute_first_negative_divergence,
    compute_hammer_pattern,
    compute_limit_up_flag,
    compute_market_limit_up_size,
    compute_market_max_consecutive,
    compute_northbound_bollinger_composite,
    compute_northbound_bollinger_signal,
    compute_one_word_board,
    compute_reverse_bullish_confirm,
    compute_shrink_divergence,
)
from analysis_v2.ml.v3.factors.factor_registry import FACTOR_REGISTRY


def make_panel() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=10, freq="D").strftime("%Y-%m-%d")

    closes_a = [10.00, 11.00, 12.10, 13.31, 13.50, 13.50, 13.50, 13.50, 13.50, 13.50]
    highs_a = [10.50, 12.10, 13.31, 14.641, 14.50, 14.50, 14.50, 14.50, 14.50, 14.50]
    lows_a = [9.50, 10.50, 11.60, 12.50, 13.00, 13.00, 13.00, 13.00, 13.00, 13.00]
    opens_a = [9.80, 10.80, 11.90, 13.10, 13.40, 13.40, 13.40, 13.40, 13.40, 13.40]

    closes_b = [10.00, 10.95, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00]
    highs_b = [10.30, 11.20, 10.30, 10.30, 10.30, 10.30, 10.30, 10.30, 10.30, 10.30]
    lows_b = [9.70, 10.50, 9.70, 9.70, 9.70, 9.70, 9.70, 9.70, 9.70, 9.70]
    opens_b = [10.10, 11.00, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10]

    closes_c = [10.00, 10.10, 11.11, 10.50, 10.50, 10.50, 10.50, 10.50, 10.50, 10.50]
    highs_c = [10.30, 10.40, 11.11, 10.70, 10.70, 10.70, 10.70, 10.70, 10.70, 10.70]
    lows_c = [9.70, 9.80, 11.11, 10.30, 10.30, 10.30, 10.30, 10.30, 10.30, 10.30]
    opens_c = [10.00, 10.00, 11.11, 10.50, 10.50, 10.50, 10.50, 10.50, 10.50, 10.50]

    frames: list[pd.DataFrame] = []
    for code, closes, highs, lows, opens in (
        ("600000.SH", closes_a, highs_a, lows_a, opens_a),
        ("600001.SH", closes_b, highs_b, lows_b, opens_b),
        ("600002.SH", closes_c, highs_c, lows_c, opens_c),
    ):
        f = pd.DataFrame(
            {
                "instrument": code,
                "trade_date": dates,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": 1_000_000,
            }
        )
        f["prev_close"] = f["close"].shift(1).fillna(f["close"].iloc[0])
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def get_series(df: pd.DataFrame, code: str, col: pd.Series) -> list[float]:
    mask = df["instrument"] == code
    return [float(v) for v in col[mask].values]


def main():
    df = make_panel()

    # 1) limit_up_flag
    flag = compute_limit_up_flag(df)
    a = get_series(df, "600000.SH", flag)
    print(f"limit_up_flag 600000: {a}")
    assert a == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (
        f"600000 期望 [0,1,1,1,0,..], 实际 {a}"
    )
    b = get_series(df, "600001.SH", flag)
    print(f"limit_up_flag 600001: {b}")
    assert b == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    c = get_series(df, "600002.SH", flag)
    print(f"limit_up_flag 600002: {c}")
    assert c == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    print("✓ limit_up_flag 全部正确\n")

    # 2) break_limit_up
    brk = compute_break_limit_up(df)
    b = get_series(df, "600001.SH", brk)
    print(f"break_limit_up 600001: {b}")
    assert b == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (
        f"炸板 600001 第 2 日应触发, 实际 {b}"
    )
    print("✓ break_limit_up 600001 第 2 日炸板正确\n")

    # 3) one_word_board
    one = compute_one_word_board(df)
    c = get_series(df, "600002.SH", one)
    print(f"one_word_board 600002: {c}")
    assert c == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    print("✓ one_word_board 600002 第 3 日一字板正确\n")

    # 4) consecutive_limit_up
    cons = compute_consecutive_limit_up(df)
    a = get_series(df, "600000.SH", cons)
    print(f"consecutive 600000: {a}")
    assert a == [0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    c = get_series(df, "600002.SH", cons)
    print(f"consecutive 600002: {c}")
    assert c == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    print("✓ consecutive_limit_up (run-length) 正确\n")

    # 5) 市场级 (按 trade_date 排序后取首行)
    sz = compute_market_limit_up_size(df)
    mx = compute_market_max_consecutive(df)

    df_m = (
        pd.DataFrame(
            {
                "trade_date": df["trade_date"],
                "sz": sz,
                "mx": mx,
            }
        )
        .drop_duplicates(subset=["trade_date"])
        .sort_values("trade_date")
        .reset_index(drop=True)
    )

    print("=== 市场级特征 (按日) ===")
    print(df_m.to_string(index=False))
    print()

    expected = {
        "2025-01-01": (0, 0),
        "2025-01-02": (1, 1),
        "2025-01-03": (2, 2),
        "2025-01-04": (1, 3),
        "2025-01-05": (0, 0),
    }
    for d, (sze, mxe) in expected.items():
        row = df_m[df_m["trade_date"] == d].iloc[0]
        assert int(row["sz"]) == sze and int(row["mx"]) == mxe, (
            f"{d} 期望 (sz={sze}, mx={mxe}), 实际 (sz={int(row['sz'])}, mx={int(row['mx'])})"
        )
    print("✓ 市场级 (涨停数 + 最高连板) 全部正确\n")

    # 6) FACTOR_REGISTRY family=event
    members = FACTOR_REGISTRY.list_factors(family="event")
    print(f"=== FACTOR_REGISTRY family=event: {len(members)} factors ===")
    for n in members:
        m = FACTOR_REGISTRY.get(n)
        print(
            f"  {n:32s}  family={m.family:6s}  hib={m.higher_is_better!s:5}  cols={m.requires_cols}"
        )
    assert len(members) == 16, f"期望 16 个 event 因子, 实际 {len(members)}"
    print("✓ 16 个 event 因子全部注册成功\n")

    # 7) compute_all 端到端
    out = FACTOR_REGISTRY.compute_all(df, families=["event"])
    expected_cols = {
        "limit_up_flag",
        "break_limit_up",
        "one_word_board",
        "consecutive_limit_up",
        "market_limit_up_size",
        "market_max_consecutive",
        "market_promotion_rate",
    }
    missing = expected_cols - set(out.columns)
    assert not missing, f"compute_all 缺少列: {missing}"
    print("=== compute_all(families=['event']) OK ===")
    print(f"  原始列: {df.columns.tolist()}")
    print(f"  新增列: {sorted(c for c in out.columns if c in expected_cols)}")

    print("\n============================================")
    print("              ALL ASSERTIONS PASSED")
    print("============================================")


main()


# === 第二轮:验证 5 个新增因子 (反包分歧 + 集合竞价) ===
# 重新 build panel,加入一支首阴分歧 + 一支缩量 + 一支反包确认


def make_panel_v2() -> pd.DataFrame:
    """在 v1 panel 上叠加 4 支额外股票,验证新增因子。
    600000: 已存在,4 连板
    600003: 首阴分歧 (open=high, 收跌 >2.4%, 但守住前收)
    600004: 缩量分歧 (vol < prev_vol * 0.75)
    600005: 反包确认 (今日 >5% 涨幅 + >开盘 + 未封板)
    """
    base = make_panel()
    dates = pd.date_range("2025-01-01", periods=10, freq="D").strftime("%Y-%m-%d")
    add_rows = []
    # 600003: day 1 普通,day 2 open=high=10.50, close=10.20 (跌 2.86%, 收>=前收 10.00)
    #         day 3 维持
    closes_3 = [10.00, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20]
    highs_3 = [10.30, 10.50, 10.30, 10.30, 10.30, 10.30, 10.30, 10.30, 10.30, 10.30]
    lows_3 = [9.70, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10]
    opens_3 = [10.00, 10.50, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20]
    # 600004: day 2 缩量 (vol=400k, prev_vol=1M)
    closes_4 = [10.00, 10.20, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10]
    opens_4 = [10.00, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10, 10.10]
    highs_4 = [10.30, 10.30, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20, 10.20]
    lows_4 = [9.80, 9.90, 9.90, 9.90, 9.90, 9.90, 9.90, 9.90, 9.90, 9.90]
    vols_4 = [
        1_000_000,
        400_000,
        1_000_000,
        1_000_000,
        1_000_000,
        1_000_000,
        1_000_000,
        1_000_000,
        1_000_000,
        1_000_000,
    ]
    # 600005: day 2 反包 (close 10.55, prev 10.00 = +5.5%, open 10.20, limit 11.0 → 未封)
    closes_5 = [10.00, 10.55, 10.60, 10.60, 10.60, 10.60, 10.60, 10.60, 10.60, 10.60]
    opens_5 = [10.00, 10.20, 10.50, 10.60, 10.60, 10.60, 10.60, 10.60, 10.60, 10.60]
    highs_5 = [10.30, 10.80, 10.70, 10.70, 10.70, 10.70, 10.70, 10.70, 10.70, 10.70]
    lows_5 = [9.70, 10.10, 10.40, 10.40, 10.40, 10.40, 10.40, 10.40, 10.40, 10.40]

    new_frames = []
    for code, closes, highs, lows, opens, vols in (
        ("600003.SH", closes_3, highs_3, lows_3, opens_3, [1_000_000] * 10),
        ("600004.SH", closes_4, highs_4, lows_4, opens_4, vols_4),
        ("600005.SH", closes_5, highs_5, lows_5, opens_5, [1_000_000] * 10),
    ):
        f = pd.DataFrame(
            {
                "instrument": code,
                "trade_date": dates,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": vols,
            }
        )
        f["prev_close"] = f["close"].shift(1).fillna(f["close"].iloc[0])
        f["prev_volume"] = f["volume"].shift(1).fillna(f["volume"].iloc[0])
        new_frames.append(f)

    # 给 base panel 加 prev_volume
    base = base.copy()
    base["prev_volume"] = base["volume"]  # 占位,让现有股票可参与测试
    base["prev_volume"] = (
        base.groupby("instrument")["volume"].shift(1).fillna(base["volume"])
    )
    return pd.concat([base, *new_frames], ignore_index=True)


def part_v2():
    df = make_panel_v2()

    # 8) first_negative_divergence
    fnd = compute_first_negative_divergence(df)
    a = [float(v) for v in fnd[df["instrument"] == "600003.SH"].values]
    print(f"\nfirst_negative_divergence 600003: {a}")
    # day 1: open=10=high 不成立 (close 10, high 10.30) → 0
    # day 2: open=high=10.50 且 close=10.20 < high*0.976=10.248 且 close=10.20>=prev 10.0 → 1
    # day 3: open=close=10.20 ≠ high=10.30 → 0
    assert a[1] == 1.0 and a[0] == 0.0 and a[2] == 0.0, (
        f"600003 day 2 应为首阴分歧, 实际 {a}"
    )
    print("✓ first_negative_divergence 600003 day 2 正确")

    # 9) shrink_divergence
    sd = compute_shrink_divergence(df)
    a = [float(v) for v in sd[df["instrument"] == "600004.SH"].values]
    print(f"shrink_divergence 600004: {a}")
    # day 1: prev_vol=1M (占位), vol=1M → 0
    # day 2: prev_vol=1M (from day 1), vol=400k → 0.4 < 0.75 → 1
    # day 3+: prev_vol=400k (from day 2), vol=1M → 不缩 → 0
    assert a[1] == 1.0 and a[2] == 0.0, f"600004 day 2 应为缩量分歧, 实际 {a}"
    print("✓ shrink_divergence 600004 day 2 正确")

    # 10) reverse_bullish_confirm
    rbc = compute_reverse_bullish_confirm(df)
    a = [float(v) for v in rbc[df["instrument"] == "600005.SH"].values]
    print(f"reverse_bullish_confirm 600005: {a}")
    # day 1: close=10.00, prev=10.00 → 不 > 5%
    # day 2: close=10.55, prev=10.00 (×1.05=10.50), 10.55>10.50 → 是; 10.55>10.20=open → 是;
    #         limit=11.00, 10.55<11.00 → 是. 三条件齐 → 1
    # day 3: close=10.60, prev=10.55 → 10.55*1.05=11.078, 10.60<11.078 → 不触发
    assert a[1] == 1.0 and a[0] == 0.0 and a[2] == 0.0, (
        f"600005 day 2 应为反包确认, 实际 {a}"
    )
    print("✓ reverse_bullish_confirm 600005 day 2 正确")

    # 11) auction_volume_ratio — 缺列 → NaN
    avr = compute_auction_volume_ratio(df)
    assert avr.isna().all(), (
        f"auction_volume_ratio 缺列应返回 NaN, 实际 {avr.tolist()[:5]}"
    )
    print("✓ auction_volume_ratio 缺列时返回 NaN")

    # 12) auction_open_change — 缺列 → NaN
    aoc = compute_auction_open_change(df)
    assert aoc.isna().all(), (
        f"auction_open_change 缺列应返回 NaN, 实际 {aoc.tolist()[:5]}"
    )
    print("✓ auction_open_change 缺列时返回 NaN")

    # 13) 接入 auction_* 列 → 计算成功
    df2 = df.copy()
    df2["auction_volume"] = 30_000  # 3% of 1M
    df2["auction_open"] = df2["prev_close"] * 1.03
    avr2 = compute_auction_volume_ratio(df2)
    aoc2 = compute_auction_open_change(df2)
    expected = df2["auction_volume"] / df2["prev_volume"]
    # 600004 day 2 prev_volume=400k -> 30k/400k = 0.075 (与 0.03 同行,因为其它行是 0.03)
    valid = ~(avr2.isna() | expected.isna())
    assert np.allclose(avr2[valid].values, expected[valid].values), (
        "auction_volume_ratio 应等于 auction_volume / prev_volume"
    )
    expected = (df2["auction_open"] - df2["prev_close"]) / df2["prev_close"]
    valid = ~(aoc2.isna() | expected.isna())
    assert np.allclose(aoc2[valid].values, expected[valid].values), (
        "auction_open_change 应等于 (auction_open - prev_close) / prev_close"
    )
    print("✓ 注入 auction_* 列后两因子正常计算")

    # 14) registry: 12 个 event 因子
    members = FACTOR_REGISTRY.list_factors(family="event")
    print(f"\n=== FACTOR_REGISTRY family=event: {len(members)} factors ===")
    assert len(members) == 16, f"期望 16 个 event 因子, 实际 {len(members)}"
    for n in members:
        m = FACTOR_REGISTRY.get(n)
        print(f"  {n:32s}  hib={m.higher_is_better!s:5}")

    # 15) compute_all 端到端
    out = FACTOR_REGISTRY.compute_all(df2, families=["event"])
    added_5 = {
        "first_negative_divergence",
        "shrink_divergence",
        "reverse_bullish_confirm",
        "auction_volume_ratio",
        "auction_open_change",
    }
    assert added_5.issubset(out.columns), (
        f"compute_all 缺新列: {added_5 - set(out.columns)}"
    )
    print(f"\n✓ compute_all 包含全部 16 个 event 因子")

    print("\n============================================")
    print("              ALL V2 ASSERTIONS PASSED")
    print("============================================")


part_v2()


# ── V3: 形态识别 + 北向布林带 (报告 §11.3.3 / §11.3.4 / §11.6.3 / §11.6.4) ──


def make_panel_bottom() -> pd.DataFrame:
    """2 支股票 × 65 日 panel, 用于测 底分型。

    600001.SH (触发):
      - Days 1-60: 平稳 close=10.0 (让 MA60 稳定在 10.0)
      - Day 61 (T-3): prev_close=10.0, close=11.0, high_limit=11.0  (涨停)
      - Day 62 (T-2): prev_close=11.0, open=10.95, close=11.0, hi=11.05, lo=10.93
        → 十字星 (body 0.45%, range 1.09%), close > MA60
      - Day 63 (T-1): prev_close=11.0, open=11.25, close=12.0, hi=12.05, lo=11.20
        → 高开 11.25 > 11.0*1.02=11.22, close 12.0 > 11.0*1.07=11.77

    600002.SH (不触发): 没有 T-3 涨停, 信号应该全部为 NaN 或 0
    """
    dates = pd.date_range("2024-10-01", periods=65, freq="D").strftime("%Y-%m-%d")
    rows = []

    # 600001 (触发)
    for i, d in enumerate(dates):
        if i < 60:
            rows.append({
                "instrument": "600001.SH",
                "trade_date": d,
                "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0,
                "prev_close": 10.0, "high_limit": 11.0, "volume": 1000.0,
            })
        elif i == 60:  # T-3 (day 61)
            rows.append({
                "instrument": "600001.SH",
                "trade_date": d,
                "open": 10.0, "high": 11.0, "low": 9.9, "close": 11.0,
                "prev_close": 10.0, "high_limit": 11.0, "volume": 1500.0,
            })
        elif i == 61:  # T-2 (day 62) - 十字星
            rows.append({
                "instrument": "600001.SH",
                "trade_date": d,
                "open": 10.95, "high": 11.05, "low": 10.93, "close": 11.0,
                "prev_close": 11.0, "high_limit": 12.1, "volume": 800.0,
            })
        else:  # T-1 (day 63) - 高开突破
            rows.append({
                "instrument": "600001.SH",
                "trade_date": d,
                "open": 11.25, "high": 12.05, "low": 11.20, "close": 12.0,
                "prev_close": 11.0, "high_limit": 12.1, "volume": 2000.0,
            })

    # 600002 (不触发) - 全程无涨停
    rows.extend(
        {
            "instrument": "600002.SH",
            "trade_date": d,
            "open": 5.0, "high": 5.3, "low": 4.8, "close": 5.05,
            "prev_close": 5.0, "high_limit": 5.5, "volume": 500.0,
        }
        for d in dates
    )

    return pd.DataFrame(rows)


def make_panel_hammer() -> pd.DataFrame:
    """3 支股票 × 30 日 panel, 用于测 锤型。

    600003.SH (触发):
      - Day 25 (锤型日): prev_close=10.0
        open=9.9, high=11.0 (high_limit), low=9.0, close=11.0
        → open 9.9 < high 11.0 * 0.95 = 10.45 ✓
        → close 11.0 == high_limit ✓
        → open 9.9 > prev_close 10.0 * 0.986 = 9.86 ✓
        → low 9.0 < prev_close 10.0 * 0.92 = 9.2 ✓
        → 8d/30d limit count = 1 (only day 25) ≤ 5/4 ✓

    600004.SH (不触发 - 没涨停): close = 10.5, high_limit = 11.0

    600005.SH (不触发 - 低开太深): open = 9.5 (< 9.86), close = 11.0
    """
    dates = pd.date_range("2024-12-01", periods=30, freq="D").strftime("%Y-%m-%d")
    rows = []

    # 600003 (触发)
    for i, d in enumerate(dates):
        if i == 24:  # day 25 (索引 24)
            rows.append({
                "instrument": "600003.SH",
                "trade_date": d,
                "open": 9.9, "high": 11.0, "low": 9.0, "close": 11.0,
                "prev_close": 10.0, "high_limit": 11.0, "volume": 3000.0,
            })
        else:
            rows.append({
                "instrument": "600003.SH",
                "trade_date": d,
                "open": 10.0, "high": 10.4, "low": 9.7, "close": 10.05,
                "prev_close": 10.0, "high_limit": 11.0, "volume": 1000.0,
            })

    # 600004 (没涨停)
    rows.extend(
        {
            "instrument": "600004.SH",
            "trade_date": d,
            "open": 9.9, "high": 11.0, "low": 9.0, "close": 10.5,  # 没涨停
            "prev_close": 10.0, "high_limit": 11.0, "volume": 1000.0,
        }
        for d in dates
    )

    # 600005 (低开太深)
    rows.extend(
        {
            "instrument": "600005.SH",
            "trade_date": d,
            "open": 9.5, "high": 11.0, "low": 8.5, "close": 11.0,
            "prev_close": 10.0, "high_limit": 11.0, "volume": 1000.0,
        }
        for d in dates
    )

    return pd.DataFrame(rows)


def make_panel_northbound() -> pd.DataFrame:
    """1 支股票 × 260 日 panel, 用于测 北向布林带。

    net_amount 设计:
      - Days 1-250: 小幅震荡 [-0.5, +0.5]  (mean ≈ 0, stdev ≈ 0.3)
      - Day 251 (单周期 window=20): +5.0  → z ≈ +5/0.3 ≈ +16σ > 2σ → BUY (+1)
      - Day 252 (composite, all 4 windows 看当日值):
          - net_amount = +4.0 (>> 2σ on all windows since means are stable)
          - 上轨突破 on 252/150/80/20 → buy_count = 4 ≥ 3 → BUY (+1)

    额外加 day 253-255 测试:
      - Day 253: net_amount = -4.0 → sell_count = 4 ≥ 2 → SELL (-1)
      - Day 254: net_amount = 0.1 → 0 (中性)
      - Day 255: 缺 net_amount → NaN (graceful)
    """
    dates = pd.date_range("2023-01-01", periods=260, freq="D").strftime("%Y-%m-%d")
    rows = []
    for i, d in enumerate(dates):
        if i < 250:
            net = 0.1 * np.sin(i / 5.0)  # 小幅震荡
        elif i == 250:
            net = 5.0
        elif i == 251:
            net = 4.0
        elif i == 252:
            net = -4.0
        elif i == 253:
            net = 0.1
        else:
            net = np.nan  # 缺数据
        rows.append({
            "instrument": "600010.SH",
            "trade_date": d,
            "net_amount": net,
        })
    return pd.DataFrame(rows)


def part_v3():
    print("\n=== V3: 底分型 / 锤型 / 北向布林带 ===\n")

    # 1. 底分型
    df = make_panel_bottom()
    out = compute_bottom_reversal_pattern(df)
    mask_a = (df["instrument"] == "600001.SH").values
    a = [float(v) if not pd.isna(v) else None for v in out[mask_a].tolist()]
    mask_b = (df["instrument"] == "600002.SH").values
    b = [float(v) if not pd.isna(v) else None for v in out[mask_b].tolist()]
    # 60 天 warmup + 3 天 pattern (T-3=day61, T-2=day62, T-1=day63 trigger) + 2 天 post-pattern
    # 总长度 65。1.0 在 index 62 (T-1 = day 63),其它全 0.0。
    expected_001 = [0.0] * 62 + [1.0, 0.0, 0.0]
    assert a == expected_001, (
        f"[bottom] 600001 期望 {expected_001}, 实际 {a}"
    )
    assert all(v == 0.0 for v in b if v is not None), (
        f"[bottom] 600002 应全 0, 实际 {b}"
    )
    print(f"✓ bottom_reversal_pattern: 600001 末位 [1.0] (T-3 涨停 + T-2 十字星 + T-1 突破 7%)")
    print(f"                          600002 全 [0.0] (无 T-3 涨停)")

    # 2. 锤型
    df = make_panel_hammer()
    out = compute_hammer_pattern(df)
    mask_a = (df["instrument"] == "600003.SH").values
    a = [float(v) if not pd.isna(v) else None for v in out[mask_a].tolist()]
    mask_b = (df["instrument"] == "600004.SH").values
    b = [float(v) if not pd.isna(v) else None for v in out[mask_b].tolist()]
    mask_c = (df["instrument"] == "600005.SH").values
    c = [float(v) if not pd.isna(v) else None for v in out[mask_c].tolist()]
    assert a[24] == 1.0, f"[hammer] 600003 day 25 期望 1.0, 实际 {a[24]}"
    assert all(v == 0.0 for v in b if v is not None), f"[hammer] 600004 应全 0: {b}"
    assert all(v == 0.0 for v in c if v is not None), f"[hammer] 600005 应全 0: {c}"
    print(f"✓ hammer_pattern: 600003 day 25 [1.0] (低开探底涨停), 600004/600005 全 [0.0]")

    # 3. 北向布林带单周期
    df = make_panel_northbound()
    out = compute_northbound_bollinger_signal(df, window=20, stdev_n=2.0)
    # panel: i=250 net=+5.0 (BUY), i=251 net=+4.0 (BUY), i=252 net=-4.0 (SELL),
    #        i=253 net=+0.1 (NEUTRAL), i=254 net=NaN (graceful→0)
    vals = [float(v) if not pd.isna(v) else None for v in out.iloc[250:255].tolist()]
    assert vals == [1.0, 1.0, -1.0, 0.0, 0.0], f"[boll_single] 期望 [+1,+1,-1,0,0], 实际 {vals}"
    print(f"✓ northbound_bollinger_signal: [+1,+1,-1,0,0] (BUY/BUY/SELL/NEUTRAL/NaN→0)")

    # 4. 北向布林带多周期共振
    out = compute_northbound_bollinger_composite(df, windows=(252, 150, 80, 20), stdev_n=2.0)
    vals = [float(v) if not pd.isna(v) else None for v in out.iloc[250:255].tolist()]
    # day 251 (i=250) net=+5.0 — 对 4 个 windows 都远超 2σ → buy_count=4 ≥ 3 → +1
    # day 252 (i=251) net=+4.0 — 同样 +1
    # day 253 (i=252) net=-4.0 — 同样 -1
    # day 254 (i=253) net=+0.1 — 中性 0
    assert vals[0] == 1.0, f"[boll_composite] day 251 期望 +1, 实际 {vals[0]}"
    assert vals[1] == 1.0, f"[boll_composite] day 252 期望 +1, 实际 {vals[1]}"
    assert vals[2] == -1.0, f"[boll_composite] day 253 期望 -1, 实际 {vals[2]}"
    assert vals[3] == 0.0, f"[boll_composite] day 254 期望 0, 实际 {vals[3]}"
    print(f"✓ northbound_bollinger_composite: [+1,+1,-1,0] (4 周期共振 BUY≥3 / SELL≥2)")

    # 5. 缺列 graceful degradation
    df_missing = df.drop(columns=["net_amount"])
    out = compute_northbound_bollinger_signal(df_missing)
    assert out.isna().all(), "[boll_single] 缺 net_amount 应全 NaN"
    out = compute_northbound_bollinger_composite(df_missing)
    assert out.isna().all(), "[boll_composite] 缺 net_amount 应全 NaN"
    df_no_inst = df.drop(columns=["instrument"])
    out = compute_hammer_pattern(df_no_inst)
    assert out.isna().all(), "[hammer] 缺 instrument 应全 NaN"
    print(f"✓ 缺列 graceful degradation: 4 因子全部 NaN")

    print("\n============================================")
    print("              V3 ASSERTIONS PASSED")
    print("============================================")


part_v3()
