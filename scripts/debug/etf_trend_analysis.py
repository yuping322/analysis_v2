"""ETF 趋势变化分析 — 哪些在反转、改善、催化

用法:
    uv run python scripts/debug/etf_trend_analysis.py [代码1] [代码2] ...
    例: uv run python scripts/debug/etf_trend_analysis.py 159730.SZ 520830.SH
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data_cache/market_data/daily/etf_hist")


def load_one(code: str) -> pd.DataFrame:
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = raw[raw["etf_code"] == code].sort_values("date").copy()
    if df.empty:
        return pd.DataFrame()
    df = df.set_index("date")
    return df[["open", "high", "low", "close", "volume", "amount"]]


def trend_analysis(df: pd.DataFrame, code: str) -> dict:
    """分析单只ETF的完整趋势状态和变化方向"""
    c = df["close"]
    v = df["volume"]
    n = len(c)
    result = {"code": code, "n_days": n}

    if n < 10:
        return result

    # --- 价格通道 ---
    result["latest_close"] = round(c.iloc[-1], 4)
    result["high_60d"] = round(c.max(), 4) if n >= 2 else None
    result["low_60d"] = round(c.min(), 4) if n >= 2 else None

    # --- 各周期收益 ---
    for period in [1, 5, 10, 20]:
        result[f"ret_{period}d"] = (
            round(float((c.iloc[-1] / c.iloc[-period - 1] - 1) * 100), 1)
            if n > period
            else None
        )

    # --- RSI ---
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rsi_series = 100 - 100 / (1 + gain / (loss + 1e-10))
    result["rsi_14"] = round(rsi_series.iloc[-1], 1) if n >= 15 else None

    # --- MA偏离 ---
    for ma_period in [5, 10, 20]:
        if n >= ma_period:
            ma = c.rolling(ma_period).mean()
            result[f"ma{ma_period}_dev"] = round(
                float((c.iloc[-1] / ma.iloc[-1] - 1) * 100), 1
            )

    # --- 波动率 ---
    if n >= 10:
        daily_ret = c.pct_change().dropna()
        result["volatility_10d"] = round(
            float(daily_ret.tail(10).std() * np.sqrt(252) * 100), 1
        )
    if n >= 20:
        result["volatility_20d"] = round(
            float(daily_ret.tail(20).std() * np.sqrt(252) * 100), 1
        )

    # --- 成交量变化 ---
    if n >= 10:
        v_5 = v.tail(5).mean()
        v_10 = v.tail(10).mean()
        result["vol_ratio_5v10"] = round(float(v_5 / v_10), 2) if v_10 > 0 else 1.0
        v_20 = v.tail(20).mean() if n >= 20 else v_10
        result["vol_ratio_5v20"] = round(float(v_5 / v_20), 2) if v_20 > 0 else 1.0

    # --- 回撤状态 ---
    peak = c.expanding().max()
    dd = (c / peak - 1) * 100
    result["current_dd_pct"] = round(float(dd.iloc[-1]), 1)
    result["max_dd_pct"] = round(float(dd.min()), 1)
    result["days_since_peak"] = (c.index[-1] - c.idxmax()).days if c.idxmax() is not pd.NaT else 0

    # --- 🔥 趋势改善信号 ---
    improvements = []

    # 信号1: RSI从超卖区回升（RSI < 35 后反弹超过5）
    rsi_now = result.get("rsi_14")
    rsi_3d_ago = round(rsi_series.iloc[-4], 1) if n >= 18 else None
    if rsi_now is not None and rsi_3d_ago is not None:
        if rsi_now > rsi_3d_ago + 5 and rsi_now < 50:
            improvements.append(f"RSI从{rsi_3d_ago}回升至{rsi_now}，超卖反弹中")

    # 信号2: MA5上穿MA10
    if n >= 10:
        ma5 = c.rolling(5).mean()
        ma10 = c.rolling(10).mean()
        if ma5.iloc[-1] > ma10.iloc[-1] and ma5.iloc[-3] <= ma10.iloc[-3]:
            improvements.append("MA5上穿MA10，短期趋势转多")

    # 信号3: 连续2天收涨且成交量放大
    if n >= 5:
        last3 = c.tail(3)
        up_days = (last3.diff() > 0).sum()
        recent_vol_up = result.get("vol_ratio_5v10", 1.0) > 1.1
        if up_days >= 2 and recent_vol_up:
            improvements.append(f"连续{int(up_days)}天收涨+放量，短期走强")

    # 信号4: 价格站上MA5
    if n >= 5:
        ma5 = c.rolling(5).mean()
        if c.iloc[-1] > ma5.iloc[-1] and c.iloc[-3] <= ma5.iloc[-3]:
            improvements.append("价格站上MA5，短线企稳")

    # 信号5: MA20偏离改善（从远离到靠近）
    if n >= 20:
        ma20 = c.rolling(20).mean()
        dev_now = (c.iloc[-1] / ma20.iloc[-1] - 1) * 100
        dev_5ago = (c.iloc[-6] / ma20.iloc[-6] - 1) * 100 if n >= 25 else None
        if dev_5ago is not None and dev_now > dev_5ago + 5:
            improvements.append(
                f"MA20偏离从{dev_5ago:.0f}%修复至{dev_now:.0f}%，跌幅收窄"
            )

    # 信号6: MACD金叉
    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9).mean()
    if n >= 35:
        if macd.iloc[-1] > signal.iloc[-1] and macd.iloc[-3] <= signal.iloc[-3]:
            improvements.append("MACD金叉，中期趋势转多")

    result["improvements"] = improvements
    result["improvement_count"] = len(improvements)

    return result


def load_name(code: str) -> str:
    fl = Path("data_cache/market_data/meta/fund_list")
    if not fl.exists():
        return ""
    files = sorted(fl.rglob("*.parquet"))
    fund_df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    match = fund_df[fund_df["fund_code"] == code]
    return match.iloc[0].get("name", "") if not match.empty else ""


def print_detail(result: dict, name: str):
    print(f"\n{'='*70}")
    print(f"  {result['code']}  {name}")
    print(f"  数据天数: {result['n_days']}天")
    print(f"{'='*70}")

    # 价格
    print(f"\n  📊 价格:")
    print(f"    最新: {result.get('latest_close')}")
    print(f"    区间: {result.get('low_60d')} ~ {result.get('high_60d')}")

    # 收益
    print(f"  📈 收益:")
    for p in [1, 5, 10, 20]:
        r = result.get(f"ret_{p}d")
        if r is not None:
            icon = "🟢" if r > 0 else "🔴"
            print(f"    {p}日: {icon} {r:+.1f}%")

    # 技术指标
    print(f"  📐 技术指标:")
    print(f"    RSI(14): {result.get('rsi_14', 'N/A')}")
    for ma in [5, 10, 20]:
        dev = result.get(f"ma{ma}_dev")
        if dev is not None:
            icon = "🟢" if dev > 0 else "🔴"
            print(f"    MA{ma}偏离: {icon} {dev:+.1f}%")
    print(f"    波动率(20d): {result.get('volatility_20d', 'N/A')}%")
    print(f"    量比(5v20): {result.get('vol_ratio_5v20', 'N/A')}")

    # 回撤
    print(f"  📉 回撤:")
    print(f"    当前回撤: {result.get('current_dd_pct', 'N/A')}%")
    print(f"    最大回撤: {result.get('max_dd_pct', 'N/A')}%")
    print(f"    距前高: {result.get('days_since_peak', 'N/A')}天")

    # 🔥 改善信号
    imprs = result.get("improvements", [])
    print(f"  🔥 改善信号 ({result.get('improvement_count', 0)}个):")
    if imprs:
        for imp in imprs:
            print(f"    ✅ {imp}")
    else:
        print(f"    (无明显改善信号)")


def scan_all(df_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """扫描所有ETF，找改善信号最多的"""
    results = []
    for code, df in df_dict.items():
        r = trend_analysis(df, code)
        if r.get("improvement_count", 0) >= 2:
            results.append(
                {
                    "code": code,
                    "signal_count": r["improvement_count"],
                    "ret_20d": r.get("ret_20d"),
                    "rsi_14": r.get("rsi_14"),
                    "ma20_dev": r.get("ma20_dev"),
                    "vol_ratio": r.get("vol_ratio_5v20"),
                    "improvements": " | ".join(r.get("improvements", [])),
                }
            )
    scan = pd.DataFrame(results).sort_values("signal_count", ascending=False)
    return scan


def main():
    codes = sys.argv[1:] if len(sys.argv) > 1 else []

    # 加载全部数据
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    all_dfs: dict[str, pd.DataFrame] = {}
    for code in raw["etf_code"].unique():
        df = raw[raw["etf_code"] == code].sort_values("date").set_index("date")
        all_dfs[code] = df[["open", "high", "low", "close", "volume", "amount"]]

    fl = Path("data_cache/market_data/meta/fund_list")
    name_map = {}
    if fl.exists():
        fdf = pd.concat(
            [pd.read_parquet(f) for f in sorted(fl.rglob("*.parquet"))], ignore_index=True
        )
        name_map = dict(zip(fdf["fund_code"], fdf.get("name", "")))

    if codes:
        # 分析指定的ETF
        for code in codes:
            if code in all_dfs:
                r = trend_analysis(all_dfs[code], code)
                print_detail(r, name_map.get(code, ""))
            else:
                print(f"未找到 {code}")
    else:
        # 扫描全市场，找改善信号最多的
        print("扫描全部ETF，找趋势改善信号最多的...")
        scan = scan_all(all_dfs)
        print(f"\n{'='*90}")
        print(f"  趋势改善信号排行榜 (信号数>=2, 共{len(scan)}只)")
        print(f"{'='*90}")
        print(
            f"{'排名':>4} {'代码':<12} {'名称':<26} {'信号':>4} {'20d收益':>8} {'RSI':>6} {'MA20偏离':>8} {'量比':>6}"
        )
        print(f"{'='*90}")
        for i, (_, row) in enumerate(scan.head(30).iterrows(), 1):
            name = name_map.get(row["code"], "")
            r20 = f"{row['ret_20d']:+.1f}%" if row["ret_20d"] is not None else "N/A"
            rsi = f"{row['rsi_14']:.0f}" if row["rsi_14"] is not None else "N/A"
            dev = f"{row['ma20_dev']:+.1f}%" if row["ma20_dev"] is not None else "N/A"
            vr = f"{row['vol_ratio']:.2f}x" if row["vol_ratio"] is not None else "N/A"
            print(
                f"{i:>4} {row['code']:<12} {name[:24]:<26} {row['signal_count']:>4} {r20:>8} {rsi:>6} {dev:>8} {vr:>6}"
            )


if __name__ == "__main__":
    main()
