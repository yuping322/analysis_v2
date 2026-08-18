"""
2026-06-22 信号检测分析
最新可用数据日期: 2026-06-22 (目标日期 2026-06-29 数据尚未更新)
"""

import sys

sys.path.insert(0, ".")

from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.indicators import (
    boll,
    cross_down,
    cross_up,
    ma,
    macd,
    rsi,
)

TARGET_DATE = "2026-06-22"
LOOKBACK = 500

idx_dir = Path("data_cache/market_data/daily/index_daily")
dates = sorted([d.name.replace("date=", "") for d in idx_dir.glob("date=*")])
print(f"Available dates: {len(dates)}, last 10: {dates[-10:]}")
print(f"Target date in data: {TARGET_DATE in dates}")

major_indices = {
    "000001.SH": "上证指数",
    "000300.SH": "沪深300",
    "000016.SH": "上证50",
    "000905.SH": "中证500",
    "000852.SH": "中证1000",
    "000688.SH": "科创50",
    "399006.SZ": "创业板指",
}

all_data = []
for d in dates[-LOOKBACK:]:
    f = list(idx_dir.glob(f"date={d}/*.parquet"))
    if f:
        day_df = pd.read_parquet(f[0])
        day_df["date"] = d
        all_data.append(day_df)

full_df = pd.concat(all_data, ignore_index=True)
full_df["symbol"] = full_df["index_code"]
print(f"Full data shape: {full_df.shape}")
print(f"Symbols: {sorted(full_df['symbol'].unique())}")


def detect_signals(symbol, name, df):
    sub = df[df["symbol"] == symbol].sort_values("date").reset_index(drop=True)
    if len(sub) < 60:
        return None

    c = sub["close"].values.astype(float)
    h = sub["high"].values.astype(float)
    l = sub["low"].values.astype(float)
    v = sub["volume"].values.astype(float)
    dates = sub["date"].values
    close_s = sub["close"]
    high_s = sub["high"]
    low_s = sub["low"]
    vol_s = sub["volume"]

    signals = {}
    last = -1

    # ── 均线信号 ──
    ma5 = ma(close_s, 5)
    ma10 = ma(close_s, 10)
    ma20 = ma(close_s, 20)
    ma60 = ma(close_s, 60)

    signals["ma5_10_cross"] = ""
    if cross_up(ma5, ma10).iloc[last]:
        signals["ma5_10_cross"] = "金叉"
    elif cross_down(ma5, ma10).iloc[last]:
        signals["ma5_10_cross"] = "死叉"

    signals["ma10_20_cross"] = ""
    if cross_up(ma10, ma20).iloc[last]:
        signals["ma10_20_cross"] = "金叉"
    elif cross_down(ma10, ma20).iloc[last]:
        signals["ma10_20_cross"] = "死叉"

    signals["ma20_60_cross"] = ""
    if cross_up(ma20, ma60).iloc[last]:
        signals["ma20_60_cross"] = "金叉"
    elif cross_down(ma20, ma60).iloc[last]:
        signals["ma20_60_cross"] = "死叉"

    # 均线排列
    ma5_v = ma5.iloc[last] if not pd.isna(ma5.iloc[last]) else 0
    ma10_v = ma10.iloc[last] if not pd.isna(ma10.iloc[last]) else 0
    ma20_v = ma20.iloc[last] if not pd.isna(ma20.iloc[last]) else 0
    ma60_v = ma60.iloc[last] if not pd.isna(ma60.iloc[last]) else 0

    if ma5_v > ma10_v > ma20_v > ma60_v:
        signals["ma_arrangement"] = "多头排列"
    elif ma5_v < ma10_v < ma20_v < ma60_v:
        signals["ma_arrangement"] = "空头排列"
    else:
        signals["ma_arrangement"] = "交叉/盘整"

    # ── MACD信号 ──
    dif, dea, hist = macd(close_s)
    signals["macd_cross"] = ""
    if not pd.isna(dif.iloc[last]) and not pd.isna(dea.iloc[last]):
        if cross_up(dif, dea).iloc[last]:
            signals["macd_cross"] = "金叉"
        elif cross_down(dif, dea).iloc[last]:
            signals["macd_cross"] = "死叉"
        elif dif.iloc[last] > dea.iloc[last]:
            signals["macd_cross"] = "DIF>DEA(多头)"
        else:
            signals["macd_cross"] = "DIF<DEA(空头)"

    signals["macd_hist"] = ""
    hv = hist.iloc[last] if not pd.isna(hist.iloc[last]) else 0
    if hv > 0:
        signals["macd_hist"] = f"红柱({hv:.2f})"
    else:
        signals["macd_hist"] = f"绿柱({hv:.2f})"

    # MACD柱线背离检测
    macd_div = ""
    price_high_idx = close_s.rolling(5, min_periods=5).apply(
        lambda x: (
            x.iloc[-1] if x.iloc[-1] == x.max() and x.iloc[-1] > x.iloc[-2] else np.nan
        )
    )
    price_low_idx = close_s.rolling(5, min_periods=5).apply(
        lambda x: (
            x.iloc[-1] if x.iloc[-1] == x.min() and x.iloc[-1] < x.iloc[-2] else np.nan
        )
    )

    hist_vals = hist.dropna()
    close_vals = close_s.dropna()
    common = close_vals.align(hist_vals, join="inner")

    # 找最近的两个高点
    from analysis_v2.signals.divergence import _find_local_extrema

    p_high, p_low = _find_local_extrema(common[0], window=5)
    _hist_high, _hist_low = _find_local_extrema(common[1], window=5)

    high_idx = p_high[p_high].index
    if len(high_idx) >= 2:
        if (
            common[0].loc[high_idx[-1]] > common[0].loc[high_idx[-2]]
            and common[1].loc[high_idx[-1]] < common[1].loc[high_idx[-2]]
        ):
            macd_div = "顶背离"

    low_idx = p_low[p_low].index
    if len(low_idx) >= 2:
        if (
            common[0].loc[low_idx[-1]] < common[0].loc[low_idx[-2]]
            and common[1].loc[low_idx[-1]] > common[1].loc[low_idx[-2]]
        ):
            macd_div = "底背离" if macd_div == "" else macd_div + " + 底背离"
    signals["macd_divergence"] = macd_div or "无"

    # ── RSI信号 ──
    rsi_val = rsi(close_s, 14)
    rsi_last = rsi_val.iloc[last]
    if pd.isna(rsi_last):
        rsi_str = "N/A"
    elif rsi_last >= 70:
        rsi_str = f"{rsi_last:.1f}(超买)"
    elif rsi_last <= 30:
        rsi_str = f"{rsi_last:.1f}(超卖)"
    else:
        rsi_str = f"{rsi_last:.1f}(正常)"
    signals["rsi_14"] = rsi_str

    # RSI背离
    rsi_div = ""
    _rsi_high, _rsi_low = _find_local_extrema(rsi_val.dropna(), window=5)
    r_high_idx = p_high[p_high].index.intersection(rsi_val.dropna().index)
    r_low_idx = p_low[p_low].index.intersection(rsi_val.dropna().index)

    if len(r_high_idx) >= 2:
        if (
            close_s.loc[r_high_idx[-1]] > close_s.loc[r_high_idx[-2]]
            and rsi_val.loc[r_high_idx[-1]] < rsi_val.loc[r_high_idx[-2]]
        ):
            rsi_div = "顶背离"

    if len(r_low_idx) >= 2:
        if (
            close_s.loc[r_low_idx[-1]] < close_s.loc[r_low_idx[-2]]
            and rsi_val.loc[r_low_idx[-1]] > rsi_val.loc[r_low_idx[-2]]
        ):
            rsi_div = "底背离" if rsi_div == "" else rsi_div + " + 底背离"
    signals["rsi_divergence"] = rsi_div or "无"

    # ── 布林带信号 ──
    upper, mid, lower = boll(close_s, 20, 2)
    c_last = c[last]
    u_last = upper.iloc[last]
    l_last = lower.iloc[last]

    if c_last > u_last:
        bb_signal = "突破上轨"
    elif c_last < l_last:
        bb_signal = "跌破下轨"
    else:
        band_pos = (
            (c_last - l_last) / (u_last - l_last) * 100 if u_last != l_last else 50
        )
        bb_signal = f"轨道内({band_pos:.0f}%)"
    signals["bollinger"] = bb_signal

    # 带宽
    bwidth = boll(close_s, 20, 2)[1]  # reuse
    bw = (upper - lower) / mid * 100
    bw_now = bw.iloc[last]
    bw_20 = bw.rolling(20).mean().iloc[last]
    if not pd.isna(bw_now) and not pd.isna(bw_20):
        if bw_now > bw_20 * 1.3:
            signals["bollinger_width"] = f"扩张({bw_now:.1f}%)"
        elif bw_now < bw_20 * 0.7:
            signals["bollinger_width"] = f"收缩({bw_now:.1f}%)"
        else:
            signals["bollinger_width"] = f"正常({bw_now:.1f}%)"

    # ── 成交量信号 ──
    vol_ma5 = vol_s.rolling(5).mean()
    vol_ma20 = vol_s.rolling(20).mean()
    vr = vol_s.iloc[last] / vol_ma20.iloc[last] if vol_ma20.iloc[last] > 0 else 1
    prev_vr = vol_s.iloc[-2] / vol_ma20.iloc[-2] if len(vol_ma20) > 1 else 1

    if vr > 2:
        vol_signal = f"放量突破(vr={vr:.1f})"
    elif vr < 0.5:
        vol_signal = f"缩量调整(vr={vr:.1f})"
    elif vr > 1.5:
        vol_signal = f"量能放大(vr={vr:.1f})"
    else:
        vol_signal = f"量能正常(vr={vr:.1f})"
    signals["volume"] = vol_signal

    # 价格涨跌
    pct = (c[last] / c[last - 1] - 1) * 100 if last > 0 else 0

    return {
        "symbol": symbol,
        "name": name,
        "close": c[last],
        "pct_chg": round(pct, 2),
        "ma5_10": signals.get("ma5_10_cross", ""),
        "ma10_20": signals.get("ma10_20_cross", ""),
        "ma20_60": signals.get("ma20_60_cross", ""),
        "ma_arr": signals.get("ma_arrangement", ""),
        "macd": signals.get("macd_cross", ""),
        "macd_hist": signals.get("macd_hist", ""),
        "macd_div": signals.get("macd_divergence", ""),
        "rsi": signals.get("rsi_14", ""),
        "rsi_div": signals.get("rsi_divergence", ""),
        "boll": signals.get("bollinger", ""),
        "boll_w": signals.get("bollinger_width", ""),
        "volume": signals.get("volume", ""),
    }


results = []
for sym, name in major_indices.items():
    r = detect_signals(sym, name, full_df)
    if r:
        results.append(r)

df_results = pd.DataFrame(results)
print("\n=== 信号检测汇总 ===")
for _, row in df_results.iterrows():
    print(f"\n{'=' * 60}")
    print(
        f"{row['name']}({row['symbol']})  收盘:{row['close']:.2f}  涨幅:{row['pct_chg']:+.2f}%"
    )
    print(f"{'=' * 60}")
    print(
        f"  均线: MA5/10={row['ma5_10']}  MA10/20={row['ma10_20']}  MA20/60={row['ma20_60']}  排列:{row['ma_arr']}"
    )
    print(f"  MACD: {row['macd']} {row['macd_hist']}  背离:{row['macd_div']}")
    print(f"  RSI(14): {row['rsi']}  背离:{row['rsi_div']}")
    print(f"  布林带: {row['boll']}  带宽:{row['boll_w']}")
    print(f"  成交量: {row['volume']}")


# ── 综合评分 ──
def score_signal(row):
    score = 0
    details = []

    # 均线金叉/死叉
    if "金叉" in str(row["ma5_10"]):
        score += 1
        details.append("MA5/10金叉+1")
    elif "死叉" in str(row["ma5_10"]):
        score -= 1
        details.append("MA5/10死叉-1")
    if "金叉" in str(row["ma10_20"]):
        score += 1
        details.append("MA10/20金叉+1")
    elif "死叉" in str(row["ma10_20"]):
        score -= 1
        details.append("MA10/20死叉-1")
    if "金叉" in str(row["ma20_60"]):
        score += 2
        details.append("MA20/60金叉+2")
    elif "死叉" in str(row["ma20_60"]):
        score -= 2
        details.append("MA20/60死叉-2")

    # 均线排列
    if "多头" in str(row["ma_arr"]):
        score += 2
        details.append("多头排列+2")
    elif "空头" in str(row["ma_arr"]):
        score -= 2
        details.append("空头排列-2")

    # MACD
    if "金叉" in str(row["macd"]):
        score += 1
        details.append("MACD金叉+1")
    elif "死叉" in str(row["macd"]):
        score -= 1
        details.append("MACD死叉-1")
    if "多头" in str(row["macd"]):
        score += 1
        details.append("MACD多头+1")
    elif "空头" in str(row["macd"]):
        score -= 1
        details.append("MACD空头-1")

    if "红柱" in str(row["macd_hist"]):
        score += 1
        details.append("MACD红柱+1")
    else:
        score -= 1
        details.append("MACD绿柱-1")

    # 背离
    if "顶背离" in str(row["macd_div"]):
        score -= 2
        details.append("MACD顶背离-2")
    if "底背离" in str(row["macd_div"]):
        score += 2
        details.append("MACD底背离+2")
    if "顶背离" in str(row["rsi_div"]):
        score -= 2
        details.append("RSI顶背离-2")
    if "底背离" in str(row["rsi_div"]):
        score += 2
        details.append("RSI底背离+2")

    # RSI
    if "超买" in str(row["rsi"]):
        score -= 1
        details.append("RSI超买-1")
    elif "超卖" in str(row["rsi"]):
        score += 1
        details.append("RSI超卖+1")

    # 布林带
    if "突破上轨" in str(row["boll"]):
        score += 1
        details.append("突破上轨+1")
    elif "跌破下轨" in str(row["boll"]):
        score -= 1
        details.append("跌破下轨-1")

    if "扩张" in str(row["boll_w"]):
        score += 0.5
        details.append("带宽扩张+0.5")
    elif "收缩" in str(row["boll_w"]):
        score -= 0.5
        details.append("带宽收缩-0.5")

    # 成交量
    if "放量突破" in str(row["volume"]):
        if row["pct_chg"] > 0:
            score += 1
            details.append("放量上涨+1")
        else:
            score -= 1
            details.append("放量下跌-1")
    elif "量能放大" in str(row["volume"]) and row["pct_chg"] > 0:
        score += 0.5
        details.append("量能放大+0.5")
    elif "缩量" in str(row["volume"]):
        score += 0.5
        details.append("缩量调整+0.5")

    if score >= 3:
        conclusion = "看多"
    elif score <= -3:
        conclusion = "看空"
    elif score >= 1:
        conclusion = "偏多"
    elif score <= -1:
        conclusion = "偏空"
    else:
        conclusion = "中性"

    return score, conclusion, "; ".join(details)


print("\n\n" + "=" * 70)
print("              2026-06-22 信号检测分析报告")
print("=" * 70)

rows_list = []
for _, row in df_results.iterrows():
    s, c, d = score_signal(row)
    rows_list.append(
        {
            "指数": f"{row['name']}({row['symbol']})",
            "收盘": f"{row['close']:.2f}",
            "涨跌幅": f"{row['pct_chg']:+.2f}%",
            "均线": f"MA5/10:{row['ma5_10']} MA10/20:{row['ma10_20']} MA20/60:{row['ma20_60']}",
            "MACD": f"{row['macd']} {row['macd_hist']}",
            "RSI": row["rsi"],
            "布林带": row["boll"],
            "成交量": row["volume"],
            "评分": s,
            "结论": c,
            "详情": d,
        }
    )

report_df = pd.DataFrame(rows_list)
print("\n\n## 1. 各指数信号汇总表")
print(report_df[["指数", "收盘", "涨跌幅", "评分", "结论"]].to_string(index=False))

print("\n\n## 2. 金叉/死叉信号清单")
for _, row in df_results.iterrows():
    crosses = []
    if row["ma5_10"]:
        crosses.append(f"MA5/10:{row['ma5_10']}")
    if row["ma10_20"]:
        crosses.append(f"MA10/20:{row['ma10_20']}")
    if row["ma20_60"]:
        crosses.append(f"MA20/60:{row['ma20_60']}")
    if row["macd"] and "叉" in str(row["macd"]):
        crosses.append(f"MACD:{row['macd']}")
    print(f"  {row['name']}: {' | '.join(crosses) if crosses else '无'}")

print("\n\n## 3. 背离信号")
for _, row in df_results.iterrows():
    divs = []
    if row["macd_div"] != "无":
        divs.append(f"MACD:{row['macd_div']}")
    if row["rsi_div"] != "无":
        divs.append(f"RSI:{row['rsi_div']}")
    print(f"  {row['name']}: {' | '.join(divs) if divs else '无'}")

print("\n\n## 4. 综合信号评分")
for _, r in report_df.iterrows():
    print(f"  {r['指数']:30s}  评分:{r['评分']:+3.1f}  结论:{r['结论']}")

print("\n\n## 5. 交易建议")
bullish = [r["指数"] for _, r in report_df.iterrows() if r["结论"] in ("看多", "偏多")]
bearish = [r["指数"] for _, r in report_df.iterrows() if r["结论"] in ("看空", "偏空")]
neutral = [r["指数"] for _, r in report_df.iterrows() if r["结论"] == "中性"]

print(f"  看多/偏多: {len(bullish)} 个 — {', '.join(bullish) if bullish else '无'}")
print(f"  中性: {len(neutral)} 个 — {', '.join(neutral) if neutral else '无'}")
print(f"  看空/偏空: {len(bearish)} 个 — {', '.join(bearish) if bearish else '无'}")
print()

bull_count = len([r for _, r in report_df.iterrows() if r["结论"] in ("看多", "偏多")])
bear_count = len([r for _, r in report_df.iterrows() if r["结论"] in ("看空", "偏空")])

if bull_count > bear_count:
    print("  >>> 整体市场偏多: 多数指数信号积极，可适当增加仓位。")
elif bear_count > bull_count:
    print("  >>> 整体市场偏空: 多数指数信号消极，建议控制仓位、谨慎操作。")
else:
    print("  >>> 整体市场中性: 多空信号均衡，建议观望或精选个股。")

# 保存到 output
from pathlib import Path as P

output = P("output")
output.mkdir(exist_ok=True)

with open(output / "signal_detection_20260629.md", "w") as f:
    f.write("# 2026-06-29 信号检测分析报告\n\n")
    f.write("> 注：最新可用数据截至 2026-06-22（2026-06-29 数据尚未同步）\n\n")
    f.write("## 1. 各指数信号汇总表\n\n")
    f.write(
        report_df[["指数", "收盘", "涨跌幅", "评分", "结论"]].to_string(index=False)
        + "\n\n"
    )

    f.write("## 2. 金叉/死叉信号清单\n\n")
    for _, row in df_results.iterrows():
        crosses = []
        if row["ma5_10"]:
            crosses.append(f"MA5/10:{row['ma5_10']}")
        if row["ma10_20"]:
            crosses.append(f"MA10/20:{row['ma10_20']}")
        if row["ma20_60"]:
            crosses.append(f"MA20/60:{row['ma20_60']}")
        if row["macd"] and "叉" in str(row["macd"]):
            crosses.append(f"MACD:{row['macd']}")
        f.write(f"- {row['name']}: {' | '.join(crosses) if crosses else '无'}\n")

    f.write("\n## 3. 背离信号\n\n")
    for _, row in df_results.iterrows():
        divs = []
        if row["macd_div"] != "无":
            divs.append(f"MACD:{row['macd_div']}")
        if row["rsi_div"] != "无":
            divs.append(f"RSI:{row['rsi_div']}")
        f.write(f"- {row['name']}: {' | '.join(divs) if divs else '无'}\n")

    f.write("\n## 4. 综合信号评分\n\n")
    f.write("| 指数 | 评分 | 结论 | 详细 |\n")
    f.write("|------|------|------|------|\n")
    for _, r in report_df.iterrows():
        f.write(f"| {r['指数']} | {r['评分']:+3.1f} | {r['结论']} | {r['详情']} |\n")

    f.write("\n## 5. 交易建议\n\n")
    f.write(
        f"- 看多/偏多: {len(bullish)} 个 — {', '.join(bullish) if bullish else '无'}\n"
    )
    f.write(f"- 中性: {len(neutral)} 个 — {', '.join(neutral) if neutral else '无'}\n")
    f.write(
        f"- 看空/偏空: {len(bearish)} 个 — {', '.join(bearish) if bearish else '无'}\n\n"
    )

    if bull_count > bear_count:
        f.write("**整体判断：偏多** — 多数指数信号积极，可适当增加仓位。\n")
    elif bear_count > bull_count:
        f.write("**整体判断：偏空** — 多数指数信号消极，建议控制仓位、谨慎操作。\n")
    else:
        f.write("**整体判断：中性** — 多空信号均衡，建议观望或精选个股。\n")

print("\n报告已保存到 output/signal_detection_20260629.md")
