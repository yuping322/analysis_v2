"""板块深度分析 + 未来情景推演

用法:
    uv run python scripts/debug/sector_deep_dive.py 证券 电池 机器人
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data_cache/market_data/daily/etf_hist")
FUND_DIR = Path("data_cache/market_data/meta/fund_list")

# 板块→典型ETF映射
SECTOR_REPS: dict[str, list[str]] = {
    "证券": ["159016.SZ", "159008.SZ", "562870.SH"],
    "电池": ["159147.SZ", "159796.SZ", "561160.SH"],
    "锂电池": ["159156.SZ", "159775.SZ", "560410.SH"],
    "机器人": ["159551.SZ", "562500.SH", "159213.SZ"],
    "半导体芯片": ["589020.SH", "562590.SH", "159516.SZ"],
    "科创板成长": ["589700.SH", "588110.SH", "588070.SH"],
    "港股": ["520650.SH", "513120.SH", "520970.SH"],
    "红利": ["159307.SZ", "159569.SZ", "159691.SZ"],
    "消费综合": ["159220.SZ", "517550.SH"],
    "REITs": ["508028.SH", "508017.SH", "508055.SH"],
    "医疗器械": ["159676.SZ", "159873.SZ"],
    "自由现金流": ["159276.SZ", "159718.SZ"],
    "汽车": ["159512.SZ", "159237.SZ"],
    "军工国防": ["159208.SZ", "563380.SH"],
    "电力": ["159560.SZ", "159611.SZ"],
    "石油天然气": ["159518.SZ", "159319.SZ"],
    "创新药": ["159748.SZ", "560900.SH"],
    "有色资源": ["159029.SZ", "159168.SZ"],
}


def load_data():
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    panels = {}
    for col in ("open", "high", "low", "close", "volume"):
        panels[col] = raw.pivot_table(index="date", columns="etf_code", values=col, aggfunc="first").sort_index()
    # 基金名称
    name_map = {}
    if FUND_DIR.exists():
        ff = sorted(FUND_DIR.rglob("*.parquet"))
        fdf = pd.concat([pd.read_parquet(f) for f in ff], ignore_index=True)
        name_map = dict(zip(fdf["fund_code"], fdf.get("name", "")))
    return panels, name_map


def compute(code: str, c: pd.Series, h: pd.Series, l: pd.Series, v: pd.Series) -> dict:
    n = len(c)
    out = {"code": code}
    if n < 15:
        return out

    ret = c.pct_change().dropna()
    latest = c.iloc[-1]

    # 收益
    for p in [1, 5, 10, 20]:
        out[f"ret_{p}d"] = round(float((latest / c.iloc[-(p+1)] - 1) * 100), 1) if n > p else None

    # MA
    for p in [5, 10, 20]:
        if n >= p:
            ma = c.rolling(p).mean().iloc[-1]
            out[f"ma{p}"] = round(float(ma), 4)
            out[f"ma{p}_dev"] = round(float((latest / ma - 1) * 100), 1)

    # RSI
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    out["rsi_14"] = round(float((100 - 100 / (1 + rs)).iloc[-1]), 1) if n >= 15 else None

    # MACD金叉死叉
    if n >= 35:
        ema12 = c.ewm(span=12).mean()
        ema26 = c.ewm(span=26).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9).mean()
        out["macd"] = round(float(macd.iloc[-1]), 4)
        out["macd_signal"] = round(float(signal.iloc[-1]), 4)
        macd_cross = "金叉" if macd.iloc[-1] > signal.iloc[-1] and macd.iloc[-3] <= signal.iloc[-3] else ("死叉" if macd.iloc[-1] < signal.iloc[-1] and macd.iloc[-3] >= signal.iloc[-3] else "无")
        out["macd_cross"] = macd_cross

    # 波动率
    if n >= 20:
        out["vol_20d"] = round(float(ret.tail(20).std() * np.sqrt(252) * 100), 1)

    # ADX
    if n >= 30:
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        dm_plus = (h.diff().clip(lower=0) > (-l.diff()).clip(lower=0)) * h.diff().clip(lower=0)
        dm_minus = ((-l.diff()).clip(lower=0) > h.diff().clip(lower=0)) * (-l.diff()).clip(lower=0)
        di_plus = 100 * dm_plus.rolling(14).mean() / atr
        di_minus = 100 * dm_minus.rolling(14).mean() / atr
        dx = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus + 1e-10)
        out["adx"] = round(float(dx.rolling(14).mean().iloc[-1]), 1)
        # +DI vs -DI 方向
        dp = round(float(di_plus.iloc[-1]), 1)
        dm = round(float(di_minus.iloc[-1]), 1)
        out["di_plus"] = dp
        out["di_minus"] = dm
        out["di_cross"] = "+DI上穿" if dp > dm else "-DI上穿"

    # 成交量
    if n >= 20:
        v20 = v.rolling(20).mean()
        v5 = v.rolling(5).mean()
        out["vol_ratio"] = round(float(v5.iloc[-1] / (v20.iloc[-1] + 1e-10)), 2)

    # 价格位置 (当前在20日区间的位置)
    if n >= 20:
        h20 = h.rolling(20).max().iloc[-1]
        l20 = l.rolling(20).min().iloc[-1]
        out["price_pos"] = round(float((latest - l20) / (h20 - l20 + 1e-10) * 100), 1)

    # 连续涨跌和max drawdown
    up_down = c.diff().dropna()
    cu = cd = 0
    for val in up_down.tail(10).iloc[::-1]:
        if val > 0: cu += 1; cd = 0
        elif val < 0: cd += 1; cu = 0
        else: break
    out["consec_up"] = cu
    out["consec_down"] = cd
    if n >= 20:
        sub = c.iloc[-20:]
        out["max_dd"] = round(float((sub / sub.expanding().max() - 1).min() * 100), 1)

    return out


def scenario(r: dict) -> list[str]:
    """基于技术指标推演情景"""
    scenarios = []
    rsi = r.get("rsi_14") or 50
    adx = r.get("adx") or 20
    dp = r.get("di_plus") or 25
    dm = r.get("di_minus") or 25
    pos = r.get("price_pos") or 50
    vol = r.get("vol_ratio") or 1
    ret20 = r.get("ret_20d") or 0
    macd_cross = r.get("macd_cross", "")

    # 判断市场状态
    trending = adx > 30
    strong_trend = adx > 45

    if strong_trend:
        if dm > dp:
            scenarios.append(f"⚠️ 极强下跌趋势(ADX={adx})，空头主导，不宜抄底等待+DI上穿")
        else:
            scenarios.append(f"🔥 极强上涨趋势(ADX={adx})，多头主导，持有但设止盈")
    elif trending:
        if dp > dm:
            scenarios.append(f"📈 上升趋势(ADX={adx}，+DI={dp}>{dm}={dm})，回调可加仓")
        else:
            scenarios.append(f"📉 下降趋势(ADX={adx}，-DI={dm}>{dp}={dp})，反弹减仓")
    else:
        scenarios.append(f"➡️ 震荡行情(ADX={adx}<30)，趋势不明，观望或做波段")

    # 超买超卖
    if rsi < 20:
        scenarios.append(f"💥 极端超卖(RSI={rsi})，历史上类似位置反弹概率>70%，可分批建仓")
    elif rsi < 30:
        scenarios.append(f"🔵 超卖区(RSI={rsi})，接近底部，关注放量止跌信号")
    elif rsi > 80:
        scenarios.append(f"🔴 超买区(RSI={rsi})，过热，注意回调风险")
    elif rsi > 70:
        scenarios.append(f"🟡 偏高(RSI={rsi})，趋势完好但不宜追高")

    # 位置判断
    if pos < 20:
        scenarios.append(f"📊 处于20日区间底部({pos}%)，支撑位附近")
    elif pos > 80:
        scenarios.append(f"📊 处于20日区间顶部({pos}%)，压力位附近")

    # 量价配合
    if vol > 1.3:
        if ret20 > 0:
            scenarios.append(f"📢 放量{vol}x上涨，资金入场积极，趋势有望延续")
        else:
            scenarios.append(f"📢 放量{vol}x下跌，有抄底资金承接，可能止跌")
    elif vol < 0.7:
        scenarios.append(f"🔇 缩量{vol}x，市场观望，突破需放量确认")

    # MACD
    if macd_cross == "金叉":
        scenarios.append("💎 MACD金叉，中期趋势转多，确认信号")
    elif macd_cross == "死叉":
        scenarios.append("⚠️ MACD死叉，中期转空，注意风险")

    return scenarios


def print_sector(sector: str, panels: dict, names: dict):
    codes = SECTOR_REPS.get(sector, [])
    if not codes:
        print(f"\n❌ 未找到 {sector} 的代表ETF")
        return

    c_panel = panels["close"]
    h_panel = panels["high"]
    l_panel = panels["low"]
    v_panel = panels["volume"]

    print(f"\n{'='*80}")
    print(f"  {sector} — 深度分析")
    print(f"{'='*80}")

    results = []
    for code in codes:
        if code not in c_panel.columns:
            continue
        ci = c_panel[code].dropna()
        hi = h_panel[code].dropna() if code in h_panel else ci
        li = l_panel[code].dropna() if code in l_panel else ci
        vi = v_panel[code].dropna() if code in v_panel else pd.Series(dtype=float)
        if len(ci) < 15:
            continue
        r = compute(code, ci, hi, li, vi)
        r["name"] = names.get(code, "")[:30]
        results.append(r)

    if not results:
        print("  无有效数据")
        return

    # 显示综合指标
    print(f"\n  {'代表ETF':<10} {'名称':<30} {'20d':>7} {'5d':>7} {'RSI':>5} {'ADX':>5} {'DI+':>5} {'DI-':>5} {'位置%':>6} {'波动':>5} {'量比':>5} {'回撤':>6}")
    print(f"  {'-'*95}")
    for r in results:
        print(f"  {r['code']:<10} {r['name']:<30} {r.get('ret_20d','N/A'):>6}% {r.get('ret_5d','N/A'):>6}% {r.get('rsi_14','N/A'):>4} {r.get('adx','N/A'):>4} {r.get('di_plus','N/A'):>4} {r.get('di_minus','N/A'):>4} {r.get('price_pos','N/A'):>5}% {r.get('vol_20d','N/A'):>4}% {r.get('vol_ratio','N/A'):>4}x {r.get('max_dd','N/A'):>5}%")

    # 平均指标推断
    avg_r = {k: np.mean([r.get(k) or 0 for r in results if r.get(k) is not None]) for k in ["ret_20d", "ret_5d", "rsi_14", "adx", "di_plus", "di_minus", "price_pos", "vol_20d", "vol_ratio", "max_dd"]}

    print(f"\n  📊 板块平均指标:")
    print(f"     20日收益: {avg_r.get('ret_20d',0):+.1f}%  |  5日收益: {avg_r.get('ret_5d',0):+.1f}%")
    print(f"     RSI(14): {avg_r.get('rsi_14',0):.0f}  |  ADX: {avg_r.get('adx',0):.0f} (DI+={avg_r.get('di_plus',0):.0f} DI-={avg_r.get('di_minus',0):.0f})")
    print(f"     价格位置: {avg_r.get('price_pos',0):.0f}%  |  波动率: {avg_r.get('vol_20d',0):.0f}%  |  量比: {avg_r.get('vol_ratio',0):.2f}x")

    # MACD状态
    macds = [r.get("macd_cross", "") for r in results if r.get("macd_cross")]
    if macds:
        from collections import Counter
        mc = Counter(macds)
        print(f"     MACD状态: 金叉{mc.get('金叉',0)}只 死叉{mc.get('死叉',0)}只 无信号{mc.get('无',0)}只")

    # 未来情景推演
    print(f"\n  🔮 未来情景推演 (基于技术指标):")
    scens = scenario(avg_r)
    for s in scens:
        print(f"    {s}")

    # 多空概率
    rsi_v = avg_r.get("rsi_14", 50)
    dp_v = avg_r.get("di_plus", 25)
    dm_v = avg_r.get("di_minus", 25)
    adx_v = avg_r.get("adx", 20)
    pos_v = avg_r.get("price_pos", 50)

    bull_prob = 0
    bear_prob = 0
    # RSI为基础
    if rsi_v > 50: bull_prob += 25
    else: bear_prob += 25
    if rsi_v > 70: bull_prob += 10  # 趋势中
    if rsi_v < 30: bear_prob += 10
    if rsi_v < 20: bear_prob += 15  # 极端
    # DI方向
    if dp_v > dm_v: bull_prob += 25
    else: bear_prob += 25
    # ADX趋势强度
    if adx_v > 40: 
        if dp_v > dm_v: bull_prob += 10
        else: bear_prob += 10
    # 位置
    if pos_v < 30: bull_prob += 10  # 低位有支撑
    if pos_v > 70: bear_prob += 10  # 高位有压力
    # 量比
    vr = avg_r.get("vol_ratio", 1)
    if vr > 1.2:
        if dp_v > dm_v: bull_prob += 10
        else: bear_prob += 10

    total = bull_prob + bear_prob
    if total > 0:
        bull_pct = bull_prob / total * 100
        bear_pct = bear_prob / total * 100
        neutral_pct = max(0, 100 - bull_pct - bear_pct)
        bar_b = "🟢" * int(bull_pct / 5)
        bar_n = "⚪" * int(neutral_pct / 5)
        bar_r = "🔴" * int(bear_pct / 5)
        print(f"\n  📊 多空概率:")
        print(f"    看多 {bull_pct:.0f}%  {bar_b}")
        print(f"    中性 {neutral_pct:.0f}%  {bar_n}")
        print(f"    看空 {bear_pct:.0f}%  {bar_r}")


def main():
    panels, names = load_data()

    sectors = sys.argv[1:] if len(sys.argv) > 1 else list(SECTOR_REPS.keys())

    for sector in sectors:
        if sector in SECTOR_REPS:
            print_sector(sector, panels, names)
        else:
            # 尝试模糊匹配
            matched = [s for s in SECTOR_REPS if sector in s]
            if matched:
                for m in matched:
                    print_sector(m, panels, names)
            else:
                print(f"\n未知板块: {sector}，可选: {', '.join(SECTOR_REPS.keys())}")


if __name__ == "__main__":
    main()
