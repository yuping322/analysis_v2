"""企稳判断框架 — 真企稳 vs 死猫跳

用法:
    uv run python scripts/debug/stability_check.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data_cache/market_data/daily/etf_hist")

# 板块→代表ETF
SECTORS = {
    "证券": ["159016.SZ", "159008.SZ"],
    "电池": ["159147.SZ", "159796.SZ"],
    "机器人": ["159551.SZ", "562500.SH"],
    "半导体芯片": ["589020.SH"],
    "科创板": ["589700.SH"],
    "港股科技50": ["517950.SH"],
    "港股互联网": ["520650.SH"],
    "港股创新药": ["520970.SH", "513120.SH"],
    "消费综合": ["159220.SZ", "517550.SH"],
    "红利": ["159307.SZ", "159569.SZ"],
    "REITs": ["508028.SH", "508017.SH"],
    "医疗器械": ["159676.SZ"],
    "自由现金流": ["159276.SZ"],
    "电力": ["159611.SZ"],
    "家电": ["159730.SZ"],
    "创新药": ["159748.SZ", "560900.SH"],
    "汽车": ["159512.SZ"],
}


def analyze(code: str, c: pd.Series, h: pd.Series, l: pd.Series, v: pd.Series) -> dict:
    n = len(c)
    out = {}

    if n < 10:
        return out

    ret = c.pct_change().dropna()
    latest = c.iloc[-1]

    # 收益
    for p in [1, 3, 5, 10, 20]:
        out[f"ret_{p}d"] = (latest / c.iloc[-(p+1)] - 1) * 100 if n > p else None

    # MA
    for p in [5, 10, 20]:
        if n >= p:
            ma = c.rolling(p).mean().iloc[-1]
            out[f"ma{p}"] = ma
            out[f"ma{p}_dev"] = (latest / ma - 1) * 100

    # RSI
    if n >= 15:
        delta = c.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        out["rsi"] = (100 - 100 / (1 + gain / (loss + 1e-10))).iloc[-1]

    # RSI 趋势 (3天前 vs 现在)
    if n >= 18:
        gain3 = delta.where(delta > 0, 0).rolling(14).mean().iloc[-4]
        loss3 = (-delta.where(delta < 0, 0)).rolling(14).mean().iloc[-4]
        rsi3 = 100 - 100 / (1 + gain3 / (loss3 + 1e-10))
        out["rsi_3d_ago"] = rsi3
        out["rsi_change"] = out.get("rsi", 50) - rsi3

    # ADX + DI
    if n >= 30:
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        dp = (h.diff().clip(lower=0) > (-l.diff()).clip(lower=0)) * h.diff().clip(lower=0)
        dm = ((-l.diff()).clip(lower=0) > h.diff().clip(lower=0)) * (-l.diff()).clip(lower=0)
        di_p = 100 * dp.rolling(14).mean() / atr
        di_m = 100 * dm.rolling(14).mean() / atr
        out["di_plus"] = di_p.iloc[-1]
        out["di_minus"] = di_m.iloc[-1]
        dx = 100 * (di_p - di_m).abs() / (di_p + di_m + 1e-10)
        out["adx"] = dx.rolling(14).mean().iloc[-1]

    # MACD
    if n >= 35:
        ema12 = c.ewm(span=12).mean()
        ema26 = c.ewm(span=26).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9).mean()
        out["macd"] = macd.iloc[-1]
        out["macd_signal"] = signal.iloc[-1]
        out["macd_hist"] = (macd - signal).iloc[-1]
        out["macd_trend"] = "金叉" if macd.iloc[-1] > signal.iloc[-1] else "死叉"

    # 成交量
    if n >= 20:
        v20 = v.rolling(20).mean()
        v5 = v.rolling(5).mean()
        out["vol_ratio"] = v5.iloc[-1] / (v20.iloc[-1] + 1e-10)

    # 价格位置
    if n >= 20:
        h20 = h.rolling(20).max().iloc[-1]
        l20 = l.rolling(20).min().iloc[-1]
        out["pos"] = (latest - l20) / (h20 - l20 + 1e-10) * 100

    # 低点反弹幅度
    low_idx = c.idxmin()
    low_p = c.min()
    days_since_low = (c.index[-1] - low_idx).days
    out["low_price"] = low_p
    out["low_date"] = low_idx
    out["days_since_low"] = days_since_low
    out["bounce_pct"] = (latest / low_p - 1) * 100

    # 最近5天涨跌比
    last5 = ret.tail(5)
    out["up_days_5"] = (last5 > 0).sum()
    out["down_days_5"] = (last5 < 0).sum()

    # 最近3天 vs 之前3天 量能对比
    if n >= 6:
        v_latest3 = v.tail(3).mean()
        v_prev3 = v.iloc[-6:-3].mean()
        out["vol_trend"] = v_latest3 / (v_prev3 + 1e-10)

    return out


def stability_score(r: dict) -> tuple[float, list[str], int, list[str]]:
    """企稳评分 0-100，返回{分数, 利好, 中性, 利空}"""
    bull, bear, signals = 0, 0, []

    # 1. 价格趋势 (30分)
    ret5 = r.get("ret_5d") or 0
    ret10 = r.get("ret_10d") or 0
    if ret5 > 0 and ret10 > 0:
        bull += 30
        signals.append(f"5d/10d双正收益(+{ret5:.0f}%/+{ret10:.0f}%)")
    elif ret5 > 0:
        bull += 15
        signals.append(f"5d转正(+{ret5:.0f}%)")
    elif ret5 < -5:
        bear += 25
        signals.append(f"5d暴跌{ret5:.0f}%")
    else:
        bear += 10

    # 2. RSI (20分)
    rsi = r.get("rsi", 50)
    rsi_chg = r.get("rsi_change", 0)
    if rsi > 45 and rsi_chg > 5:
        bull += 20
        signals.append(f"RSI回升至{rsi:.0f}(+{rsi_chg:.0f})")
    elif rsi > 40:
        bull += 10
        signals.append(f"RSI回到{rsi:.0f}")
    elif rsi < 20:
        bear += 15
        signals.append(f"RSI=极端{rsi:.0f}")
    elif rsi < 30:
        bear += 10
        signals.append(f"RSI偏低{rsi:.0f}")

    # 3. DI方向 (20分)
    dp = r.get("di_plus") or 25
    dm = r.get("di_minus") or 25
    if dp > dm:
        bull += 20
        signals.append(f"+DI>{dm:.0f}>{dp:.0f}>-DI")
    elif dp > dm - 5:
        bull += 10
        signals.append(f"DI接近交叉(+DI={dp:.0f}/-DI={dm:.0f})")
    else:
        bear += 15
        signals.append(f"-DI>{dm:.0f}>>+DI={dp:.0f}")

    # 4. 均线结构 (15分)
    ma5 = r.get("ma5", 0)
    ma10 = r.get("ma10", 0)
    ma20 = r.get("ma20", 0)
    close = r.get("ma5_dev", 0)  # placeholder, not used
    latest = (r.get("ma5_dev") or 100) + 1  # fake

    if ma5 and ma10 and ma20:
        if ma5 > ma10 > ma20:
            bull += 15
            signals.append("均线多头MA5>MA10>MA20")
        elif ma5 > ma10:
            bull += 8
            signals.append("MA5上穿MA10")
        elif ma5 < ma10 and ma5 < ma20:
            bear += 10
            signals.append("均线空头排列")

    # 5. 成交量确认 (10分)
    vr = r.get("vol_ratio", 1)
    vt = r.get("vol_trend", 1)
    if vr > 1.2 and vt > 1:
        bull += 10
        signals.append(f"放量{vr:.2f}x")
    elif vr < 0.7:
        pass  # 缩量观望
    elif vr > 1:
        bull += 5
        signals.append(f"量能回升{vr:.2f}x")

    # 6. MACD (5分)
    if r.get("macd_trend") == "金叉":
        bull += 5
        signals.append("MACD金叉")

    # 7. 低点反弹确认 (加分项)
    bounce = r.get("bounce_pct") or 0
    days = r.get("days_since_low") or 999
    if bounce > 5 and days > 3:
        bull += 10
        signals.append(f"从低点反弹{bounce:.0f}%({days}天)")
    elif bounce > 3:
        bull += 5

    # 8. 超卖反弹潜力 (偏多信号)
    if rsi < 30 and bounce > 2:
        bull += 10
        signals.append("超卖区反弹启动")

    score = min(bull / (bull + bear + 1e-10) * 100, 100)

    # 判断状态
    if score >= 70:
        status = "✅ 已企稳"
    elif score >= 50:
        status = "🟡 观察中"
    elif score >= 30:
        status = "⚠️ 偏弱"
    else:
        status = "🔴 未稳"

    return score, signals, status


def main():
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    print(f"\n{'='*100}")
    print(f"  企稳判断框架 — 数据截至 {raw['date'].max()}")
    print(f"{'='*100}")
    print(f"{'板块':<14} {'评分':>6} {'状态':<10} {'20日':>8} {'5日':>6} {'RSI':>5} {'DI+/DI-':>10} {'均线':>15} {'关键信号'}")
    print(f"{'='*100}")

    for sector, codes in SECTORS.items():
        results = []
        for code in codes:
            df = raw[raw["etf_code"] == code].sort_values("date").set_index("date")
            if len(df) < 10:
                continue
            r = analyze(code, df["close"], df["high"], df["low"], df["volume"])
            results.append(r)

        if not results:
            continue

        # 板块平均
        avg = {k: np.mean([r.get(k) or 0 for r in results]) for k in ["ret_5d", "ret_10d", "ret_20d", "rsi", "rsi_change", "di_plus", "di_minus", "bounce_pct", "vol_ratio"]}

        score, signals, status = stability_score(avg)

        # 格式化
        ret20 = avg.get("ret_20d", 0)
        ret5 = avg.get("ret_5d", 0)
        rsi_v = avg.get("rsi", 50)
        dp = avg.get("di_plus", 25)
        dm = avg.get("di_minus", 25)
        di_str = f"{dp:.0f}/{dm:.0f}" if dp and dm else "N/A"

        # 均线状态
        ma_status = ""
        if len(results) > 0:
            r0 = results[0]
            if r0.get("ma5") and r0.get("ma10") and r0.get("ma20"):
                if r0["ma5"] > r0["ma10"] > r0["ma20"]:
                    ma_status = "多头排列✅"
                elif r0["ma5"] > r0["ma10"]:
                    ma_status = "MA5上穿"
                else:
                    ma_status = "空头🔴"

        # 关键信号摘要
        signal_str = signals[0] if signals else "-"
        signal_str = signal_str[:30]

        print(f"{status} {sector:<12} {score:>5.0f} {status:<10} {ret20:>+7.1f}% {ret5:>+5.1f}% {rsi_v:>4.0f} {di_str:>10} {ma_status:>15} {signal_str}")

    # 触发条件
    print(f"\n{'='*100}")
    print(f"  各板块企稳触发条件（达到即确认企稳）")
    print(f"{'='*100}")
    for sector, codes in SECTORS.items():
        results = []
        for code in codes:
            df = raw[raw["etf_code"] == code].sort_values("date").set_index("date")
            if len(df) < 10:
                continue
            r = analyze(code, df["close"], df["high"], df["low"], df["volume"])
            results.append(r)
        if not results:
            continue

        avg = {k: np.mean([r.get(k) or 0 for r in results]) for k in ["ret_5d", "rsi", "di_plus", "di_minus", "bounce_pct", "vol_ratio"]}
        score, _, status = stability_score(avg)

        triggers = []
        rsi = avg.get("rsi", 50)
        dp = avg.get("di_plus", 25)
        dm = avg.get("di_minus", 25)

        if score >= 70:
            triggers.append("✅ 已企稳，持仓即可")
        else:
            if rsi < 40:
                triggers.append(f"RSI需>40(当前{rsi:.0f})")
            if dp < dm:
                triggers.append(f"+DI需上穿-DI(当前{dp:.0f}/{dm:.0f})")
            if avg.get("ret_5d", 0) < 0:
                triggers.append(f"5日需转正(当前{avg['ret_5d']:.1f}%)")
            # 从低点反弹确认
            bounce = avg.get("bounce_pct", 0)
            if bounce < 5:
                triggers.append(f"从低点需反弹>5%(当前{bounce:.1f}%)")
            # 成交量放大
            vr = avg.get("vol_ratio", 1)
            if vr < 1.2:
                triggers.append(f"需放量>1.2x(当前{vr:.2f}x)")

        if triggers:
            print(f"  {sector:<14} {'🟢' if score >= 70 else '🟡' if score >= 50 else '🔴'} {' | '.join(triggers)}")


if __name__ == "__main__":
    main()
