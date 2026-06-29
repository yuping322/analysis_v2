"""ETF 多策略选股 — 动量追击 / 超跌反弹 / 稳健底仓

用法:
    uv run python scripts/debug/etf_picks.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data_cache/market_data/daily/etf_hist")
TOP_N = 15


def load():
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    panels = {}
    for col in ("open", "high", "low", "close", "volume"):
        panels[col] = raw.pivot_table(
            index="date", columns="etf_code", values=col, aggfunc="first"
        ).sort_index()
    return raw, panels


def load_names() -> dict[str, tuple[str, str]]:
    fl = Path("data_cache/market_data/meta/fund_list")
    if not fl.exists():
        return {}
    files = sorted(fl.rglob("*.parquet"))
    fund_df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return {
        r["fund_code"]: (r.get("name", ""), r.get("fund_type", ""))
        for _, r in fund_df.iterrows() if r.get("fund_code")
    }


def get_classifier() -> dict:
    """根据基金代码前缀判断板块"""
    return {
        "513": "美股",
        "1595": "美股",
        "588": "科创板",
        "589": "科创板",
        "159": "深市ETF",
        "51": "沪市ETF",
        "56": "沪市ETF",
        "58": "沪市ETF",
    }


def classify(code: str) -> str:
    for prefix, label in get_classifier().items():
        if code.startswith(prefix):
            return label
    return "其他"


def compute_all(c: pd.Series, h: pd.Series, l: pd.Series, v: pd.Series, code: str) -> dict:
    """计算完整的技术指标"""
    result = {"code": code}
    n = len(c)

    # --- 基础 ---
    ret1 = c.pct_change().iloc[-1] if n >= 2 else None
    ret5 = c.pct_change(5).iloc[-1] if n >= 6 else None
    ret10 = c.pct_change(10).iloc[-1] if n >= 11 else None
    ret20 = c.pct_change(20).iloc[-1] if n >= 21 else None

    result.update({"ret1d": ret1, "ret5d": ret5, "ret10d": ret10, "ret20d": ret20})

    # --- RSI ---
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rsi = (100 - 100 / (1 + gain / (loss + 1e-10))).iloc[-1] if n >= 15 else None
    result["rsi_14"] = rsi

    # --- MA 偏离 ---
    if n >= 20:
        ma20 = c.rolling(20).mean().iloc[-1]
        result["ma20_dev"] = (c.iloc[-1] / ma20 - 1) * 100
    else:
        result["ma20_dev"] = None
    if n >= 60:
        ma60 = c.rolling(60).mean().iloc[-1]
        result["ma60_dev"] = (c.iloc[-1] / ma60 - 1) * 100
    else:
        result["ma60_dev"] = None

    # --- 波动率 ---
    if n >= 20:
        vol = c.pct_change().dropna().rolling(20).std().iloc[-1] * np.sqrt(252)
    else:
        vol = None
    result["ann_vol"] = vol

    # --- 成交量 ---
    if n >= 20:
        v20 = v.rolling(20).mean().iloc[-1]
        v5 = v.rolling(5).mean().iloc[-1]
        result["vol_ratio"] = v5 / v20 if v20 > 0 else 1.0
    else:
        result["vol_ratio"] = None

    # --- 最大回撤(60d) ---
    if n >= 60:
        peak = c.iloc[-60:].expanding().max()
        dd = (c.iloc[-60:] / peak - 1).min()
    elif n >= 20:
        peak = c.iloc[-20:].expanding().max()
        dd = (c.iloc[-20:] / peak - 1).min()
    else:
        dd = None
    result["max_dd_60d"] = dd

    return result


# ==== 四种策略打分 ====

def score_momentum(r: dict) -> tuple[float, str]:
    """策略1: 动量追击 — 强者恒强"""
    s = 0.0
    parts = []
    if r.get("ret20d") is not None:
        s += 30 * np.clip((r["ret20d"] + 0.05) / 0.25, 0, 1)
        parts.append(f"20d={r['ret20d']*100:.0f}%")
    if r.get("ret10d") is not None:
        s += 20 * np.clip((r["ret10d"] + 0.03) / 0.15, 0, 1)
        parts.append(f"10d={r['ret10d']*100:.0f}%")
    if r.get("rsi_14") is not None:
        s += 20 * np.clip((r["rsi_14"] - 40) / 30, 0, 1)
        parts.append(f"RSI={r['rsi_14']:.0f}")
    if r.get("ma20_dev") is not None:
        s += 20 * np.clip((r["ma20_dev"] + 2) / 12, 0, 1)
        parts.append(f"MA20=+{r['ma20_dev']:.1f}%")
    if r.get("vol_ratio") is not None:
        s += 10 * np.clip(r["vol_ratio"] / 2, 0, 1)
        parts.append(f"量={r['vol_ratio']:.2f}x")
    return s, " | ".join(parts)


def score_reversal(r: dict) -> tuple[float, str]:
    """策略2: 超跌反弹 — 跌多了就是机会 (RSI<35, 远离MA, 放量止跌)"""
    s = 0.0
    parts = []

    if r.get("rsi_14") is not None:
        rsi = r["rsi_14"]
        if rsi < 35:
            s += 30 * (1 - rsi / 35)  # 越低越好
            parts.append(f"超卖RSI={rsi:.0f}")
        elif rsi < 45:
            s += 15
            parts.append(f"偏低RSI={rsi:.0f}")

    if r.get("ma20_dev") is not None:
        dev = r["ma20_dev"]
        if dev < -5:
            s += 20 * np.clip((-dev - 3) / 12, 0, 1)
            parts.append(f"远离MA20={dev:.1f}%")
        elif dev < -2:
            s += 10
            parts.append(f"MA20下方={dev:.1f}%")

    if r.get("ma60_dev") is not None:
        dev60 = r["ma60_dev"]
        if dev60 < -10:
            s += 10
            parts.append(f"远离MA60={dev60:.0f}%")

    if r.get("max_dd_60d") is not None:
        dd = r["max_dd_60d"]
        if dd < -0.15:
            s += 15 * np.clip((-dd - 0.10) / 0.20, 0, 1)
            parts.append(f"回撤{dd*100:.0f}%")

    if r.get("vol_ratio") is not None:
        vr = r["vol_ratio"]
        if vr > 1.3:
            s += 10
            parts.append(f"放量{vr:.2f}x")
        elif vr > 1.0:
            s += 5

    if r.get("ret1d") is not None and r.get("ret5d") is not None:
        if r["ret1d"] > 0 and r["ret5d"] < -0.03:
            s += 15
            parts.append("初现止跌")

    return s, " | ".join(parts)


def score_quality(r: dict) -> tuple[float, str]:
    """策略3: 稳健底仓 — 低波动+正收益+趋势健康"""
    s = 0.0
    parts = []

    if r.get("ann_vol") is not None:
        av = r["ann_vol"]
        if av < 0.20:
            s += 30 * (1 - av / 0.20)
            parts.append(f"低波动{av*100:.0f}%")
        elif av < 0.35:
            s += 15
            parts.append(f"中波动{av*100:.0f}%")

    if r.get("ret20d") is not None:
        if r["ret20d"] > 0.03:
            s += 20
            parts.append(f"正收益{r['ret20d']*100:.0f}%")

    if r.get("ret10d") is not None and r["ret10d"] is not None:
        if r["ret5d"] > r["ret20d"] if None not in (r["ret5d"], r["ret20d"]) else False:
            s += 20
            parts.append("趋势改善")

    if r.get("max_dd_60d") is not None:
        dd = r["max_dd_60d"]
        if dd > -0.08:
            s += 15
            parts.append(f"回撤小{dd*100:.0f}%")
        elif dd > -0.15:
            s += 5

    if r.get("vol_ratio") is not None:
        if 0.8 <= r["vol_ratio"] <= 1.2:
            s += 15
            parts.append(f"量能平稳{r['vol_ratio']:.2f}x")

    return s, parts


def display(df, label: str, names: dict):
    print(f"\n{'='*95}")
    print(f"  {label}")
    print(f"{'='*95}")
    print(f"{'排名':>4} {'代码':<12} {'名称':<28} {'板块':<8} {'总分':>5} {'策略明细':<35}")
    print(f"{'='*95}")
    for _, row in df.iterrows():
        name, ftype = names.get(row["code"], ("", ""))
        short_name = name[:26] if len(name) > 26 else name
        print(f"{row['rank']:>4} {row['code']:<12} {short_name:<28} {classify(row['code']):<8} {row['score']:>5} {row['detail']:<35}")
    print(f"{'='*95}")


def main():
    raw, panels = load()
    names = load_names()
    close = panels["close"]
    high = panels["high"]
    low = panels["low"]
    volume = panels["volume"]

    all_metrics = []
    for code in close.columns:
        c = close[code].dropna()
        h = high[code].dropna() if code in high else c
        l = low[code].dropna() if code in low else c
        v = volume[code].dropna() if code in volume else pd.Series(dtype=float)
        if len(c) < 20:
            continue
        all_metrics.append(compute_all(c, h, l, v, code))

    print(f"\n{'='*95}")
    print(f"  ETF 三策略选股 — 数据区间: {close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"{'='*95}")

    # --- 策略1: 动量追击 ---
    rows = []
    for r in all_metrics:
        sc, det = score_momentum(r)
        rows.append({"code": r["code"], "score": sc, "detail": det, "ret20d": r.get("ret20d")})
    df1 = pd.DataFrame(rows).sort_values("score", ascending=False).head(TOP_N)
    df1["rank"] = range(1, len(df1) + 1)
    display(df1, "策略1: 动量追击 — 强者恒强", names)

    # --- 策略2: 超跌反弹 ---
    rows = []
    for r in all_metrics:
        sc, det = score_reversal(r)
        if sc > 0:
            rows.append({"code": r["code"], "score": sc, "detail": det, "rsi": r.get("rsi_14"), "ma20_dev": r.get("ma20_dev"), "max_dd": r.get("max_dd_60d")})
    df2 = pd.DataFrame(rows).sort_values("score", ascending=False).head(TOP_N)
    df2["rank"] = range(1, len(df2) + 1)
    display(df2, "策略2: 超跌反弹 — 跌出来的机会", names)

    # --- 策略3: 稳健底仓 ---
    rows = []
    for r in all_metrics:
        sc, det = score_quality(r)
        if sc > 0:
            detail = " | ".join(det) if isinstance(det, list) else det
            rows.append({"code": r["code"], "score": sc, "detail": detail, "vol": r.get("ann_vol"), "ret20d": r.get("ret20d")})
    df3 = pd.DataFrame(rows).sort_values("score", ascending=False).head(TOP_N)
    df3["rank"] = range(1, len(df3) + 1)
    display(df3, "策略3: 稳健底仓 — 低波动+趋势健康", names)

    print(f"\n{'='*95}")
    print("  策略说明:")
    print("  · 动量追击: 趋势已经走出来的强势ETF，适合顺势交易（风险：追高被套）")
    print("  · 超跌反弹: 近期跌幅大、超卖严重的ETF，赌技术性反弹（风险：继续跌）")
    print("  · 稳健底仓: 波动率低、回撤小、趋势健康的ETF，适合中长期持有")
    print("\n  建议: 三种策略搭配使用，勿单押一种。数据仅反映技术面，不构成投资建议。")


if __name__ == "__main__":
    main()
