"""ETF 板块因子全景扫描 — 40+因子 × 板块聚类 × 多策略评分

用法:
    uv run python scripts/debug/sector_factor_scan.py
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data_cache/market_data/daily/etf_hist")
FUND_DIR = Path("data_cache/market_data/meta/fund_list")


def load_data():
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    panels = {
        col: raw.pivot_table(
            index="date", columns="etf_code", values=col, aggfunc="first"
        ).sort_index()
        for col in ("open", "high", "low", "close", "volume")
    }
    return raw, panels


def load_names() -> dict:
    if not FUND_DIR.exists():
        return {}
    files = sorted(FUND_DIR.rglob("*.parquet"))
    fdf = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return dict(zip(fdf["fund_code"], fdf.get("name", "")))


# ─── 板块分类规则 ───
SECTOR_RULES: list[tuple[str, list[str]]] = [
    ("半导体", ["半导体", "芯片", "集成电路", "光刻"]),
    ("科创板", ["上证科创板", "科创板成长", "科创板50", "科创材料", "科创芯片", "科创信息", "科创生物"]),
    ("新能源", ["新能源", "光伏", "碳中和", "环保", "储能", "电池", "风电"]),
    ("医药生物", ["医药", "医疗", "生物", "创新药", "医美", "中药", "疫苗"]),
    ("消费", ["消费", "家电", "食品", "饮料", "酒", "乳品", "农业", "养殖"]),
    ("金融地产", ["银行", "证券", "保险", "金融", "地产", "基建", "建材"]),
    ("科技互联", ["科技", "互联网", "信息", "软件", "大数据", "AI", "人工智能", "云计算", "通信", "5G"]),
    ("军工", ["军工", "航天", "国防", "船舶", "航空"]),
    ("有色资源", ["有色", "煤炭", "资源", "钢铁", "黄金", "稀土", "矿业"]),
    ("汽车", ["汽车", "新能源车", "智能驾驶", "车联网"]),
    ("REITs", ["REIT"]),
    ("境外QDII", ["QDII", "纳斯达克", "标普", "恒生", "港股", "境外", "沙特", "日经", "德国"]),
    ("红利价值", ["红利", "价值", "股息"]),
    ("央国企", ["央企", "国企", "国新", "国企改革"]),
    ("宽基", ["沪深300", "中证500", "中证1000", "中证2000", "创业板", "上证50", "深证", "A50", "双创"]),
    ("机械制造", ["机床", "制造", "工业", "机械", "装备", "机器人"]),
    ("周期", ["化工", "化工", "有色", "航运", "物流", "运输"]),
]


def classify_sector(name: str) -> str:
    if not name:
        return "其他"
    for sector, keywords in SECTOR_RULES:
        for kw in keywords:
            if kw in name:
                return sector
    return "其他"


def compute_all_factors(code: str, c: pd.Series, h: pd.Series, l: pd.Series, v: pd.Series) -> dict:
    """计算40+因子，返回字典"""
    n = len(c)
    f: dict = {"code": code, "n_days": n}
    if n < 15:
        return f

    ret = c.pct_change().dropna()
    latest_close = c.iloc[-1]

    # ─── 1. 动量类 (12个) ───
    for p in [1, 5, 10, 20]:
        f[f"ret_{p}d"] = c.iloc[-1] / c.iloc[-(p+1)] - 1 if n > p else None

    f["ret_1d"] = c.pct_change().iloc[-1] if n >= 2 else None
    f["ret_5d_10d"] = (c.iloc[-1]/c.iloc[-6]-1) - (c.iloc[-1]/c.iloc[-11]-1) if n >= 11 else None
    f["ret_accel"] = (c.iloc[-1]/c.iloc[-6]-1) - (c.iloc[-1]/c.iloc[-21]-1) if n >= 21 else None

    # ─── 2. 趋势类 (10个) ───
    for p in [5, 10, 20]:
        ma = c.rolling(p).mean()
        f[f"ma{p}_dev"] = latest_close / ma.iloc[-1] - 1

    for p in [10, 20]:
        f[f"price_pos_{p}"] = (latest_close - l.rolling(p).min().iloc[-1]) / (
            h.rolling(p).max().iloc[-1] - l.rolling(p).min().iloc[-1] + 1e-10
        ) * 100

    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / (loss + 1e-10))
    f["rsi_14"] = rsi.iloc[-1]

    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    macd = ema12 - ema26
    f["macd"] = macd.iloc[-1]
    f["macd_signal_diff"] = (macd.iloc[-1] - macd.ewm(span=9).mean().iloc[-1]) if n >= 35 else None

    # ADX-like trend strength
    if n >= 20:
        tr = pd.concat([
            h - l,
            (h - c.shift()).abs(),
            (l - c.shift()).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        dm_plus = (h.diff().clip(lower=0) > (-l.diff()).clip(lower=0)) * h.diff().clip(lower=0)
        dm_minus = ((-l.diff()).clip(lower=0) > h.diff().clip(lower=0)) * (-l.diff()).clip(lower=0)
        di_plus = 100 * dm_plus.rolling(14).mean() / atr
        di_minus = 100 * dm_minus.rolling(14).mean() / atr
        dx = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus + 1e-10)
        f["adx_14"] = dx.rolling(14).mean().iloc[-1]
        f["trend_strength"] = "强趋势" if f["adx_14"] > 30 else ("弱趋势" if f["adx_14"] < 20 else "中趋势")

    # ─── 3. 波动率类 (8个) ───
    for p in [5, 10, 20]:
        vol = ret.tail(p).std() * np.sqrt(252)
        f[f"vol_{p}d"] = vol
        down_ret = ret.where(ret < 0, 0)
        f[f"down_vol_{p}d"] = down_ret.tail(p).std() * np.sqrt(252)
        if n >= p + 1:
            f[f"skew_{p}d"] = ret.tail(p).skew()
            f[f"kurt_{p}d"] = ret.tail(p).kurtosis()

    # Parkinson volatility
    if n >= 20:
        hl = np.log(h / l) ** 2
        f["parkinson_vol"] = np.sqrt(hl.tail(20).mean() / (4 * np.log(2)))

    # ─── 4. 质量类 (6个) ───
    # 夏普
    for p in [10, 20]:
        if n >= p:
            mu = ret.tail(p).mean() * 252
            sig = ret.tail(p).std() * np.sqrt(252)
            f[f"sharpe_{p}d"] = mu / (sig + 1e-10)

    # 最大回撤 (20d / 60d / full)
    for p_label, p_val in [("20d", 20), ("60d", min(60, n)), ("all", n)]:
        if n >= p_val:
            sub = c.iloc[-p_val:]
            peak = sub.expanding().max()
            dd = (sub / peak - 1).min()
            f[f"max_dd_{p_label}"] = dd

    # Calmar ratio
    ret20 = f.get("ret_20d") or 0
    dd20 = f.get("max_dd_20d") or -0.01
    f["calmar_20d"] = ret20 / (-dd20 + 1e-10)

    # ─── 5. 成交量类 (6个) ───
    if n >= 20:
        v20 = v.rolling(20).mean()
        v5 = v.rolling(5).mean()
        f["vol_ratio_5v20"] = v5.iloc[-1] / (v20.iloc[-1] + 1e-10)
        f["vol_ma20_trend"] = (v20.iloc[-1] / v20.iloc[-10] - 1) if n >= 30 else None
        # Amihud
        f["amihud_illq"] = (ret.abs() / (v + 1e-10)).tail(20).mean()
        # Volume × price (粗略资金流)
        f["money_flow_5d"] = (c.diff() * v).tail(5).sum()
        # 量价相关性
        f["vol_price_corr_10"] = ret.tail(10).corr(v.tail(10).pct_change()) if n >= 11 else None

    # ─── 6. 反转信号类 (5个) ───
    # Mean reversion signal: how far from MA
    f["mean_rev_score"] = -f.get("ma20_dev", 0) * f.get("vol_ratio_5v20", 1)

    # RSI rebound (RSI从低位回升)
    if n >= 20:
        rsi_5d_ago = rsi.iloc[-6] if n >= 20 else None
        if rsi_5d_ago is not None and rsi.iloc[-1] > rsi_5d_ago + 5:
            f["rsi_bounce"] = rsi.iloc[-1] - rsi_5d_ago

    # 连续涨跌天数
    up_down = c.diff().dropna()
    f["consec_up"] = 0
    f["consec_down"] = 0
    for val in up_down.tail(10).iloc[::-1]:
        if val > 0:
            f["consec_up"] += 1
            f["consec_down"] = 0
        elif val < 0:
            f["consec_down"] += 1
            f["consec_up"] = 0
        else:
            break

    return f


# ─── 板块聚合 ───
def sector_analysis(all_factors: list[dict], names: dict) -> pd.DataFrame:
    """计算板块级别的因子聚合"""
    rows = []
    for f in all_factors:
        code = f["code"]
        name = names.get(code, "")
        sector = classify_sector(name)
        rows.append({**f, "name": name, "sector": sector})

    df = pd.DataFrame(rows).dropna(subset=["ret_20d", "rsi_14", "vol_20d"])

    # 板块聚合
    group = df.groupby("sector")

    factor_cols = [c for c in df.columns if c in (
        "ret_5d", "ret_10d", "ret_20d", "ma5_dev", "ma10_dev", "ma20_dev",
        "rsi_14", "price_pos_20", "vol_20d", "max_dd_20d", "sharpe_20d",
        "vol_ratio_5v20", "adx_14"
    )]

    agg = group[factor_cols].mean().round(3)
    agg["count"] = group.size()
    agg["improving_pct"] = (
        df[df["consec_up"] >= 2].groupby("sector").size() / group.size() * 100
    ).round(1)
    agg["oversold_pct"] = (
        df[df["rsi_14"] < 30].groupby("sector").size() / group.size() * 100
    ).round(1)
    agg["overbought_pct"] = (
        df[df["rsi_14"] > 70].groupby("sector").size() / group.size() * 100
    ).round(1)

    return agg.sort_values("ret_20d", ascending=False)


def composite_score(df: pd.DataFrame) -> pd.DataFrame:
    """综合多维度打分"""
    scores = {}

    for sector, row in df.iterrows():
        s = 0.0
        details = []

        # 动量 (30分)
        mom = max(row.get("ret_20d", 0), -0.2)
        s += 30 * (0.5 + np.clip(mom, -0.2, 0.2) / 0.4)
        if row.get("ret_20d", 0) > 0:
            details.append(f"正动量+{row['ret_20d']*100:.0f}%")

        # 趋势强度 ADX (15分)
        adx = row.get("adx_14", 20)
        s += 15 * np.clip((adx - 15) / 25, 0, 1)
        if adx > 25:
            details.append(f"趋势强ADX={adx:.0f}")

        # 低波动 (15分)
        vol = row.get("vol_20d", 0.3)
        s += 15 * np.clip(1 - (vol - 0.1) / 0.4, 0, 1)
        if vol < 0.25:
            details.append(f"低波动{vol*100:.0f}%")

        # 夏普 (10分)
        sharpe = row.get("sharpe_20d", 0)
        s += 10 * np.clip(sharpe, 0, 1)
        if sharpe > 0.5:
            details.append(f"夏普={sharpe:.2f}")

        # 回撤控制 (10分)
        dd = row.get("max_dd_20d", -0.1)
        s += 10 * np.clip(1 + dd / 0.15, 0, 1)

        # 成交量配合 (10分)
        vr = row.get("vol_ratio_5v20", 1)
        s += 10 * np.clip(vr / 2, 0, 1)
        if vr > 1.1:
            details.append(f"放量{vr:.2f}x")

        # 改善比例 (10分)
        imp = row.get("improving_pct", 0)
        s += 10 * np.clip(imp / 50, 0, 1)
        if imp > 20:
            details.append(f"改善占比{imp:.0f}%")

        # 超买/超卖
        ob = row.get("overbought_pct", 0)
        os_ = row.get("oversold_pct", 0)
        if os_ > 30:
            details.append(f"超卖{os_:.0f}%(反转机会)")
        if ob > 30:
            details.append("注意超买过热")

        scores[sector] = {
            "score": round(min(s, 100), 1),
            "count": row["count"],
            "details": " | ".join(details[:4]),
            "ret_20d": f"{row.get('ret_20d', 0)*100:.1f}%",
            "rsi": f"{row.get('rsi_14', 0):.0f}",
            "volatility": f"{row.get('vol_20d', 0)*100:.0f}%",
            "improving": f"{row.get('improving_pct', 0):.0f}%",
            "oversold": f"{row.get('oversold_pct', 0):.0f}%",
        }

    result = pd.DataFrame(scores).T.sort_values("score", ascending=False)
    result.index.name = "板块"
    return result


def print_heatmap(df: pd.DataFrame):
    """打印板块 × 因子热力图"""
    print(f"\n{'='*110}")
    print("  板块 × 因子热力图 (均值)")
    print(f"{'='*110}")

    cols = ["count", "ret_5d", "ret_20d", "rsi_14", "ma20_dev", "vol_20d", "sharpe_20d",
            "vol_ratio_5v20", "max_dd_20d", "improving_pct", "oversold_pct"]
    display_cols = ["数量", "5日收益", "20日收益", "RSI", "MA20偏离", "波动率", "夏普",
                    "量比", "回撤", "改善%", "超卖%"]

    header = f"{'板块':<12}" + "".join(f"{h:>8}" for h in display_cols)
    print(header)
    print("-" * 110)

    for sector, row in df.iterrows():
        vals = [str(row.get(c, "")) for c in cols]
        formatted = []
        for v in vals:
            if v and v != "":
                try:
                    fv = float(v)
                    if abs(fv) < 1:
                        formatted.append(f"{fv:>7.2f}%")
                    else:
                        formatted.append(f"{fv:>7.1f}")
                except:
                    formatted.append(f"{v:>8}")
            else:
                formatted.append(f"{'N/A':>8}")

        # 颜色标记
        r20 = float(df.loc[sector, "ret_20d"]) if pd.notna(df.loc[sector, "ret_20d"]) else 0
        marker = "🟢" if r20 > 0.03 else ("🔴" if r20 < -0.03 else "⚪")
        print(f"{marker} {sector:<10}" + "".join(formatted))

    print("-" * 110)


def top_etfs_by_sector(all_factors: list[dict], names: dict, sector: str, top_n: int = 5) -> list:
    """返回指定板块内综合评分最高的ETF"""
    scored = []
    for f in all_factors:
        code = f["code"]
        name = names.get(code, "")
        if classify_sector(name) != sector:
            continue
        if f.get("ret_20d") is None:
            continue

        # 综合评分 (动量40 + 趋势25 + 质量25 + 量10)
        s = 0
        s += 40 * np.clip((f["ret_20d"] + 0.1) / 0.3, 0, 1)
        s += 25 * np.clip((f.get("rsi_14", 50) - 30) / 40, 0, 1)
        s += 15 * np.clip((f.get("sharpe_20d", 0) + 1) / 3, 0, 1)
        s += 10 * np.clip(f.get("vol_ratio_5v20", 1) / 2, 0, 1)

        scored.append({
            "code": code,
            "name": name[:24],
            "score": round(s, 1),
            "ret_20d": f"{f.get('ret_20d', 0)*100:.1f}%",
            "rsi": f"{f.get('rsi_14', 0):.0f}",
            "vol": f"{f.get('vol_20d', 0)*100:.0f}%",
            "sharpe": f"{f.get('sharpe_20d', 0):.2f}",
            "improving": "✅" if f.get("consec_up", 0) >= 2 else "",
        })

    return sorted(scored, key=lambda x: x["score"], reverse=True)[:top_n]


def main():
    print("加载数据...")
    raw, panels = load_data()
    names = load_names()
    c, h, l, v = panels["close"], panels["high"], panels["low"], panels["volume"]

    print(f"计算因子... ({c.shape[1]}只ETF, {c.shape[0]}天)")
    all_factors = []
    for code in c.columns:
        ci = c[code].dropna()
        hi = h[code].dropna() if code in h else ci
        li = l[code].dropna() if code in l else ci
        vi = v[code].dropna() if code in v else pd.Series(dtype=float)
        if len(ci) < 15:
            continue
        all_factors.append(compute_all_factors(code, ci, hi, li, vi))

    print(f"有效ETF: {len(all_factors)}只")

    # 1. 板块因子热力
    sec_df = sector_analysis(all_factors, names)
    print_heatmap(sec_df)

    # 2. 综合评分排名
    print(f"\n{'='*60}")
    print("  板块综合评分排名")
    print(f"{'='*60}")
    comp = composite_score(sec_df)
    print(f"\n{'板块':<12} {'总分':>6} {'数量':>6} {'20日收益':>10} {'RSI':>6} {'波动率':>8} {'改善%':>8} {'核心逻辑':<40}")
    print("-" * 100)
    for sector, row in comp.iterrows():
        print(f"{sector:<12} {row['score']:>6} {row['count']:>6} {row['ret_20d']:>10} {row['rsi']:>6} {row['volatility']:>8} {row['improving']:>8} {row['details']:<40}")
    print("-" * 100)

    # 3. 每个板块的TOP ETF
    print(f"\n{'='*100}")
    print("  各板块头部ETF")
    print(f"{'='*100}")
    for sector in comp.index:
        tops = top_etfs_by_sector(all_factors, names, sector)
        if not tops:
            continue
        print(f"\n  {sector} (共{sec_df.loc[sector, 'count']:.0f}只):")
        print(f"    {'代码':<12} {'名称':<26} {'总分':>6} {'20d':>8} {'RSI':>5} {'波动':>6} {'夏普':>6}")
        for t in tops:
            print(f"    {t['code']:<12} {t['name']:<26} {t['score']:>6} {t['ret_20d']:>8} {t['rsi']:>5} {t['vol']:>6} {t['sharpe']:>6} {t['improving']}")

    # 4. 全ETF多维度排名
    print(f"\n\n{'='*100}")
    print("  全ETF多维度排名 — 动量/反转/质量 Top10")
    print(f"{'='*100}")

    for label, sort_key, asc in [
        ("🔥 动量最强 (20日收益最高)", "ret_20d", False),
        ("🧊 超卖最深 (RSI最低)", "rsi_14", True),
        ("🛡️ 最稳健 (夏普最高)", "sharpe_20d", False),
        ("📊 趋势最强 (ADX最高)", "adx_14", False),
        ("💡 反转信号 (均值回归分最高)", "mean_rev_score", False),
    ]:
        valid = [f for f in all_factors if f.get(sort_key) is not None]
        top = sorted(valid, key=lambda x: x.get(sort_key, 0), reverse=not asc)[:10]
        print(f"\n  {label}")
        print(f"    {'代码':<12} {'名称':<26} {sort_key:>10} {'20d':>8} {'RSI':>5}")
        for f in top:
            name = names.get(f["code"], "")
            val = f.get(sort_key, 0)
            if isinstance(val, float):
                val_str = f"{val:.1f}"
            else:
                val_str = str(val)
            r20 = f"{f.get('ret_20d', 0)*100:.1f}%" if f.get("ret_20d") else "N/A"
            rsi_ = f"{f.get('rsi_14', 0):.0f}" if f.get("rsi_14") else "N/A"
            print(f"    {f['code']:<12} {name[:24]:<26} {val_str:>10} {r20:>8} {rsi_:>5}")


if __name__ == "__main__":
    main()
