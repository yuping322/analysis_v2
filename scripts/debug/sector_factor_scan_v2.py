"""ETF 精准板块因子扫描 — 60+细分板块 × 40因子 × 多维度评分

用法:
    uv run python scripts/debug/sector_factor_scan_v2.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data_cache/market_data/daily/etf_hist")
FUND_DIR = Path("data_cache/market_data/meta/fund_list")


def load_data():
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    panels = {
        col: raw.pivot_table(index="date", columns="etf_code", values=col, aggfunc="first").sort_index()
        for col in ("open", "high", "low", "close", "volume")
    }
    return raw, panels


def load_names() -> dict:
    if not FUND_DIR.exists():
        return {}
    files = sorted(FUND_DIR.rglob("*.parquet"))
    fdf = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return dict(zip(fdf["fund_code"], fdf.get("name", "")))


# ─── 精准板块分类（按优先级排序）───
SECTOR_RULES: list[tuple[str, list[str]]] = [
    # === REITs ===
    ("REITs", ["REIT"]),
    # === 半导体/芯片 ===
    ("半导体芯片", ["半导体", "芯片", "集成电路", "光刻"]),
    # === 科创板细分 ===
    ("科创板半导体材料设备", ["科创半导体", "科创板半导体", "科创芯片", "科创板芯片"]),
    ("科创板新材料", ["科创板新材料", "科创材料"]),
    ("科创板成长", ["科创板成长", "科创成长"]),
    ("科创板50", ["科创板50", "科创50"]),
    ("科创板信息", ["科创板信息", "科创信息"]),
    ("科创板生物", ["科创板生物", "科创生物"]),
    ("科创板综合", ["上证科创板综", "科创综指", "科创全指", "科创指数"]),
    ("科创板其他", ["上证科创板", "科创"]),
    # === 新能源系列 ===
    ("光伏", ["光伏"]),
    ("锂电池", ["锂电池", "电池"]),
    ("新能源车", ["新能源车"]),
    ("新能源综合", ["新能源"]),
    ("碳中和环保", ["碳中和", "碳", "环保", "环境"]),
    ("风电", ["风电"]),
    ("储能", ["储能"]),
    # === 医药系列 ===
    ("创新药", ["创新药"]),
    ("生物医药", ["生物医药", "生物科技"]),
    ("医疗器械", ["医疗器械"]),
    ("医疗综合", ["医疗", "医美", "医"]),
    ("中药", ["中药"]),
    ("疫苗", ["疫苗"]),
    ("制药", ["制药"]),
    # === 消费系列 ===
    ("消费电子", ["消费电子"]),
    ("家电", ["家电"]),
    ("食品饮料", ["食品", "饮料", "酒"]),
    ("农业养殖", ["农业", "养殖", "畜牧", "农牧", "粮食"]),
    ("消费综合", ["消费", "零售", "免税", "旅游", "龙头"]),
    # === 金融系列 ===
    ("证券", ["证券", "券商"]),
    ("银行", ["银行"]),
    ("保险", ["保险"]),
    ("地产", ["地产", "房地产"]),
    ("金融科技", ["金融科技"]),
    # === 基建地产 ===
    ("基建工程", ["基建", "建设", "建材", "水泥"]),
    # === 军工 ===
    ("军工国防", ["军工", "国防", "航天", "航空", "船舶"]),
    # === TMT/科技 ===
    ("人工智能", ["人工智能", "AI"]),
    ("大数据", ["大数据"]),
    ("云计算", ["云计算", "云"]),
    ("软件", ["软件"]),
    ("数字经济", ["数字经济"]),
    ("信息安全", ["信息安全"]),
    ("信息技术综合", ["信息技术", "信息科技"]),
    ("通信", ["通信", "5G", "电信"]),
    ("互联网", ["互联网", "互联"]),
    ("物联网", ["物联网"]),
    ("卫星产业", ["卫星产业"]),
    ("游戏传媒", ["游戏", "传媒", "文化"]),
    # === 制造 ===
    ("机器人", ["机器人"]),
    ("机床", ["机床"]),
    ("工业制造", ["制造", "工业", "机械", "装备"]),
    # === 汽车 ===
    ("汽车", ["汽车", "智能驾驶", "车联网", "无人驾驶"]),
    # === 周期资源 ===
    ("黄金", ["黄金", "上海金"]),
    ("稀有金属", ["稀有金属", "稀土"]),
    ("有色金属", ["有色", "工业有色", "矿业"]),
    ("煤炭", ["煤炭", "煤"]),
    ("钢铁", ["钢铁"]),
    ("化工石化", ["化工", "石化"]),
    ("石油天然气", ["石油", "天然气"]),
    ("油气", ["油气"]),
    ("电力", ["电力"]),
    ("电网设备", ["电网"]),
    ("新材料", ["新材料"]),
    # === 交通物流 ===
    ("交通运输", ["运输", "物流", "航运"]),
    ("通用航空", ["通用航空"]),
    # === 综合指数 ===
    ("上证180", ["上证180"]),
    ("上证综合", ["上证综合"]),
    ("上证50", ["上证50", "上证50"]),
    ("沪深300", ["沪深300"]),
    ("中证500", ["中证500"]),
    ("中证1000", ["中证1000"]),
    ("中证2000", ["中证2000"]),
    ("中证800", ["中证800"]),
    ("深证100", ["深证100"]),
    ("深证50", ["深证50"]),
    ("创业板", ["创业板"]),
    ("双创", ["双创"]),
    ("A100", ["A100"]),
    ("A50", ["A50"]),
    ("中证A股", ["中证A股"]),
    # === Smart Beta ===
    ("红利", ["红利", "股息"]),
    ("价值", ["价值"]),
    ("低波", ["低波", "低波动"]),
    ("质量", ["质量"]),
    ("成长", ["成长"]),
    ("自由现金流", ["自由现金流"]),
    ("ESG", ["ESG"]),
    # === 央企国企 ===
    ("央企国企", ["央企", "国企", "国企改革"]),
    # === 债券 ===
    ("国债", ["国债"]),
    ("公司债", ["公司债", "信用债"]),
    ("政金债", ["政策性金融债", "国开行", "国开债"]),
    ("债券综合", ["债", "债券"]),
    # === 境外 ===
    ("纳斯达克", ["纳斯达克"]),
    ("标普", ["标普"]),
    ("道琼斯", ["道琼斯", "道指"]),
    ("MSCI美国", ["MSCI美国"]),
    ("港股", ["港股", "恒生", "H股", "香港"]),
    ("恒生生物科技", ["恒生生物科技"]),
    ("港股创新药", ["港股创新药", "港股通医药", "港股通医疗"]),
    ("沙特", ["沙特"]),
    ("日经", ["日经", "日本"]),
    ("德国", ["德国", "法兰克福"]),
    ("亚太", ["亚太", "新兴亚洲"]),
    ("东南亚科技", ["东南亚"]),
    ("巴西", ["巴西", "伊博维斯帕"]),
    ("全球", ["全球", "环球"]),
    ("海外科技", ["海外科技"]),
    ("境外综合", ["QDII", "境外"]),
    # === FOF/LOF ===
    ("FOF混合", ["FOF", "LOF"]),
    # === 其他 ===
    ("ESG", ["ESG"]),
    ("综合", ["综指", "全指", "指数", "综合"]),
    ("成渝经济圈", ["成渝"]),
    ("长江保护", ["长江保护"]),
    ("新能源材料", ["新能源材料"]),
]


def classify_sector(name: str) -> str:
    if not name:
        return "未分类"
    for sector, keywords in SECTOR_RULES:
        for kw in keywords:
            if kw in name:
                return sector
    return "未分类"

# ─── 因子计算 ───
def compute_factors(code, c, h, l, v):
    n = len(c)
    f = {"code": code, "n_days": n}
    if n < 10:
        return f

    ret = c.pct_change().dropna()
    latest = c.iloc[-1]

    # 收益
    for p in [1, 5, 10, 20]:
        f[f"ret_{p}d"] = c.iloc[-1] / c.iloc[-(p+1)] - 1 if n > p else None

    # MA偏离
    for p in [5, 10, 20]:
        ma = c.rolling(p).mean()
        f[f"ma{p}_dev"] = latest / ma.iloc[-1] - 1 if n >= p else None

    # RSI
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / (loss + 1e-10))
    f["rsi_14"] = rsi.iloc[-1] if n >= 15 else None

    # 价格位置
    for p in [10, 20]:
        if n >= p:
            f[f"price_pos_{p}"] = (latest - l.rolling(p).min().iloc[-1]) / (
                h.rolling(p).max().iloc[-1] - l.rolling(p).min().iloc[-1] + 1e-10
            ) * 100

    # MACD
    if n >= 26:
        ema12 = c.ewm(span=12).mean()
        ema26 = c.ewm(span=26).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9).mean()
        f["macd"] = macd.iloc[-1]
        f["macd_hist"] = (macd - signal).iloc[-1]

    # 波动率
    for p in [5, 10, 20]:
        if n >= p:
            f[f"vol_{p}d"] = ret.tail(p).std() * np.sqrt(252)
            f[f"down_vol_{p}d"] = ret.where(ret < 0, 0).tail(p).std() * np.sqrt(252)

    # ADX
    if n >= 30:
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        dm_plus = (h.diff().clip(lower=0) > (-l.diff()).clip(lower=0)) * h.diff().clip(lower=0)
        dm_minus = ((-l.diff()).clip(lower=0) > h.diff().clip(lower=0)) * (-l.diff()).clip(lower=0)
        di_plus = 100 * dm_plus.rolling(14).mean() / atr
        di_minus = 100 * dm_minus.rolling(14).mean() / atr
        dx = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus + 1e-10)
        f["adx_14"] = dx.rolling(14).mean().iloc[-1]

    # 夏普
    for p in [10, 20]:
        if n >= p:
            mu = ret.tail(p).mean() * 252
            sig = ret.tail(p).std() * np.sqrt(252)
            f[f"sharpe_{p}d"] = mu / (sig + 1e-10)

    # 回撤
    for lbl, p in [("20d", 20), ("60d", min(60, n)), ("all", n)]:
        if n >= p:
            sub = c.iloc[-p:]
            f[f"max_dd_{lbl}"] = (sub / sub.expanding().max() - 1).min()

    # 成交量
    if n >= 20:
        v20 = v.rolling(20).mean()
        v5 = v.rolling(5).mean()
        f["vol_ratio"] = v5.iloc[-1] / (v20.iloc[-1] + 1e-10)

    # 连续涨跌
    up_down = c.diff().dropna()
    consec_up = consec_down = 0
    for val in up_down.tail(10).iloc[::-1]:
        if val > 0: consec_up += 1; consec_down = 0
        elif val < 0: consec_down += 1; consec_up = 0
        else: break
    f["consec_up"] = consec_up
    f["consec_down"] = consec_down

    # 综合状态
    rsi_val = f.get("rsi_14")
    if rsi_val is not None:
        f["is_oversold"] = rsi_val < 30
        f["is_overbought"] = rsi_val > 70
    else:
        f["is_oversold"] = False
        f["is_overbought"] = False
    f["is_improving"] = consec_up >= 2
    f["is_declining"] = consec_down >= 3

    return f


# ─── 主流程 ───
def main():
    print("加载数据...")
    raw, panels = load_data()
    names = load_names()
    c, h, l, v = panels["close"], panels["high"], panels["low"], panels["volume"]
    total_etfs = c.shape[1]
    print(f"计算因子... ({total_etfs}只ETF, {c.shape[0]}天)")

    all_factors = []
    for code in c.columns:
        ci = c[code].dropna()
        if len(ci) < 10: continue
        hi = h[code].dropna() if code in h else ci
        li = l[code].dropna() if code in l else ci
        vi = v[code].dropna() if code in v else pd.Series(dtype=float)
        all_factors.append(compute_factors(code, ci, hi, li, vi))
    print(f"有效ETF: {len(all_factors)}只\n")

    # 构建板块DF
    rows = []
    for f in all_factors:
        name = names.get(f["code"], "")
        sector = classify_sector(name)
        rows.append({**f, "name": name, "sector": sector})
    df = pd.DataFrame(rows).dropna(subset=["ret_20d", "rsi_14"])

    # 板块聚合
    group = df.groupby("sector")
    factor_cols = [c for c in df.columns if c in (
        "ret_5d", "ret_10d", "ret_20d", "ma5_dev", "ma10_dev", "ma20_dev",
        "rsi_14", "price_pos_20", "vol_20d", "max_dd_20d", "sharpe_20d",
        "vol_ratio", "adx_14"
    )]
    agg = group[factor_cols].mean().round(4)
    agg["count"] = group.size()
    agg["improving_pct"] = (df[df["is_improving"]].groupby("sector").size() / group.size() * 100).round(1)
    agg["oversold_pct"] = (df[df["is_oversold"]].groupby("sector").size() / group.size() * 100).round(1)
    agg["overbought_pct"] = (df[df["is_overbought"]].groupby("sector").size() / group.size() * 100).round(1)
    agg = agg.sort_values("ret_20d", ascending=False)

    # 综合评分
    scores = {}
    for sector, row in agg.iterrows():
        s = 0.0
        details = []

        d20 = row.get("ret_20d", 0) or 0
        s += 30 * (0.5 + np.clip(d20, -0.2, 0.2) / 0.4)

        adx = row.get("adx_14") or 20
        s += 10 * np.clip((adx - 15) / 25, 0, 1)
        if adx > 25: details.append(f"趋势ADX={adx:.0f}")

        vol = row.get("vol_20d", 0.3) or 0.3
        s += 15 * np.clip(1 - (vol - 0.1) / 0.4, 0, 1)
        if vol < 0.22: details.append(f"低波动{vol*100:.0f}%")

        sp = row.get("sharpe_20d", 0) or 0
        s += 10 * np.clip(sp, 0, 1)
        if sp > 0.5: details.append(f"夏普={sp:.2f}")

        dd = row.get("max_dd_20d", -0.1) or -0.1
        s += 10 * np.clip(1 + dd / 0.15, 0, 1)

        vr = row.get("vol_ratio", 1) or 1
        s += 10 * np.clip(vr / 2, 0, 1)
        if vr > 1.1: details.append(f"放量{vr:.2f}x")

        imp = row.get("improving_pct", 0) or 0
        s += 10 * np.clip(imp / 50, 0, 1)
        if imp > 20: details.append(f"改善{imp:.0f}%")

        os_ = row.get("oversold_pct", 0) or 0
        ob = row.get("overbought_pct", 0) or 0
        if os_ > 40: details.append(f"超卖{os_:.0f}%")
        if ob > 40: details.append(f"过热{ob:.0f}%")

        scores[sector] = {
            "score": round(min(s, 100), 1), "count": int(row["count"]),
            "ret_20d": f"{d20*100:.1f}%", "rsi": f"{row.get('rsi_14',50):.0f}",
            "vol": f"{vol*100:.0f}%", "improving": f"{imp:.0f}%",
            "oversold": f"{os_:.0f}%", "details": " | ".join(details[:4]),
        }

    comp = pd.DataFrame(scores).T.sort_values("score", ascending=False)
    comp.index.name = "板块"

    # ─── 输出 ───
    print(f"{'='*110}")
    print(f"  板块 × 因子全景 (共{len(comp)}个板块)")
    print(f"{'='*110}")
    header_cols = ["数量", "5日收益", "20日收益", "RSI", "MA20偏离", "波动率", "夏普", "量比",
                   "回撤", "改善%", "超卖%", "过热%"]
    print(f"{'板块':<18}" + "".join(f"{h:>8}" for h in header_cols))
    print("-" * 110)
    for sector, row in agg.iterrows():
        marker = "🟢" if (row.get("ret_20d") or 0) > 0.03 else ("🔴" if (row.get("ret_20d") or 0) < -0.03 else "⚪")
        vals = [
            int(row["count"]),
            f"{(row.get('ret_5d') or 0)*100:.1f}%",
            f"{(row.get('ret_20d') or 0)*100:.1f}%",
            f"{(row.get('rsi_14') or 50):.0f}",
            f"{(row.get('ma20_dev') or 0)*100:.1f}%",
            f"{(row.get('vol_20d') or 0)*100:.0f}%",
            f"{(row.get('sharpe_20d') or 0):.2f}",
            f"{(row.get('vol_ratio') or 1):.2f}x",
            f"{(row.get('max_dd_20d') or 0)*100:.1f}%",
            f"{(row.get('improving_pct') or 0):.0f}%",
            f"{(row.get('oversold_pct') or 0):.0f}%",
            f"{(row.get('overbought_pct') or 0):.0f}%",
        ]
        print(f"{marker} {sector:<16}" + "".join(f"{v:>8}" for v in vals))

    # 综合排名
    print(f"\n\n{'='*60}")
    print("  板块综合评分排名")
    print(f"{'='*60}")
    print(f"{'板块':<18} {'总分':>6} {'数量':>5} {'收益':>8} {'RSI':>5} {'波动':>6} {'改善':>6} {'核心逻辑':<40}")
    print("-" * 100)
    for sector, row in comp.iterrows():
        print(f"{sector:<18} {row['score']:>6} {row['count']:>5} {row['ret_20d']:>8} {row['rsi']:>5} {row['vol']:>6} {row['improving']:>6} {row['details']:<40}")

    # 各板块TOP ETF
    print(f"\n\n{'='*100}")
    print(f"  板块头部ETF精选")
    print(f"{'='*100}")
    for sector in [s for s in comp.index if comp.loc[s, "count"] >= 2][:30]:
        sub = df[df["sector"] == sector].copy()
        def _score_row(r):
            ret20 = r.get("ret_20d") or 0
            rsi = r.get("rsi_14") or 50
            sh = r.get("sharpe_20d") or 0
            vr = r.get("vol_ratio") or 1
            return 40 * np.clip((ret20 + 0.1) / 0.3, 0, 1) + 30 * np.clip((rsi - 30) / 40, 0, 1) + 15 * np.clip((sh + 1) / 3, 0, 1) + 15 * np.clip(vr / 2, 0, 1)
        sub["score2"] = sub.apply(_score_row, axis=1)
        tops = sub.nlargest(3, "score2")
        print(f"\n  {sector} ({int(agg.loc[sector,'count'])}只):")
        for _, t in tops.iterrows():
            name = names.get(t["code"], "")
            impr = "✅" if t.get("is_improving") else ""
            print(f"    {t['code']:<12} {name[:24]:<24} 20d={t.get('ret_20d',0)*100:.1f}% RSI={t.get('rsi_14',0):.0f} 波动={t.get('vol_20d',0)*100:.0f}% 夏普={t.get('sharpe_20d',0):.2f} {impr}")

    # 全ETF排名
    print(f"\n\n{'='*100}")
    print(f"  全市场多维排名")
    print(f"{'='*100}")
    for label, key, asc, topn in [
        ("🔥 20日动量最强", "ret_20d", False, 10),
        ("🧊 超卖最深 (RSI最低)", "rsi_14", True, 10),
        ("🛡️ 夏普最高 (最稳健)", "sharpe_20d", False, 10),
        ("📈 改善信号 (连续上涨天数最多)", "consec_up", False, 10),
        ("📉 连续下跌 (需回避)", "consec_down", False, 10),
    ]:
        valid = [f for f in all_factors if f.get(key) is not None and isinstance(f.get(key), (int, float))]
        top = sorted(valid, key=lambda x: x.get(key, 0), reverse=not asc)[:topn]
        print(f"\n  {label}")
        print(f"    {'代码':<12} {'名称':<26} {'板块':<16} {key:>10} {'20d':>8} {'RSI':>5}")
        for f in top:
            name = names.get(f["code"], "")
            sec = classify_sector(name)
            val = f.get(key, 0)
            if isinstance(val, float):
                vs = f"{val:.2f}" if abs(val) < 10 else f"{val:.1f}"
            else:
                vs = str(val)
            r20 = f"{f.get('ret_20d',0)*100:.1f}%" if f.get("ret_20d") else "N/A"
            rsi_ = f"{f.get('rsi_14',0):.0f}" if f.get("rsi_14") else "N/A"
            print(f"    {f['code']:<12} {name[:24]:<26} {sec:<16} {vs:>10} {r20:>8} {rsi_:>5}")


if __name__ == "__main__":
    main()
