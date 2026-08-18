#!/usr/bin/env python3
"""A股主要指数综合投资分析：收益/风险/估值/资金/宏观/行业"""

import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)

PROJECT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
CSV = PROJECT / "A股主要指数表现.csv"
D = PROJECT / "data_cache/market_data/daily"


def header(text):
    print(f"\n{'=' * 70}\n  {text}\n{'=' * 70}")


def section(text):
    print(f"\n{'─' * 70}\n  {text}\n{'─' * 70}")


# ═══════════════════════════════════════════════════════════════
# PART 1: CSV 数据收益 / 风险 / 相关性分析
# ═══════════════════════════════════════════════════════════════
header("PART 1: 多维度收益 + 风险 + 相关性分析")

df = pd.read_csv(CSV, skiprows=1, parse_dates=["日期"], index_col="日期")
df.columns = df.columns.str.strip()
df = df.sort_index()
# 将 "--" 转为 NaN
df = df.apply(pd.to_numeric, errors="coerce")
# 部分指数 2020 年前缺失，用第一个有效值填充前向空行（仅用于后文计算）
# 先去掉全部是 NaN 的列
valid_mask = df.iloc[-1].notna()
available = df.columns[valid_mask]
print(f"数据范围: {df.index[0].date()} → {df.index[-1].date()}  ({len(df)}个交易日)")
print(f"可用指数 ({len(available)}个): {', '.join(available)}")

# 取有效率 >50% 的列
cols = [c for c in available if df[c].notna().mean() > 0.5]
print(f"分析范围: {len(cols)}个指数")

price = df[cols].copy()


# 计算各维度收益
def retn(prices, periods):
    """计算不同持有期的收益率（用于整个序列或特定区间）"""
    results = {}
    for label, n in periods.items():
        chg = (
            prices.pct_change(n).iloc[-1]
            if isinstance(prices.iloc[-1], pd.Series)
            else prices.pct_change(n).iloc[-1]
        )
        # 对于整个序列
        if len(price) > n:
            chg = prices.iloc[-1] / prices.iloc[-1 - n] - 1
        results[label] = round(chg * 100, 2)
    return pd.Series(results)


# 最后一天的日期
latest = price.index[-1]
print(f"\n最新数据日期: {latest.date()}")

# 计算多时间窗口收益
periods_map = {
    "近1周(5d)": 5,
    "近1月(21d)": 21,
    "近3月(63d)": 63,
    "近6月(126d)": 126,
    "近1年(252d)": 252,
    "近2年(504d)": 504,
    "近3年(756d)": 756,
    "近5年(1260d)": 1260,
}
returns = {}
for label, n in periods_map.items():
    if n >= len(price):
        continue
    ret = price.iloc[-1] / price.iloc[-1 - n] - 1
    returns[label] = (ret * 100).round(2)

ret_df = pd.DataFrame(returns).T
print("\n▶ 各时间窗口收益率 (%)")
print(ret_df.to_string())

# 年化收益（全周期）
print("\n▶ 全周期年化收益率 (CAGR %)")
total_days = len(price)
for c in cols:
    start = price[c].dropna().iloc[0]
    end = price[c].iloc[-1]
    days = (price.index[-1] - price[c].dropna().index[0]).days
    if days > 0 and start > 0:
        cagr = ((end / start) ** (365 / days) - 1) * 100
        print(f"  {c:12s}  {cagr:7.2f}%  (起点: {price[c].dropna().index[0].date()})")

# 最大回撤
print("\n▶ 最大回撤 (%) — 历史最高点到现在")
for c in cols:
    s = price[c].dropna()
    peak = s.cummax()
    drawdown = s / peak - 1
    max_dd = drawdown.min() * 100
    current_dd = (s.iloc[-1] / peak.iloc[-1] - 1) * 100
    print(f"  {c:12s}  最大回撤 {max_dd:8.2f}%  当前距高点 {current_dd:8.2f}%")

# 波动率
print("\n▶ 年化波动率 (%) — 近1年")
for c in cols:
    s = price[c].dropna().iloc[-252:]
    vol = s.pct_change().std() * np.sqrt(252) * 100 if len(s) > 1 else np.nan
    print(f"  {c:12s}  {vol:.2f}%")

# 相关性矩阵
print("\n▶ 相关性矩阵 (近1年日收益率)")
corr_1y = price[cols].pct_change().iloc[-252:].corr()
# 只打印科创50相关的
if "科创50" in cols:
    kc_corr = corr_1y["科创50"].sort_values(ascending=False)
    print("\n  科创50 vs 其他指数相关性:")
    for c2, v in kc_corr.items():
        flag = (
            " ★★★ 高度相关"
            if v > 0.85
            else (" ★  低相关" if v < 0.7 else " ★★  中度相关")
        )
        print(f"    {c2:20s}  {v:.4f}{flag}")

# 风险收益散点数据
print("\n▶ 近1年夏普比率 (无风险利率=2.5%)")
for c in cols:
    s = price[c].dropna().iloc[-252:]
    if len(s) > 1:
        ret = s.iloc[-1] / s.iloc[0] - 1
        vol = s.pct_change().std() * np.sqrt(252)
        sharpe = (ret - 0.025) / vol if vol > 0 else 0
        print(
            f"  {c:12s}  收益 {ret * 100:6.2f}%  波动 {vol * 100:5.2f}%  夏普 {sharpe:.2f}"
        )


# ═══════════════════════════════════════════════════════════════
# PART 2: 宏观数据
# ═══════════════════════════════════════════════════════════════
header("PART 2: 宏观环境 — PMI / 社融 / M2")

# PMI
section("PMI (采购经理指数)")
pmi_files = sorted(Path(D / "pmi_index").glob("date=*"))
pmi_list = []
for f in pmi_files:
    pdf = pd.read_parquet(f / "data.parquet")
    pmi_list.append(pdf)
if pmi_list:
    pmi_all = pd.concat(pmi_list).sort_values("date")
    pmi_all["date"] = pd.to_datetime(pmi_all["date"])
    print(
        f"PMI 数据范围: {pmi_all['date'].min().date()} → {pmi_all['date'].max().date()}"
    )
    print("最近6期 PMI:")
    recent = pmi_all.tail(6)[["date", "pmi_manufacturing", "pmi_non_manufacturing"]]
    for _, r in recent.iterrows():
        mfg = r["pmi_manufacturing"]
        nmfg = r["pmi_non_manufacturing"]
        mfg_status = "扩张" if mfg >= 50 else "收缩"
        nmfg_status = "扩张" if nmfg >= 50 else "收缩"
        print(
            f"  {r['date'].date()}  制造业 PMI: {mfg:.1f} ({mfg_status})  非制造业 PMI: {nmfg:.1f} ({nmfg_status})"
        )

# M2
section("M2 货币供应量")
m2_files = sorted(Path(D / "m2_supply").glob("date=*"))
if m2_files:
    m2_df = pd.read_parquet(m2_files[-1] / "data.parquet")
    print(f"最新 M2 数据列: {m2_df.columns.tolist()}")
    print(m2_df.head(3).to_string())

# 社融
section("社会融资规模")
sf_files = sorted(Path(D / "social_financing").glob("date=*"))
if sf_files:
    sf_df = pd.read_parquet(sf_files[-1] / "data.parquet")
    print(f"最新社融数据列: {sf_df.columns.tolist()}")
    print(sf_df.head(3).to_string())


# ═══════════════════════════════════════════════════════════════
# PART 3: 资金面 — 北向 + 两融
# ═══════════════════════════════════════════════════════════════
header("PART 3: 资金面 — 北向资金 + 两融余额")

# 北向资金（季度数据）
section("北向资金持仓 (最近两期)")
nb_files = sorted(Path(D / "north_holdings").glob("date=*"))
nb_hist = []
for f in nb_files[-4:]:  # 最近4期
    nbf = pd.read_parquet(f / "data.parquet")
    date_str = f.name.split("=")[-1]
    nb_hist.append(
        {
            "date": date_str,
            "stocks": len(nbf),
            "total_hold_amount": nbf["hold_amount"].sum()
            if "hold_amount" in nbf.columns
            else 0,
        }
    )
for h in nb_hist:
    print(
        f"  {h['date']}  持仓股票数: {h['stocks']}  持仓市值(亿): {h['total_hold_amount']:.2f}"
        if h["total_hold_amount"] > 0
        else f"  {h['date']}  持仓股票数: {h['stocks']}"
    )

# 两融余额趋势
section("两融余额近期趋势")
mt_files = sorted(Path(D / "margin_trading").glob("date=*"))
mt_list = []
for f in mt_files[-60:]:  # 最近60天
    mtf = pd.read_parquet(f / "data.parquet")
    date_str = f.name.split("=")[-1]
    mt_list.append(
        {
            "date": date_str,
            "total_margin": mtf["margin_balance"].sum() / 1e8,  # 转为亿
            "total_short": mtf["short_balance"].sum() / 1e8,
        }
    )
mt_df = pd.DataFrame(mt_list).sort_values("date")
if len(mt_df) >= 2:
    print(
        f"两融数据: {mt_df['date'].iloc[0]} → {mt_df['date'].iloc[-1]} ({len(mt_df)}天)"
    )
    print(
        f"最新: 融资余额 {mt_df['total_margin'].iloc[-1]:.0f}亿  融券余额 {mt_df['total_short'].iloc[-1]:.0f}亿"
    )
    chg = (mt_df["total_margin"].iloc[-1] / mt_df["total_margin"].iloc[-2] - 1) * 100
    month_chg = (
        (mt_df["total_margin"].iloc[-1] / mt_df["total_margin"].iloc[0] - 1) * 100
        if len(mt_df) > 20
        else 0
    )
    print(f"日变动: {chg:+.2f}%  期内变动: {month_chg:+.2f}%")

# 资金流向
section("资金流向 (最近数据)")
mf_files = sorted(Path(D / "money_flow").glob("date=*"))
if len(mf_files) >= 2:
    mf1 = pd.read_parquet(mf_files[-1] / "data.parquet")
    mf2 = pd.read_parquet(mf_files[-2] / "data.parquet")
    # 汇总全市场
    for label, mf in [("最新日", mf1), ("前一交易日", mf2)]:
        total_inflow = mf["net_inflow"].sum() / 1e8
        super_large = mf["super_large_net_inflow"].sum() / 1e8
        large = mf["large_net_inflow"].sum() / 1e8
        print(
            f"  {label}: 全市场净流入 {total_inflow:+.1f}亿  超大单 {super_large:+.1f}亿  大单 {large:+.1f}亿"
        )


# ═══════════════════════════════════════════════════════════════
# PART 4: 指数行业构成
# ═══════════════════════════════════════════════════════════════
header("PART 4: 指数行业构成")

# 读取行业分类
ind_dir = PROJECT / "data_cache/market_data/meta/industry"
ind_files = sorted(ind_dir.glob("fetch_date=*")) if ind_dir.exists() else []

if ind_files:
    ind_df = pd.read_parquet(ind_files[-1] / "data.parquet")
    print(f"行业分类列: {ind_df.columns.tolist()}")
    print(f"行业分类样本数: {len(ind_df)}")
    # Use industry_l1 as primary classification
    ind_col = "industry_l1" if "industry_l1" in ind_df.columns else None
    if ind_col:
        print(f"\n前10大行业 (按 {ind_col}):")
        print(ind_df[ind_col].value_counts().head(10).to_string())

# 指数成分
comp_files = sorted(
    Path(PROJECT / "data_cache/market_data/snapshot/index_components").glob("date=*")
)
if len(comp_files) > 0:
    comp_df = pd.read_parquet(comp_files[-1] / "data.parquet")
    print(f"\n指数成分数据: {comp_files[-1].name}")
    print(f"覆盖指数 ({len(comp_df['index_code'].unique())}个):")
    for code in sorted(comp_df["index_code"].unique()):
        cnt = len(comp_df[comp_df["index_code"] == code])
        print(f"  {code}: {cnt}只")

    if ind_files and ind_col:
        comp_with_ind = comp_df.merge(
            ind_df[["symbol", ind_col]], on="symbol", how="left"
        )
        print("\n▶ 主要指数行业分布 (Top 8):")
        target_indices = {
            "000300.SH": "沪深300",
            "000905.SH": "中证500",
            "000688.SH": "科创50",
            "000852.SH": "中证1000",
            "399006.SZ": "创业板指数",
            "000016.SH": "上证50",
        }
        for code, name in target_indices.items():
            sub = comp_with_ind[comp_with_ind["index_code"] == code]
            if len(sub) == 0:
                continue
            ind_count = sub[ind_col].value_counts().head(8)
            total = len(sub)
            print(f"\n  {name} ({code}) 共{total}只成分股:")
            for ind, cnt in ind_count.items():
                pct = cnt / total * 100 if total > 0 else 0
                print(f"    {ind}: {cnt}只 ({pct:.1f}%)")


# ═══════════════════════════════════════════════════════════════
# PART 5: 综合结论
# ═══════════════════════════════════════════════════════════════
header("PART 5: 综合投资建议")

print("""
┌─ 短期 (1-3月) ─────────────────────────────────────────────┐
│  根据近1月/近3月涨幅，判断短期动量。                        │
│  涨得过快+距高点近 → 短期不宜追高                           │
│  涨得合理+资金流入 → 短期可继续持有                         │
└────────────────────────────────────────────────────────────┘
""")

# 短期判断：近3月涨幅 vs 历史高点距离
for c in cols:
    ret3m = ret_df.loc["近3月(63d)", c] if "近3月(63d)" in ret_df.index else np.nan
    ret1m = ret_df.loc["近1月(21d)", c] if "近1月(21d)" in ret_df.index else np.nan
    s = price[c].dropna()
    from_peak = (s.iloc[-1] / s.cummax().iloc[-1] - 1) * 100
    peak_date = s.idxmax()
    days_from_peak = (s.index[-1] - peak_date).days

    risk = "⚠️ 追高风险"
    if from_peak < -15:
        risk = "✅ 低位区域"
    elif from_peak < -5:
        risk = "⚪ 中位"
    elif from_peak < -2:
        risk = "⚡ 接近高点"

    print(
        f"  {c:12s}  近1月 {ret1m:+.1f}%  近3月 {ret3m:+.1f}%  距高点 {from_peak:.1f}% ({days_from_peak}天前)  {risk}"
    )

print("""
┌─ 中长期 (1-3年) ──────────────────────────────────────────┐
│  核心判断依据：                                              │
│  1. 年化收益 + 回撤 → 长期性价比                              │
│  2. PMI/社融方向 → 风格偏好（价值 vs 成长）                   │
│  3. 行业构成 → 科技/消费/周期占比                              │
└────────────────────────────────────────────────────────────┘
""")

# 年化 vs 最大回撤 排序
print("\n▶ 性价比排序 (年化收益 / 最大回撤绝对值):")
perf = []
for c in cols:
    s = price[c].dropna()
    start_v = s.iloc[0]
    end_v = s.iloc[-1]
    days = (s.index[-1] - s.index[0]).days
    if days > 365:
        cagr = (end_v / start_v) ** (365 / days) - 1
        peak = s.cummax()
        max_dd = (s / peak - 1).min()
        ratio = cagr / abs(max_dd) if max_dd != 0 else 0
        perf.append((c, cagr, max_dd, ratio))

perf.sort(key=lambda x: x[3], reverse=True)
for i, (name, cagr, dd, ratio) in enumerate(perf):
    print(
        f"  {i + 1}. {name:12s}  年化 {cagr * 100:6.2f}%  最大回撤 {dd * 100:6.1f}%  效率比 {ratio:.3f}"
    )


# ═══════════════════════════════════════════════════════════════
# PART 6: 科创50 专项分析
# ═══════════════════════════════════════════════════════════════
header("PART 6: 科创50 专项分析")

if "科创50" in cols:
    s = price["科创50"].dropna()
    peak = s.max()
    now = s.iloc[-1]
    from_peak = (now / peak - 1) * 100
    peak_date = s.idxmax()

    ret1m = (now / s.iloc[-min(21, len(s))] - 1) * 100
    ret3m = (now / s.iloc[-min(63, len(s))] - 1) * 100
    ret1y = (now / s.iloc[-min(252, len(s))] - 1) * 100

    start = s.iloc[0]
    days = (s.index[-1] - s.index[0]).days
    cagr = (now / start) ** (365 / days) - 1 if days > 0 else 0

    print(f"""
  科创50 关键数据:
  ─────────────────────────────────────────────
  当前点位:   {now:.2f}
  历史最高:   {peak:.2f}  ({peak_date.date()})
  距高点:     {from_peak:.1f}%
  近1月涨幅:  {ret1m:+.1f}%
  近3月涨幅:  {ret3m:+.1f}%
  近1年涨幅:  {ret1y:+.1f}%
  年化收益:   {cagr * 100:.1f}%
  成立以来:   {(now / start - 1) * 100:.1f}%

  ┌─ 问题1: 短期是否在高点？ ─────────────────────────────┐
  {"  ⚠️ 是的！距历史高点仅 " + f"{abs(from_peak):.1f}%" if from_peak > -5 else "  ✅ 不在高点，距峰值 " + f"{abs(from_peak):.1f}%"}
  {"  近期涨幅极大，追高风险明显" if ret1m > 10 else "  近期涨幅温和" if ret1m < 5 else "  近期有一定涨幅"}
  └────────────────────────────────────────────────────────┘
""")

    # 科创 vs 中证500 相关性
    if "中证500" in cols:
        corr_kc_zz500 = (
            corr_1y.loc["科创50", "中证500"]
            if "科创50" in corr_1y.index and "中证500" in corr_1y.columns
            else np.nan
        )
        print(f"""  ┌─ 问题2: 科创50 vs 中证500 相关性 ────────────────────┐
  │  近1年日收益率相关性: {corr_kc_zz500:.4f}
  │  {"  ★★★ 高度相关(>{0.85})！不建议同时重仓" if corr_kc_zz500 > 0.85 else "  ★★  中度相关，可部分分散配置" if corr_kc_zz500 > 0.7 else "  ★  低相关，可同时配置"}
  └────────────────────────────────────────────────────────┘
""")

    print("""  ┌─ 问题3: 现在是否入手时机？ ──────────────────────────┐
  │  综合判断：看短期位置、资金面、宏观方向               │
  │  如果距高点<5% + 近1月涨幅>10% → 等待回调             │
  │  如果距高点>10% + 资金持续流入 → 可以考虑分批建仓     │
  └────────────────────────────────────────────────────────┘
""")


# ═══════════════════════════════════════════════════════════════
# FINAL: 最大涨幅阶段识别
# ═══════════════════════════════════════════════════════════════
header("附: 各指数近期涨势阶段识别")
print("\n(是否处于'加速赶顶'还是'正常上涨')")

for c in cols:
    s = price[c].dropna()
    # 近1月涨速 vs 近3月涨速 vs 近1年涨速
    if len(s) >= 252:
        v1m = s.iloc[-1] / s.iloc[-21] - 1
        v3m = s.iloc[-1] / s.iloc[-63] - 1
        v6m = s.iloc[-1] / s.iloc[-126] - 1
        v1y = s.iloc[-1] / s.iloc[-252] - 1
        # 判断加速还是减速
        monthly_rate_3m = v3m / 3
        monthly_rate_6m = v6m / 6
        monthly_rate_1y = v1y / 12

        if monthly_rate_3m > monthly_rate_1y * 1.5:
            phase = "🔥 加速上涨"
        elif monthly_rate_3m < monthly_rate_1y * 0.5:
            phase = "🐢 涨速放缓"
        else:
            phase = "➡️  匀速上漲"

        print(
            f"  {c:12s}  月均涨速: 近3月{monthly_rate_3m * 100:+.1f}%  近6月{monthly_rate_6m * 100:+.1f}%  近1年{monthly_rate_1y * 100:+.1f}%  {phase}"
        )

print(f"\n{'=' * 70}")
print(f"  报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print(f"{'=' * 70}")
