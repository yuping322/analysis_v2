import os

import pandas as pd
from scipy import stats

DATA_DIR = "data_cache/ml_data/factors_all/2026"
dates = ["20260622", "20260625", "20260626"]

dfs = {}
for d in dates:
    f = os.path.join(DATA_DIR, f"factors_{d}.csv")
    df = pd.read_csv(f, low_memory=False)
    df = df.loc[:, ~df.columns.duplicated()]
    # lowercase all column names for case-insensitive access
    df.columns = [c.lower() for c in df.columns]
    dfs[d] = df

td = dfs["20260626"]
yd = dfs["20260625"]
wd = dfs["20260622"]

# Print actual column names for key indicators
for col in [
    "rsi_14",
    "bias20",
    "bias_20",
    "roc20",
    "roc_20",
    "macdc",
    "boll_up",
    "variance20",
    "beta",
    "momentum",
    "earnings_to_price_ratio",
    "book_to_price_ratio",
]:
    found = [c for c in td.columns if col in c]
    if found:
        pass

print(f"{'=' * 70}")
print("  A股因子数据洞察报告 (2026-06-22 ~ 2026-06-26)")
print(f"{'=' * 70}")

# ── 1. Market Status ──
print(f"\n{'─' * 70}")
print("一、市场整体状态")
print(f"{'─' * 70}")
print(f"{'指标':<24} {'06-22':>10} {'06-25':>10} {'06-26':>10} {'解读'}")
print(f"{'─' * 70}")

rows = [
    (
        "CCI超买>100%",
        "cci20",
        100,
        "gt",
        "pct",
        ".1f",
        lambda s: "过热" if s > 25 else ("偏高" if s > 15 else "正常"),
    ),
    (
        "CCI超卖<-100%",
        "cci20",
        -100,
        "lt",
        "pct",
        ".1f",
        lambda s: "超卖明显" if s > 10 else "正常",
    ),
    (
        "MACD多头%",
        "macdc",
        0,
        "gt",
        "pct",
        ".1f",
        lambda s: "多头主导" if s > 60 else ("空头主导" if s < 40 else "均衡"),
    ),
    (
        "BIAS20>0%",
        "bias20",
        0,
        "gt",
        "pct",
        ".1f",
        lambda s: "强势" if s > 50 else "弱势",
    ),
    (
        "ROC20强势>15%",
        "roc20",
        15,
        "gt",
        "pct",
        ".1f",
        lambda s: "动量强" if s > 20 else "动量弱",
    ),
    (
        "ROC20中位数",
        "roc20",
        None,
        None,
        "median",
        ".2f",
        lambda s: "上升趋势" if s > 0 else "下降趋势",
    ),
    ("BOLL宽度均值", None, None, None, "boll_width", ".3f", None),
    ("20D波动率(方差)中位数", "variance20", None, None, "median", ".4f", None),
]

for label, col, thresh, op, mode, fmt, thresh_desc in rows:
    vals = []
    for df in [wd, yd, td]:
        if mode == "boll_width":
            bw = (df["boll_up"] - df["boll_down"]).dropna() / df["close"].dropna()
            vals.append(bw.mean())
        elif mode == "pct":
            v = df[col].dropna()
            vals.append(
                100 * (v > thresh).sum() / len(v)
                if op == "gt"
                else 100 * (v < thresh).sum() / len(v)
            )
        elif mode == "median":
            vals.append(df[col].dropna().median())
    interp = thresh_desc(vals[2]) if thresh_desc and callable(thresh_desc) else ""
    s = [f"{v:{fmt}}" for v in vals]
    print(f"{label:<24} {s[0]:>10}  {s[1]:>10}  {s[2]:>10}  {interp}")

macd_latest = td["macdc"].dropna()
roc_latest = td["roc20"].dropna()
bias_latest = td["bias20"].dropna()
cci_latest = td["cci20"].dropna()

print(
    f"\n综合判断：CCI中位数{cci_latest.median():.1f}，MACD多头{100 * (macd_latest > 0).sum() / len(macd_latest):.1f}%，ROC20中位数{roc_latest.median():.2f}，BIAS20>0占比{100 * (bias_latest > 0).sum() / len(bias_latest):.1f}%。"
)

# ── 2. Valuation ──
print(f"\n{'─' * 70}")
print("二、估值结构")
print(f"{'─' * 70}")
print(f"{'指标':<24} {'06-22':>10} {'06-25':>10} {'06-26':>10}")
print(f"{'─' * 70}")


def ep_to_pe(v):
    """Convert E/P to P/E, filter positive only."""
    pe = 1.0 / v
    return pe[(pe > 0) & (pe < 1000)]


val_items = [
    ("PE(TTM)均值(盈利)", None, ".1f", "pe_mean"),
    ("PE(TTM)中位数(盈利)", None, ".1f", "pe_median"),
    ("低PE(<20)%", None, ".1f", "pe_pct_lt_20"),
    ("高PE(>50)%", None, ".1f", "pe_pct_gt_50"),
    ("PB均值(正资产)", None, ".2f", "pb_mean"),
    ("PB中位数(正资产)", None, ".2f", "pb_median"),
    ("市值均值(亿)", "market_cap", ".1f", "mean_cap"),
    ("市值中位数(亿)", "market_cap", ".1f", "median_cap"),
]

for label, col, fmt, mode in val_items:
    vals = []
    for df in [wd, yd, td]:
        if mode == "pe_mean":
            pe = ep_to_pe(df["earnings_to_price_ratio"].dropna())
            vals.append(pe.mean() if len(pe) > 0 else 0)
        elif mode == "pe_median":
            pe = ep_to_pe(df["earnings_to_price_ratio"].dropna())
            vals.append(pe.median() if len(pe) > 0 else 0)
        elif mode == "pe_pct_lt_20":
            pe = ep_to_pe(df["earnings_to_price_ratio"].dropna())
            vals.append(100 * (pe < 20).sum() / len(pe) if len(pe) > 0 else 0)
        elif mode == "pe_pct_gt_50":
            pe = ep_to_pe(df["earnings_to_price_ratio"].dropna())
            vals.append(100 * (pe > 50).sum() / len(pe) if len(pe) > 0 else 0)
        elif mode == "pb_mean":
            bp = df["book_to_price_ratio"].dropna()
            pb = 1.0 / bp[bp > 0]
            vals.append(pb.mean() if len(pb) > 0 else 0)
        elif mode == "pb_median":
            bp = df["book_to_price_ratio"].dropna()
            pb = 1.0 / bp[bp > 0]
            vals.append(pb.median() if len(pb) > 0 else 0)
        elif "cap" in mode:
            v = df[col].dropna() / 1e8
            vals.append(v.mean() if "mean" in mode else v.median())
    s = [f"{v:{fmt}}" for v in vals]
    print(f"{label:<24} {s[0]:>10}  {s[1]:>10}  {s[2]:>10}")

# compute PE from E/P ratio (1 / earnings_to_price_ratio), filter positive only
ep = td["earnings_to_price_ratio"].dropna()
pe_computed = 1.0 / ep[ep > 0]
pb_col = td["book_to_price_ratio"].dropna()
pb_computed = 1.0 / pb_col[pb_col > 0]

mc = td["market_cap"].dropna()
pe_med = pe_computed.median() if len(pe_computed) > 0 else float("nan")
pb_med = pb_computed.median() if len(pb_computed) > 0 else float("nan")
lo_pe_pct = (
    100 * (pe_computed < 20).sum() / len(pe_computed) if len(pe_computed) > 0 else 0
)
hi_pe_pct = (
    100 * (pe_computed > 50).sum() / len(pe_computed) if len(pe_computed) > 0 else 0
)
print(
    f"\n解读：PE中位数{pe_med:.1f}(盈利公司)，低PE(<20)占{lo_pe_pct:.1f}%，高PE(>50)占{hi_pe_pct:.1f}%，PB中位数{pb_med:.2f}，市值中位数{mc.median() / 1e8:.1f}亿。"
)

# ── 3. Barra ──
print(f"\n{'─' * 70}")
print("三、Barra风格暴露")
print(f"{'─' * 70}")
print(f"{'风格因子':<24} {'06-22':>10} {'06-25':>10} {'06-26':>10} {'变化趋势'}")
print(f"{'─' * 70}")

for label, col, fmt in [
    ("Beta(raw)", "raw_beta", ".3f"),
    ("Value(Book-to-Price)", "book_to_price_ratio", ".3f"),
    ("Momentum", "momentum", ".4f"),
    ("Size(市值亿)", "market_cap", ".1f"),
]:
    vals = []
    for df in [wd, yd, td]:
        v = df[col].dropna()
        if col == "market_cap":
            v = v / 1e8
        vals.append(v.mean())
    trend = "↑" if vals[2] > vals[0] else ("↓" if vals[2] < vals[0] else "→")
    pct_chg = (vals[2] / vals[0] - 1) * 100 if vals[0] != 0 else 0
    s = [f"{v:{fmt}}" for v in vals]
    print(f"{label:<24} {s[0]:>10}  {s[1]:>10}  {s[2]:>10}  {trend} ({pct_chg:+.1f}%)")

# ── 4. Volatility ──
v = td["variance20"].dropna()
q33, q67 = v.quantile(0.33), v.quantile(0.67)
print(f"\n{'─' * 70}")
print("四、波动率聚类")
print(f"{'─' * 70}")
print(f"低波动(Q33以下): <{q33:.4f} → {100 * (v < q33).sum() / len(v):.1f}%")
print(
    f"中波动(Q33-Q67): [{q33:.4f}, {q67:.4f}] → {100 * ((v >= q33) & (v <= q67)).sum() / len(v):.1f}%"
)
print(f"高波动(Q67以上): >{q67:.4f} → {100 * (v > q67).sum() / len(v):.1f}%")

# ── 5. Factor IC ──
key_factors = [
    "bias20",
    "bias60",
    "bias10",
    "bias5",
    "macdc",
    "boll_up",
    "boll_down",
    "atr14",
    "beta",
    "raw_beta",
    "book_to_price_ratio",
    "variance20",
    "variance60",
    "variance120",
    "momentum",
    "roc6",
    "roc12",
    "roc60",
    "roc120",
    "cci20",
    "cci88",
    "cci15",
    "bbic",
    "psy",
    "ar",
    "arbr",
    "br",
    "vr",
    "cr20",
    "emac12",
    "emac20",
    "emac26",
    "emac120",
    "emac10",
    "mac10",
    "mac20",
    "mac60",
    "mac120",
    "mac5",
    "degm",
    "degm_8y",
    "roe_ttm",
    "money_flow_20",
    "wvad",
    "mawvad",
    "bull_power",
    "bear_power",
    "plrc6",
    "plrc12",
    "plrc24",
    "trix5",
    "trix10",
    "sharpe_ratio_20",
    "sharpe_ratio_60",
    "average_share_turnover_quarterly",
    "vroc6",
    "vroc12",
    "mass",
    "skewness20",
    "skewness60",
    "kurtosis20",
    "kurtosis60",
    "davol5",
    "davol10",
    "davol20",
    "mfi14",
]

existing_factors = [f for f in key_factors if f in td.columns]
merged = td[["instrument", "roc20"]].copy()
for f in existing_factors:
    merged[f] = td[f].values

merged = merged.dropna()

ic_results = []
for f in existing_factors:
    x = merged[f].dropna()
    y = merged.loc[x.index, "roc20"]
    if len(x) > 30 and x.std() > 0 and y.std() > 0:
        ic, pval = stats.spearmanr(x, y)
        ic_results.append({"factor": f, "ic": ic, "abs_ic": abs(ic), "pval": pval})

ic_df = pd.DataFrame(ic_results).sort_values("abs_ic", ascending=False)

print(f"\n{'─' * 70}")
print("五、因子IC分析（选股能力排序，使用ROC20为收益代理）")
print(f"{'─' * 70}")
print(f"{'排名':>4} {'因子':<28} {'IC':>8} {'|IC|':>8} {'p值':>8} {'含义'}")
print(f"{'─' * 70}")

for i, row in ic_df.head(15).iterrows():
    f = row["factor"]
    ic = row["ic"]
    abs_ic = row["abs_ic"]
    pval = row["pval"]
    if "bias" in f or "ema" in f or ("mac" in f and f != "macdc"):
        meaning = "趋势跟随" if ic > 0 else "反转"
    elif "roc" in f or "vroc" in f or "momentum" in f or "plrc" in f or "trix" in f:
        meaning = "动量" if ic > 0 else "反转"
    elif f in ("ar", "arbr", "br", "psy", "vr", "cr20"):
        meaning = "情绪" if ic > 0 else "情绪(负)"
    elif "sharpe" in f:
        meaning = "风险调整收益"
    elif "variance" in f or "volatility" in f or "skewness" in f or "kurtosis" in f:
        meaning = "波动率" if ic > 0 else "低波"
    elif "cci" in f:
        meaning = "超买超卖"
    elif "degm" in f:
        meaning = "成长动量"
    elif "roe" in f:
        meaning = "盈利能力"
    elif "book_to_price" in f:
        meaning = "价值"
    elif "atr" in f:
        meaning = "波动幅度"
    elif "beta" in f:
        meaning = "市场敏感" if ic > 0 else "低Beta"
    elif "money_flow" in f or "wvad" in f or "mawvad" in f:
        meaning = "资金流"
    elif "bull_power" in f:
        meaning = "多头强度"
    elif "bear_power" in f:
        meaning = "空头强度"
    elif "davol" in f:
        meaning = "量价背离"
    elif "mfi" in f:
        meaning = "资金流向"
    elif "mass" in f:
        meaning = "价格形态"
    elif "macdc" in f:
        meaning = "趋势"
    else:
        meaning = ""
    print(f"{i + 1:>4} {f:<28} {ic:>8.4f} {abs_ic:>8.4f} {pval:>8.4f} {meaning}")

# ── 6. Beta ──
beta_raw = td["raw_beta"].dropna()
print(f"\n{'─' * 70}")
print("六、Beta风格分析 (raw_beta)")
print(f"{'─' * 70}")
print(f"Beta均值 = {beta_raw.mean():.3f}, 中位数 = {beta_raw.median():.3f}")

low_r = 100 * (beta_raw < 0.8).sum() / len(beta_raw)
mid_r = 100 * ((beta_raw >= 0.8) & (beta_raw <= 1.2)).sum() / len(beta_raw)
high_r = 100 * (beta_raw > 1.2).sum() / len(beta_raw)
print(f"低Beta(<0.8): {low_r:.1f}%")
print(f"中Beta(0.8-1.2): {mid_r:.1f}%")
print(f"高Beta(>1.2): {high_r:.1f}%")

roc75 = td["roc20"].quantile(0.75)
defensive = td[(td["raw_beta"] < 0.8) & (td["roc20"] > roc75)].sort_values(
    "roc20", ascending=False
)
print("\n防御型强势股TOP 5（低Beta高ROC20）:")
print(f"{'股票':<10} {'Beta':>8} {'ROC20%':>8} {'市值(亿)':>10}")
for _, row in defensive.head(5).iterrows():
    inst = str(row["instrument"])[-6:]
    print(
        f"{inst:<10} {row['raw_beta']:>8.3f} {row['roc20']:>8.2f} {row['market_cap'] / 1e8:>10.1f}"
    )

# ── 7. Overbought/Oversold via CCI ──
oversold_cci = td[td["cci20"] < -100].sort_values("cci20")
overbought_cci = td[td["cci20"] > 100].sort_values("cci20", ascending=False)
print(f"\n{'─' * 70}")
print("七、CCI超买超卖信号")
print(f"{'─' * 70}")
print(f"CCI>100(超买): {len(overbought_cci)}只 | CCI<-100(超卖): {len(oversold_cci)}只")

print("\n超卖反弹机会 (CCI<-100, TOP 10):")
if len(oversold_cci) > 0:
    print(f"{'股票':<10} {'CCI20':>8} {'ROC20%':>8} {'市值(亿)':>10}")
    for _, row in oversold_cci.head(10).iterrows():
        inst = str(row["instrument"])[-6:]
        print(
            f"{inst:<10} {row['cci20']:>8.1f} {row['roc20']:>8.2f} {row['market_cap'] / 1e8:>10.1f}"
        )
else:
    print("无")

print("\n超买预警 (CCI>100, TOP 10):")
if len(overbought_cci) > 0:
    print(f"{'股票':<10} {'CCI20':>8} {'ROC20%':>8} {'市值(亿)':>10}")
    for _, row in overbought_cci.head(10).iterrows():
        inst = str(row["instrument"])[-6:]
        print(
            f"{inst:<10} {row['cci20']:>8.1f} {row['roc20']:>8.2f} {row['market_cap'] / 1e8:>10.1f}"
        )

# ── 8. Strongest/Weakest ──
print(f"\n{'─' * 70}")
print("八、最强/最弱股票（按ROC20排序）")
print(f"{'─' * 70}")
strong = td.nlargest(5, "roc20")
weak = td.nsmallest(5, "roc20")
print("\nTOP 5（最强）:")
print(f"{'股票':<10} {'ROC20%':>8} {'动量':>8} {'市值(亿)':>10}")
for _, row in strong.iterrows():
    inst = str(row["instrument"])[-6:]
    print(
        f"{inst:<10} {row['roc20']:>8.2f} {row['momentum']:>8.2f} {row['market_cap'] / 1e8:>10.1f}"
    )
print("\nBOTTOM 5（最弱）:")
print(f"{'股票':<10} {'ROC20%':>8} {'动量':>8} {'市值(亿)':>10}")
for _, row in weak.iterrows():
    inst = str(row["instrument"])[-6:]
    print(
        f"{inst:<10} {row['roc20']:>8.2f} {row['momentum']:>8.2f} {row['market_cap'] / 1e8:>10.1f}"
    )

# ── 9. Summary ──
print(f"\n{'─' * 70}")
print("九、综合结论与策略建议")
print(f"{'─' * 70}")

macd_bull = 100 * (macd_latest > 0).sum() / len(macd_latest)
roc_med = roc_latest.median()
bias_pct = 100 * (bias_latest > 0).sum() / len(bias_latest)
cci_med = cci_latest.median()

print(
    f"\n当前市场特征：CCI中位数{cci_med:.1f}，MACD多头占比{macd_bull:.1f}%，ROC20中位数{roc_med:.2f}，BIAS20>0占比{bias_pct:.1f}%。"
)
if cci_med > 100:
    print("→ 市场过热(CCI中位数>100)，注意回调风险")
elif cci_med < -100:
    print("→ 市场超卖(CCI中位数<-100)，孕育反弹机会")
elif macd_bull > 60:
    print("→ MACD多头主导，趋势偏多")
elif macd_bull < 40:
    print("→ MACD空头主导，趋势偏空")
else:
    print("→ 市场中性偏稳")
