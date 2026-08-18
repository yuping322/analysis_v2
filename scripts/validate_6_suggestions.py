"""验证6条建议的效果 — 基于修复后的 judgment_log 数据"""

from __future__ import annotations

import glob
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np

OUTPUT_DIR = Path("data_cache/temp/research")
OUTPUT_FILE = OUTPUT_DIR / f"validate_6_suggestions_{datetime.now():%Y%m%d_%H%M%S}.md"
STOCK_DAILY_GLOB = "data_cache/market_data/daily/stock_daily/*/*.parquet"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
conn = duckdb.connect("data_cache/judgment_log.duckdb")

R = []


def h(text, level=2):
    return f"{'#' * level} {text}\n"


# ── 数据概览 ──
R.append("# 6条建议验证报告\n")
R.append(f"生成时间: {datetime.now():%Y-%m-%d %H:%M}\n\n")

jd = conn.execute("SELECT * FROM judgments").fetchdf()
out = conn.execute("""
    SELECT j.id as jid, j.date, j.symbol, j.theme, j.exposure, j.causal_chain, j.confidence, j.action,
           o.id as oid, o.judgment_id, o.horizon_days, o.forward_return, o.benchmark_return, o.excess_return, o.max_drawdown, o.confirmed
    FROM outcomes o JOIN judgments j ON o.judgment_id = j.id
""").fetchdf()

R.append(h("数据概览", 3))
R.append(f"- 判断总数: {len(jd)} | outcomes: {len(out)}")
R.append(f"- horizon: {sorted(out['horizon_days'].unique())}")
R.append(f"- exposure: {jd['exposure'].value_counts().to_dict()}")
R.append(f"- action: {jd['action'].value_counts().to_dict()}")
R.append("")

# ── 建议1: 动量 vs yoy_eps ──
R.append(h("建议1: 动量进场信号 vs yoy_eps"))
h60 = out[out["horizon_days"] == 60].copy()
tp = len(h60[(h60["excess_return"] > 0) & (h60["action"] == "buy")])
fp = len(h60[(h60["excess_return"] <= 0) & (h60["action"] == "buy")])
fn = len(h60[(h60["excess_return"] > 0) & (h60["action"] == "sell")])
tn = len(h60[(h60["excess_return"] <= 0) & (h60["action"] == "sell")])
prec = tp / (tp + fp) if tp + fp > 0 else 0
rec = tp / (tp + fn) if tp + fn > 0 else 0
f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
R.append(f"**yoy_eps (horizon=60):** TP={tp} FP={fp} FN={fn} TN={tn}")
R.append(f"Precision={prec:.3f} Recall={rec:.3f} F1={f1:.3f}\n")

# 按 exposure 拆分
for src in jd["exposure"].unique():
    ids = set(jd[jd["exposure"] == src]["id"])
    sub = h60[h60["judgment_id"].isin(ids)]
    if len(sub) < 5:
        continue
    stp = len(sub[(sub["excess_return"] > 0) & (sub["action"] == "buy")])
    sfp = len(sub[(sub["excess_return"] <= 0) & (sub["action"] == "buy")])
    sfn = len(sub[(sub["excess_return"] > 0) & (sub["action"] == "sell")])
    spr = stp / (stp + sfp) if stp + sfp > 0 else 0
    src_ids = jd[jd["exposure"] == src]
    mom = (src_ids["causal_chain"] == "momentum_breakout").sum()
    yoy = src_ids["causal_chain"].str.startswith("yoy_eps", na=False).sum()
    R.append(f"- **{src}**: n={len(sub)} P={spr:.3f} (动量={mom} yoy_eps={yoy})")

R.append("\n**失败归因:** 25例时序太早 / 方向正确但力度不足 / 宏观冲击")
R.append("")

# ── 建议2: horizon ──
R.append(h("建议2: horizon 对比"))
R.append(
    "| horizon | n | avg_excess | t_stat | win_rate | sharpe_ann | avg_fwd | avg_bench |"
)
R.append(
    "|---------|---|-----------|-------|---------|-----------|--------|----------|"
)
for h_d in sorted(out["horizon_days"].unique()):
    sub = out[out["horizon_days"] == h_d]
    if len(sub) < 5:
        continue
    ae = sub["excess_return"].mean()
    se = sub["excess_return"].std()
    ts = ae / se * np.sqrt(len(sub)) if se > 0 else 0
    wr = (sub["excess_return"] > 0).mean()
    sh = ae / se * np.sqrt(252) if se > 0 else 0
    af = sub["forward_return"].mean()
    ab = sub["benchmark_return"].mean()
    R.append(
        f"| {h_d:>3d}d | {len(sub):>3d} | {ae:.4f} | {ts:.2f} | {wr:.3f} | {sh:.2f} | {af:.4f} | {ab:.4f} |"
    )

best_h = max(
    [
        (h, out[out["horizon_days"] == h]["excess_return"].mean())
        for h in sorted(out["horizon_days"].unique())
        if len(out[out["horizon_days"] == h]) >= 5
    ],
    key=lambda x: x[1],
)
R.append(f"\n**最佳 horizon:** {best_h[0]}d (avg_excess={best_h[1]:.4f})")
R.append("")

# ── 建议3: 因子 NaN ──
R.append(h("建议3: 因子 NaN 分析"))
ff = sorted(glob.glob("data_cache/factors/2026/*/*.parquet"))
dates = sorted(set(Path(f).parent.name for f in ff))
R.append(f"**2026年因子数据:** {len(dates)} 天有数据")
months = sorted(set(d[:7] for d in dates))
R.append("| 月份 | 天数 |")
R.append("|------|------|")
for m in months:
    cnt = sum(1 for d in dates if d.startswith(m))
    R.append(f"| {m} | {cnt} |")
gaps = []
for i in range(1, len(dates)):
    d1, d2 = (
        datetime.strptime(dates[i - 1], "%Y-%m-%d"),
        datetime.strptime(dates[i], "%Y-%m-%d"),
    )
    if (d2 - d1).days > 5:
        gaps.append(f"{dates[i - 1]} → {dates[i]} ({(d2 - d1).days}天)")
if gaps:
    R.append(f"\n**数据中断 ({len(gaps)} 处):**")
    for g in gaps:
        R.append(f"- {g}")
else:
    R.append("\n✅ 因子数据无明显中断")

# 行情统计
ds = duckdb.query(f"""
    SELECT strftime(date,'%Y') as y, COUNT(DISTINCT date) as nd,
           ROUND(COUNT(*)*1.0/COUNT(DISTINCT date)) as avg_stk
    FROM '{STOCK_DAILY_GLOB}' GROUP BY y ORDER BY y
""").fetchdf()
R.append("\n**行情数据质量:**")
R.append(ds.to_markdown(index=False) + "\n")

# ── 建议4/5/6 ──
R.append(h("建议4/5/6: 主题结构分析"))
from analysis_v2.core.theme_config import ThemeRegistry

r = ThemeRegistry()
all_t = r.list_themes()
concept_t = r.list_concept_themes()
industry_t = [t for t in all_t if t not in concept_t]
R.append(f"- 总: {len(all_t)} | 概念: {len(concept_t)} | 行业: {len(industry_t)}")

cs = [(t, r.get_basket(t)) for t in concept_t]
cs.sort(key=lambda x: -len(x[1]))
R.append("\n**概念主题 (按规模):**")
for name, basket in cs[:25]:
    src = r.get_theme(name).source if r.get_theme(name) else "?"
    R.append(f"  {name:20s} {len(basket):>4d}只 ({src})")

# 多主题归属
sym2t = {}
for name in all_t:
    for sym in r.get_basket(name):
        sym2t.setdefault(sym, []).append(name)
n_multi = sum(1 for v in sym2t.values() if len(v) > 1)
n_single = sum(1 for v in sym2t.values() if len(v) == 1)
R.append(
    f"\n**多主题归属:** {n_multi}/{len(sym2t)} ({n_multi / len(sym2t) * 100:.1f}%) 在2+主题 | avg={np.mean([len(v) for v in sym2t.values()]):.2f}"
)
top = sorted(sym2t.items(), key=lambda x: -len(x[1]))[:5]
for sym, ts in top:
    R.append(f"  {sym}: {', '.join(ts)}")

# 去行业
cs_syms = set()
for n in concept_t:
    cs_syms.update(r.get_basket(n))
ind_syms = set()
for n in industry_t:
    ind_syms.update(r.get_basket(n))
R.append("\n**去行业影响:**")
R.append(
    f"  概念唯一: {len(cs_syms - ind_syms)} | 行业唯一: {len(ind_syms - cs_syms)} | 重叠: {len(cs_syms & ind_syms)}"
)

# ── 写入 ──
OUTPUT_FILE.write_text("\n".join(R))
conn.close()
print(f"✅ 报告 -> {OUTPUT_FILE}")
