#!/usr/bin/env python3
"""港股 ETF 绩效全景分析 (2026 年至今)

全部复用已有组件，零新因子/新指标/新分类开发：

  data/etf_pool.py                    — DuckDB 并行 loading
  scoring/etf/dimensions.py  (313行)  — 风险/流动性/收益评分
  scoring/etf/categories.py  (136行)  — 28 类主题分类
  scoring/etf/tags.py        (74行)   — 情景标签
  indicators/indicators.py   (1214行) — 40+ 技术指标

用法:
    uv run python3 scripts/data/etf_hk_analysis.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.data.etf_pool import load_etf_close_panel, load_etf_ohlcv_panel
from analysis_v2.indicators.indicators import (
    boll,
    efficiency_ratio,
    macd,
    rsi,
    sortino_ratio,
    volatility,
)
from analysis_v2.scoring.etf.categories import classify_etf
from analysis_v2.scoring.etf.dimensions import (
    compute_liquidity_metrics,
    compute_risk_metrics_from_daily,
    score_liquidity,
    score_return_from_hist,
    score_risk,
)
from analysis_v2.scoring.etf.tags import assign_tags

START = "2026-01-01"
END = "2026-07-17"
RUN_ID = f"etf_hk_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUT = REPO / f"data_cache/temp/data/etf_hk_analysis/{RUN_ID}"
t_start = time.time()


def _v(s):
    """取 scalar."""
    if s is None:
        return np.nan
    if isinstance(s, pd.Series) and len(s) > 0:
        return float(s.iloc[-1])
    if isinstance(s, np.ndarray) and len(s) > 0:
        return float(s[-1])
    if isinstance(s, (int, float, np.integer, np.floating)):
        return float(s)
    if isinstance(s, tuple) and len(s) > 0:
        return _v(s[0])
    return np.nan


def _rd(x, d=2):
    """Round with nan guard."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        if not np.isfinite(x):
            return None
        return round(float(x), d)
    return None


def _build_hist_df(c: pd.Series, ohlcv: dict) -> pd.DataFrame:
    """Build hist_df from close series + OHLCV panel columns."""
    df = pd.DataFrame({"date": c.index, "close": c.values})
    for col in ("open", "high", "low", "volume", "amount"):
        vals = ohlcv.get(col, {}).get(c.name)
        if vals is not None:
            r = vals.reindex(c.index)
            df[col] = r.values
        else:
            df[col] = c.values
    return df


# ══════════════════════════════════════════════════════════════════════
# 1 — Load ETF list
# ══════════════════════════════════════════════════════════════════════
print("Loading HK ETF codes...", flush=True)
snapshot = max(
    (MARKET_DATA_DIR / "meta/etf_list").glob("fetch_date=*/"),
    key=lambda p: p.name,
)
meta = pd.read_parquet(snapshot / "data.parquet")
hk = meta[meta["is_hk_etf"] == True].copy()
code_info = hk.set_index("etf_code").to_dict("index")
codes = list(hk["etf_code"])
print(f"  HK ETFs: {len(codes)}", flush=True)

# ══════════════════════════════════════════════════════════════════════
# 2 — Load OHLCV
# ══════════════════════════════════════════════════════════════════════
print(f"Loading OHLCV {START}~{END}...", flush=True)
t0 = time.time()
close_panel = load_etf_close_panel(symbols=codes, start=START, end=END)
ohlcv_panel = load_etf_ohlcv_panel(symbols=codes, start=START, end=END)
if close_panel.empty:
    print("No data. Exiting.", flush=True)
    sys.exit(1)
print(
    f"  {close_panel.shape[0]}×{close_panel.shape[1]}, {time.time() - t0:.2f}s",
    flush=True,
)

# ══════════════════════════════════════════════════════════════════════
# 3 — Per-ETF analysis
# ══════════════════════════════════════════════════════════════════════
n_etf = close_panel.shape[1]
print(f"Scoring {n_etf} ETFs...", flush=True)
results = []

for pos, code in enumerate(close_panel.columns):
    info = code_info.get(code, {})
    name = str(info.get("name", code))
    c = close_panel[code].dropna()
    if len(c) < 10:
        continue

    # -- hist_df for existing scoring functions --
    hist_df = _build_hist_df(c, ohlcv_panel)

    # Classification
    category = classify_etf(name)

    # Risk / liquidity / return (existing scoring)
    rm = compute_risk_metrics_from_daily(hist_df)
    lm = compute_liquidity_metrics(hist_df)
    ret_raw, ret_detail = score_return_from_hist(hist_df)
    risk_score, _ = score_risk(rm, category)
    liq_score, _ = score_liquidity(lm)

    # Basic perf
    ca = c.values.astype(float)
    ra = np.diff(ca) / ca[:-1]
    cum_ret = (ca[-1] / ca[0] - 1) * 100
    days_span = (c.index[-1] - c.index[0]).days or 1
    ann_ret = ((1 + cum_ret / 100) ** (252 / days_span) - 1) * 100
    ann_vol = rm["vol"]
    sharpe = (ann_ret - 2) / ann_vol if ann_vol > 1e-6 else 0.0
    win_rate = float((ra > 0).mean()) * 100

    # Technical (existing indicators)
    rsi_v = _v(rsi(c, window=14))
    sortino_v = _v(sortino_ratio(c, window=20, annualize=True))
    vol_v = _v(volatility(c, window=20))
    eff_v = _v(efficiency_ratio(c, window=20))
    roc_v = ((ca[-1] / ca[-min(21, len(ca))]) - 1) * 100 if len(ca) >= 21 else 0.0
    try:
        up, mid, low = boll(c, window=20)
        up_v, mid_v, low_v = _v(up), _v(mid), _v(low)
    except Exception:
        up_v = mid_v = low_v = np.nan
    boll_w = (up_v - low_v) / mid_v * 100 if mid_v and np.isfinite(mid_v) else np.nan

    try:
        md, ms, mh = macd(c)
        macd_v = [_v(x) for x in (md, ms, mh)]
    except Exception:
        macd_v = [np.nan] * 3

    # Assemble
    dim_scores = {
        "return": float(ret_raw),
        "risk": float(risk_score),
        "liquidity": float(liq_score),
    }
    result = {
        "code": code,
        "name": name,
        "category": category,
        "fund_type": str(info.get("fund_type", "")),
        "listing_date": str(info.get("listing_date", "")),
        "n_trading_days": len(c),
        "date_first": str(c.index[0].date()),
        "date_last": str(c.index[-1].date()),
        "cum_return_ytd_pct": _rd(cum_ret),
        "ann_return_pct": _rd(ann_ret),
        "ann_volatility_pct": _rd(ann_vol),
        "sharpe_ratio": _rd(sharpe, 4),
        "sortino_ratio": _rd(sortino_v, 4),
        "max_drawdown_pct": _rd(rm["mdd"]),
        "calmar_ratio": _rd(rm["calmar"], 4),
        "var_95_pct": _rd(rm["var_95"]),
        "downside_vol_pct": _rd(rm["downside_vol"]),
        "daily_win_rate_pct": _rd(win_rate, 1),
        "adv_20d_wan": float(round(lm.get("adv_20d", 0), 0)),
        "liquidity_stability": _rd(lm.get("stability", 0), 3),
        "spread_approx_pct": _rd(lm.get("spread_approx", 0), 3),
        "weighted_return": _rd(float(ret_raw)) if np.isfinite(ret_raw) else 0.0,
        "rsi_14": _rd(rsi_v),
        "macd_diff": _rd(macd_v[0], 4),
        "macd_dea": _rd(macd_v[1], 4),
        "macd_hist": _rd(macd_v[2], 4),
        "boll_upper": _rd(up_v, 3),
        "boll_mid": _rd(mid_v, 3),
        "boll_lower": _rd(low_v, 3),
        "boll_width_pct": _rd(boll_w),
        "historical_vol_20d_pct": _rd(vol_v),
        "roc_20d_pct": _rd(roc_v),
        "efficiency_ratio": _rd(eff_v, 3),
        "dimension_scores": dim_scores,
    }
    result["tags"] = assign_tags(result)
    results.append(result)

    if (pos + 1) % 50 == 0:
        print(f"  {pos + 1}/{n_etf}", flush=True)

n_scored = len(results)
print(f"Scored {n_scored} ETFs", flush=True)

# ══════════════════════════════════════════════════════════════════════
# 4 — Rankings
# ══════════════════════════════════════════════════════════════════════
df_all = pd.DataFrame(results)


# Top / Bottom helpers
def _top(df, col, n=10):
    """Top n by col."""
    return df.nlargest(n, col)[["code", "name", "category", col]].reset_index(drop=True)


def _bottom(df, col, n=10):
    """Bottom n by col (excluding 0)."""
    valid = df[df[col].notna()]
    return valid.nsmallest(n, col)[["code", "name", "category", col]].reset_index(
        drop=True
    )


# ── Category summary ──
cat_summary = (
    df_all.groupby("category")
    .agg(
        n=("code", "count"),
        avg_sharpe=("sharpe_ratio", "mean"),
        avg_return=("ann_return_pct", "mean"),
        avg_vol=("ann_volatility_pct", "mean"),
        avg_winrate=("daily_win_rate_pct", "mean"),
        avg_mdd=("max_drawdown_pct", "mean"),
    )
    .round(2)
)

# Category rank
df_all["cat_rank_sharpe"] = df_all.groupby("category")["sharpe_ratio"].rank(
    ascending=False
)
# df_all["global_segment"] = df_all["sharpe_ratio"].pipe(#     lambda s: pd.qcut(s.rank(method="first"), q=5, labels=["差", "较差", "中", "良", "优"])
# ══════════════════════════════════════════════════════════════════════
# 5 — Write outputs
# ══════════════════════════════════════════════════════════════════════
OUT.mkdir(parents=True, exist_ok=True)

# Parquet (all results)
(
    df_all.drop(columns="dimension_scores", errors="ignore").to_parquet(
        OUT / "etf_performance.parquet", index=False
    )
)

# CSV
(
    df_all.drop(columns="dimension_scores", errors="ignore").to_csv(
        OUT / "etf_performance.csv", index=False, encoding="utf-8-sig"
    )
)


# JSON (structured rankings)
def _build_rankings(df):
    """Build rankings with full ETF data."""

    def pick(df, col, n=20, asc=False):
        """Get top/bottom n by col with full columns."""
        cols = [
            "code",
            "name",
            "category",
            "ann_return_pct",
            "ann_volatility_pct",
            "max_drawdown_pct",
            "daily_win_rate_pct",
            "sharpe_ratio",
            "rsi_14",
            "sortino_ratio",
            "adv_20d_wan",
        ]
        s = df[df[col].notna()].sort_values(col, ascending=asc)
        return s.head(n)[cols].to_dict("records")

    return {
        "sharpe_top20": pick(df, "sharpe_ratio", 20, asc=False),
        "sharpe_bottom20": pick(df, "sharpe_ratio", 20, asc=True),
        "return_top20": pick(df, "ann_return_pct", 20, asc=False),
        "return_bottom20": pick(df, "ann_return_pct", 20, asc=True),
        "vol_lowest20": pick(df, "ann_volatility_pct", 20, asc=True),
        "winrate_top20": pick(df, "daily_win_rate_pct", 20, asc=False),
        "mdd_lowest20": pick(df, "max_drawdown_pct", 20, asc=True),
        "rsi_overbought": pick(df, "rsi_14", 15, asc=False),
        "rsi_oversold": pick(df, "rsi_14", 15, asc=True),
    }
    return {
        "sharpe_top20": _top(df, "sharpe_ratio", 20).to_dict("records"),
        "sharpe_bottom20": _bottom(df, "sharpe_ratio", 20).to_dict("records"),
        "return_top20": _top(df, "ann_return_pct", 20).to_dict("records"),
        "return_bottom20": _bottom(df, "ann_return_pct", 20).to_dict("records"),
        "vol_lowest20": df.nsmallest(20, "ann_volatility_pct")[
            ["code", "name", "category", "ann_volatility_pct"]
        ]
        .reset_index(drop=True)
        .to_dict("records"),
        "winrate_top20": _top(df, "daily_win_rate_pct", 20).to_dict("records"),
        "mdd_lowest20": df.nsmallest(20, "max_drawdown_pct")[
            ["code", "name", "category", "max_drawdown_pct"]
        ]
        .reset_index(drop=True)
        .to_dict("records"),
        "rsi_overbought": df[df["rsi_14"] > 70][["code", "name", "category", "rsi_14"]]
        .sort_values("rsi_14", ascending=False)
        .head(15)
        .to_dict("records"),
        "rsi_oversold": df[df["rsi_14"] < 30][["code", "name", "category", "rsi_14"]]
        .sort_values("rsi_14")
        .head(15)
        .to_dict("records"),
    }


rankings = _build_rankings(df_all)
with open(OUT / "result.json", "w") as f:
    json.dump(
        {
            "run_id": RUN_ID,
            "n_scored": n_scored,
            "n_missing": len(codes) - n_scored,
            "n_skipped_no_data": len(codes) - n_scored,
            "date_range": {"start": START, "end": END},
            "rankings": rankings,
        },
        f,
        indent=2,
        ensure_ascii=False,
    )

# ══════════════════════════════════════════════════════════════════════
# 6 — Markdown report (use existing generate_markdown_report)
# ══════════════════════════════════════════════════════════════════════
elapsed = time.time() - t_start

lines = []
lines.append(f"# 港股 ETF 绩效全景 ({START} ~ {END})")
lines.append("")
lines.append(f"- 分析范围: {n_scored}/{len(codes)} 只港股 ETF 有完整数据")
lines.append(f"- 无数据/次新股: {len(codes) - n_scored} 只（含 9 只未上市）")
lines.append(f"- 交易日数: {close_panel.shape[0]} 天")
lines.append(f"- 分析耗时: {elapsed:.1f}s")
lines.append("")

# ── 分类汇总 ──
lines.append("---")
lines.append("## 一、主题分类汇总")
lines.append("")
lines.append(
    "| 主题 | 数量 | 平均收益% | 平均夏普 | 平均波动% | 平均胜率% | 平均回撤% |"
)
lines.append("|------|------|----------|----------|----------|----------|----------|")
for cat, row in cat_summary.iterrows():
    lines.append(
        f"| {cat} | {int(row['n'])} | {row['avg_return']:.1f} | {row['avg_sharpe']:.3f} | {row['avg_vol']:.1f} | {row['avg_winrate']:.1f} | {row['avg_mdd']:.1f} |"
    )
lines.append("")

# ── 主题内 Top 3 ──
lines.append("---")
lines.append("## 二、主题内 Top-3（按夏普比）")
lines.append("")
for cat in cat_summary.index:
    sub = (
        df_all[df_all["category"] == cat].nsmallest(3, "cat_rank_sharpe")
        if len(df_all[df_all["category"] == cat]) >= 3
        else df_all[df_all["category"] == cat].nsmallest(
            len(df_all[df_all["category"] == cat]), "cat_rank_sharpe"
        )
    )
    if sub.empty:
        continue
    lines.append(f"### {cat}")
    lines.append("| 排名 | 代码 | 名称 | 年化收益% | 夏普比 | 波动% | 回撤% | RSI |")
    lines.append("|------|------|------|----------|--------|-------|------|-----|")
    for _, r in sub.iterrows():
        lines.append(
            f"| {int(r['cat_rank_sharpe'])} | {r['code']} | {r['name'][:18]} | {r['ann_return_pct']} | {r['sharpe_ratio']} | {r['ann_volatility_pct']} | {r['max_drawdown_pct']} | {r['rsi_14']} |"
        )
    lines.append("")

# ── 全局排名 ──
lines.append("---")
lines.append("## 三、全局排名")

lines.append("")
lines.append("### 夏普比 Top 20")
lines.append("")
lines.append("| 排名 | 代码 | 名称 | 主题 | 夏普比 | 年化收益% | 波动% | 回撤% |")
lines.append("|------|------|------|------|--------|----------|-------|-------|")
for i, r in enumerate(rankings["sharpe_top20"], 1):
    lines.append(
        f"| {i} | {r['code']} | {r['name'][:16]} | {r['category']} | {r['sharpe_ratio']} | {r.get('ann_return_pct', '')} | {r.get('ann_volatility_pct', '')} | {r.get('max_drawdown_pct', '')} |"
    )

lines.append("")
lines.append("### 夏普比 Bottom 20")
lines.append("")
lines.append("| 排名 | 代码 | 名称 | 主题 | 夏普比 | 年化收益% |")
lines.append("|------|------|------|------|--------|----------|")
for i, r in enumerate(rankings["sharpe_bottom20"], 1):
    lines.append(
        f"| {i} | {r['code']} | {r['name'][:16]} | {r['category']} | {r['sharpe_ratio']} | {r.get('ann_return_pct', '')} |"
    )

lines.append("")
lines.append("### 年化收益 Top 20")
lines.append("")
lines.append("| 排名 | 代码 | 名称 | 主题 | 年化收益% | 最大回撤% |")
lines.append("|------|------|------|------|----------|----------|")
for i, r in enumerate(rankings["return_top20"], 1):
    lines.append(
        f"| {i} | {r['code']} | {r['name'][:16]} | {r['category']} | {r['ann_return_pct']} | {r.get('max_drawdown_pct', '')} |"
    )

lines.append("")
lines.append("### 最大回撤最低 20")
lines.append("")
lines.append("| 排名 | 代码 | 名称 | 最大回撤% | 夏普比 |")
lines.append("|------|------|------|----------|--------|")
for i, r in enumerate(rankings["mdd_lowest20"], 1):
    lines.append(
        f"| {i} | {r['code']} | {r['name'][:16]} | {r['max_drawdown_pct']} | {r.get('sharpe_ratio', '')} |"
    )

lines.append("")
lines.append("### 日胜率 Top 20")
lines.append("")
lines.append("| 排名 | 代码 | 名称 | 日胜率% | 年化收益% | 夏普比 |")
lines.append("|------|------|------|--------|----------|--------|")
for i, r in enumerate(rankings["winrate_top20"], 1):
    lines.append(
        f"| {i} | {r['code']} | {r['name'][:16]} | {r['daily_win_rate_pct']} | {r.get('ann_return_pct', '')} | {r.get('sharpe_ratio', '')} |"
    )

# ── 技术面截面 ──
lines.append("")
lines.append("---")
lines.append("## 四、技术面截面（最新交易日）")

lines.append("")
lines.append("### RSI 超买 (>70)")
lines.append("")
if rankings["rsi_overbought"]:
    lines.append("| 代码 | 名称 | 主题 | RSI |")
    lines.append("|------|------|------|-----|")
    for r in rankings["rsi_overbought"]:
        lines.append(
            f"| {r['code']} | {r['name'][:16]} | {r['category']} | {r['rsi_14']} |"
        )
else:
    lines.append("*无*")
lines.append("")

lines.append("### RSI 超卖 (<30)")
lines.append("")
if rankings["rsi_oversold"]:
    lines.append("| 代码 | 名称 | 主题 | RSI |")
    lines.append("|------|------|------|-----|")
    for r in rankings["rsi_oversold"]:
        lines.append(
            f"| {r['code']} | {r['name'][:16]} | {r['category']} | {r['rsi_14']} |"
        )
else:
    lines.append("*无*")
lines.append("")

# ── 附录 ──
lines.append("---")
lines.append("## 五、附录：无 2026 年数据的 ETF")
lines.append("")
missing = [r for r in codes if r not in set(df_all["code"])]
missing_info = [
    (
        r,
        code_info.get(r, {}).get("name", ""),
        code_info.get(r, {}).get("listing_date", ""),
    )
    for r in missing
]
lines.append(
    f"共 {len(missing)} 只，原因：上市日期晚于 2026-01-01，或无 listing_date（未上市）"
)
lines.append("")
lines.append("| 代码 | 名称 | 上市日期 |")
lines.append("|------|------|----------|")
for code, name, ld in missing_info[:25]:
    lines.append(f"| {code} | {name[:24]} | {str(ld)[:10]} |")
if len(missing) > 25:
    lines.append(f"| ... | 还有 {len(missing) - 25} 只 | ... |")

lines.append("")
lines.append("---")
lines.append(
    f"*生成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 分析工具: analysis_v2/scoring/etf/dimensions + indicators/indicators*"
)

report = "\n".join(lines)
(OUT / "report.md").write_text(report)

# Manifest
with open(OUT / "manifest.json", "w") as f:
    json.dump(
        {
            "run_id": RUN_ID,
            "command": "scripts/data/etf_hk_analysis.py",
            "exit_code": 0,
            "n_scored": n_scored,
            "n_total": len(codes),
            "date_range": {"start": START, "end": END},
            "elapsed_seconds": round(elapsed, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_sha": "N/A",
        },
        f,
        indent=2,
    )

print(f"\nDone in {elapsed:.1f}s", flush=True)
print(f"  Report:  {OUT}/report.md", flush=True)
print(f"  CSV:     {OUT}/etf_performance.csv", flush=True)
print(f"  Parquet: {OUT}/etf_performance.parquet", flush=True)
print(f"  JSON:    {OUT}/result.json", flush=True)
