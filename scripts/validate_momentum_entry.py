"""
验证脚本：动量突破进场信号 vs yoy_eps 财务信号

比较两种入场信号在主题验证系统上的表现：
  A) 当前方案：yoy_eps（同比净利润增长率）> 中位数 × 1.5
  B) 新方案：20日新高突破 + 成交量确认（动量确认）

输出：两种方案的 Precision / Recall / F1 / 超额收益对比表
"""

import sys

# ── 配置 ──────────────────────────────────────────────────────
JUDGMENT_DATE = "2025-12-31"  # 判断日期（必须有 raw_daily + financial 数据）
MOMENTUM_LOOKBACK = 20  # 动量回溯窗口
BREAKOUT_THRESHOLD = 1.00  # 突破阈值（1.00 = 超过20日最高价即触发）
VOLUME_CONFIRMATION = 1.00  # 成交量确认阈值（1.00 = 超过20日均量即触发）
MARKET_DATA_GLOB = "data_cache/market_data/daily/stock_daily/*/*.parquet"

import numpy as np
import pandas as pd

from analysis_v2.attribution.judgment_log import JudgmentLog, JudgmentRecord
from analysis_v2.core.theme_config import ThemeRegistry

print("=" * 72)
print("  动量突破 vs yoy_eps — 入场信号对比验证")
print("=" * 72)
print()

# ── Step 1: 读取数据 ──────────────────────────────────────────
print(f"📥 读取 {JUDGMENT_DATE} 因子数据...")

raw_path = f"data_cache/factors/2025/{JUDGMENT_DATE}/factors_raw_daily.parquet"
fin_path = f"data_cache/factors/2025/{JUDGMENT_DATE}/factors_financial.parquet"

try:
    raw_df = pd.read_parquet(raw_path)
    print(f"    raw_daily: {len(raw_df)} 行, {len(raw_df.columns)} 列")
except FileNotFoundError:
    print(f"❌ 未找到 raw_daily 文件: {raw_path}")
    sys.exit(1)

try:
    fin_df = pd.read_parquet(fin_path)
    print(f"    financial: {len(fin_df)} 行, {len(fin_df.columns)} 列")
except FileNotFoundError:
    print(f"❌ 未找到 financial 文件: {fin_path}")
    sys.exit(1)

# ── Step 2: Theme Registry ──────────────────────────────────────
r = ThemeRegistry()
themes = r.list_themes()
symbols = list(r._symbol_to_themes.keys())
print(f"\n📋 主题注册表: {len(themes)} 主题, {len(symbols)} 独立股票")

# Filter to concept themes only (skip 110 industry themes)
concept_themes = [t for t in themes if not t.startswith("行业_")]
print(
    f"   概念主题: {len(concept_themes)} 个 (排除 {len(themes) - len(concept_themes)} 个行业主题)"
)

# ── Step 3: 计算动量信号 ────────────────────────────────────────
print(f"\n📊 计算动量信号 (回溯{MOMENTUM_LOOKBACK}日)...")

# Column names in raw_daily
close_cols = [f"raw_daily_close_lag{i}" for i in range(MOMENTUM_LOOKBACK + 1)]
vol_cols = [f"raw_daily_volume_lag{i}" for i in range(MOMENTUM_LOOKBACK + 1)]

# Check available columns
avail_close = [c for c in close_cols if c in raw_df.columns]
avail_vol = [c for c in vol_cols if c in raw_df.columns]
print(f"   可用 close 列: {len(avail_close)}/{MOMENTUM_LOOKBACK + 1}")
print(f"   可用 volume 列: {len(avail_vol)}/{MOMENTUM_LOOKBACK + 1}")

if len(avail_close) < MOMENTUM_LOOKBACK:
    print("⚠️  lag 数据不足，尝试以可用数据计算")
    actual_lookback = len(avail_close) - 1
else:
    actual_lookback = MOMENTUM_LOOKBACK

# Compute breakout signal
# 20-day high = max(close_lag1 .. close_lag20)
close_lag0 = raw_df["raw_daily_close_lag0"].values
lookback_close = np.column_stack(
    [raw_df[f"raw_daily_close_lag{i}"].values for i in range(1, actual_lookback + 1)]
)
max_20d = np.nanmax(lookback_close, axis=1)
breakout = close_lag0 > max_20d * BREAKOUT_THRESHOLD

# Volume confirmation: today's volume > avg volume of last 20 days
vol_lag0 = raw_df["raw_daily_volume_lag0"].values
lookback_vol = np.column_stack(
    [raw_df[f"raw_daily_volume_lag{i}"].values for i in range(1, actual_lookback + 1)]
)
avg_vol_20d = np.nanmean(lookback_vol, axis=1)
vol_confirm = vol_lag0 > avg_vol_20d * VOLUME_CONFIRMATION

# Combined signal
momentum_signal = breakout & vol_confirm
n_breakout = breakout.sum()
n_vol_confirm = vol_confirm.sum()
n_momentum = momentum_signal.sum()

print(
    f"   20日新高突破: {n_breakout}/{len(raw_df)} ({100 * n_breakout / len(raw_df):.1f}%)"
)
print(
    f"   成交量确认: {n_vol_confirm}/{len(raw_df)} ({100 * n_vol_confirm / len(raw_df):.1f}%)"
)
print(
    f"   动量进场信号: {n_momentum}/{len(raw_df)} ({100 * n_momentum / len(raw_df):.1f}%)"
)


# ── Step 4: 生成动量判断 ────────────────────────────────────────
def to_xshe(sym: str) -> str:
    """Normalize symbol to XSHE/XSHG format."""
    s = sym.strip().upper().replace(".SZ", ".XSHE").replace(".SH", ".XSHG")
    if not s.endswith(".XSHE") and not s.endswith(".XSHG"):
        if s.startswith("6") or s.startswith("9"):
            s += ".XSHG"
        else:
            s += ".XSHE"
    return s


print("\n🎯 生成动量判断...")
momentum_judgments = []
n_theme_signal = 0

for idx in raw_df.index:
    sym_raw = raw_df.loc[idx, "symbol"]
    sym = to_xshe(sym_raw)
    themes_for_stock = r.resolve_theme(sym)
    if not themes_for_stock:
        continue
    if not momentum_signal[idx]:
        continue

    n_theme_signal += 1
    conf = min(
        0.9,
        max(0.3, float(max_20d[idx] / close_lag0[idx] if close_lag0[idx] > 0 else 0.5)),
    )

    # Use all themes (capped at 2 to avoid explosion)
    for theme in themes_for_stock[:2]:
        # Skip industry themes for cleaner comparison
        if theme.startswith("行业_"):
            continue
        momentum_judgments.append(
            JudgmentRecord(
                run_id="momentum_validate",
                date=JUDGMENT_DATE,
                symbol=sym,
                theme=theme,
                exposure="long",
                causal_chain=f"momentum_breakout(close_lag0/20d_high={close_lag0[idx] / max_20d[idx]:.3f},vol_ratio={vol_lag0[idx] / avg_vol_20d[idx]:.2f})",
                confidence=conf,
                action="buy",
            )
        )

print(f"   主题篮子中符合条件的判断: {len(momentum_judgments)} 条")

# ── Step 5: 生成 yoy_eps 判断 (对照) ───────────────────────────
print("\n🎯 生成 yoy_eps 对照判断...")

eps_judgments = []
eps_median = fin_df["yoy_eps"].median()
fin_df["signal"] = "hold"
fin_df.loc[fin_df["yoy_eps"] > eps_median * 1.5, "signal"] = "buy"
fin_df.loc[fin_df["yoy_eps"] < -abs(eps_median * 1.5), "signal"] = "sell"

for _, row in fin_df.iterrows():
    sym = to_xshe(row["symbol"].upper())
    themes = r.resolve_theme(sym)
    if not themes:
        continue
    signal = row["signal"]
    if signal == "hold":
        continue
    conf = min(0.9, max(0.3, abs(float(row.get("yoy_eps", 0) or 0))))
    for theme in themes[:2]:
        if theme.startswith("行业_"):
            continue
        eps_judgments.append(
            JudgmentRecord(
                run_id="yoyeps_validate",
                date=JUDGMENT_DATE,
                symbol=sym,
                theme=theme,
                exposure="long" if signal == "buy" else "short",
                causal_chain=f"yoy_eps={row['yoy_eps']:.3f}",
                confidence=conf,
                action=signal,
            )
        )

print(f"   yoy_eps 判断: {len(eps_judgments)} 条 (来自 {len(fin_df)} 只股票)")

if not momentum_judgments and not eps_judgments:
    print("❌ 未生成任何判断！")
    sys.exit(1)

# ── Step 6: 写入判断日志 ───────────────────────────────────────
print("\n💾 写入判断日志...")
log = JudgmentLog()

# Clear previous validate runs
log._conn.execute(
    "DELETE FROM judgments WHERE run_id IN ('momentum_validate', 'yoyeps_validate')"
)
log._conn.execute(
    "DELETE FROM outcomes WHERE judgment_id NOT IN (SELECT id FROM judgments)"
)

if momentum_judgments:
    n_m = log.record(momentum_judgments)
    print(f"   动量判断: 写入 {n_m} 条")

if eps_judgments:
    n_e = log.record(eps_judgments)
    print(f"   yoy_eps 判断: 写入 {n_e} 条")
# ── Step 7: 计算事后验证 ───────────────────────────────────────
print("\n📈 计算事后验证收益...")

# Compute ONCE for all judgments (compute_outcomes deletes all outcomes first)
all_ids = (
    log._conn.execute(
        "SELECT id FROM judgments WHERE run_id IN ('momentum_validate', 'yoyeps_validate') ORDER BY id"
    )
    .fetchdf()["id"]
    .tolist()
)
print(f"   合并计算 {len(all_ids)} 条判断的 outcomes...")

try:
    outcomes = log.compute_outcomes(
        horizon_days=[20, 60, 120],
        judgment_ids=all_ids,
        market_data_glob=MARKET_DATA_GLOB,
    )
    print(f"   生成 {len(outcomes)} 条 outcomes")
except Exception as e:
    print(f"   ❌ 计算失败: {e}")

# Per-group summary
if not outcomes.empty:
    outcomes_with_run = outcomes.merge(
        log._conn.execute("SELECT id, run_id FROM judgments").fetchdf(),
        left_on="judgment_id",
        right_on="id",
        how="left",
    )
    for run_id, label in [
        ("momentum_validate", "动量突破"),
        ("yoyeps_validate", "yoy_eps"),
    ]:
        sub = outcomes_with_run[outcomes_with_run["run_id"] == run_id]
        if sub.empty:
            print(f"   {label}: 无 outcomes")
            continue
        stats = (
            sub.groupby("horizon_days")
            .agg(
                n=("forward_return", "count"),
                avg_fwd=("forward_return", "mean"),
                avg_excess=("excess_return", "mean"),
                hit_rate=("excess_return", lambda x: (x > 0).mean()),
            )
            .round(4)
        )
        print(f"\n   {label} ({len(sub)} outcomes):")
        print(f"      {stats.to_string()}")
    print()

# ── Step 8: 归因矩阵对比 ───────────────────────────────────────
print("\n📊 归因矩阵对比 (horizon=60)...")

for run_id, label in [("momentum_validate", "动量"), ("yoyeps_validate", "yoy_eps")]:
    count = log._conn.execute(
        "SELECT COUNT(*) as n FROM judgments j JOIN outcomes o ON j.id = o.judgment_id WHERE j.run_id=? AND o.horizon_days=60",
        [run_id],
    ).fetchone()[0]
    if count == 0:
        print(f"   {label}: 无 outcomes，跳过")
        continue

    # Compute confusion matrix
    result = log._conn.execute(
        """
        SELECT 
            j.action,
            CASE WHEN o.excess_return > 0 THEN 1 ELSE 0 END as actual_positive
        FROM judgments j 
        JOIN outcomes o ON j.id = o.judgment_id 
        WHERE j.run_id=? AND o.horizon_days=60
    """,
        [run_id],
    ).fetchdf()

    if result.empty:
        continue

    tp = ((result["action"] == "buy") & (result["actual_positive"] == 1)).sum()
    fp = ((result["action"] == "buy") & (result["actual_positive"] == 0)).sum()
    fn = (
        ((result["action"] != "buy") & (result["actual_positive"] == 1)).sum()
        if "sell" in result["action"].values
        else 0
    )
    tn = (
        ((result["action"] != "buy") & (result["actual_positive"] == 0)).sum()
        if "sell" in result["action"].values
        else 0
    )

    n_total = len(result)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    accuracy = (tp + tn) / n_total if n_total > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )

    # Average excess return
    avg_excess = (
        log._conn.execute(
            """
        SELECT AVG(o.excess_return) as avg_ex
        FROM outcomes o 
        JOIN judgments j ON j.id = o.judgment_id
        WHERE j.run_id=? AND o.horizon_days=60 AND o.excess_return IS NOT NULL
    """,
            [run_id],
        ).fetchone()[0]
        or 0
    )

    print(f"   {label}:")
    print(f"     TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"     Precision={precision:.3f}  Recall={recall:.3f}  F1={f1:.3f}")
    print(f"     Accuracy={accuracy:.3f}  Avg Excess={avg_excess:+.4f}")
    print()

# ── Step 9: 汇总对比表 ─────────────────────────────────────────
print("=" * 72)
print("  📋 汇总对比表")
print("=" * 72)
print()

# Get all distinct run_ids for comparison
runs = log._conn.execute("""
       SELECT DISTINCT run_id FROM judgments WHERE run_id IN ('momentum_validate', 'yoyeps_validate')
""").fetchdf()

header = f"  {'信号':<18} {'n判断':>6} {'nOutcomes':>10} {'Prec':>6} {'Recall':>6} {'F1':>6} {'Excess60':>9}"
print(header)
print("  " + "-" * len(header))

for run_id, label in [
    ("momentum_validate", "动量突破"),
    ("yoyeps_validate", "yoy_eps"),
]:
    nj = log._conn.execute(
        "SELECT COUNT(*) FROM judgments WHERE run_id=?", [run_id]
    ).fetchone()[0]

    for horizon in [60]:
        no = log._conn.execute(
            """
            SELECT COUNT(*) FROM outcomes o JOIN judgments j ON j.id=o.judgment_id
            WHERE j.run_id=? AND o.horizon_days=?
        """,
            [run_id, horizon],
        ).fetchone()[0]

        if no == 0:
            print(
                f"  {label:<18} {nj:>6} {no:>10} {'N/A':>6} {'N/A':>6} {'N/A':>6} {'N/A':>9}"
            )
            continue

        result = log._conn.execute(
            """
            SELECT j.action, o.excess_return
            FROM judgments j JOIN outcomes o ON j.id=o.judgment_id
            WHERE j.run_id=? AND o.horizon_days=?
        """,
            [run_id, horizon],
        ).fetchdf()

        tp = ((result["action"] == "buy") & (result["excess_return"] > 0)).sum()
        fp = ((result["action"] == "buy") & (result["excess_return"] <= 0)).sum()
        fn = ((result["action"] != "buy") & (result["excess_return"] > 0)).sum()

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        ex = result["excess_return"].mean()

        print(
            f"  {label:<18} {nj:>6} {no:>10} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f} {ex:>+9.4f}"
        )

print()
print("=" * 72)

# ── Step 10: 失败归因对比 ───────────────────────────────────────
print("\n🔍 假阳性归因 (horizon=60)...")

for run_id, label in [("momentum_validate", "动量"), ("yoyeps_validate", "yoy_eps")]:
    fps = log._conn.execute(
        """
        SELECT j.date, j.symbol, j.theme, j.causal_chain, o.excess_return, o.forward_return,
               o.benchmark_return
        FROM judgments j JOIN outcomes o ON j.id=o.judgment_id
        WHERE j.run_id=? AND o.horizon_days=60 AND j.action='buy' AND o.excess_return <= 0
        ORDER BY o.excess_return
        LIMIT 5
    """,
        [run_id],
    ).fetchdf()

    if fps.empty:
        print(f"   {label}: 无假阳性")
        continue

    n_fp = log._conn.execute(
        """
        SELECT COUNT(*) FROM judgments j JOIN outcomes o ON j.id=o.judgment_id
        WHERE j.run_id=? AND o.horizon_days=60 AND j.action='buy' AND o.excess_return <= 0
    """,
        [run_id],
    ).fetchone()[0]

    print(f"   {label}: {n_fp} 个假阳性 (Top 5 最差)")
    for _, fp in fps.iterrows():
        print(
            f"     {fp['symbol']:<12} {fp['theme']:<16} excess={fp['excess_return']:+.2%}  fwd={fp['forward_return']:+.2%}  bench={fp['benchmark_return']:+.2%}"
        )

print()
print("✅ 验证完成")
