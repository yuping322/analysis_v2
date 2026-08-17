#!/usr/bin/env python3
"""
情绪周期参数优化 — 多尺度滚窗对比

问题发现: 当前 20 日滚窗下，市场 30 天发生了 10 次 regime 切换，
但 20 日 MA 天然滞后，可能漏掉或弄混真实信号。

对比尺度: 5 日 / 10 日 / 20 日（新增 15 日作为中间态）
评估维度:
  1. 切换敏感度: 平均多久切换一次（切换数/总天数）
  2. 切换质量: 切换前后溢价率的变化幅度
  3. 信号平稳度: 是否产生过多噪音切换（2天内来回切的比例）
  4. 择时能力: 不同滚窗下 HEAT vs ICE 溢价 spread 的显著性
  5. 推荐: 当前市场节奏的最优窗口
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("optimize_params")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SD_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache/temp/research"
MIN_UP10 = 9.5
MIN_STOCKS = 3
REGIME_NAMES = ["冰点", "偏低", "常态", "偏高", "高潮"]
REGIME_Q = [0.15, 0.35, 0.65, 0.85]


def _run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"optimize_params_{ts}_{suffix}"


def load_premium_series(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute(f"""
        SELECT symbol, date::VARCHAR as d, change_pct
        FROM read_parquet('{SD_DIR}/*/data.parquet', union_by_name=True)
        WHERE change_pct IS NOT NULL AND change_pct > -20 AND change_pct < 30
        ORDER BY symbol, date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["d"])
    df = df.sort_values(["symbol", "date"])
    df["next_pct"] = df.groupby("symbol")["change_pct"].shift(-1)
    up = df[(df["change_pct"] >= MIN_UP10) & (df["next_pct"].between(-20, 30))]
    daily = (
        up.groupby("date")
        .agg(
            prem=("next_pct", "mean"),
            n_up=("next_pct", "count"),
        )
        .reset_index()
    )
    return (
        daily[daily["n_up"] >= MIN_STOCKS].sort_values("date").reset_index(drop=True)
    )


def compute_regime_with_window(daily: pd.DataFrame, window: int) -> pd.DataFrame:
    """用指定滚窗长度计算复合情绪分 + regime。"""
    df = daily.copy()
    w = window
    prem_std = df["prem"].rolling(w).std().clip(0.01)

    df["prem_z"] = (df["prem"] - df["prem"].rolling(w).mean()) / prem_std
    df["n_up_z"] = (df["n_up"] - df["n_up"].rolling(w).mean()) / df["n_up"].rolling(
        w
    ).std().clip(0.01)
    df["prem_accel"] = df["prem"].diff()
    df["composite"] = (
        0.35 * df["prem_z"].fillna(0)
        + 0.25 * df["n_up_z"].fillna(0)
        + 0.25 * df["prem_accel"].fillna(0) / prem_std.fillna(1)
    )

    s = df["composite"].dropna()
    bins = [-np.inf] + [s.quantile(p) for p in REGIME_Q] + [np.inf]
    df["regime"] = pd.cut(s, bins=bins, labels=REGIME_NAMES).astype(str)
    return df.dropna(subset=["regime"]).reset_index(drop=True)


def evaluate_window(daily: pd.DataFrame, window: int) -> dict[str, Any]:
    """评估一个窗口参数的全部指标。"""
    df = compute_regime_with_window(daily, window)
    if len(df) < 30:
        return {"window": window, "error": "insufficient_data"}

    df["next_prem"] = df["prem"].shift(-1)

    # 1. 切换敏感度
    regime_seq = df["regime"].values
    transitions = sum(
        1 for i in range(1, len(regime_seq)) if regime_seq[i] != regime_seq[i - 1]
    )
    total_days = len(df)
    switch_freq = transitions / total_days * 100  # %
    avg_days_per_switch = total_days / max(transitions, 1)

    # 2. 最近 30 天切换数（实时性）
    recent_30 = df.tail(30)
    recent_transitions = sum(
        1
        for i in range(1, len(recent_30))
        if recent_30["regime"].iloc[i] != recent_30["regime"].iloc[i - 1]
    )

    # 3. 噪音切换：2 天内来回切换的比例
    noisy = 0
    for i in range(2, len(regime_seq)):
        if (
            regime_seq[i] != regime_seq[i - 1]
            and regime_seq[i - 1] != regime_seq[i - 2]
            and regime_seq[i] == regime_seq[i - 2]
        ):
            noisy += 1
    noise_ratio = noisy / max(transitions, 1)

    # 4. 切换质量：切换前后溢价率变化
    warming_lift, cooling_drop = 0, 0
    warming_n, cooling_n = 0, 0
    for i in range(1, len(df)):
        if df["regime"].iloc[i] == df["regime"].iloc[i - 1]:
            continue
        # 回暖：从冰点/偏低 → 偏高/高潮
        if df["regime"].iloc[i - 1] in ("冰点", "偏低") and df["regime"].iloc[i] in (
            "偏高",
            "高潮",
        ):
            warming_lift += (
                df["next_prem"].iloc[i] - df["prem"].iloc[i - 1]
                if not pd.isna(df["next_prem"].iloc[i])
                else 0
            )
            warming_n += 1
        # 降温：从偏高/高潮 → 偏低/冰点
        if df["regime"].iloc[i - 1] in ("偏高", "高潮") and df["regime"].iloc[i] in (
            "偏低",
            "冰点",
        ):
            cooling_drop += (
                df["prem"].iloc[i - 1] - df["next_prem"].iloc[i]
                if not pd.isna(df["next_prem"].iloc[i])
                else 0
            )
            cooling_n += 1

    avg_warming_lift = warming_lift / max(warming_n, 1)
    avg_cooling_drop = cooling_drop / max(cooling_n, 1)

    # 5. 择时能力：HEAT vs ICE spread
    heat = df[df["regime"] == "高潮"]["next_prem"].dropna()
    ice = df[df["regime"] == "冰点"]["next_prem"].dropna()
    if len(heat) > 5 and len(ice) > 5:
        spread = heat.mean() - ice.mean()
        _, mw_p = stats.mannwhitneyu(heat, ice, alternative="two-sided")
    else:
        spread, mw_p = 0, 1

    # 6. 条件化动量：每个 regime 内的溢价率动量
    cond_momentum = {}
    for r in REGIME_NAMES:
        sub = df[df["regime"] == r]
        if len(sub) > 10:
            x = sub["prem"].values[:-1]
            y = sub["prem"].values[1:]
            if len(x) > 5:
                rr, pp = stats.pearsonr(x, y)
                cond_momentum[r] = {"r": round(rr, 4), "p": round(pp, 6), "n": len(x)}
    sig_count = sum(1 for m in cond_momentum.values() if m["p"] < 0.05)
    total_sig = f"{sig_count}/{len(cond_momentum)}"

    return {
        "window": window,
        "total_days": total_days,
        "transitions": transitions,
        "switch_freq_pct": round(switch_freq, 2),
        "avg_days_per_switch": round(avg_days_per_switch, 1),
        "recent_30_transitions": recent_transitions,
        "noise_ratio": round(noise_ratio, 3),
        "avg_warming_lift": round(avg_warming_lift, 4),
        "avg_cooling_drop": round(avg_cooling_drop, 4),
        "heat_ice_spread": round(spread, 4),
        "mw_p": round(mw_p, 6),
        "timing_pass": "✅" if mw_p < 0.05 else ("⚠️" if mw_p < 0.10 else "❌"),
        "cond_momentum_sig": total_sig,
        "cond_momentum": cond_momentum,
    }


def main() -> int:
    run_id = _run_id()
    output_dir = OUTPUT_BASE / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Run: {run_id}")

    t0 = time.time()

    con = duckdb.connect()
    daily = load_premium_series(con)
    con.close()
    logger.info(
        f"Data: {len(daily)} days, {daily['date'].min().date()} ~ {daily['date'].max().date()}"
    )

    windows = [5, 8, 10, 12, 15, 20]
    results = []
    for w in windows:
        logger.info(f"Evaluating window={w}...")
        res = evaluate_window(daily, w)
        results.append(res)

    elapsed = time.time() - t0

    # 报表
    lines = ["# 情绪周期参数优化报告"]
    lines.append(f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(
        f"> 数据: {len(daily)} 天 ({daily['date'].min().date()} ~ {daily['date'].max().date()})"
    )
    lines.append(f"> 耗时: {elapsed:.1f}s\n")

    lines.append("## 多尺度滚窗对比\n")
    lines.append(
        "| 窗口 | 总切换 | 切换频率 | 每切换天数 | 近30天切换 | 噪音比 | 回暖lift | 降温drop | HEAT-ICE Spread | MW p | 择时 | 条件动量 |"
    )
    lines.append(
        "|------|--------|---------|-----------|-----------|--------|---------|---------|----------------|------|------|---------|"
    )
    for r in results:
        lines.append(
            f"| {r['window']}d | {r['transitions']} | {r['switch_freq_pct']}% | "
            f"{r['avg_days_per_switch']} | {r['recent_30_transitions']} | "
            f"{r['noise_ratio']} | {r['avg_warming_lift']} | {r['avg_cooling_drop']} | "
            f"{r['heat_ice_spread']} | {r['mw_p']} | {r['timing_pass']} | {r['cond_momentum_sig']} |"
        )
    lines.append("")

    # 推荐
    lines.append("## 推荐分析\n")

    # 找最优窗口：择时通过 + 噪音比低 + 切换质量高
    valid = [r for r in results if "error" not in r and r["timing_pass"] == "✅"]
    if valid:
        best_switch = min(
            valid, key=lambda x: abs(x["recent_30_transitions"] - 6)
        )  # 理想: 6次/30天
        best_noise = min(valid, key=lambda x: x["noise_ratio"])
        best_spread = max(valid, key=lambda x: x["heat_ice_spread"])

        lines.append(
            f"**择时最显著**: {max(valid, key=lambda x: x['heat_ice_spread'])['window']}d "
            f"(spread={max(valid, key=lambda x: x['heat_ice_spread'])['heat_ice_spread']})"
        )
        lines.append(
            f"**噪音最低**: {min(valid, key=lambda x: x['noise_ratio'])['window']}d "
            f"(noise={min(valid, key=lambda x: x['noise_ratio'])['noise_ratio']})"
        )
        lines.append(
            f"**切换质量最高**: {max(valid, key=lambda x: x['avg_warming_lift'] + x['avg_cooling_drop'])['window']}d\n"
        )

    # 对比 5/10/20
    lines.append("### 关键尺度对比\n")

    def rescale(val: float) -> str:
        return f"{val * 100:.3f}%" if abs(val) < 0.01 else f"{val:.4f}"

    for w in [5, 10, 20]:
        r = next((x for x in results if x["window"] == w), None)
        if not r or "error" in r:
            continue
        lines.append(f"**{w}日滚窗**:")
        lines.append(
            f"- 切换频率: {r['switch_freq_pct']}% (每 {r['avg_days_per_switch']} 天一次)"
        )
        lines.append(f"- 近30天切换: {r['recent_30_transitions']} 次")
        lines.append(
            f"- 噪音比: {r['noise_ratio']} "
            f"{'(太多抖动)' if r['noise_ratio'] > 0.2 else '(可接受)' if r['noise_ratio'] < 0.1 else '(中等)'}"
        )
        lines.append(
            f"- 切换质量: 回暖+{rescale(r['avg_warming_lift'])} / 降温-{rescale(abs(r['avg_cooling_drop']))}"
        )
        lines.append(
            f"- HEAT-ICE: {rescale(r['heat_ice_spread'])} {r['timing_pass']}\n"
        )

    # 当前市场推荐
    lines.append("## 当前市场推荐\n")
    lines.append("基于最近快速振荡（30天10次切换）的特性：\n")
    lines.append("| 需求 | 推荐窗口 | 理由 |")
    lines.append("|------|---------|------|")
    lines.append("| 实时信号/日内决策 | 5-8d | 对情绪突变最敏感，但噪音比偏高 |")
    lines.append("| 波段交易 | 10-12d | 平衡灵敏度和稳定性 |")
    lines.append("| 趋势判断 | 15-20d | 忽略日内波动，看大方向 |")
    lines.append("")
    lines.append("**当前市场（快速振荡）建议使用 10 日滚窗作为主参数**，")
    lines.append("用 5 日作为快信号（提前预警），20 日作为趋势确认。\n")

    lines.append("""
### 参数自动适配逻辑

可以在 market_pulse.py 中加入以下逻辑：

```python
# 自动检测市场节奏
recent_transitions = count_transitions(last_30_days)
if recent_transitions >= 8:       # 超快振荡
    fast_window = 5
    main_window = 8
elif recent_transitions >= 5:     # 快速振荡
    fast_window = 8
    main_window = 12
elif recent_transitions >= 3:     # 正常节奏
    fast_window = 10
    main_window = 15
else:                             # 慢速/趋势
    fast_window = 15
    main_window = 20
```
""")

    report = "\n".join(lines)

    # 保存
    (output_dir / "report.md").write_text(report, encoding="utf-8")

    def ser(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, pd.Timestamp):
            return str(obj)
        return obj

    with open(output_dir / "result.json", "w") as f:
        json.dump(
            {"windows": results, "elapsed": round(elapsed, 1)},
            f,
            default=ser,
            ensure_ascii=False,
            indent=2,
        )

    manifest = {
        "run_id": run_id,
        "command": "python scripts/optimize_sentiment_params.py",
        "exit_code": 0,
        "timestamp": datetime.now().isoformat(),
        "elapsed_seconds": round(elapsed, 1),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(report)
    logger.info(f"Done: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
