#!/usr/bin/env python3
"""
情绪周期市场脉搏 — 跑当前市场状态 + 最近趋势 + 交易方向建议

用法:
    python scripts/sentiment_market_pulse.py

输出:
    data_cache/temp/research/sentiment_pulse_YYYYMMDD_HHMMSS_xxxxxx/
        report.md     可读版市场状态报告
        result.json   结构化数据
        manifest.json

回答的问题:
    1. 当前市场处于哪个情绪 regime？（冰点/偏低/常态/偏高/高潮）
    2. 最近 N 天趋势如何？（处于什么变化方向）
    3. 溢价率动量方向？（明天应该看多还是看空涨停股）
    4. 给出可操作的建议（当前 regime 下应做什么/不应做什么）
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("market_pulse")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SD_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache/temp/research"
MIN_UP10 = 9.5
MIN_STOCKS = 3

# Regime 名称颜色
REGIME_ADVICE = {
    "冰点": {
        "emoji": "🥶",
        "action": "等待，不追连板",
        "focus": "观察炸板率是否见顶回落，首板溢价是否转正",
        "do": "轻仓试错首板，不做高标接力",
        "dont": "不追 3 板以上，不做右侧加仓",
    },
    "偏低": {
        "emoji": "🌧️",
        "action": "谨慎试多",
        "focus": "关注溢价率是否触底反弹，首板封板率提升",
        "do": "小仓参与首板/1进2，关注题材小龙头",
        "dont": "不重仓，不格局",
    },
    "常态": {
        "emoji": "☁️",
        "action": "中性，按题材做",
        "focus": "溢价率围绕均线波动，等方向突破",
        "do": "按正常题材节奏操作，侧重首板套利",
        "dont": "不追后排跟风，不做情绪博弈",
    },
    "偏高": {
        "emoji": "🌤️",
        "action": "积极做多",
        "focus": "关注龙头晋级率是否持续提升，涨停加速",
        "do": "参与龙头接力、题材扩散补涨",
        "dont": "不做首板杂毛，聚焦辨识度",
    },
    "高潮": {
        "emoji": "🔥",
        "action": "积极做多，但准备减仓",
        "focus": "警戒炸板率上升，高标分歧信号",
        "do": "持有核心龙头，但不加仓后排",
        "dont": "不追高标封板股（炸板风险上升）",
    },
}


def _run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"sentiment_pulse_{ts}_{suffix}"


def load_premium_series(
    con: duckdb.DuckDBPyConnection, start: str = "2018-01-01"
) -> pd.DataFrame:
    """加载 stock_daily，计算每日溢价率序列。"""
    df = con.execute(f"""
        SELECT symbol, date::VARCHAR as d, change_pct
        FROM read_parquet('{SD_DIR}/*/data.parquet', union_by_name=True)
        WHERE date >= DATE '{start}'
          AND change_pct IS NOT NULL
          AND change_pct > -20 AND change_pct < 30
        ORDER BY symbol, date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["d"])
    df = df.sort_values(["symbol", "date"])
    df["next_pct"] = df.groupby("symbol")["change_pct"].shift(-1)

    up = df[(df["change_pct"] >= MIN_UP10) & (df["next_pct"].between(-20, 30))].copy()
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


def compute_regime_zscore(daily: pd.DataFrame) -> pd.DataFrame:
    """Z-score 复合方法 + regime 分类。"""
    df = daily.copy()
    w = 20
    df["prem_z"] = (df["prem"] - df["prem"].rolling(w).mean()) / df["prem"].rolling(
        w
    ).std().clip(0.01)
    df["n_up_z"] = (df["n_up"] - df["n_up"].rolling(w).mean()) / df["n_up"].rolling(
        w
    ).std().clip(0.01)
    df["prem_accel"] = df["prem"].diff()
    prem_std = df["prem"].rolling(w).std().clip(0.01)

    df["composite"] = (
        0.35 * df["prem_z"].fillna(0)
        + 0.25 * df["n_up_z"].fillna(0)
        + 0.25 * df["prem_accel"].fillna(0) / prem_std.fillna(1)
    )

    s = df["composite"].copy()
    q = [0.15, 0.35, 0.65, 0.85]
    bins = [-np.inf] + [s.quantile(p) for p in q] + [np.inf]
    labels = ["冰点", "偏低", "常态", "偏高", "高潮"]
    df["regime"] = pd.cut(s, bins=bins, labels=labels).astype(str)

    # 条件化动量：每个 regime 内的 Lag-1 自相关
    regime_order = ["冰点", "偏低", "常态", "偏高", "高潮"]
    momentum = {}
    for r in regime_order:
        sub = df[df["regime"] == r]
        if len(sub) > 10:
            x = sub["prem"].values[:-1]
            y = sub["prem"].values[1:]
            if len(x) > 5:
                rr, pp = stats.pearsonr(x, y)
                momentum[r] = {"r": round(rr, 4), "p": round(pp, 6), "n": len(x)}

    # regime 分布统计
    dist = df["regime"].value_counts().to_dict()

    return df, {"distribution": dist, "momentum": momentum}


def analyze_recent(daily: pd.DataFrame, recent_days: int = 60) -> dict[str, Any]:
    """分析最近 N 天的详细状态。"""
    recent_days = min(recent_days, len(daily))
    recent = daily.tail(recent_days).copy()

    current_regime = daily["regime"].iloc[-1]

    # 最近 regime 变化趋势
    last_20 = daily["regime"].tail(min(20, len(daily))).tolist()
    regime_numeric = {"冰点": 0, "偏低": 1, "常态": 2, "偏高": 3, "高潮": 4}
    numeric_trend = [regime_numeric.get(r, 2) for r in last_20]
    trend_slope = (
        np.polyfit(range(len(numeric_trend)), numeric_trend, 1)[0]
        if len(numeric_trend) > 3
        else 0
    )

    # 最近 N 天溢价率表现
    prem_recent = recent["prem"].values
    prem_mean = float(np.mean(prem_recent))
    prem_median = float(np.median(prem_recent))
    prem_positive_ratio = float(np.mean(prem_recent > 0))
    prem_trend = (
        float(np.polyfit(range(len(prem_recent)), prem_recent, 1)[0]) * recent_days
    )

    # 连续溢价率符号
    last_n = min(10, len(daily))
    last_10_prem = daily["prem"].tail(last_n).values
    pos_streak = 0
    for v in reversed(last_10_prem):
        if v > 0:
            pos_streak += 1
        else:
            break

    # 最近 regime 切换
    transitions = []
    for i in range(1, len(daily)):
        if daily["regime"].iloc[i] != daily["regime"].iloc[i - 1]:
            transitions.append(
                {
                    "date": str(daily["date"].iloc[i].date()),
                    "from": daily["regime"].iloc[i - 1],
                    "to": daily["regime"].iloc[i],
                }
            )

    recent_transitions = [
        t
        for t in transitions
        if t["date"] >= str((daily["date"].max() - timedelta(days=30)).date())
    ]

    return {
        "current_regime": current_regime,
        "current_advice": REGIME_ADVICE.get(current_regime, {}),
        "recent_days": int(recent_days),
        "prem_mean": round(prem_mean, 4),
        "prem_median": round(prem_median, 4),
        "prem_positive_ratio": round(prem_positive_ratio, 4),
        "prem_trend_slope": round(prem_trend, 4),
        "regime_trend_slope": round(trend_slope, 4),
        "recent_transitions": recent_transitions[-10:],
        "positive_prem_streak": pos_streak,
        "last_n_prem": {
            str(daily["date"].iloc[-i].date()): round(daily["prem"].iloc[-i], 4)
            for i in range(1, min(11, len(daily) + 1))
        },
    }


def run_pulse() -> dict[str, Any]:
    """运行一次市场脉搏检测。"""
    con = duckdb.connect()

    # 加载全量历史（用于 regime 分类）
    daily = load_premium_series(con, start="2018-01-01")
    con.close()

    # 计算 regime
    daily, reg_info = compute_regime_zscore(daily)

    # 分析最近数据
    recent = analyze_recent(daily, recent_days=60)

    # 全量 regime 分布
    reg_dist = reg_info["distribution"]
    reg_momentum = reg_info["momentum"]

    # 全量兑现链
    chain = {}
    for lag in [1, 2]:
        x = daily["prem"].values[:-lag]
        y = daily["n_up"].values[lag:]
        mask = ~(np.isnan(x) | np.isnan(y))
        if len(x[mask]) > 10:
            r, p = stats.pearsonr(x[mask], y[mask])
            chain[f"prem_to_nup_lag{lag}"] = {
                "r": round(r, 4),
                "p": round(p, 6),
                "n": len(x[mask]),
                "sig": p < 0.05,
            }

    return {
        "timestamp": datetime.now().isoformat(),
        "data_range": f"{daily['date'].min().date()} ~ {daily['date'].max().date()}",
        "total_days": len(daily),
        "regime_distribution": reg_dist,
        "regime_conditional_momentum": reg_momentum,
        "recent": recent,
        "chain": chain,
    }


def gen_report(result: dict[str, Any]) -> str:
    """生成可读的市场报告。"""
    r = result
    rec = r["recent"]
    adv = rec.get("current_advice", {})

    lines = ["# 情绪周期市场脉搏报告"]
    lines.append(f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"> 数据范围: {r['data_range']} 总计 {r['total_days']} 天\n")

    # ═══ 当前状态 ═══
    lines.append("## 📊 当前市场状态")
    regime = rec["current_regime"]
    emoji = adv.get("emoji", "")
    lines.append(f"\n**当前情绪 regime: {emoji} {regime}**")
    lines.append(f"\n{adv.get('action', '')}\n")
    lines.append(f"- 聚焦: {adv.get('focus', '')}")
    lines.append(f"- ✅ 做: {adv.get('do', '')}")
    lines.append(f"- ❌ 不做: {adv.get('dont', '')}\n")

    # ═══ 最近趋势 ═══
    lines.append("## 📈 最近 60 天趋势")
    lines.append(f"- 溢价率均值: {rec['prem_mean']:.2f}%")
    lines.append(f"- 溢价率中位数: {rec['prem_median']:.2f}%")
    lines.append(f"- 溢价率为正占比: {rec['prem_positive_ratio'] * 100:.1f}%")
    lines.append(
        f"- 溢价率趋势斜率: {rec['prem_trend_slope']:.4f} "
        f"{'↗️' if rec['prem_trend_slope'] > 0 else '↘️'}"
    )
    lines.append(
        f"- Regime 趋势斜率: {rec['regime_trend_slope']:.4f} "
        f"{'↗️ (回暖)' if rec['regime_trend_slope'] > 0.3 else '↘️ (降温)' if rec['regime_trend_slope'] < -0.3 else '→ (震荡)'}"
    )
    lines.append(f"- 连续正溢价天数: {rec['positive_prem_streak']} 天\n")

    # 最近 10 天溢价率
    lines.append("### 最近 10 天溢价率")
    lines.append("| 日期 | 溢价率 |")
    lines.append("|------|--------|")
    for d, p in rec.get("last_n_prem", {}).items():
        arrow = "🟢" if p > 0 else "🔴"
        lines.append(f"| {d} | {p:.2f}% {arrow} |")
    lines.append("")

    # ═══ Regime 切换 ═══
    if rec["recent_transitions"]:
        lines.append("## 🔄 最近 30 天 Regime 切换")
        lines.append("| 日期 | 从 → 到 | 方向 |")
        lines.append("|------|---------|------|")
        for t in rec["recent_transitions"]:
            dir_emoji = (
                "🟢"
                if REGIME_ADVICE.get(t["to"], {}).get("emoji", "") == "🔥"
                else "🔴"
            )
            lines.append(f"| {t['date']} | {t['from']} → {t['to']} | {dir_emoji} |")
        lines.append("")

    # ═══ 全市场 regime 分布 ═══
    lines.append("## 📊 全量 Regime 分布 (2018~2026)")
    lines.append("| Regime | 天数 | 占比 |")
    lines.append("|--------|------|------|")
    for reg in ["冰点", "偏低", "常态", "偏高", "高潮"]:
        cnt = r["regime_distribution"].get(reg, 0)
        pct = cnt / r["total_days"] * 100
        lines.append(f"| {reg} | {cnt} | {pct:.1f}% |")
    lines.append("")

    # ═══ 条件化动量 ═══
    lines.append("## 📊 Regime 条件化动量")
    lines.append(
        "(每个 regime 内部溢价率的 Lag-1 自相关 — 高且显著 = 该 regime 下溢价率有延续性)"
    )
    lines.append("| Regime | Lag-1 r | p-value | 显著? |")
    lines.append("|--------|---------|---------|------|")
    for reg in ["冰点", "偏低", "常态", "偏高", "高潮"]:
        m = r["regime_conditional_momentum"].get(reg, {})
        if m:
            sig = "✅" if m["p"] < 0.05 else "❌"
            lines.append(f"| {reg} | {m['r']} | {m['p']} | {sig} |")
    lines.append("")

    # ═══ 兑现链 ═══
    lines.append("## 🔗 兑现链")
    for key, val in r["chain"].items():
        label = {
            "prem_to_nup_lag1": "溢价率(t)→涨停数(t+1)",
            "prem_to_nup_lag2": "溢价率(t)→涨停数(t+2)",
        }.get(key, key)
        sig = "✅" if val["sig"] else "❌"
        lines.append(f"- {label}: r={val['r']}, p={val['p']} {sig}")
    lines.append("")

    # ═══ 交易指导 ═══
    lines.append("## 💡 当前操作思路")
    lines.append(f"""
当前处于 **{emoji} {regime}** 阶段：
{adv.get("action", "")}

建议关注:
1. {adv.get("focus", "")}
2. 做: {adv.get("do", "")}
3. 不做: {adv.get("dont", "")}
""")

    regime_change = (
        "回暖"
        if rec.get("regime_trend_slope", 0) > 0.3
        else ("降温" if rec.get("regime_trend_slope", 0) < -0.3 else "震荡")
    )
    lines.append(f"""
### 近期关键信号
- Regime 趋势: **{regime_change}**
- 溢价率方向: **{"偏多" if rec.get("prem_trend_slope", 0) > 0 else "偏空"}**
- 连续正溢价: {rec.get("positive_prem_streak", 0)} 天

{
        (
            "⚠️ 若连续正溢价超过 5 天，说明情绪过热，警惕高潮退潮"
            if rec.get("positive_prem_streak", 0) >= 5
            else "✅ 溢价率刚转正不久，情绪处于回暖初期，做多窗口仍在"
            if rec.get("positive_prem_streak", 0) >= 2
            else "⏳ 溢价率持续为负，等转正信号再入场"
        )
    }
""")

    return "\n".join(lines)


def main() -> int:
    run_id = _run_id()
    output_dir = OUTPUT_BASE / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Run: {run_id}")

    t0 = time.time()

    result = run_pulse()
    report = gen_report(result)

    elapsed = time.time() - t0
    result["elapsed_seconds"] = round(elapsed, 1)

    # 写入
    (output_dir / "report.md").write_text(report, encoding="utf-8")

    def ser(obj: Any) -> Any:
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
        json.dump(result, f, default=ser, ensure_ascii=False, indent=2)

    manifest = {
        "run_id": run_id,
        "command": "python scripts/sentiment_market_pulse.py",
        "exit_code": 0,
        "timestamp": datetime.now().isoformat(),
        "elapsed_seconds": round(elapsed, 1),
        "git_sha": os.popen("git rev-parse HEAD 2>/dev/null").read().strip()
        or "unknown",
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(report)
    logger.info(f"Done: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
