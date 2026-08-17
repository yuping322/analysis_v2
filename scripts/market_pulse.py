#!/usr/bin/env python3
"""
情绪周期市场脉搏 — 自适应多尺度分析

功能:
  1. 自动检测市场节奏（振荡频率自适应滚窗）
  2. 多尺度分析：快(8d)/主(15d)/慢(20d) 三窗对比
  3. 连续情绪得分 + 离散 regime 双视图
  4. 当前操作建议
  5. 可运行: python scripts/market_pulse.py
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
logger = logging.getLogger("market_pulse")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SD_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache/temp/research"
MIN_UP10 = 9.5
MIN_STOCKS = 3
REGIME_NAMES = ["冰点", "偏低", "常态", "偏高", "高潮"]
REGIME_Q = [0.15, 0.35, 0.65, 0.85]
REGIME_COLORS = {
    "冰点": "blue",
    "偏低": "cyan",
    "常态": "gray",
    "偏高": "orange",
    "高潮": "red",
}

REGIME_ADVICE = {
    "冰点": {
        "action": "等待，不追连板",
        "do": "轻仓试错首板，不做高标接力",
        "dont": "不追 3 板以上，不做右侧加仓",
        "focus": "观察首板溢价是否转正，炸板率是否见顶",
    },
    "偏低": {
        "action": "谨慎试多",
        "do": "小仓参与首板/1进2",
        "dont": "不重仓，不格局",
        "focus": "关注溢价率是否触底反弹，首板封板率提升",
    },
    "常态": {
        "action": "中性，按题材做",
        "do": "按正常题材节奏操作，侧重首板套利",
        "dont": "不追后排跟风，不做情绪博弈",
        "focus": "溢价率围绕均线波动，等方向突破",
    },
    "偏高": {
        "action": "积极做多",
        "do": "参与龙头接力、题材扩散补涨",
        "dont": "不做首板杂毛，聚焦辨识度",
        "focus": "关注龙头晋级率是否持续提升",
    },
    "高潮": {
        "action": "积极做多，但准备减仓",
        "do": "持有核心龙头，但不加仓后排",
        "dont": "不追高标封板股（炸板风险上升）",
        "focus": "警戒炸板率上升，高标分歧信号",
    },
}


def _run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"market_pulse_{ts}_{suffix}"


# ====================================================================
# 数据层
# ====================================================================


def load_daily() -> pd.DataFrame:
    """加载 stock_daily 返回溢价率+涨停数序列 (2013~至今)。"""
    con = duckdb.connect()
    df = con.execute(f"""
        SELECT symbol, date::VARCHAR as d, change_pct
        FROM read_parquet('{SD_DIR}/*/data.parquet', union_by_name=True)
        WHERE change_pct IS NOT NULL AND change_pct > -20 AND change_pct < 30
        ORDER BY symbol, date
    """).fetchdf()
    con.close()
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


# ====================================================================
# 核心计算
# ====================================================================


def compute_composite(daily: pd.DataFrame, window: int) -> pd.DataFrame:
    """计算复合情绪分 + regime 分类。"""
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


def detect_market_rhythm(daily: pd.DataFrame) -> dict[str, Any]:
    """检测市场节奏，返回推荐窗口参数。

    最近 30 天 regime 切换数决定当前市场类型。
    """
    # 用 15d 滚窗检测节奏
    df = compute_composite(daily, 15)
    last_30 = df.tail(30)
    transitions = sum(
        1
        for i in range(1, len(last_30))
        if last_30["regime"].iloc[i] != last_30["regime"].iloc[i - 1]
    )

    if transitions >= 12:
        rhythm = "超快振荡"
        fast_w, main_w, slow_w = 5, 8, 15
    elif transitions >= 8:
        rhythm = "快速振荡"
        fast_w, main_w, slow_w = 8, 12, 15
    elif transitions >= 5:
        rhythm = "正常节奏"
        fast_w, main_w, slow_w = 10, 15, 20
    else:
        rhythm = "慢速趋势"
        fast_w, main_w, slow_w = 15, 20, 30

    return {
        "rhythm": rhythm,
        "recent_30_transitions": transitions,
        "fast_window": fast_w,
        "main_window": main_w,
        "slow_window": slow_w,
    }


def multi_scale_analysis(
    daily: pd.DataFrame,
    fast_w: int,
    main_w: int,
    slow_w: int,
) -> dict[str, dict[str, Any]]:
    """多尺度分析，返回三个窗口的结果。"""
    results = {}
    for label, w in [("fast", fast_w), ("main", main_w), ("slow", slow_w)]:
        df = compute_composite(daily, w)
        latest = df.iloc[-1]

        df["next_prem"] = df["prem"].shift(-1)
        heat = df[df["regime"] == "高潮"]["next_prem"].dropna()
        ice = df[df["regime"] == "冰点"]["next_prem"].dropna()
        spread = heat.mean() - ice.mean() if len(heat) > 5 and len(ice) > 5 else 0
        _, mw_p = (
            stats.mannwhitneyu(heat, ice, alternative="two-sided")
            if len(heat) > 5 and len(ice) > 5
            else (0, 1)
        )

        # 最新 N 天溢价率
        recent = df.tail(min(10, len(df)))
        prem_recent = recent["prem"].values
        prem_trend = float(
            np.polyfit(range(len(prem_recent)), prem_recent, 1)[0]
        ) * len(prem_recent)

        results[label] = {
            "window": w,
            "current_regime": latest["regime"],
            "composite_score": float(round(latest["composite"], 4)),
            "prem": float(round(latest["prem"], 4)),
            "n_up": int(latest["n_up"]),
            "prem_z": float(round(latest["prem_z"], 4)),
            "n_up_z": float(round(latest["n_up_z"], 4)),
            "prem_accel": float(round(latest["prem_accel"], 4)),
            "heat_ice_spread": round(spread, 4),
            "timing_p": round(mw_p, 6),
            "timing_pass": "✅" if mw_p < 0.05 else ("⚠️" if mw_p < 0.10 else "❌"),
            "prem_trend": round(prem_trend, 4),
            "last_5_prem": [float(round(x, 4)) for x in df["prem"].tail(5).values],
        }
    return results


# ====================================================================
# 报表
# ====================================================================


def gen_report(
    rhythm: dict[str, Any],
    scales: dict[str, dict[str, Any]],
    daily: pd.DataFrame,
) -> str:
    lines = []

    lines.append("# 情绪周期市场脉搏")
    lines.append(f"\n> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"> 数据: {daily['date'].min().date()} ~ {daily['date'].max().date()}")
    lines.append(f"> 总计 {len(daily)} 交易日\n")

    # ── 市场节奏 ──
    lines.append("## ⏱ 市场节奏 (自适应)")
    lines.append(f"- 最近 30 天 regime 切换: **{rhythm['recent_30_transitions']} 次**")
    lines.append(f"- 判定: **{rhythm['rhythm']}**")
    lines.append(
        f"- 推荐参数: 快={rhythm['fast_window']}d / 主={rhythm['main_window']}d / 慢={rhythm['slow_window']}d\n"
    )

    # ── 当前状态（主窗口） ──
    main = scales.get("main", {})
    curr_regime = main.get("current_regime", "未知")
    adv = REGIME_ADVICE.get(curr_regime, {})

    lines.append("## 📊 当前状态")
    emoji = {"冰点": "🥶", "偏低": "🌧️", "常态": "☁️", "偏高": "🌤️", "高潮": "🔥"}.get(
        curr_regime, "•"
    )
    lines.append(f"\n**{emoji} {curr_regime}** (主窗口 {main.get('window', '?')}d)")
    lines.append(f"- 复合情绪分: {main.get('composite_score')}")
    lines.append(f"- 溢价率: {main.get('prem')}%")
    lines.append(f"- 涨停数: {main.get('n_up')}")
    lines.append(f"- 溢价率 Z: {main.get('prem_z')}")
    lines.append(f"- 涨停数 Z: {main.get('n_up_z')}")
    lines.append(f"- 溢价率加速度: {main.get('prem_accel')}")
    lines.append(
        f"- 溢价率趋势(10d): {main.get('prem_trend')} {'↗️' if (main.get('prem_trend') or 0) > 0 else '↘️'}"
    )
    timing = main.get("timing_pass", "?")
    lines.append(
        f"- Regime 择时能力: {timing} (spread={main.get('heat_ice_spread')})\n"
    )
    lines.append(f"**{adv.get('action', '')}**\n")
    lines.append(f"- 做: {adv.get('do', '')}")
    lines.append(f"- 不做: {adv.get('dont', '')}")
    lines.append(f"- 关注: {adv.get('focus', '')}\n")

    # ── 多尺度对比 ──
    lines.append("## 📐 多尺度对比")
    lines.append("| 维度 | 快指标 | 主指标 | 慢指标 |")
    lines.append("|------|--------|--------|--------|")
    for metric, label in [
        ("window", "滚窗"),
        ("current_regime", "regime"),
        ("composite_score", "情绪分"),
        ("prem", "溢价率(%)"),
        ("prem_z", "溢价率Z"),
        ("n_up_z", "涨停数Z"),
        ("prem_trend", "溢价率趋势"),
        ("timing_pass", "择时能力"),
    ]:
        vals = [
            str(scales.get(k, {}).get(metric, "?")) for k in ["fast", "main", "slow"]
        ]
        lines.append(f"| {label} | {' | '.join(vals)} |")
    lines.append("")

    # ── 最近 N 天溢价率 ──
    lines.append("## 📈 最近 10 天溢价率")
    lines.append("| 日期 | 溢价率 |")
    lines.append("|------|--------|")
    for i in range(min(10, len(daily))):
        row = daily.iloc[-1 - i]
        arrow = "🟢" if row["prem"] > 0 else "🔴"
        lines.append(f"| {row['date'].date()} | {row['prem']:.2f}% {arrow} |")
    lines.append("")

    # ── 操作建议 ──
    lines.append("## 💡 操作建议\n")
    # 根据 regime + 趋势组合建议
    trend = main.get("prem_trend", 0)
    regime = curr_regime

    if regime in ("高潮", "偏高") and trend < 0:
        lines.append("**🔥 高风险信号**: 在高潮/偏高区域溢价率趋势转负，警惕退潮。")
        lines.append("建议: 减仓高标，不开新仓，等冰点再入场。")
    elif regime in ("冰点", "偏低") and trend > 0:
        lines.append("**🌱 回暖信号**: 冰点/偏低区域溢价率趋势转正，机会在靠近。")
        lines.append("建议: 轻仓试错首板，关注 1 进 2。")
    elif regime in ("偏高", "高潮"):
        lines.append("**🌤️ 乐观信号**: 情绪偏暖，做多窗口仍在。")
        lines.append("建议: 积极参与，但设定止损。")
    elif regime in ("冰点", "偏低"):
        lines.append("**🥶 谨慎信号**: 情绪偏冷，等确认回暖再入场。")
        lines.append("建议: 不做右侧追涨，做左侧低吸。")
    else:
        lines.append("**☁️ 中性信号**: 常态振荡，按题材分化操作。")
        lines.append("建议: 跟随题材节奏，不追不杀。")

    lines.append(f"""
### 近期操作框架
- **当前 regime**: {emoji} {curr_regime}
- **方向**: {"做多" if regime in ("偏高", "高潮") else "观望" if regime in ("冰点", "偏低") else "中性"}
- **仓位**: {"6-8成" if regime == "高潮" else "4-6成" if regime == "偏高" else "3-5成" if regime == "常态" else "1-3成" if regime == "偏低" else "0-1成"}
- **核心关注**: {adv.get("focus", "")}
- **明天溢价率**: {"正→继续持有，负→减仓" if regime in ("偏高", "高潮") else "正→开始试多，负→继续等" if regime in ("冰点", "偏低") else "等待方向确认"}
""")

    return "\n".join(lines)


# ====================================================================
# 主入口
# ====================================================================


def main() -> int:
    run_id = _run_id()
    output_dir = OUTPUT_BASE / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Run: {run_id}")

    t0 = time.time()

    # 1. 加载数据
    daily = load_daily()
    logger.info(f"Loaded {len(daily)} days")

    # 2. 检测市场节奏
    rhythm = detect_market_rhythm(daily)
    logger.info(
        f"Rhythm: {rhythm['rhythm']} ({rhythm['recent_30_transitions']} transitions/30d)"
    )

    # 3. 多尺度分析
    scales = multi_scale_analysis(
        daily,
        rhythm["fast_window"],
        rhythm["main_window"],
        rhythm["slow_window"],
    )

    # 4. 报表
    elapsed = time.time() - t0
    report = gen_report(rhythm, scales, daily)

    # 5. 保存
    result = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "elapsed": round(elapsed, 1),
        "rhythm": rhythm,
        "scales": scales,
        "total_days": len(daily),
        "date_range": f"{daily['date'].min().date()} ~ {daily['date'].max().date()}",
    }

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
        json.dump(result, f, default=ser, ensure_ascii=False, indent=2)

    manifest = {
        "run_id": run_id,
        "command": "python scripts/market_pulse.py",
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
