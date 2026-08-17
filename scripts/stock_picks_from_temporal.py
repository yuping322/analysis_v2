#!/usr/bin/env python3
"""基于因子时序增强分析的选股脚本。

使用最新因子数据 + 时序分析确定的最优因子权重，生成选股清单。

用法:
    python3 scripts/stock_picks_from_temporal.py [--top-n 30] [--date 2026-05-20]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from analysis_v2.core.config import ML_FACTORS_ALL_DIR, OUTPUT_DIR

REPORT_PATH = OUTPUT_DIR / "temporal_analysis" / "latest_report.json"
# 信号权重映射
SIGNAL_WEIGHT = {"Strong Buy": 1.0, "Buy": 0.7, "Watch": 0.4, "None": 0.1}


def load_report() -> dict:
    with open(REPORT_PATH) as f:
        return json.load(f)


def get_factor_weights(report: dict) -> pd.DataFrame:
    """从时序报告提取因子权重。

    权重 = composite_score/100 * signal_weight
    同时叠加反转奖励：超卖区因子给额外权重。
    """
    rows = []
    for r in report["factors"]:
        sw = SIGNAL_WEIGHT.get(r["signal"], 0.1)
        base_w = r["composite_score"] / 100.0 * sw
        # 反转奖励: 位置<15% 激励+20%
        bonus = 1.0
        if r["position_pct"] is not None and r["position_pct"] < 15:
            bonus = 1.2
        weight = base_w * bonus
        rows.append(
            {
                "factor": r["factor"],
                "weight": round(weight, 4),
                "signal": r["signal"],
                "composite_score": r["composite_score"],
                "position_pct": r["position_pct"],
                "ic_20d": r["ic_20d"],
                "weight_raw": base_w,
            }
        )
    wdf = pd.DataFrame(rows)
    return wdf[wdf["weight"] > 0.1].sort_values("weight", ascending=False)


from analysis_v2.core.config import FACTOR_FAMILY_MAP


def factor_family(f: str) -> str:
    for fam, cols in FACTOR_FAMILY_MAP.items():
        if f in cols:
            return fam
    return "other"


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--date", type=str, default="2026-05-20")
    parser.add_argument(
        "--min-stocks", type=int, default=50, help="因子有效截面最少股票数"
    )
    args = parser.parse_args()

    latest_date = args.date
    top_n = args.top_n

    # 1. 加载时序报告权重
    print("=" * 60)
    print("因子时序增强 — 选股")
    print("=" * 60)
    report = load_report()
    wdf = get_factor_weights(report)
    print("\n因子权重 (前10):")
    for _, r in wdf.head(10).iterrows():
        fam = factor_family(r["factor"])
        print(f"  {r['factor']:35s}  w={r['weight']:.3f}  [{fam}]")

    # 2. 加载最新因子数据
    year = latest_date[:4]
    fname = f"factors_{latest_date.replace('-', '')}.csv"
    fpath = ML_FACTORS_ALL_DIR / year / fname
    if not fpath.exists():
        # 尝试回退
        files = sorted(ML_FACTORS_ALL_DIR.glob(f"{year}/factors_*.csv"))
        fpath = files[-2] if len(files) > 1 else files[-1]
        print(f"\n⚠ 未找到 {fname}，使用 {fpath.name}")

    use_factors = wdf["factor"].tolist()[:20]  # 用前20个因子
    needed = {"instrument", "trade_date"} | set(use_factors)
    all_cols = pd.read_csv(fpath, nrows=0).columns.tolist()
    needed = [c for c in needed if c in all_cols]
    df = pd.read_csv(fpath, usecols=needed, dtype={"instrument": str})

    # 过滤
    for col in ["is_suspended", "is_st", "risk_flag"]:
        if col in df.columns:
            df = df[df[col] != 1]

    print(f"\n数据: {fpath.name} | {len(df)} 只股票")
    print(f"因子: {len(use_factors)} 个")

    # 3. 计算综合得分
    weights = wdf.set_index("factor")["weight"].to_dict()
    scores = pd.Series(np.zeros(len(df)), index=df.index)
    n_used = 0
    for f in use_factors:
        if f not in df.columns:
            continue
        vals = df[f].values
        mask = ~(np.isnan(vals) | np.isinf(vals))
        if mask.sum() < args.min_stocks:
            continue
        # 截面 rank 归一化到 [-1, 1]
        rank = pd.Series(vals).rank(pct=True)
        norm = rank * 2 - 1
        scores += norm * weights.get(f, 0)
        n_used += 1

    df["composite"] = scores / max(n_used, 1)
    df = df.dropna(subset=["composite"]).sort_values("composite", ascending=False)

    # 4. 输出选股结果
    picks = df.head(top_n * 2)  # 更多候选以过滤重复
    print(f"\n综合得分: {n_used} 个因子参与")
    print(f"\n{'=' * 60}")
    print(f"Top {top_n} 选股 ({latest_date})")
    print(f"{'=' * 60}")

    out_cols = ["instrument", "composite", "trade_date"]
    out_cols += [f for f in use_factors[:3] if f in df.columns]
    out_cols = [c for c in out_cols if c in picks.columns]

    for i, (_, row) in enumerate(picks.head(top_n).iterrows()):
        idx = i + 1
        inst = row["instrument"]
        score = row["composite"]
        # 各因子 rank 展示
        parts = []
        for f in use_factors[:3]:
            if f in row:
                v = row[f]
                parts.append(f"{f}={v:.3f}" if not np.isnan(v) else f"{f}=NaN")
        factor_str = "  ".join(parts)
        print(f"  {idx:2d}. {inst:12s}  score={score:.3f}  {factor_str}")

    # 5. 保存
    out_path = OUTPUT_DIR / "temporal_analysis" / f"stock_picks_{latest_date}.csv"
    picks.head(top_n * 3).to_csv(out_path, index=False)
    print(f"\n已保存: {out_path}")

    # 6. 因子族权重分布
    wdf["family"] = wdf["factor"].map(factor_family)
    fam_w = wdf.groupby("family")["weight"].sum().sort_values(ascending=False)
    print("\n因子族权重分布:")
    for fam, w in fam_w.items():
        bar = "█" * int(w * 20 / fam_w.max())
        print(f"  {fam:12s} {bar} {w:.2f}")


if __name__ == "__main__":
    main()
