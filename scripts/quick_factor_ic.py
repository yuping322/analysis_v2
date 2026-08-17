#!/usr/bin/env python3
"""快速 IC 验证：从 1426 个注册因子中抽样 30 个跑 5d 截面 IC。

用法:
  uv run python3 scripts/quick_factor_ic.py --start 2024-01-01 --end 2025-12-31
  uv run python3 scripts/quick_factor_ic.py --category momentum volatility --limit 50
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from analysis_v2.core import FactorCache


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--limit", type=int, default=30, help="每类别抽样上限")
    p.add_argument(
        "--category",
        nargs="*",
        default=None,
        help="限定类别（默认覆盖量价/动量/波动/估值/质量/资金流/AI/技术）",
    )
    p.add_argument("--top", type=int, default=15, help="展示前 N 个有效因子")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    cache = FactorCache()

    # 1. 选因子：从注册表按类别抽样
    import json
    import subprocess

    r = subprocess.run(
        ["analysis-v2", "factor", "list", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    all_factors = json.loads(r.stdout)
    print(f"注册因子总数: {len(all_factors)}")

    # 默认覆盖 8 大类
    default_cats = [
        "momentum",
        "volatility",
        "volume",
        "valuation",
        "quality",
        "fund_flow",
        "alpha101",
        "qlib_alpha158",
    ]
    target_cats = set(args.category) if args.category else set(default_cats)

    picks = []
    by_cat = {}
    for f in all_factors:
        c = f["category"]
        if c in target_cats:
            by_cat.setdefault(c, []).append(f["factor"])

    for c, fs in by_cat.items():
        # 取前 limit 个
        for name in fs[: args.limit]:
            picks.append(name)

    picks = list(dict.fromkeys(picks))  # 去重保序
    print(f"选取因子: {len(picks)} 个（按类别 {sorted(target_cats)}）")
    for c, fs in by_cat.items():
        print(f"  {c}: {len(fs[: args.limit])}")

    # 2. 检查可用性
    avail = cache.list_available(args.start, args.end)
    avail_set = set(avail) if isinstance(avail, (list, set)) else set()
    if not avail_set:
        print("WARNING: list_available 返回空，仍尝试逐个加载")
    picks_avail = [p for p in picks if p in avail_set] if avail_set else picks
    print(f"可用因子: {len(picks_avail)}/{len(picks)}")

    if not picks_avail:
        print("ERROR: 无可用因子")
        return

    # 3. 加载因子面板 + 收益面板
    print(f"\n加载因子面板 {args.start}→{args.end}...")
    t1 = time.time()
    panels = cache.get_many(picks_avail, args.start, args.end)
    print(f"  加载 {len(panels)} 个因子面板, {time.time() - t1:.1f}s")

    if not panels:
        print("ERROR: 无面板数据")
        return

    # 4. 加载收盘价 → 计算前瞻收益
    t2 = time.time()
    ohlcv = cache.load_market_panel(args.start, args.end)
    close = ohlcv.get("close")
    if close is None:
        print("ERROR: 无 close 面板")
        return
    fwd_5d = (close.shift(-5) / close - 1).stack().rename("fwd_5d")
    fwd_5d.index = fwd_5d.index.set_names(["date", "symbol"])
    print(f"  前瞻收益面板: {len(fwd_5d)} 行, {time.time() - t2:.1f}s")

    # 5. 计算每个因子的截面 IC（Spearman rank correlation）
    print("\n计算 IC...")
    t3 = time.time()
    results = []
    for name, panel in panels.items():
        if panel is None or panel.empty:
            continue
        # 对齐：stack 因子面板
        try:
            if isinstance(panel.index, pd.MultiIndex):
                fac = panel.stack().rename(name)
                fac.index = fac.index.set_names(["date", "symbol"])
            else:
                # wide format: rows=date, columns=symbol
                fac = panel.stack().rename(name)
                fac.index = fac.index.set_names(["date", "symbol"])
        except Exception as e:
            print(f"  {name}: 面板格式错 {e}")
            continue

        # 合并
        df = pd.concat([fac, fwd_5d], axis=1, join="inner").dropna()
        if len(df) < 200:
            continue

        # 截面 IC: 每日 spearman
        ic_series = (
            df.groupby(level=0)
            .apply(lambda g: g[name].rank().corr(g["fwd_5d"].rank()))
            .dropna()
        )
        if len(ic_series) < 30:
            continue

        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        ir = ic_mean / (ic_std + 1e-10)
        # 胜率
        win_rate = (ic_series > 0).mean() if ic_mean > 0 else (ic_series < 0).mean()
        results.append(
            {
                "factor": name,
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "ir": ir,
                "win_rate": win_rate,
                "t_stat": ic_mean / (ic_std / (len(ic_series) ** 0.5) + 1e-10),
                "n_days": len(ic_series),
            }
        )

    print(f"  IC 计算完成: {time.time() - t3:.1f}s, {len(results)} 个因子有结果")

    if not results:
        print("ERROR: 无有效 IC 结果")
        return

    # 6. 排序展示
    res = pd.DataFrame(results).sort_values("ir", ascending=False)
    print(f"\n=== Top {args.top} 因子（按 IR 排序）===")
    print(res.head(args.top).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Bottom 5（负向因子）===")
    print(res.tail(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 7. 类别汇总
    print("\n=== 类别平均 IR ===")
    res["category"] = res["factor"].str.split("_").str[0]
    cat_summary = (
        res.groupby("category")
        .agg(
            n=("factor", "count"),
            avg_ir=("ir", "mean"),
            avg_ic=("ic_mean", "mean"),
            positive_rate=("ir", lambda x: (x > 0).mean()),
        )
        .sort_values("avg_ir", ascending=False)
    )
    print(cat_summary.to_string(float_format=lambda x: f"{x:.3f}"))

    if args.save:
        from analysis_v2.core.config import TEMP_DIR

        out = Path(TEMP_DIR) / "quick_factor_ic"
        out.mkdir(parents=True, exist_ok=True)
        res.to_parquet(out / "ic_results.parquet")
        print(f"\n已保存: {out / 'ic_results.parquet'}")

    print(f"\n总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
