#!/usr/bin/env python3
"""W3.2 R6 — v19 wide + R3 板块龙头 best 真等权 50/50 mix (用真 NAV).

从 R5 已跑出 v19 wide NAV 与 R3 best NAV 做精确 mix.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_BASE = Path("data_cache/temp/backtest/w32_r6_mix")

R5_DIR = Path("data_cache/temp/backtest/w32_r5_20260722_111239_6e930e")
R3_DIR = Path("data_cache/temp/backtest/w32_r3_20260722_095640_871f00")


def metrics(nav):
    ret = nav.pct_change().dropna()
    ann_ret = float(nav.iloc[-1] ** (252 / len(nav)) - 1) if len(nav) > 1 else 0
    vol = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / vol if vol > 0 else 0
    drawdown = nav / nav.cummax() - 1
    max_dd = float(drawdown.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    return {
        "annual_return": round(ann_ret, 6),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar_ratio": round(calmar, 4),
        "total_return": round(float(nav.iloc[-1] - 1), 4),
    }


def main():
    print("=" * 72)
    print("W3.2 R6 — v19 wide + R3 best 真等权 50/50 mix")
    print("=" * 72)
    t0 = time.time()

    r5_nav_df = pd.read_parquet(R5_DIR / "nav.parquet")
    r3_nav_df = pd.read_parquet(R3_DIR / "nav.parquet")

    # v19 wide
    v19_nav = r5_nav_df["A_v19_wide"].dropna()
    print(f"v19 wide: {len(v19_nav)} days, last={v19_nav.iloc[-1]:.4f}")

    # R3 best
    r3_best_col = "A_limup20__comp_liq__3x7__M"
    r3_nav = r3_nav_df[r3_best_col].dropna()
    print(f"R3 best ({r3_best_col}): {len(r3_nav)} days, last={r3_nav.iloc[-1]:.4f}")

    # Reindex 到公共日期
    common_idx = v19_nav.index.intersection(r3_nav.index)
    v19_al = v19_nav.reindex(common_idx).fillna(method="ffill")
    r3_al = r3_nav.reindex(common_idx).fillna(method="ffill")
    print(f"common index: {len(common_idx)} days")

    results: dict[str, dict] = {}
    navs: dict[str, pd.Series] = {}

    # v19 only (reindexed)
    m_v19 = metrics(v19_al)
    results["v19_wide_only"] = m_v19
    navs["v19_wide_only"] = v19_al
    print(
        f"v19 wide: S={m_v19['sharpe_ratio']:.3f} R={m_v19['annual_return'] * 100:.2f}% DD={m_v19['max_drawdown'] * 100:.1f}%"
    )

    # R3 only
    m_r3 = metrics(r3_al)
    results["r3_best_only"] = m_r3
    navs["r3_best_only"] = r3_al
    print(
        f"R3 best: S={m_r3['sharpe_ratio']:.3f} R={m_r3['annual_return'] * 100:.2f}% DD={m_r3['max_drawdown'] * 100:.1f}%"
    )

    # Mix 各种比例
    print("\nMix 网格:")
    for w_v19 in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        w_r3 = 1.0 - w_v19
        mix = v19_al * w_v19 + r3_al * w_r3
        # 关键: NAV mix 重新归一, 因为初始 mix 可能不为 1.0
        # v19_wide 与 r3 best 第 1 天都是 1.0, 所以 mix 也 1.0
        m = metrics(mix)
        label = f"mix_v19x{w_v19:.1f}_r3x{w_r3:.1f}"
        results[label] = m
        navs[label] = mix
        print(
            f"  {label}: S={m['sharpe_ratio']:.3f} R={m['annual_return'] * 100:.2f}% DD={m['max_drawdown'] * 100:.1f}%"
        )

    # Best Sharpe mix
    ranking = sorted(
        [(k, v) for k, v in results.items() if "error" not in v],
        key=lambda x: x[1]["sharpe_ratio"],
        reverse=True,
    )
    top = ranking[0]
    print()
    print(
        f"Best mix: {top[0]}: S={top[1]['sharpe_ratio']:.3f} R={top[1]['annual_return'] * 100:.2f}% DD={top[1]['max_drawdown'] * 100:.1f}%"
    )

    beat_v19 = top[1]["sharpe_ratio"] > 1.110
    beat_w31 = top[1]["sharpe_ratio"] > 1.301
    print(f"beat v19 (1.110): {beat_v19}")
    print(f"beat w31 (1.301): {beat_w31}")

    # 输出
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_BASE.parent / f"w32_r6_{ts}_{abs(hash(ts)) % 0xFFFFFF:06x}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if navs:
        nav_df = pd.concat(navs, axis=1)
        nav_df.columns = [
            "_".join(c) if isinstance(c, tuple) else c for c in nav_df.columns
        ]
        nav_df.to_parquet(out_dir / "nav.parquet")

    (out_dir / "result.json").write_text(
        json.dumps(
            {
                "config": "v19 wide + R3 best 真等权 mix",
                "start": "2020-01-01",
                "end": "2026-06-30",
                "baseline_v19": {
                    "sharpe": 1.110,
                    "annual_return": 0.285,
                    "max_drawdown": -0.353,
                },
                "baseline_w31_wide": {
                    "sharpe": 1.301,
                    "annual_return": 0.359,
                    "max_drawdown": -0.272,
                },
                "configs": results,
                "ranking": [{"config": k, **v} for k, v in ranking],
                "beat_v19": beat_v19,
                "beat_w31": beat_w31,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    lines = [
        "# W3.2 R6 — v19 wide + R3 best 真等权 mix 结果",
        "",
        "- Period: 2020-01 ~ 2026-06",
        "- v19 wide NAV from R5 (复现 S=0.939)",
        "- R3 best NAV = A_limup20__comp_liq__3x7__M (S=0.711)",
        "",
        "## Baseline",
        "| 配置 | Sharpe | AnnRet | MaxDD |",
        "|---|---|---|---|",
        "| v19 baseline (cli) | 1.110 | 28.5% | -35.3% |",
        "| W3.1 wide (cli)    | 1.301 | 35.9% | -27.2% |",
        "",
        "## Mix 网格",
        "",
        "| 配置 | S | AnnRet | MaxDD | Calmar |",
        "|---|---|---|---|---|",
    ]
    for k, v in ranking:
        lines.append(
            f"| `{k}` | {v['sharpe_ratio']:.3f} | {v['annual_return'] * 100:.2f}% | {v['max_drawdown'] * 100:.1f}% | {v['calmar_ratio']:.3f} |"
        )

    best = ranking[0]
    lines += [
        "",
        "## 总结",
        f"- 最佳组合: `{best[0]}` S={best[1]['sharpe_ratio']:.3f} R={best[1]['annual_return'] * 100:.2f}% DD={best[1]['max_drawdown'] * 100:.1f}%",
        f"- 跑过 v19 (1.110): {'YES' if beat_v19 else 'NO'}",
        f"- 跑过 W3.1 wide (1.301): {'YES' if beat_w31 else 'NO'}",
    ]
    (out_dir / "report.md").write_text("\n".join(lines))

    print(f"\nOutput: {out_dir}")
    print(f"✓ Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
