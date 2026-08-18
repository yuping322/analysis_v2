#!/usr/bin/env python3
"""快速打印 unified comparison 结果 — 避开超时."""

import json
from pathlib import Path

path = Path("data_cache/temp/research/unified_strategy_comparison/result.json")
if not path.exists():
    print("result.json not found, reading report.md...")
    print(
        Path(
            "data_cache/temp/research/unified_strategy_comparison/report.md"
        ).read_text()
    )
else:
    data = json.loads(path.read_text())
    print(
        f"{'Rank':<5} {'Strategy':<35} {'Sharpe':>8} {'AnnRet':>9} {'MDD':>8} {'Days':>6}"
    )
    print("=" * 72)
    for i, r in enumerate(data):
        s = r.get("sharpe")
        a = r.get("ann_ret")
        m = r.get("mdd")
        if s is None or a is None:
            continue
        rank = "—" if r.get("name") == "MarketEqualWeight" else f"{i:>2}"
        print(
            f"{rank:<5} {r['name']:<35} {s:+8.2f} {a:+8.1%} {m:+7.1%} {r.get('n_days', 0):>5}"
        )
