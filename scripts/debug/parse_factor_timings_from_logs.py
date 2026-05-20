#!/usr/bin/env python3
"""从 factor_batch 日志解析单因子耗时并汇总 Top-N。"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "logs" / "factor_batch"

# 优先分析 5/19 临时跑批日志
PRIORITY_GLOBS = (
    "factor_temp_20260519_*.log",
    "factor_bench_20260519_*.log",
    "bench_*.log",
)


def _parse_logs(paths: list[Path]) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """返回 (per_factor_times, per_group_total_times)"""
    re_took = re.compile(
        r"factor '(?P<name>[^']+)' took (?P<sec>[\d.]+)s \((?P<n>\d+) symbols\)"
    )
    re_summary = re.compile(
        r"factor timings \[total=(?P<total>[\d.]+)s\]: (?P<body>.+)$"
    )
    re_pair = re.compile(r"([\w.]+)=([\d.]+)s")

    per_factor: dict[str, list[float]] = defaultdict(list)
    per_group: dict[str, list[float]] = defaultdict(list)

    for path in paths:
        text = path.read_text(errors="replace")
        for line in text.splitlines():
            m = re_took.search(line)
            if m:
                per_factor[m.group("name")].append(float(m.group("sec")))
                continue
            m = re_summary.search(line)
            if m:
                body = m.group("body")
                # 用文件名 + 行前缀粗分 file group（前一条 Phase 2 日志）
                per_group[str(path.name)].append(float(m.group("total")))
                for name, sec in re_pair.findall(body):
                    per_factor[name].append(float(sec))
    return per_factor, per_group


def _stats(times: list[float]) -> dict[str, float]:
    if not times:
        return {}
    return {
        "count": len(times),
        "max": max(times),
        "mean": sum(times) / len(times),
        "sum": sum(times),
    }


def main() -> None:
    paths: list[Path] = []
    for pat in PRIORITY_GLOBS:
        paths.extend(sorted(LOG_DIR.glob(pat)))
    if not paths:
        paths = sorted(LOG_DIR.glob("*.log"))
    if not paths:
        print("无日志文件", file=sys.stderr)
        sys.exit(1)

    per_factor, _ = _parse_logs(paths)

    rows = []
    for name, times in per_factor.items():
        if not times or max(times) <= 0:
            continue
        st = _stats(times)
        rows.append((st["max"], st["mean"], st["count"], st["sum"], name))
    rows.sort(reverse=True)

    print(f"解析日志 {len(paths)} 个, 有耗时记录的因子 {len(rows)} 个\n")
    print(f"{'因子':<40} {'最大(s)':>8} {'均值(s)':>8} {'次数':>6} {'累计(s)':>10}")
    print("-" * 78)
    for mx, mean, cnt, total, name in rows[:40]:
        print(f"{name:<40} {mx:8.2f} {mean:8.2f} {cnt:6d} {total:10.1f}")


if __name__ == "__main__":
    main()
