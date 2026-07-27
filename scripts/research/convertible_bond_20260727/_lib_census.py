"""可转债 Alpha 研究 — trial census 写盘。

每个 phase 调参网格 + 选参依据写盘到
data_cache/temp/research/convertible_bond_20260727/trial_census/
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def write_census(
    run_root: Path,
    phase: str,
    records: list[dict[str, Any]],
    source_note: str = "",
) -> Path:
    """写入 trial census CSV。

    Args:
        run_root: phase_X_<run_id>/ 目录
        phase: phase 名称（如 "phase_1"）
        records: 调参结果列表
        source_note: 附加说明

    Returns:
        产出 CSV 路径
    """
    census_dir = run_root.parent / "trial_census"
    census_dir.mkdir(parents=True, exist_ok=True)

    # 规范 phase 格式
    phase_name = phase.replace(" ", "_").lower()
    csv_path = census_dir / f"{phase_name}_census.csv"

    all_keys: set[str] = set()
    for r in records:
        all_keys.update(r.keys())

    fieldnames = sorted(all_keys)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    logger.info("trial census written: %s (%d rows)", csv_path, len(records))
    return csv_path


def write_census_md(
    run_root: Path,
    phase: str,
    records: list[dict[str, Any]],
    selection_logic: str,
    final_params: dict[str, Any],
    source_note: str = "",
) -> Path:
    """写入 trial census Markdown。

    Args:
        run_root: phase_X_<run_id>/ 目录
        phase: phase 名称
        records: 调参结果
        selection_logic: 选参逻辑说明
        final_params: 最终选定参数
        source_note: 附加说明

    Returns:
        产出 MD 路径
    """
    census_dir = run_root.parent / "trial_census"
    phase_name = phase.replace(" ", "_").lower()
    md_path = census_dir / f"{phase_name}_census.md"

    lines = [
        f"# {phase} Trial Census",
        "",
        "## 调参网格",
        "",
        "| 参数 | 值 |",
        "|---|---|",
    ]

    for r in records:
        lines.append(
            f"| {json.dumps({k: r[k] for k in r if k in r}, ensure_ascii=False)} | |"
        )

    lines += [
        "",
        "## 选参逻辑",
        "",
        selection_logic,
        "",
        "## 最终选定参数",
        "",
        json.dumps(final_params, ensure_ascii=False, indent=2),
        "",
    ]
    if source_note:
        lines += [source_note, ""]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("trial census md written: %s", md_path)
    return md_path
