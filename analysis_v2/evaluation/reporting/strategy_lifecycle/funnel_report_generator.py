"""FunnelReportGenerator — 卫星策略阶段汇总报告。

从账本读取全部证书记录，按 lifecycle Stage 归类，
输出 funnel 报告（Markdown）。

用法:
    python -m analysis_v2.evaluation.strategy_lifecycle.funnel_report_generator
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from analysis_v2.evaluation.statistics.audit.ledger import Ledger
from analysis_v2.evaluation.reporting.strategy_lifecycle.config import Stage
from analysis_v2.evaluation.reporting.strategy_lifecycle.funnel import compute_funnel

logger = logging.getLogger(__name__)


def generate_funnel_markdown() -> str:
    """生成卫星策略 funnel 报告（Markdown）。"""
    ledger = Ledger()
    count = ledger.count()
    entries = ledger.iter_all()

    # 按因子分组，取最新证书
    latest: dict[str, dict[str, Any]] = {}
    for e in entries:
        f = e.get("factor", "unknown")
        latest[f] = e  # 覆盖 = 取最新

    # 卫星策略因子列表
    satellite_factors = ["PEAD_S1", "INSIDER_S2", "REPO_S3", "RETAIL_REVERSAL_S4"]

    lines = []
    lines.append("# 卫星策略 Funnel 报告")
    lines.append(f"\n> 生成时间: {__import__('datetime').datetime.now().isoformat()[:19]}")
    lines.append(f"> 账本总记录: {count}")
    lines.append("")

    lines.append("## 各策略证书状态\n")
    lines.append("| 策略 | 因子 | 证书 | 得分 | 账本哈希 | 阶段 |")
    lines.append("|------|------|------|------|----------|------|")

    for name in satellite_factors:
        cert_entry = latest.get(name)
        if cert_entry:
            cert = cert_entry.get("cert", "N/A")
            score = cert_entry.get("score", "N/A")
            ch = cert_entry.get("content_hash", "N/A")[:12]
            # 阶段判定
            if cert == "PASS":
                stage = Stage.CANDIDATE.label_cn
            elif cert == "WEAK":
                stage = "观察"
            else:
                stage = "研究"
            lines.append(f"| {name} | {cert_entry.get('factor', '?')} | {cert} | {score} | {ch}... | {stage} |")
        else:
            lines.append(f"| {name} | - | 未提交 | - | - | 研究 |")

    lines.append("")
    lines.append("## 沉淀结论\n")

    for name in satellite_factors:
        cert_entry = latest.get(name)
        if cert_entry and cert_entry.get("cert") == "FAIL":
            lines.append(f"- **{name}**: FAIL — 按设计预期关闭方向，不进入 paper")
        elif cert_entry and cert_entry.get("cert") == "PASS":
            lines.append(f"- **{name}**: PASS — 进入 paper 模拟盘")
        elif cert_entry and cert_entry.get("cert") == "WEAK":
            lines.append(f"- **{name}**: WEAK — 观察 1 个跟踪期后决定")
        else:
            lines.append(f"- **{name}**: 未提交 — 仍需评估")

    lines.append("")
    lines.append("## 账本完整性\n")
    lines.append(f"- 总提交数: {count}")
    lines.append(f"- 链完整性: {'通过' if ledger.verify_chain() else 'FAIL'}")
    lines.append(f"- 账本路径: `{ledger._path}`")

    return "\n".join(lines)


def main() -> int:
    md = generate_funnel_markdown()
    output_dir = Path("data_cache") / "temp" / "research"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "funnel_report.md"
    path.write_text(md)
    print(md)
    print(f"\n[funnel 报告写入: {path}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
