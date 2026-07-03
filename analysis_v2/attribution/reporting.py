"""归因报告生成 — Markdown 格式"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from analysis_v2.attribution.judgment_log import JudgmentLog
from analysis_v2.attribution.matrix import AttributionMatrix
from analysis_v2.attribution.decomposition import ReturnDecomposer
from analysis_v2.core.config import TEMP_EVALUATION_DIR


def generate_attribution_report(
    log: JudgmentLog | None = None,
    date_range: tuple[str, str] | None = None,
    output_dir: str | Path | None = None,
) -> str:
    """生成完整的归因分析报告（Markdown）。

    Args:
        log: JudgmentLog 实例，None 则新建
        date_range: (start_date, end_date)
        output_dir: 输出目录，默认 TEMP_EVALUATION_DIR

    Returns:
        Markdown 报告文件路径
    """
    if log is None:
        log = JudgmentLog()
    mat = AttributionMatrix(log.db_path)

    output_dir = Path(output_dir or TEMP_EVALUATION_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"attribution_report_{timestamp}.md"

    lines: list[str] = []

    # 标题
    lines.append("# 主题验证 — 成败归因报告\n")
    date_str = f"{date_range[0]} ~ {date_range[1]}" if date_range else "全部日期"
    lines.append(
        f"**报告时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}  "
        f"|  **日期范围**: {date_str}\n\n"
    )

    # 一、成败总览
    result = mat.build(date_range=date_range, horizon=60)
    lines.append("## 一、成败总览\n\n")
    lines.append("| 指标 | 值 |\n|------|-----|\n")
    lines.append(f"| 判断总次数 | {result['n_judgments']} |\n")
    lines.append(f"| 精确率 (Precision) | {result['precision']:.3f} |\n")
    lines.append(f"| 召回率 (Recall) | {result['recall']:.3f} |\n")
    lines.append(f"| 准确率 (Accuracy) | {result['accuracy']:.3f} |\n")
    lines.append(f"| F1 Score | {result['f1_score']:.3f} |\n\n")

    # 混淆矩阵
    m = result["matrix"]
    lines.append("### 混淆矩阵\n\n")
    lines.append("| | 实际 Positive | 实际 Negative |\n|------|------|------|\n")
    lines.append(f"| **预测 Positive** | TP: {m.get('TP', 0)} | FP: {m.get('FP', 0)} |\n")
    lines.append(f"| **预测 Negative** | FN: {m.get('FN', 0)} | TN: {m.get('TN', 0)} |\n\n")

    # 各象限超额收益
    qr = result["quadrant_returns"]
    if qr:
        lines.append("### 各象限超额收益\n\n")
        lines.append("| 象限 | 均值 | 标准差 | 数量 |\n|------|------|--------|------|\n")
        for quad in ["TP", "FP", "TN", "FN"]:
            if quad in qr:
                quad_data = qr[quad]
                lines.append(
                    f"| {quad} | {quad_data.get('mean', 0):.4f} | "
                    f"{quad_data.get('std', 0):.4f} | {quad_data.get('count', 0)} |\n"
                )
        lines.append("\n")

    # 二、假阳性归因
    lines.append("## 二、假阳性归因\n\n")
    try:
        fail_df = log._conn.execute(
            """
            SELECT j.*, o.forward_return, o.excess_return, o.max_drawdown
            FROM judgments j
            INNER JOIN outcomes o ON j.id = o.judgment_id
            WHERE o.horizon_days = 60 AND o.confirmed = 0 AND j.action = 'buy'
            """
        ).fetchdf()
        if not fail_df.empty:
            failure_counts: dict[str, int] = {}
            for _, row in fail_df.iterrows():
                j_dict = {
                    "confidence": row.get("confidence", 0.5),
                    "confirmation_score": row.get("confirmation_score", 0.0),
                    "causal_chain": row.get("causal_chain", ""),
                    "action": row.get("action", "hold"),
                }
                o_dict = {
                    "forward_return": row.get("forward_return", 0.0),
                    "excess_return": row.get("excess_return", 0.0),
                    "max_drawdown": row.get("max_drawdown", 0.0),
                }
                ftype = AttributionMatrix.classify_failure(j_dict, o_dict)
                failure_counts[ftype] = failure_counts.get(ftype, 0) + 1
            lines.append("| 失败类型 | 次数 | 占比 |\n|----------|------|------|\n")
            total_fail = sum(failure_counts.values())
            for ftype, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
                pct = count / total_fail * 100 if total_fail > 0 else 0
                lines.append(f"| {ftype} | {count} | {pct:.1f}% |\n")
        else:
            lines.append("（无假阳性判断）\n")
    except Exception:
        lines.append("（数据不足，无法归因）\n")
    lines.append("\n")

    # 三、收益分解
    lines.append("## 三、收益分解\n\n")
    try:
        port_returns = log._conn.execute(
            "SELECT excess_return FROM outcomes WHERE horizon_days = 60"
        ).fetchdf()["excess_return"]
        if not port_returns.empty and len(port_returns) > 5:
            decomposer = ReturnDecomposer()
            bench_returns = pd.Series(
                [0.0] * len(port_returns), index=port_returns.index
            )
            decomp = decomposer.decompose(port_returns, bench_returns)
            lines.append("| 成分 | 值 |\n|------|-----|\n")
            lines.append(f"| 总收益 | {decomp['total_return']:.4f} |\n")
            lines.append(f"| Beta 收益 | {decomp['beta_return']:.4f} |\n")
            lines.append(f"| 主题 Beta | {decomp['theme_beta_return']:.4f} |\n")
            lines.append(f"| 结构 Alpha | {decomp['structure_alpha']:.4f} |\n")
            lines.append(f"| 择时 Alpha | {decomp['timing_alpha']:.4f} |\n")
            lines.append(f"| 残差 | {decomp['residual']:.4f} |\n")
            lines.append(f"| R² | {decomp['r_squared']:.4f} |\n")
        else:
            lines.append("（数据不足，无法分解）\n")
    except Exception:
        lines.append("（数据不足，无法计算）\n")
    lines.append("\n")

    # 四、按主题汇总
    lines.append("## 四、按主题汇总\n\n")
    try:
        theme_summary = log._conn.execute(
            """
            SELECT
                j.theme,
                COUNT(*) as n_judgments,
                AVG(o.excess_return) as avg_excess_return,
                SUM(CASE WHEN o.confirmed = 1 THEN 1 ELSE 0 END) as n_confirmed,
                SUM(CASE WHEN j.action = 'buy' THEN 1 ELSE 0 END) as n_buy
            FROM judgments j
            INNER JOIN outcomes o ON j.id = o.judgment_id
            WHERE o.horizon_days = 60
            GROUP BY j.theme
            ORDER BY n_judgments DESC
            """
        ).fetchdf()
        if not theme_summary.empty:
            lines.append(theme_summary.to_markdown(index=False))
        else:
            lines.append("（无数据）\n")
    except Exception:
        lines.append("（查询失败）\n")
    lines.append("\n")

    report_content = "\n".join(lines)
    report_path.write_text(report_content, encoding="utf-8")
    return str(report_path)
