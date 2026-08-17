"""
报告生成 — 参考 docs/etf_fund_evaluation_framework.md 第7章
"""

import os
from datetime import datetime


def make_star_str(score: float) -> str:
    """分数 → 星级"""
    if score >= 80:
        return "五星"
    if score >= 60:
        return "四星"
    if score >= 45:
        return "三星"
    if score >= 30:
        return "二星"
    return "一星"


def generate_category_report(results: list[dict], category: str) -> str:
    """生成单个品类的推荐报告"""
    lines = []
    lines.append(f"### {category}\n")
    lines.append(
        "| 排名 | 代码 | 名称 | 总分 | 收益 | 风险 | 流动 | 成本 | 稳定 | 跟踪 | 星级 | 标签 |"
    )
    lines.append(
        "|------|------|------|------|------|------|------|------|------|------|------|------|"
    )

    for i, r in enumerate(results[:10], 1):
        dims = r.get("dim_scores", {})
        tags = ", ".join(r.get("tags", []))[:30]
        code = r.get("code", "")
        name = r.get("name", "")[:16]
        score = r.get("total_score", 0)
        star = make_star_str(score)
        lines.append(
            f"| {i} | {code} | {name} | **{score:.0f}** "
            f"| {dims.get('return', 0):.0f} | {dims.get('risk', 0):.0f} "
            f"| {dims.get('liquidity', 0):.0f} | {dims.get('cost', 0):.0f} "
            f"| {dims.get('stability', 0):.0f} | {dims.get('tracking', 0):.0f} "
            f"| {star} | {tags} |"
        )
    lines.append("")
    return "\n".join(lines)


def generate_markdown_report(
    all_results: dict[str, list[dict]], date_str: str = ""
) -> str:
    """生成综合 Markdown 报告 — 参考docs/etf_fund_evaluation_framework.md 第7章"""
    if not date_str:
        date_str = datetime.now().strftime("%Y-%m-%d")

    lines = []
    lines.append(f"# ETF & 基金综合评价 {date_str}")
    lines.append("")
    lines.append("---")

    for cat, results in sorted(all_results.items()):
        if not results:
            continue
        lines.append(generate_category_report(results, cat))

    lines.append("---")
    lines.append(f"*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}*")
    return "\n".join(lines)


# Backwards-compat alias
generate_market_brief = generate_markdown_report


def save_report(content: str, path: str = "") -> str:
    """保存报告到文件"""
    if not path:
        path = f"output/evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path
