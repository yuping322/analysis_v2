"""
推荐标签系统 — 参考 docs/etf_fund_evaluation_framework.md 第6章
"""

def assign_tags(row: dict, cat_group: str) -> list:
    """根据多维度评分打标签

    Args:
        row: 评分结果字典
        cat_group: 品类组

    Returns:
        str list 标签列表
    """
    tags = []

    # ── 基础标签 ──
    rank = row.get("category_rank", 999)
    dims = row.get("dim_scores", {})

    if rank == 1 and all(d > 50 for d in dims.values()):
        tags.append("品类标杆")

    adv = row.get("avg_daily_turnover_wan", 0)
    if adv > 5000:
        tags.append("流动性之选")

    fee = row.get("total_fee_pct", 1)
    if fee < 0.20:
        tags.append("低成本选择")

    vol = row.get("ann_vol_pct", 100)
    cal = row.get("calmar", 0)
    if vol < 15 and cal > 1:
        tags.append("稳健型")

    ret_score = dims.get("return", 0)
    if ret_score >= 80:
        tags.append("进取型")

    # ── 情景标签 ──
    if adv > 1000 and vol < 25:
        tags.append("底仓配置")
    if adv > 5000 and 15 < vol < 35:
        tags.append("波段交易")

    # ── 警告标签 ──
    if adv < 100:
        tags.append("风险:流动性")
    premium = row.get("avg_premium_pct") or 0
    if premium > 3:
        tags.append("风险:溢价")
    age = row.get("age_years", 10)
    if age < 1:
        tags.append("风险:新基")
    size = row.get("size_yuan", 0)
    if size < 5000 * 10000:
        tags.append("风险:迷你")
    td = row.get("tracking_diff_pct")
    if td is not None and td < -0.5:
        tags.append("风险:负偏离")

    return tags
