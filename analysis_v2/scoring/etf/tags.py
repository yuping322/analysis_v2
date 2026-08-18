"""推荐标签系统"""

from __future__ import annotations

from .dimensions import liquidity_grade


def assign_tags(result: dict) -> list[str]:
    """根据评分结果打标签"""
    tags = []
    dims = result.get("dimension_scores", {})

    # ── 基础标签 ──

    # 品类标杆: 品类第一且所有维度 > 50
    if result.get("category_rank") == 1:
        all_above_50 = all(
            dims.get(k, 0) > 50 for k in ("return", "risk", "liquidity", "cost")
        )
        if all_above_50:
            tags.append("品类标杆")

    # 流动性之选
    adv = result.get("adv_20d", 0)
    if adv > 5000:
        tags.append("流动性之选")

    # 低成本选择
    total_fee = result.get("total_fee", 1)
    if total_fee < 0.20:
        tags.append("低成本选择")

    # 稳健型
    vol = result.get("volatility", 999)
    calmar = result.get("calmar", 0)
    if vol < 15 and calmar > 1:
        tags.append("稳健型")

    # 进取型
    ret_score = dims.get("return", 0)
    if ret_score >= 60 and vol >= 15:
        tags.append("进取型")

    # ── 情景标签 ──

    # 底仓配置: 低波动 + 高流动性 + 低费率 + 高分
    if (
        vol < 20
        and adv > 500
        and total_fee < 0.3
        and result.get("total_score", 0) >= 60
    ):
        tags.append("底仓配置")

    # 波段交易: 高流动性 + 中等波动
    if adv > 1000 and 10 <= vol <= 30:
        tags.append("波段交易")

    # 现金管理
    if "货币" in result.get("category", "") or "短融" in result.get("category", ""):
        tags.append("现金管理")

    # ── 警告标签 ──

    grade = liquidity_grade(adv)
    if grade == "D" or adv < 100:
        tags.append("⚠风险:流动性不足")
    elif grade == "C":
        tags.append("⚠注意:流动性一般")

    if result.get("fund_size", 10) < 1:
        tags.append("⚠风险:迷你基金")

    premium = result.get("avg_premium", 0)
    if premium > 3:
        tags.append("⚠风险:高溢价")

    if result.get("n_trading_days", 0) < 20:
        tags.append("⚠注意:新基")

    return tags
