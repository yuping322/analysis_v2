"""
把 active_fund_scores.csv 格式化追加到 non_industry_etf_ranked.md
同时对比 DingTalk trade_score，评估方法差异
"""

import csv

import numpy as np

CSV_PATH = "output/active_fund_scores.csv"
REPORT_PATH = "output/non_industry_etf_ranked.md"


# ── DingTalk trade_score 实现（为了对比）─────────────────────────────
def trade_score_from_row(avg_ret, max_dd, rank_pct):
    """模拟 DingTalk 的 trade_score 对已有打分的基金进行同口径对比"""
    # 基础: score_one_row = 收益 - 0.5 * 回撤
    base = avg_ret - 0.5 * max_dd
    # 排名惩罚: rank_pct > 50 罚 -30
    penalty = -30 if rank_pct > 50 else 0
    raw = base + penalty
    # tanh 压缩
    fs = np.tanh(raw / 50) * 100
    return round(float(min(95, max(0, fs))), 1)


def load_csv():
    rows = []
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def format_section():
    rows = load_csv()
    # 按 score 降序
    rows.sort(key=lambda r: float(r["score"]), reverse=True)

    lines = []
    lines.append("\n\n---\n")
    lines.append("## 十一、主动股混基金\n")
    lines.append(
        "> 数据来源: 雪球多周期业绩 | 评价方法: v3多维度打分（收益权重40%+排名20%+回撤20%+稳定性10%）"
    )
    lines.append("> 对比: DingTalk trade_score（收益-0.5×回撤-排名惩罚->tanh压缩）\n")
    lines.append(
        "| 排名 | 代码 | 名称 | 管理人 | 投资类型 | v3总分 | 星级 | DingTalk分 | 排名%↓ | 最大回撤% | 平均收益% |"
    )
    lines.append(
        "|------|------|------|--------|--------|--------|------|-----------|---------|---------|----------|"
    )

    # 按管理人聚合
    mgmt_groups = {}
    for r in rows:
        mgmt = r["management"]
        if mgmt not in mgmt_groups:
            mgmt_groups[mgmt] = []
        mgmt_groups[mgmt].append(r)

    # 全局排名
    rank = 0
    for r in rows:
        rank += 1
        code = r["code"]
        name = r["name"]
        ftype = r["type"]
        mgmt = r["management"]
        score = float(r["score"])
        star = r["star"]
        rank_pct = float(r.get("rank_pct", 0))
        max_dd = float(r.get("max_dd", 0))
        avg_ret = float(r.get("avg_ret", 0))

        # 计算 DingTalk trade_score
        dingtalk_score = trade_score_from_row(avg_ret, max_dd, rank_pct)

        lines.append(
            f"| {rank} | {code} | {name} | {mgmt} | {ftype} "
            f"| {score:.1f} | {star} | {dingtalk_score} "
            f"| {rank_pct:.1f} | {max_dd:.2f} | {avg_ret:.1f} |"
        )

    # ── 统计信息 ──
    lines.append("\n**统计摘要**")
    scores = [float(r["score"]) for r in rows]
    dt_scores = [
        trade_score_from_row(
            float(r.get("avg_ret", 0)),
            float(r.get("max_dd", 0)),
            float(r.get("rank_pct", 0)),
        )
        for r in rows
    ]
    lines.append(f"- 样本数: {len(rows)} 只")
    lines.append(
        f"- v3评分: 最高 {max(scores):.1f} | 最低 {min(scores):.1f} | 中位数 {np.median(scores):.1f}"
    )
    lines.append(
        f"- DingTalk分: 最高 {max(dt_scores):.1f} | 最低 {min(dt_scores):.1f} | 中位数 {np.median(dt_scores):.1f}"
    )

    # v3 vs DingTalk 差异分析
    diffs = [abs(s - d) for s, d in zip(scores, dt_scores, strict=False)]
    lines.append(f"- 两方法平均差异: {np.mean(diffs):.1f} 分")

    # ── 按管理人 Top3 ──
    lines.append("\n### 管理人标杆\n")
    for mgmt, funds in sorted(mgmt_groups.items()):
        top3 = sorted(funds, key=lambda f: float(f["score"]), reverse=True)[:3]
        names = "、".join([f"{f['name']}({f['score']}分)" for f in top3])
        lines.append(f"- **{mgmt}**: Top3 → {names}")

    # ── 两方法差异说明 ──
    lines.append("\n### 评价方法对比\n")
    lines.append("| 维度 | v3评价 (本报告) | DingTalk trade_score |")
    lines.append("|------|----------------|---------------------|")
    lines.append(
        "| 核心逻辑 | 多维度加权（收益+排名+回撤+稳定） | 收益 - 0.5×回撤 + 排名惩罚 |"
    )
    lines.append("| 收益权重 | 40% (tanh压缩) | 线性（未压缩） |")
    lines.append("| 排名 | 独立维度20分 | 阈值惩罚（>50%罚30） |")
    lines.append("| 回撤 | 独立维度20分 | 隐含在收益内（-0.5×回撤） |")
    lines.append("| 稳定性 | 10分（年度排名波动） | 无 |")
    lines.append("| 新基金修正 | 无（依赖排名数据） | sqrt(1/5)折价 |")
    lines.append(
        "\n**结论**: v3维度更全面，排名和回撤各自独立计分，稳定性加分降低偶然性。"
    )
    lines.append(
        "DingTalk版本轻量快速，但排名惩罚是硬阈值（>50%才罚），缺少稳定性维度。\n"
    )

    # ── 值得关注 ──
    lines.append("\n### 值得关注的主动基金\n")
    for r in rows[:5]:
        score_v3 = float(r["score"])
        dt_s = trade_score_from_row(
            float(r.get("avg_ret", 0)),
            float(r.get("max_dd", 0)),
            float(r.get("rank_pct", 0)),
        )
        if score_v3 >= 60 and dt_s >= 50:
            lines.append(
                f"- **{r['name']}({r['code']})**: v3={score_v3:.1f} DingTalk={dt_s} 两方法一致看好"
            )
        elif score_v3 >= 60:
            lines.append(
                f"- **{r['name']}({r['code']})**: v3={score_v3:.1f} DingTalk={dt_s} (v3看好)"
            )
        elif dt_s >= 50:
            lines.append(
                f"- **{r['name']}({r['code']})**: v3={score_v3:.1f} DingTalk={dt_s} (DingTalk看好)"
            )

    lines.append(
        "\n> ⚠️ 当前样本来自头部10家管理人近1年新发基金，02xxxx新基金较多、历史数据短。"
    )
    lines.append(
        "> 建议用知名老基金（000xxx/110xxx/166xxx等）重新评估以获得更可靠的对比。\n"
    )

    return "\n".join(lines)


def main():
    section = format_section()
    with open(REPORT_PATH, "a", encoding="utf-8") as f:
        f.write(section)
    print(f"✓ 已追加到 {REPORT_PATH}")
    print(f"  新增行数: {len(section.splitlines())}")

    # 统计
    rows = load_csv()
    print(f"  基金数: {len(rows)}")
    print(f"  管理人: {len(set(r['management'] for r in rows))}家")
    top5 = sorted(rows, key=lambda r: float(r["score"]), reverse=True)[:5]
    print("  Top5:")
    for i, r in enumerate(top5, 1):
        dt = trade_score_from_row(
            float(r.get("avg_ret", 0)),
            float(r.get("max_dd", 0)),
            float(r.get("rank_pct", 0)),
        )
        print(f"    {i}. {r['name']} v3={r['score']} DingTalk={dt}")


if __name__ == "__main__":
    main()
