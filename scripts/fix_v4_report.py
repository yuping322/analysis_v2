"""
读取 v4 评估CSV → 修复数据 → 生成报告 → 替换原有第十一章
修复:
  1. 负分设零 (max(0, score))
  2. 管理人从基金名推断（不只是 prefix）
  3. 更新星级
"""
import pandas as pd
import numpy as np
import os, re

CSV_PATH = "output/active_fund_v4_scores.csv"
REPORT_PATH = "output/non_industry_etf_ranked.md"

# 管理人推断（从基金简称开头）
MGMT_NAMES = [
    "易方达", "华夏", "嘉实", "富国", "招商", "中欧", "景顺长城",
    "南方", "汇添富", "兴全", "兴证全球", "交银施罗德", "交银",
    "广发", "华安", "银华", "国泰", "诺德", "银河", "光大保德信",
    "博时", "鹏华", "建信", "工银", "天弘", "中银",
]

def detect_mgmt(name):
    for m in sorted(MGMT_NAMES, key=len, reverse=True):
        if name.startswith(m):
            if m in ("交银",):
                return "交银施罗德基金"
            if m in ("兴全",):
                return "兴证全球基金"
            return m + "基金"
    # fallback
    return name[:4] + "..." if len(name) > 4 else name


def fix_star(score):
    if score >= 75: return '⭐⭐⭐⭐⭐'
    if score >= 60: return '⭐⭐⭐⭐'
    if score >= 45: return '⭐⭐⭐'
    if score >= 30: return '⭐⭐'
    return '⭐'


def generate_report():
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig", dtype={"code": str})
    
    # 修复
    df["code"] = df["code"].str.zfill(6)
    df["score"] = df["score"].clip(lower=0)  # 负分设零
    df['star'] = df['score'].apply(fix_star)
    df['mgmt'] = df['name'].apply(detect_mgmt)
    
    # 按分数排序
    df = df.sort_values('score', ascending=False).reset_index(drop=True)
    df['rank'] = range(1, len(df)+1)
    
    valid = df[df['score'] > 0].copy()
    zero_count = len(df) - len(valid)
    
    lines = []
    lines.append("\n\n---\n")
    lines.append("## 十一、主动股混基金 (v4评价)\n")
    lines.append("> 评价方法: v4多维度打分 — 收益(35%) + 排名稳定度(20%) + Calmar风险调整(20%) + 回撤控制(15%) + 穿越周期(10%)")
    lines.append("> 样本: 99只精选偏股混合型老基金（成立>3年，知名管理人）")
    lines.append("> 数据时间: 雪球多周期业绩，截至2026-06-29\n")
    lines.append("| 排名 | 代码 | 名称 | 管理人 | v4总分 | 星级 | 收益分 | 排名分 | Calmar | 回撤分 | 穿越分 | 最大回撤% |")
    lines.append("|------|------|------|--------|--------|------|--------|--------|--------|--------|--------|----------|")
    
    for _, r in df.iterrows():
        name = r['name']
        # 缩短过长名称
        if len(name) > 24:
            name = name[:24]
        lines.append(
            f"| {int(r['rank'])} | {r['code']} | {name} | {r['mgmt']} "
            f"| {r['score']:.1f} | {r['star']} | {r['ret_score']} | {r['rank_score']} "
            f"| {r['calmar_score']} | {r['dd_score']} | {r['cycle_score']} | {r['max_dd']} |"
        )
    
    # 统计
    scores = df['score'].values
    lines.append(f"\n**统计摘要**")
    lines.append(f"- 有效样本: {len(valid)}/{len(df)} 只（{zero_count}只近5年亏损过深，得分为0）")
    lines.append(f"- v4评分: 最高 {df['score'].max():.1f} | 最低 {df['score'].min():.1f} | 中位数 {np.median(scores):.1f}")
    lines.append(f"- ⭐⭐⭐⭐+ (60分以上): {(df['score']>=60).sum()} 只")
    lines.append(f"- ⭐⭐⭐ (45-59分): {((df['score']>=45)&(df['score']<60)).sum()} 只")
    
    # 管理人 Top3
    lines.append("\n### 管理人标杆\n")
    for mgmt in sorted(df['mgmt'].unique()):
        subset = df[df['mgmt'] == mgmt].sort_values('score', ascending=False)
        top3 = subset.head(3)
        names = "、".join([f"{r['name'][:10]}({r['score']:.0f}分)" for _, r in top3.iterrows()])
        mgmt_score = subset['score'].mean()
        lines.append(f"- **{mgmt}**: 均分{mgmt_score:.0f} | Top3 → {names}")
    
    # Top 10 值得关注
    lines.append("\n### ⭐ 值得关注的主动基金（Top10）\n")
    for _, r in df.head(10).iterrows():
        lines.append(f"- **{r['name']}**({r['code']}): v4={r['score']:.0f}分 {r['star']}")
        lines.append(f"  收益{r['ret_score']}+排名{r['rank_score']}+Calmar{r['calmar_score']}+回撤{r['dd_score']}+穿越{r['cycle_score']} | 最大回撤{r['max_dd']}%")
    
    # 各维度最佳
    dims = [('收益分', 'ret_score'), ('排名分', 'rank_score'), ('Calmar分', 'calmar_score'),
            ('回撤分', 'dd_score'), ('穿越分', 'cycle_score')]
    lines.append("\n### 各维度表现最佳\n")
    for dname, dkey in dims:
        top3 = df.nlargest(3, dkey)
        names = "、".join([f"{r['name'][:10]}({r[dkey]})" for _, r in top3.iterrows()])
        lines.append(f"- **{dname}**: {names}")
    
    # 评价方法说明书
    lines.append("\n### 评价方法 (v4) 说明\n")
    lines.append("| 维度 | 权重 | 评分方式 |")
    lines.append("|------|------|----------|")
    lines.append("| 多周期收益 | 35% | 近1年15%+近3年35%+近5年35%+近6月15%，tanh压缩到0-35分 |")
    lines.append("| 排名稳定度 | 20% | 近1/3/5年排名均值+低波动奖励（前30%满分，后50%零分） |")
    lines.append("| Calmar风险调整 | 20% | 年化收益/最大回撤，>1优秀→tanh映射到0-20分 |")
    lines.append("| 回撤控制 | 15% | 最大回撤绝对值惩罚，<15%满分，>50%零分 |")
    lines.append("| 穿越周期 | 10% | 2018/2022熊市年的排名表现，前30%加分 |")
    lines.append(f"\n> 相比v3/DingTalk方案: 长期权重提高(减少短期噪音)，")
    lines.append("> Calmar比率(专业风险调整)，穿越周期(反映真实选股能力)。")
    lines.append("> 注意: 近5年(2021-2026)A股持续下跌，很多老基金回撤大、得分偏低，")
    lines.append("> 高分基金是近几年表现相对坚挺的品种。\n")
    
    return "\n".join(lines)


def replace_section_11(report_path, new_section):
    """替换已有的第十一章"""
    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 找到 "## 十一、" 的位置, 删除从它到末尾
    marker = "## 十一、"
    idx = content.find(marker)
    if idx >= 0:
        content = content[:content.rfind("\n---\n", 0, idx)]  # 保留前面的分隔线
        content = content[:content.rfind("\n\n", 0, idx) + 2] if "\n\n" in content[:idx] else content[:idx]
    
    # 追加新章节
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(content.rstrip() + new_section)
    
    return True


if __name__ == '__main__':
    print("生成 v4 报告...")
    section = generate_report()
    print(f"报告长度: {len(section.splitlines())} 行")
    
    print(f"\n替换 {REPORT_PATH} 中的第十一章...")
    replace_section_11(REPORT_PATH, section)
    print(f"✓ 完成！已更新 {REPORT_PATH}")
    
    # 显示 Top10
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig", dtype={"code": str})
    df['score'] = df['score'].clip(lower=0)
    print("\nTop10:")
    for i, (_, r) in enumerate(df.sort_values('score', ascending=False).head(10).iterrows(), 1):
        mgmt = detect_mgmt(r['name'])
        print(f"  {i}. {r['code']} {r['name']} | {mgmt} | {r['score']:.1f}分")
