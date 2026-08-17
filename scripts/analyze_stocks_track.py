"""分析 30 只入选股票的赛道质量。

数据源：
- 申万行业: data_cache/market_data/meta/industry/fetch_date=2026-05-31/data.parquet
- 概念表现: data_cache/temp/evaluation/by_concept/all_concepts_2026-01-01_2026-06-04.csv
- 行业行情: data_cache/market_data/daily/industry_daily/date=2026-04-30/data.parquet (latest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

PICKS_FILE = (
    PROJECT_ROOT
    / "data_cache/temp/evaluation/phase1_2026/integration_v2/final_stock_picks.csv"
)
INDUSTRY_FILE = (
    PROJECT_ROOT
    / "data_cache/market_data/meta/industry/fetch_date=2026-05-31/data.parquet"
)
CONCEPT_CSV = (
    PROJECT_ROOT
    / "data_cache/temp/evaluation/by_concept/all_concepts_2026-01-01_2026-06-04.csv"
)
OUT_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/track_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────
# 2026 年 A 股 "好赛道" 关键词-行业映射
# 数据源: 2025-2026 政策方向 + 卖方共识
# ──────────────────────────────────────────────────────────────────
GOOD_TRACKS: dict[str, list[str]] = {
    "AI算力/数字经济": [
        "通信",
        "计算机",
        "传媒",
        "电子",
        "半导体",
        "国产软件",
        "数字经济",
        "数据中心",
        "算力",
        "云计算",
        "光模块",
        "CPO",
    ],
    "半导体/存储/先进封装": [
        "电子",
        "半导体",
        "存储芯片",
        "先进封装",
        "HBM",
        "国产替代",
        "光刻机",
        "设备",
        "材料",
        "IC设计",
        "集成电路",
    ],
    "机器人/具身智能": [
        "机械设备",
        "自动化设备",
        "机器人",
        "减速器",
        "丝杠",
        "传感器",
        "电机",
        "伺服",
        "具身智能",
    ],
    "创新药/CXO/医疗器械": [
        "医药生物",
        "创新药",
        "CXO",
        "医疗器械",
        "生物制品",
        "化学制药",
        "中药",
        "原料药",
        "体外诊断",
    ],
    "新能源/固态电池/储能": [
        "电力设备",
        "新能源",
        "锂电池",
        "固态电池",
        "储能",
        "光伏",
        "风电",
        "氢能",
        "电池",
        "锂电材料",
    ],
    "军工/商业航天/低空经济": [
        "国防军工",
        "军工",
        "商业航天",
        "低空经济",
        "无人机",
        "航空",
        "船舶",
        "北斗",
        "卫星",
    ],
    "新能源车/智驾/零部件": [
        "汽车",
        "新能源车",
        "智能驾驶",
        "智驾",
        "零部件",
        "特斯拉",
        "一体化压铸",
        "线控底盘",
    ],
    "可控核聚变/核电": [
        "电力设备",
        "核电",
        "可控核聚变",
        "核能",
        "高温超导",
    ],
    "高端制造/工业母机": [
        "机械设备",
        "工业母机",
        "数控机床",
        "工业母机",
        "五轴机床",
        "高端装备",
        "减速机",
    ],
    "新材料/有色": [
        "有色金属",
        "新材料",
        "稀土",
        "永磁",
        "钨",
        "钼",
        "锑",
        "镓",
        "特种材料",
    ],
    "金融/券商 (顺周期)": [
        "非银金融",
        "券商",
        "金融",
        "保险",
        "银行",
        "多元金融",
    ],
    "大消费/新消费": [
        "食品饮料",
        "白酒",
        "新消费",
        "化妆品",
        "医美",
        "宠物经济",
        "商贸零售",
        "社会服务",
    ],
    "红利/高股息 (防御)": [
        "公用事业",
        "煤炭",
        "银行",
        "高速",
        "港口",
        "电力",
        "水电",
    ],
}

# 行业 → 主赛道 映射
INDUSTRY_TO_TRACK = {
    "通信": "AI算力/数字经济",
    "计算机": "AI算力/数字经济",
    "传媒": "AI算力/数字经济",
    "电子": "AI算力/数字经济",  # 申万电子混合, 需进一步二级分类
    "机械设备": "机器人/具身智能",
    "电力设备": "新能源/固态电池/储能",
    "汽车": "新能源车/智驾/零部件",
    "医药生物": "创新药/CXO/医疗器械",
    "国防军工": "军工/商业航天/低空经济",
    "有色金属": "新材料/有色",
    "钢铁": "顺周期/防御",
    "基础化工": "新能源/固态电池/储能",  # 锂电材料多
    "建筑材料": "顺周期",
    "建筑装饰": "顺周期",
    "轻工制造": "大消费/新消费",
    "纺织服饰": "大消费/新消费",
    "商贸零售": "大消费/新消费",
    "社会服务": "大消费/新消费",
    "食品饮料": "大消费/新消费",
    "家用电器": "新能源车/智驾/零部件",  # 智驾家电融合
    "农林牧渔": "防御",
    "公用事业": "红利/高股息 (防御)",
    "交通运输": "红利/高股息 (防御)",
    "房地产": "顺周期",
    "银行": "红利/高股息 (防御)",
    "非银金融": "金融/券商 (顺周期)",
    "煤炭": "红利/高股息 (防御)",
    "石油石化": "顺周期/防御",
    "环保": "新能源/储能/碳中和",
}

# 二级行业关键词 → 更精准赛道
L2_KEYWORDS: dict[str, str] = {
    # AI / 算力
    "通信设备": "AI算力/数字经济",
    "通信服务": "AI算力/数字经济",
    "IT服务": "AI算力/数字经济",
    "软件开发": "AI算力/数字经济",
    "计算机设备": "AI算力/数字经济",
    "互联网": "AI算力/数字经济",
    "游戏": "AI算力/数字经济",
    "影视": "AI算力/数字经济",
    "广告": "AI算力/数字经济",
    # 半导体
    "半导体": "半导体/存储/先进封装",
    "电子化学品": "半导体/存储/先进封装",
    "元件": "AI算力/数字经济",
    "光学光电子": "AI算力/数字经济",
    "消费电子": "AI算力/数字经济",
    "其他电子": "AI算力/数字经济",
    "电子": "半导体/存储/先进封装",
    # 机器人
    "自动化设备": "机器人/具身智能",
    "工程机械": "高端制造/工业母机",
    "专用设备": "高端制造/工业母机",
    "通用设备": "高端制造/工业母机",
    "轨交设备": "高端制造/工业母机",
    "船舶制造": "军工/商业航天/低空经济",
    # 创新药
    "化学制药": "创新药/CXO/医疗器械",
    "生物制品": "创新药/CXO/医疗器械",
    "医疗器械": "创新药/CXO/医疗器械",
    "医药商业": "创新药/CXO/医疗器械",
    "中药": "创新药/CXO/医疗器械",
    # 锂电 / 光伏
    "电池": "新能源/固态电池/储能",
    "光伏设备": "新能源/固态电池/储能",
    "风电设备": "新能源/固态电池/储能",
    "电网设备": "新能源/固态电池/储能",
    "电机": "新能源车/智驾/零部件",
    "其他电源设备": "新能源/固态电池/储能",
    # 军工
    "航空装备": "军工/商业航天/低空经济",
    "航天装备": "军工/商业航天/低空经济",
    "地面兵装": "军工/商业航天/低空经济",
    "船舶": "军工/商业航天/低空经济",
    # 整车
    "乘用车": "新能源车/智驾/零部件",
    "商用车": "新能源车/智驾/零部件",
    "汽车零部件": "新能源车/智驾/零部件",
    "摩托车": "新能源车/智驾/零部件",
    # 有色 / 材料
    "小金属": "新材料/有色",
    "金属新材料": "新材料/有色",
    "工业金属": "新材料/有色",
    "贵金属": "新材料/有色",
    "能源金属": "新能源/固态电池/储能",  # 锂钴镍
    "化学制品": "新能源/固态电池/储能",  # 锂电材料多
    "化学纤维": "新材料/有色",
    "塑料": "新材料/有色",
    "橡胶": "新材料/有色",
    # 消费
    "白酒": "大消费/新消费",
    "食品加工": "大消费/新消费",
    "饮料乳品": "大消费/新消费",
    "休闲食品": "大消费/新消费",
    "化妆品": "大消费/新消费",
    "纺织制造": "大消费/新消费",
    "服装家纺": "大消费/新消费",
    "饰品": "大消费/新消费",
    "家居用品": "大消费/新消费",
    "造纸": "大消费/新消费",
    "包装印刷": "大消费/新消费",
    "家电零部件": "新能源车/智驾/零部件",
    "白色家电": "大消费/新消费",
    "黑色家电": "大消费/新消费",
    "小家电": "大消费/新消费",
    "厨卫电器": "大消费/新消费",
    # 金融
    "证券": "金融/券商 (顺周期)",
    "保险": "金融/券商 (顺周期)",
    "多元金融": "金融/券商 (顺周期)",
    "银行": "红利/高股息 (防御)",
    # 周期
    "煤炭开采": "红利/高股息 (防御)",
    "焦炭": "红利/高股息 (防御)",
    "石油加工": "顺周期/防御",
    "油气开采": "顺周期/防御",
    "化学原料": "新材料/有色",
    "农化制品": "新材料/有色",
    "钢铁": "顺周期/防御",
    "水泥": "顺周期",
    "玻璃玻纤": "顺周期",
    "装修建材": "顺周期",
    "房屋建设": "顺周期",
    "基础建设": "顺周期",
    "专业工程": "顺周期",
    "物流": "红利/高股息 (防御)",
    "铁路公路": "红利/高股息 (防御)",
    "航运港口": "红利/高股息 (防御)",
    "航空机场": "军工/商业航天/低空经济",
    "电力": "红利/高股息 (防御)",
    "燃气": "红利/高股息 (防御)",
    "环保设备": "新能源/固态电池/储能",
    "环境治理": "新能源/固态电池/储能",
    "综合": "其他",
    "贸易": "大消费/新消费",
    "教育": "大消费/新消费",
    "酒店餐饮": "大消费/新消费",
    "旅游及景区": "大消费/新消费",
    "体育": "大消费/新消费",
    "影视院线": "AI算力/数字经济",
    "出版": "AI算力/数字经济",
    "有线电视": "AI算力/数字经济",
    "种植业": "防御",
    "渔业": "防御",
    "饲料": "防御",
    "农产品加工": "防御",
    "林业": "防御",
    "畜牧业": "防御",
    "动物保健": "防御",
    "宠物食品": "大消费/新消费",
    "房地产服务": "顺周期",
    "房地产": "顺周期",
    "医疗器械": "创新药/CXO/医疗器械",
}

# 概念 → 主赛道 映射
CONCEPT_TO_TRACK: dict[str, str] = {
    "光伏": "新能源/固态电池/储能",
    "锂电池": "新能源/固态电池/储能",
    "新能源": "新能源/固态电池/储能",
    "固态电池": "新能源/固态电池/储能",
    "储能": "新能源/固态电池/储能",
    "风电": "新能源/固态电池/储能",
    "创新药": "创新药/CXO/医疗器械",
    "军工航天": "军工/商业航天/低空经济",
    "国防军工": "军工/商业航天/低空经济",
    "军民融合": "军工/商业航天/低空经济",
    "华为汽车": "新能源车/智驾/零部件",
    "低碳经济": "新能源/固态电池/储能",
    "碳中和": "新能源/固态电池/储能",
    "节能环保": "新能源/固态电池/储能",
    "专精特新": "高端制造/工业母机",
    "重组概念": "重组主题",
    "数字经济": "AI算力/数字经济",
    "人工智能": "AI算力/数字经济",
    "5G": "AI算力/数字经济",
    "半导体": "半导体/存储/先进封装",
    "国产替代": "半导体/存储/先进封装",
    "机器人": "机器人/具身智能",
}

# 好赛道评分
TRACK_SCORE: dict[str, int] = {
    "AI算力/数字经济": 95,
    "半导体/存储/先进封装": 95,
    "机器人/具身智能": 90,
    "创新药/CXO/医疗器械": 85,
    "新能源/固态电池/储能": 80,
    "军工/商业航天/低空经济": 88,
    "新能源车/智驾/零部件": 82,
    "可控核聚变/核电": 88,
    "高端制造/工业母机": 82,
    "新材料/有色": 75,
    "金融/券商 (顺周期)": 65,
    "大消费/新消费": 60,
    "红利/高股息 (防御)": 50,
    "顺周期": 50,
    "顺周期/防御": 50,
    "重组主题": 55,
    "其他": 40,
    "防御": 40,
}


def map_track(
    industry_l1: str, industry_l2: str, concept_names: list[str]
) -> tuple[str, str, int]:
    """主赛道判定优先级: 概念 > 二级行业 > 一级行业。"""
    matched_concepts: list[str] = []
    for c in concept_names:
        if c in CONCEPT_TO_TRACK:
            matched_concepts.append(CONCEPT_TO_TRACK[c])
    if matched_concepts:
        # 优先级: 取分最高的赛道
        best = max(set(matched_concepts), key=lambda x: TRACK_SCORE.get(x, 50))
        return (
            best,
            f"概念匹配: {','.join(matched_concepts)}",
            TRACK_SCORE.get(best, 60),
        )

    if industry_l2 in L2_KEYWORDS:
        track = L2_KEYWORDS[industry_l2]
        return track, f"二级行业: {industry_l2}", TRACK_SCORE.get(track, 60)

    if industry_l1 in INDUSTRY_TO_TRACK:
        track = INDUSTRY_TO_TRACK[industry_l1]
        return track, f"一级行业: {industry_l1}", TRACK_SCORE.get(track, 50)

    return "其他", "未匹配", 40


def main() -> None:
    picks = pd.read_csv(PICKS_FILE)
    industry = pd.read_parquet(INDUSTRY_FILE)
    industry["symbol"] = industry["symbol"].str.upper()

    # 概念（从 by_concept 评估文件收集）
    by_concept = pd.read_csv(CONCEPT_CSV)
    # all_concepts_*.csv 没有 instrument 列，只有 concept 名称
    # 需要从 by_concept/ 下的各概念 CSV 找到 instrument
    concept_dir = PROJECT_ROOT / "data_cache/temp/evaluation/by_concept"
    concept_to_instruments: dict[str, set[str]] = {}
    for fp in concept_dir.glob("*.csv"):
        if fp.name.startswith("all_concepts") or fp.name == "ic_ir_matrix.csv":
            continue
        concept_name = fp.stem
        try:
            df = pd.read_csv(fp, nrows=2)
            # 通过 n_concept_stocks 列无法直接拿到股票；改为读另一个字段
            # 检查 columns
            if "instrument" in df.columns:
                df_full = pd.read_csv(fp, usecols=["instrument"])
                concept_to_instruments[concept_name] = set(
                    df_full["instrument"].str.upper().unique()
                )
        except Exception:
            pass

    # 行业映射
    picks = picks.merge(
        industry[["symbol", "industry_l1", "industry_l2", "industry_l3"]],
        left_on="instrument",
        right_on="symbol",
        how="left",
    )
    picks["industry_l1"] = picks["industry_l1"].fillna("未知")
    picks["industry_l2"] = picks["industry_l2"].fillna("未知")
    picks["industry_l3"] = picks["industry_l3"].fillna("未知")

    # 概念匹配
    def find_concepts(instr: str) -> list[str]:
        return sorted(
            [c for c, syms in concept_to_instruments.items() if instr in syms]
        )

    picks["concepts"] = picks["instrument"].apply(find_concepts)
    picks["concept_count"] = picks["concepts"].str.len()

    # 主赛道判定
    track_info = picks.apply(
        lambda r: map_track(r["industry_l1"], r["industry_l2"], r["concepts"]),
        axis=1,
    )
    picks["main_track"] = [t[0] for t in track_info]
    picks["track_reason"] = [t[1] for t in track_info]
    picks["track_score"] = [t[2] for t in track_info]

    # 综合好赛道评分: 因子总分 60% + 赛道分 40%
    picks["composite_score"] = (
        picks["total_score"] * 100 * 0.6 + picks["track_score"] * 0.4
    ).round(2)

    picks = picks.sort_values("composite_score", ascending=False).reset_index(drop=True)

    # 输出
    cols_out = [
        "rank" if "rank" in picks.columns else None,
    ]
    picks.insert(0, "rank", range(1, len(picks) + 1))

    out_cols = [
        "rank",
        "instrument",
        "industry_l1",
        "industry_l2",
        "industry_l3",
        "main_track",
        "track_reason",
        "track_score",
        "concept_count",
        "concepts",
        "total_score",
        "composite_score",
        "market_cap",
        "n_core_factors_above_median",
        "top3_factors",
    ]
    picks[out_cols].to_csv(OUT_DIR / "track_analysis.csv", index=False)
    print(f"saved: {OUT_DIR / 'track_analysis.csv'}")

    # 报告
    L: list[str] = []
    L.append("# 30 只入选股票 — 赛道质量分析 (2026-06-04)\n")
    L.append("## 1. 赛道分布概览\n")
    track_dist = picks["main_track"].value_counts()
    L.append("| 主赛道 | 数量 | 占比 | 赛道评分 |")
    L.append("|---|---:|---:|---:|")
    for t, n in track_dist.items():
        L.append(f"| {t} | {n} | {n / 30 * 100:.1f}% | {TRACK_SCORE.get(t, 50)} |")
    L.append("")

    L.append("## 2. Top 15 综合好赛道评分 (因子 60% + 赛道 40%)\n")
    L.append("| Rank | 代码 | 主赛道 | 行业(L2) | 概念数 | 因子分 | 赛道分 | 综合分 |")
    L.append("|---:|---|---|---|---:|---:|---:|---:|")
    for _, r in picks.head(15).iterrows():
        L.append(
            f"| {r['rank']} | `{r['instrument']}` | {r['main_track']} | "
            f"{r['industry_l2']} | {r['concept_count']} | "
            f"{r['total_score']:.3f} | {r['track_score']} | {r['composite_score']:.2f} |"
        )
    L.append("")

    L.append("## 3. 按主赛道分组明细\n")
    for track in track_dist.index:
        sub = picks[picks["main_track"] == track]
        L.append(f"### {track} (n={len(sub)})\n")
        L.append("| 代码 | 行业(L2) | 概念 | 因子分 | 综合分 |")
        L.append("|---|---|---|---:|---:|")
        for _, r in sub.iterrows():
            conc = ", ".join(r["concepts"][:3]) if r["concepts"] else "—"
            L.append(
                f"| `{r['instrument']}` | {r['industry_l2']} | {conc} | "
                f"{r['total_score']:.3f} | {r['composite_score']:.2f} |"
            )
        L.append("")

    L.append("## 4. 强好赛道精选 (赛道分 ≥ 80 且综合分 Top 10)\n")
    elite = picks[(picks["track_score"] >= 80)].head(10)
    if not elite.empty:
        L.append("| 代码 | 主赛道 | 行业 | 概念 | 综合分 |")
        L.append("|---|---|---|---|---:|")
        for _, r in elite.iterrows():
            conc = ", ".join(r["concepts"][:3]) if r["concepts"] else "—"
            L.append(
                f"| `{r['instrument']}` | {r['main_track']} | "
                f"{r['industry_l2']}/{r['industry_l3']} | {conc} | {r['composite_score']:.2f} |"
            )
    else:
        L.append("无 (综合分 Top 10 与赛道分 ≥ 80 无交集)")
    L.append("")

    L.append("## 5. 风险股提示 (赛道分 < 60)\n")
    weak = picks[picks["track_score"] < 60]
    if not weak.empty:
        L.append("| 代码 | 主赛道 | 行业 | 综合分 |")
        L.append("|---|---|---|---:|")
        for _, r in weak.iterrows():
            L.append(
                f"| `{r['instrument']}` | {r['main_track']} | "
                f"{r['industry_l2']} | {r['composite_score']:.2f} |"
            )
    else:
        L.append("无")
    L.append("")

    (OUT_DIR / "track_report.md").write_text("\n".join(L))
    print(f"saved: {OUT_DIR / 'track_report.md'}")
    print("\n=== 简要预览 ===")
    print(
        picks[["rank", "instrument", "main_track", "track_score", "composite_score"]]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
