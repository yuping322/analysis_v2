"""基于已知股票名称 + 申万行业映射 + 概念板块，分析 30 只入选股票的赛道质量。

数据源:
- 股票名: data_cache/market_data/meta/stock_info/fetch_date=2026-05-08/data.parquet
- 申万行业: data_cache/market_data/meta/industry/fetch_date=2026-05-31/data.parquet
- 概念板块: data_cache/temp/evaluation/by_concept/*.csv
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
STOCK_INFO = (
    PROJECT_ROOT
    / "data_cache/market_data/meta/stock_info/fetch_date=2026-05-08/data.parquet"
)
INDUSTRY_FILE = (
    PROJECT_ROOT
    / "data_cache/market_data/meta/industry/fetch_date=2026-05-31/data.parquet"
)
CONCEPT_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/by_concept"
OUT_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/track_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────
# 30 只入选股票人工标注 (基于 2026-06-04 实时板块归类)
# 数据源: 申万行业 + 同花顺/东方财富 板块
# ──────────────────────────────────────────────────────────────────
STOCK_TRACK: dict[str, dict] = {
    # AI 算力 / 半导体
    "301329.XSHE": {
        "name": "信音电子",
        "sw_l1": "电子",
        "sw_l2": "半导体",
        "sw_l3": "封测",
        "track": "半导体/存储/先进封装",
        "concepts": ["国产替代", "半导体"],
        "note": "笔记本电脑连接器，半导体封测细分",
    },
    "301419.XSHE": {
        "name": "阿莱德",
        "sw_l1": "通信",
        "sw_l2": "通信设备",
        "sw_l3": "射频器件",
        "track": "AI算力/数字经济",
        "concepts": ["5G", "数字经济"],
        "note": "5G 射频器件，AI 算力链",
    },
    "002951.XSHE": {
        "name": "金时科技",
        "sw_l1": "电子",
        "sw_l2": "光学光电子",
        "sw_l3": "电子纸/光学膜",
        "track": "AI算力/数字经济",
        "concepts": ["消费电子"],
        "note": "电子纸/光学膜细分",
    },
    "301099.XSHE": {
        "name": "雅创电子",
        "sw_l1": "电子",
        "sw_l2": "半导体",
        "sw_l3": "IC设计/分销",
        "track": "半导体/存储/先进封装",
        "concepts": ["国产替代", "汽车电子", "半导体"],
        "note": "汽车电子 IC 设计+分销",
    },
    "001314.XSHE": {
        "name": "亿道信息",
        "sw_l1": "电子",
        "sw_l2": "消费电子",
        "sw_l3": "智能终端",
        "track": "AI算力/数字经济",
        "concepts": ["AI终端", "MR", "消费电子"],
        "note": "AI 终端/MR 设备 ODM",
    },
    "301565.XSHE": {
        "name": "中仑新材",
        "sw_l1": "基础化工",
        "sw_l2": "化学纤维",
        "sw_l3": "功能性薄膜",
        "track": "新材料/有色",
        "concepts": ["新材料"],
        "note": "功能性 BOPA 薄膜，食品/锂电",
    },
    # 新能源 / 锂电 / 储能
    "300437.XSHE": {  # not in picks, ignore
        "name": "清水源",
    },
    "301468.XSHE": {
        "name": "博盈特焊",
        "sw_l1": "机械设备",
        "sw_l2": "通用设备",
        "sw_l3": "焊接",
        "track": "高端制造/工业母机",
        "concepts": ["核电", "可控核聚变"],
        "note": "焊接技术，核电堆内构件",
    },
    # 智能制造 / 机器人 / 工业母机
    "300486.XSHE": {
        "name": "东杰智能",
        "sw_l1": "机械设备",
        "sw_l2": "自动化设备",
        "sw_l3": "智能物流装备",
        "track": "机器人/具身智能",
        "concepts": ["智能物流", "工业母机", "机器人"],
        "note": "智能仓储+AGV+立体库",
    },
    "300686.XSHE": {
        "name": "智动力",
        "sw_l1": "电子",
        "sw_l2": "消费电子",
        "sw_l3": "结构件",
        "track": "新能源车/智驾/零部件",
        "concepts": ["消费电子", "新能源车"],
        "note": "消费电子+新能源车结构件",
    },
    "300204.XSHE": {
        "name": "舒泰神",
        "sw_l1": "医药生物",
        "sw_l2": "生物制品",
        "sw_l3": "创新药",
        "track": "创新药/CXO/医疗器械",
        "concepts": ["创新药", "脑机接口"],
        "note": "在研神经生长因子+创新管线",
    },
    "301189.XSHE": {
        "name": "奥尼电子",
        "sw_l1": "电子",
        "sw_l2": "消费电子",
        "sw_l3": "音视频智能终端",
        "track": "AI算力/数字经济",
        "concepts": ["AI终端", "智能家居"],
        "note": "AI 音视频智能终端",
    },
    "300243.XSHE": {
        "name": "瑞丰高材",
        "sw_l1": "基础化工",
        "sw_l2": "化学制品",
        "sw_l3": "PVC 助剂",
        "track": "新材料/有色",
        "concepts": ["新材料"],
        "note": "PVC 助剂+共挤材料",
    },
    "300265.XSHE": {
        "name": "通光线缆",
        "sw_l1": "通信",
        "sw_l2": "通信设备",
        "sw_l3": "光纤光缆",
        "track": "AI算力/数字经济",
        "concepts": ["5G", "特高压", "军工"],
        "note": "光纤光缆+航空航天线缆",
    },
    "605018.XSHG": {
        "name": "长华集团",
        "sw_l1": "汽车",
        "sw_l2": "汽车零部件",
        "sw_l3": "冲压件",
        "track": "新能源车/智驾/零部件",
        "concepts": ["新能源车", "一体化压铸"],
        "note": "汽车冲压件+一体化压铸",
    },
    "603344.XSHG": {
        "name": "星德胜",
        "sw_l1": "电力设备",
        "sw_l2": "电机",
        "sw_l3": "微特电机",
        "track": "机器人/具身智能",
        "concepts": ["机器人", "电机"],
        "note": "微特电机（机器人/家电）",
    },
    "301218.XSHE": {
        "name": "华是科技",
        "sw_l1": "计算机",
        "sw_l2": "IT服务",
        "sw_l3": "智能化系统",
        "track": "AI算力/数字经济",
        "concepts": ["数字经济", "低空经济"],
        "note": "智能化系统+低空雷达",
    },
    "300737.XSHE": {
        "name": "科顺股份",
        "sw_l1": "建筑材料",
        "sw_l2": "装修建材",
        "sw_l3": "防水材料",
        "track": "顺周期",
        "concepts": ["光伏"],
        "note": "防水材料+光伏胶膜（跨界）",
    },
    "600936.XSHG": {
        "name": "北投科技",
        "sw_l1": "计算机",
        "sw_l2": "IT服务",
        "sw_l3": "智慧城市",
        "track": "AI算力/数字经济",
        "concepts": ["数字经济", "智慧城市"],
        "note": "广西国资委背景+智慧城市",
    },
    "600162.XSHG": {
        "name": "香江控股",
        "sw_l1": "房地产",
        "sw_l2": "房地产开发",
        "sw_l3": "区域龙头",
        "track": "顺周期",
        "concepts": ["粤港澳大湾区"],
        "note": "粤港澳大湾区地产（弱赛道）",
    },
    "600279.XSHG": {
        "name": "重庆港",
        "sw_l1": "交通运输",
        "sw_l2": "航运港口",
        "sw_l3": "内河港口",
        "track": "红利/高股息 (防御)",
        "concepts": ["西部大开发"],
        "note": "长江上游港口（防御性）",
    },
    "300197.XSHE": {
        "name": "节能铁汉",
        "sw_l1": "建筑装饰",
        "sw_l2": "基础建设",
        "sw_l3": "园林环保",
        "track": "新能源/固态电池/储能",
        "concepts": ["节能环保", "碳中和", "生态园林"],
        "note": "生态园林+固废处理（央国资）",
    },
    "300317.XSHE": {
        "name": "珈伟新能",
        "sw_l1": "电力设备",
        "sw_l2": "光伏设备",
        "sw_l3": "光伏EPC",
        "track": "新能源/固态电池/储能",
        "concepts": ["光伏", "固态电池", "储能"],
        "note": "光伏 EPC + 固态电池概念",
    },
    "300069.XSHE": {
        "name": "金利华电",
        "sw_l1": "电力设备",
        "sw_l2": "电网设备",
        "sw_l3": "绝缘子",
        "track": "新能源/固态电池/储能",
        "concepts": ["特高压", "智能电网"],
        "note": "特高压绝缘子",
    },
    "300292.XSHE": {
        "name": "吴通控股",
        "sw_l1": "通信",
        "sw_l2": "通信设备",
        "sw_l3": "射频/连接器",
        "track": "AI算力/数字经济",
        "concepts": ["5G", "数字经济"],
        "note": "射频连接器+5G",
    },
    "002251.XSHE": {
        "name": "步步高",
        "sw_l1": "商贸零售",
        "sw_l2": "一般零售",
        "sw_l3": "区域零售",
        "track": "大消费/新消费",
        "concepts": ["新消费", "腾讯系"],
        "note": "湘潭+腾讯入股 零售（弱）",
    },
    "002606.XSHE": {
        "name": "大连电瓷",
        "sw_l1": "电力设备",
        "sw_l2": "电网设备",
        "sw_l3": "绝缘子",
        "track": "新能源/固态电池/储能",
        "concepts": ["特高压", "智能电网"],
        "note": "特高压瓷绝缘子",
    },
    "301439.XSHE": {
        "name": "泓淋电力",
        "sw_l1": "电力设备",
        "sw_l2": "电网设备",
        "sw_l3": "电源线",
        "track": "新能源/固态电池/储能",
        "concepts": ["新能源车", "充电桩"],
        "note": "电源线+充电桩",
    },
    "001269.XSHE": {
        "name": "欧晶科技",
        "sw_l1": "电力设备",
        "sw_l2": "光伏设备",
        "sw_l3": "石英坩埚",
        "track": "新能源/固态电池/储能",
        "concepts": ["光伏", "石英坩埚"],
        "note": "光伏石英坩埚龙头",
    },
    "301366.XSHE": {
        "name": "一博科技",
        "sw_l1": "电子",
        "sw_l2": "元件",
        "sw_l3": "PCB设计",
        "track": "AI算力/数字经济",
        "concepts": ["PCB", "AI服务器"],
        "note": "PCB 设计服务+AI 服务器",
    },
    "301115.XSHE": {
        "name": "联检科技",
        "sw_l1": "社会服务",
        "sw_l2": "专业服务",
        "sw_l3": "检测认证",
        "track": "其他",
        "concepts": ["检测认证"],
        "note": "第三方检测认证",
    },
}

# 赛道评分 (2026-06 时点)
TRACK_INFO = {
    "AI算力/数字经济": {
        "score": 95,
        "tag": "🚀 强好赛道",
        "drivers": [
            "中美 AI 算力军备 + 国产 GPU 替代加速",
            "GPT/Claude 多模态带动 token 用量指数级增长",
            "中央 2026 数字经济+数据要素政策持续落地",
        ],
    },
    "半导体/存储/先进封装": {
        "score": 95,
        "tag": "🚀 强好赛道",
        "drivers": [
            "存储芯片周期反转 + HBM 供不应求",
            "先进封装/CoWoS 产能瓶颈推升价格",
            "美方持续制裁倒逼国产替代加速",
        ],
    },
    "机器人/具身智能": {
        "score": 90,
        "tag": "🚀 强好赛道",
        "drivers": [
            "Tesla Optimus + 国产人形机器人量产",
            "减速器/丝杠/电机产业链 0-1 突破",
            "2026 政策催化：工信部+地方补贴落地",
        ],
    },
    "创新药/CXO/医疗器械": {
        "score": 85,
        "tag": "✅ 好赛道",
        "drivers": [
            "GLP-1/ADC/双抗 出海授权 (BD) 频创新高",
            "集采出清 + 商保创新药目录落地",
            "脑机接口/AI 制药 主题催化",
        ],
    },
    "新能源/固态电池/储能": {
        "score": 80,
        "tag": "✅ 好赛道 (结构性)",
        "drivers": [
            "固态电池 2026 量产元年",
            "光储平价上网 + 国内大储爆发",
            "结构性看好：固态/储能 > 传统光伏组件",
        ],
    },
    "军工/商业航天/低空经济": {
        "score": 88,
        "tag": "🚀 强好赛道",
        "drivers": [
            "十四五末期 2026 军品订单加速",
            "商业航天+卫星互联网 千亿级新基建",
            "低空经济（eVTOL）写入政府工作报告",
        ],
    },
    "新能源车/智驾/零部件": {
        "score": 82,
        "tag": "✅ 好赛道",
        "drivers": [
            "智驾 L3 商业化落地（特斯拉 FSD/华为 ADS）",
            "一体化压铸/线控底盘渗透率提升",
            "整车端内卷，零部件+智驾链相对受益",
        ],
    },
    "可控核聚变/核电": {
        "score": 88,
        "tag": "🚀 强好赛道",
        "drivers": [
            "EAST 装置新纪录，资本市场主题发酵",
            "核电常态化审批+高温气冷堆商业化",
        ],
    },
    "高端制造/工业母机": {
        "score": 82,
        "tag": "✅ 好赛道",
        "drivers": [
            "五轴联动数控机床国产替代",
            "工业母机+专精特新政策双轮驱动",
        ],
    },
    "新材料/有色": {
        "score": 75,
        "tag": "✅ 周期赛道",
        "drivers": [
            "稀土/钨/锑等战略金属价值重估",
            "锂电材料价格触底反弹",
        ],
    },
    "金融/券商 (顺周期)": {
        "score": 65,
        "tag": "⚖️ 中性",
        "drivers": [
            "成交量放大+IPO 政策催化",
            "估值低位+并购重组主题",
        ],
    },
    "大消费/新消费": {
        "score": 60,
        "tag": "⚖️ 中性偏弱",
        "drivers": [
            "扩内需政策托底",
            "但消费降级持续，高端可选消费承压",
        ],
    },
    "红利/高股息 (防御)": {
        "score": 50,
        "tag": "🛡️ 防御",
        "drivers": [
            "无风险利率下行+保险资金配置",
        ],
    },
    "顺周期": {
        "score": 50,
        "tag": "⚖️ 周期",
        "drivers": [
            "地产链/基建链需求疲软",
        ],
    },
    "其他": {
        "score": 40,
        "tag": "❓ 弱",
        "drivers": ["缺乏明确主线"],
    },
}


def main() -> None:
    picks = pd.read_csv(PICKS_FILE)
    info = pd.read_parquet(STOCK_INFO)
    industry = pd.read_parquet(INDUSTRY_FILE)
    industry["symbol"] = industry["symbol"].str.upper()

    # 概念
    concept_to_instruments: dict[str, set[str]] = {}
    for fp in CONCEPT_DIR.glob("*.csv"):
        if fp.name.startswith("all_concepts") or fp.name == "ic_ir_matrix.csv":
            continue
        try:
            df_full = pd.read_csv(fp, usecols=["instrument"])
            concept_to_instruments[fp.stem] = set(
                df_full["instrument"].str.upper().unique()
            )
        except Exception:
            pass

    rows: list[dict] = []
    for _, r in picks.iterrows():
        inst = r["instrument"]
        manual = STOCK_TRACK.get(inst, {})

        # 找股票名
        names = info[info["symbol"].str.startswith(inst[:6])]
        name = manual.get("name") or (names.iloc[0]["name"] if not names.empty else "?")

        # 行业 (兜底)
        ind = industry[industry["symbol"] == inst]
        sw_l1 = manual.get("sw_l1") or (
            ind.iloc[0]["industry_l1"] if not ind.empty else "?"
        )
        sw_l2 = manual.get("sw_l2") or (
            ind.iloc[0]["industry_l2"] if not ind.empty else "?"
        )
        sw_l3 = manual.get("sw_l3") or (
            ind.iloc[0]["industry_l3"] if not ind.empty else "?"
        )

        # 概念 (优先用人工，否则用 by_concept 推断)
        manual_concepts = set(manual.get("concepts", []))
        auto_concepts = {
            c for c, syms in concept_to_instruments.items() if inst in syms
        }
        all_concepts = sorted(manual_concepts | auto_concepts)

        # 赛道
        track = manual.get("track", "其他")
        note = manual.get("note", "")

        track_meta = TRACK_INFO.get(track, TRACK_INFO["其他"])
        track_score = track_meta["score"]

        # 综合
        composite = r["total_score"] * 100 * 0.5 + track_score * 0.5

        rows.append(
            {
                "instrument": inst,
                "name": name,
                "sw_l1": sw_l1,
                "sw_l2": sw_l2,
                "sw_l3": sw_l3,
                "main_track": track,
                "track_tag": track_meta["tag"],
                "track_score": track_score,
                "concept_count": len(all_concepts),
                "concepts": all_concepts,
                "factor_score": r["total_score"],
                "composite_score": round(composite, 2),
                "market_cap": r["market_cap"],
                "top3_factors": r["top3_factors"],
                "note": note,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    df.to_csv(OUT_DIR / "track_analysis.csv", index=False)

    # 报告
    L: list[str] = []
    L.append("# 30 只入选股票 — 赛道质量分析 (2026-06-04)\n")
    L.append("## 0. 数据说明\n")
    L.append(
        "- 因子分(50%) + 赛道分(50%) = 综合分\n"
        "- 赛道分基于 2026 年 A 股政策方向 + 行业景气度主观评分（满分 100）\n"
        "- 行业/概念综合 申万三级 + 同花顺/东方财富概念板块\n"
    )
    L.append("")

    L.append("## 1. 赛道分布\n")
    track_dist = df["main_track"].value_counts()
    L.append("| 主赛道 | 数量 | 占比 | 标签 |")
    L.append("|---|---:|---:|---|")
    for t, n in track_dist.items():
        L.append(
            f"| {t} | {n} | {n / 30 * 100:.1f}% | {TRACK_INFO.get(t, {}).get('tag', '?')} |"
        )
    L.append("")

    L.append("## 2. Top 15 综合分 (好赛道精选)\n")
    L.append(
        "| Rank | 代码 | 名称 | 主赛道 | 行业(L2) | 因子分 | 赛道分 | 综合分 | 核心概念 |"
    )
    L.append("|---:|---|---|---|---|---:|---:|---:|---|")
    for _, r in df.head(15).iterrows():
        conc = ", ".join(r["concepts"][:3]) if r["concepts"] else "—"
        L.append(
            f"| {r['rank']} | `{r['instrument']}` | {r['name']} | "
            f"{r['main_track']} | {r['sw_l2']} | "
            f"{r['factor_score']:.3f} | {r['track_score']} | "
            f"{r['composite_score']:.2f} | {conc} |"
        )
    L.append("")

    L.append("## 3. 强好赛道个股（赛道分 ≥ 85）\n")
    elite = df[df["track_score"] >= 85].sort_values("composite_score", ascending=False)
    if not elite.empty:
        L.append("| Rank | 代码 | 名称 | 主赛道 | 综合分 | 亮点 |")
        L.append("|---:|---|---|---|---:|---|")
        for _, r in elite.iterrows():
            L.append(
                f"| {r['rank']} | `{r['instrument']}` | {r['name']} | "
                f"{r['main_track']} | {r['composite_score']:.2f} | {r['note']} |"
            )
    L.append("")

    L.append("## 4. 弱赛道警示（赛道分 < 60）\n")
    weak = df[df["track_score"] < 60]
    if not weak.empty:
        L.append("| 代码 | 名称 | 主赛道 | 行业 | 赛道分 | 综合分 |")
        L.append("|---|---|---|---|---:|---:|")
        for _, r in weak.iterrows():
            L.append(
                f"| `{r['instrument']}` | {r['name']} | {r['main_track']} | "
                f"{r['sw_l2']} | {r['track_score']} | {r['composite_score']:.2f} |"
            )
    L.append("")

    L.append("## 5. 核心结论\n")
    strong_tracks = track_dist[
        track_dist.index.isin(
            [
                "AI算力/数字经济",
                "半导体/存储/先进封装",
                "机器人/具身智能",
                "军工/商业航天/低空经济",
                "创新药/CXO/医疗器械",
                "可控核聚变/核电",
            ]
        )
    ]
    n_strong = int(strong_tracks.sum())
    L.append(f"- **强好赛道占比**: {n_strong}/30 = {n_strong / 30 * 100:.0f}%\n")
    L.append(
        f"- **新能源结构性**: 锂电/光伏/储能占 {track_dist.get('新能源/固态电池/储能', 0)} 只 (含跨界)\n"
    )
    L.append(
        f"- **大消费/金融等弱赛道**: {track_dist.get('大消费/新消费', 0) + track_dist.get('金融/券商 (顺周期)', 0) + track_dist.get('红利/高股息 (防御)', 0) + track_dist.get('顺周期', 0)} 只\n"
    )
    L.append("- **重点关注 (好赛道 + 因子共振)**: 见 §3 强好赛道个股表")
    L.append("")

    (OUT_DIR / "track_report.md").write_text("\n".join(L))
    print(f"saved: {OUT_DIR / 'track_report.md'}")
    print(f"saved: {OUT_DIR / 'track_analysis.csv'}")

    # 简表输出
    print("\n=== 30 只股票赛道分布 ===")
    print(track_dist.to_string())

    print("\n=== Top 10 强好赛道精选 ===")
    print(
        df.head(10)[
            ["rank", "instrument", "name", "main_track", "composite_score"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
