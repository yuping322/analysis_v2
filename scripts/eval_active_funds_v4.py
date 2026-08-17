"""
v4 主动基金评价器
多维度打分方案：
  收益(35%) + 排名稳定度(20%) + Calmar风险调整(20%) + 回撤控制(15%) + 穿越周期(10%)

用法: uv run python3 scripts/eval_active_funds_v4.py
输出: output/active_fund_v4_scores.csv (中间数据)
      output/active_fund_v4_report.md (格式化报告章节)
"""

import os
import time

import akshare as ak
import numpy as np
import pandas as pd

# ── 配置 ──
OUTPUT_CSV = "output/active_fund_v4_scores.csv"
OUTPUT_REPORT = "output/active_fund_v4_report.md"
API_DELAY = 1.0  # seconds between API calls


# ═══════════════════════════════════════════════
# 精选偏股老基金列表 (成立早于2021, 知名管理人)
# ═══════════════════════════════════════════════
CURATED_FUNDS = [
    # ── 易方达 (11) ──
    ("110011", "易方达中小盘混合"),
    ("110013", "易方达科翔混合"),
    ("110022", "易方达消费行业股票"),
    ("110029", "易方达科讯混合"),
    ("110010", "易方达价值成长混合"),
    ("000404", "易方达新兴成长灵活配置"),
    ("001018", "易方达新经济混合"),
    ("001076", "易方达改革红利混合"),
    ("001832", "易方达瑞恒混合"),
    ("005875", "易方达中盘成长混合"),
    ("000603", "易方达创新驱动灵活配置"),
    # ── 华夏 (9) ──
    ("000001", "华夏成长混合"),
    ("000011", "华夏大盘精选混合"),
    ("002001", "华夏回报混合"),
    ("000021", "华夏优势增长混合"),
    ("000061", "华夏盛世混合"),
    ("000031", "华夏复兴混合"),
    ("001042", "华夏领先股票"),
    ("002011", "华夏红利混合"),
    ("001924", "华夏国企改革混合"),
    # ── 嘉实 (8) ──
    ("070002", "嘉实增长混合"),
    ("070006", "嘉实服务增值行业混合"),
    ("070010", "嘉实主题混合"),
    ("070013", "嘉实研究精选混合"),
    ("000751", "嘉实新兴产业股票"),
    ("001044", "嘉实新消费股票"),
    ("000082", "嘉实研究阿尔法股票"),
    ("001416", "嘉实事件驱动股票"),
    # ── 富国 (7) ──
    ("161005", "富国天惠成长混合"),
    ("100026", "富国天合稳健优选混合"),
    ("100020", "富国天益价值混合"),
    ("001508", "富国新动力灵活配置混合"),
    ("000471", "富国城镇发展股票"),
    ("100056", "富国低碳环保混合"),
    ("100022", "富国天瑞强势混合"),
    # ── 招商 (6) ──
    ("161706", "招商优质成长混合"),
    ("217005", "招商先锋混合"),
    ("000746", "招商行业精选股票"),
    ("217012", "招商行业领先混合"),
    ("000960", "招商医药健康产业股票"),
    ("001404", "招商移动互联网股票"),
    # ── 中欧 (6) ──
    ("166002", "中欧新蓝筹混合"),
    ("166001", "中欧新趋势混合"),
    ("166005", "中欧价值发现混合"),
    ("001117", "中欧精选定期开放混合"),
    ("000166", "中欧互通精选混合"),
    ("001306", "中欧永裕混合"),
    # ── 景顺长城 (7) ──
    ("260108", "景顺长城新兴成长混合"),
    ("162605", "景顺长城鼎益混合"),
    ("260104", "景顺长城增长混合"),
    ("260109", "景顺长城增长二号"),
    ("260110", "景顺长城精选蓝筹混合"),
    ("260112", "景顺长城能源基建混合"),
    ("001975", "景顺长城环保优势股票"),
    # ── 南方 (7) ──
    ("202001", "南方稳健成长混合"),
    ("202002", "南方稳健成长贰号混合"),
    ("160105", "南方积极配置混合"),
    ("000527", "南方新优享灵活配置混合"),
    ("202003", "南方绩优成长混合"),
    ("202007", "南方隆元产业主题混合"),
    ("001113", "南方大数据100指数"),  # 指数，跳过
    ("001421", "南方量化成长股票"),
    # Actually skip 001113 (指数), fix
    # ── 汇添富 (6) ──
    ("519069", "汇添富价值精选混合"),
    ("000083", "汇添富消费行业混合"),
    ("001726", "汇添富新兴消费股票"),
    ("000925", "汇添富外延增长主题股票"),
    ("470009", "汇添富民营活力混合"),
    ("470006", "汇添富医药保健混合"),
    # ── 兴全 (4) ──
    ("163402", "兴全趋势投资混合"),
    ("340007", "兴全社会责任混合"),
    ("163406", "兴全合润混合(LOF)"),
    ("163415", "兴全商业模式优选混合"),
    # ── 交银施罗德 (5) ──
    ("519736", "交银施罗德新成长混合"),
    ("519700", "交银施罗德主题优选混合"),
    ("519688", "交银施罗德精选混合"),
    ("519697", "交银优势行业灵活配置混合"),
    ("519712", "交银阿尔法核心混合"),
    # ── 广发 (6) ──
    ("270002", "广发稳健增长混合"),
    ("270005", "广发聚丰混合"),
    ("000117", "广发轮动配置混合"),
    ("002939", "广发创新升级灵活配置混合"),
    ("270008", "广发核心精选混合"),
    ("001763", "广发多策略灵活配置混合"),
    # ── 华安 (4) ──
    ("040005", "华安宏利混合"),
    ("040008", "华安策略优选混合"),
    ("040015", "华安动态灵活配置混合"),
    ("001071", "华安媒体互联网混合"),
    # ── 银华 (4) ──
    ("180012", "银华富裕主题混合"),
    ("519001", "银华价值优选混合"),
    ("180010", "银华优质增长混合"),
    ("000904", "银华回报灵活配置定期开放混合"),
    # ── 国泰 (4) ──
    ("020001", "国泰金鹰增长混合"),
    ("160211", "国泰中小盘成长混合"),
    ("020010", "国泰金牛创新混合"),
    ("000742", "国泰新经济灵活配置混合"),
    # ── 其他 (6) ──
    ("166009", "中欧新动力混合"),
    ("570001", "诺德价值优势混合"),
    ("151001", "银河稳健混合"),
    ("360005", "光大保德信红利混合"),
    ("233006", "(原大摩)华鑫领先优势混合"),  # 代码可能不对
    ("519018", "汇添富均衡增长混合"),
]

# Fix: remove 001113 (指数), 233006 (可能不存在)
CURATED_FUNDS = [
    ("110011", "易方达中小盘混合"),
    ("110013", "易方达科翔混合"),
    ("110022", "易方达消费行业股票"),
    ("110029", "易方达科讯混合"),
    ("110010", "易方达价值成长混合"),
    ("000404", "易方达新兴成长灵活配置"),
    ("001018", "易方达新经济混合"),
    ("001076", "易方达改革红利混合"),
    ("001832", "易方达瑞恒混合"),
    ("005875", "易方达中盘成长混合"),
    ("000603", "易方达创新驱动灵活配置"),
    ("000001", "华夏成长混合"),
    ("000011", "华夏大盘精选混合"),
    ("002001", "华夏回报混合"),
    ("000021", "华夏优势增长混合"),
    ("000061", "华夏盛世混合"),
    ("000031", "华夏复兴混合"),
    ("001042", "华夏领先股票"),
    ("002011", "华夏红利混合"),
    ("001924", "华夏国企改革混合"),
    ("070002", "嘉实增长混合"),
    ("070006", "嘉实服务增值行业混合"),
    ("070010", "嘉实主题混合"),
    ("070013", "嘉实研究精选混合"),
    ("000751", "嘉实新兴产业股票"),
    ("001044", "嘉实新消费股票"),
    ("000082", "嘉实研究阿尔法股票"),
    ("001416", "嘉实事件驱动股票"),
    ("161005", "富国天惠成长混合"),
    ("100026", "富国天合稳健优选混合"),
    ("100020", "富国天益价值混合"),
    ("001508", "富国新动力灵活配置混合"),
    ("000471", "富国城镇发展股票"),
    ("100056", "富国低碳环保混合"),
    ("100022", "富国天瑞强势混合"),
    ("161706", "招商优质成长混合"),
    ("217005", "招商先锋混合"),
    ("000746", "招商行业精选股票"),
    ("217012", "招商行业领先混合"),
    ("000960", "招商医药健康产业股票"),
    ("001404", "招商移动互联网股票"),
    ("166002", "中欧新蓝筹混合"),
    ("166001", "中欧新趋势混合"),
    ("166005", "中欧价值发现混合"),
    ("001117", "中欧精选定期开放混合"),
    ("000166", "中欧互通精选混合"),
    ("001306", "中欧永裕混合"),
    ("260108", "景顺长城新兴成长混合"),
    ("162605", "景顺长城鼎益混合"),
    ("260104", "景顺长城增长混合"),
    ("260109", "景顺长城增长二号"),
    ("260110", "景顺长城精选蓝筹混合"),
    ("260112", "景顺长城能源基建混合"),
    ("001975", "景顺长城环保优势股票"),
    ("202001", "南方稳健成长混合"),
    ("202002", "南方稳健成长贰号混合"),
    ("160105", "南方积极配置混合"),
    ("000527", "南方新优享灵活配置混合"),
    ("202003", "南方绩优成长混合"),
    ("202007", "南方隆元产业主题混合"),
    ("001421", "南方量化成长股票"),
    ("519069", "汇添富价值精选混合"),
    ("000083", "汇添富消费行业混合"),
    ("001726", "汇添富新兴消费股票"),
    ("000925", "汇添富外延增长主题股票"),
    ("470009", "汇添富民营活力混合"),
    ("470006", "汇添富医药保健混合"),
    ("163402", "兴全趋势投资混合"),
    ("340007", "兴全社会责任混合"),
    ("163406", "兴全合润混合(LOF)"),
    ("163415", "兴全商业模式优选混合"),
    ("519736", "交银施罗德新成长混合"),
    ("519700", "交银施罗德主题优选混合"),
    ("519688", "交银施罗德精选混合"),
    ("519697", "交银优势行业灵活配置混合"),
    ("519712", "交银阿尔法核心混合"),
    ("270002", "广发稳健增长混合"),
    ("270005", "广发聚丰混合"),
    ("000117", "广发轮动配置混合"),
    ("002939", "广发创新升级灵活配置混合"),
    ("270008", "广发核心精选混合"),
    ("001763", "广发多策略灵活配置混合"),
    ("040005", "华安宏利混合"),
    ("040008", "华安策略优选混合"),
    ("040015", "华安动态灵活配置混合"),
    ("001071", "华安媒体互联网混合"),
    ("180012", "银华富裕主题混合"),
    ("519001", "银华价值优选混合"),
    ("180010", "银华优质增长混合"),
    ("000904", "银华回报灵活配置定期开放混合"),
    ("020001", "国泰金鹰增长混合"),
    ("160211", "国泰中小盘成长混合"),
    ("020010", "国泰金牛创新混合"),
    ("000742", "国泰新经济灵活配置混合"),
    ("166009", "中欧新动力混合"),
    ("570001", "诺德价值优势混合"),
    ("151001", "银河稳健混合"),
    ("360005", "光大保德信红利混合"),
    ("519018", "汇添富均衡增长混合"),
]


# ═══════════════════════════════════════════════
# v4 评价器
# ═══════════════════════════════════════════════
class FundEvaluatorV4:
    """v4 多维度打分"""

    def fetch(self, fund_code: str) -> pd.DataFrame | None:
        """获取雪球业绩数据"""
        try:
            return ak.fund_individual_achievement_xq(fund_code)
        except Exception as e:
            return None

    def parse_rank(self, x):
        try:
            num, denom = x.split("/")
            return int(num) / int(denom)
        except:
            return None

    def score(self, df: pd.DataFrame) -> tuple:
        """
        v4 打分

        维度1: 多周期收益 (35%)
        维度2: 排名稳定度 (20%)
        维度3: Calmar风险调整 (20%)
        维度4: 回撤控制 (15%)
        维度5: 穿越周期 (10%)
        """
        if df is None or df.empty:
            return None, {}

        df1 = df.copy()
        df1["rank_pct"] = df1["周期收益同类排名"].apply(self.parse_rank)

        def val(period, col="本产品区间收益"):
            row = df1[df1["周期"] == period]
            if not row.empty:
                v = float(row.iloc[0][col])
                if not np.isnan(v):
                    return v
            return None

        def rnk(period):
            row = df1[df1["周期"] == period]
            if not row.empty:
                rp = row.iloc[0]["rank_pct"]
                if pd.notna(rp) and rp is not None:
                    return float(rp)
            return None

        # ── 1. 多周期收益 (35%) ──
        periods_w = [("近1年", 0.15), ("近3年", 0.35), ("近5年", 0.35), ("近6月", 0.15)]
        ret_vals = {}
        total_w = 0
        weighted_ret = 0
        for p, w in periods_w:
            v = val(p)
            if v is not None:
                weighted_ret += v * w
                total_w += w
                ret_vals[p] = v
        if total_w > 0:
            weighted_ret /= total_w
        ret_score = np.tanh(weighted_ret / 40) * 35  # compress to 0-35

        # ── 2. 排名稳定度 (20%) ──
        rank_list = []
        for p in ["近1年", "近3年", "近5年"]:
            r = rnk(p)
            if r is not None:
                rank_list.append(r)
        rank_score = 0
        if rank_list:
            avg_r = np.mean(rank_list)
            std_r = np.std(rank_list) if len(rank_list) >= 2 else 0.15
            # avg_rank score: 0.3→14, 0.5→0
            base = max(0, 20 * (1 - avg_r * 2.2))
            # stability bonus: std < 0.1 gets +5, >0.3 → 0
            bonus = max(0, 5 * (1 - std_r * 3.3))
            rank_score = min(20, base + bonus)

        # ── 3. Calmar 风险调整 (20%) ──
        calmar_scores = []
        for period in ["近3年", "近5年"]:
            ret = val(period)
            dd = val(period, "本产品最大回撒")
            if ret is not None and dd is not None and dd > 0 and ret > -95:
                years = 3 if period == "近3年" else 5
                annual_ret = (1 + ret / 100) ** (1 / years) - 1
                calmar = annual_ret / (dd / 100)
                cs = max(0, np.tanh(max(calmar * 1.5, -1)) * 10)
                calmar_scores.append(cs)
        calmar_score = np.mean(calmar_scores) if calmar_scores else 6

        # ── 4. 回撤控制 (15%) ──
        dds = []
        for _, row in df1.iterrows():
            dd = row["本产品最大回撒"]
            if pd.notna(dd):
                dds.append(float(dd))
        max_dd = max(dds) if dds else 60
        dd_score = max(0, 15 * (1 - max(max_dd - 15, 0) / 35))
        # <15% → full, >50% → zero

        # ── 5. 穿越周期 (10%) ──
        cycle_scores = []
        for yr in ["2022", "2018"]:
            r = rnk(yr)
            if r is not None:
                cs = max(0, 5 * (1 - r * 2))
                cycle_scores.append(cs)
        cycle_score = np.mean(cycle_scores) if cycle_scores else 3

        # ── 汇总 ──
        total = ret_score + rank_score + calmar_score + dd_score + cycle_score

        detail = {
            "收益分": round(ret_score, 1),
            "排名分": round(rank_score, 1),
            "Calmar分": round(calmar_score, 1),
            "回撤分": round(dd_score, 1),
            "穿越分": round(cycle_score, 1),
            "总分": round(total, 1),
            "最大回撤": round(max_dd, 1),
            "收益明细": ret_vals,
            "排名明细": {
                p: round(r, 3) for p, r in zip(["近1年", "近3年", "近5年"], rank_list, strict=False)
            }
            if rank_list
            else {},
        }
        # 星级
        if total >= 75:
            detail["星级"] = "⭐⭐⭐⭐⭐"
        elif total >= 60:
            detail["星级"] = "⭐⭐⭐⭐"
        elif total >= 45:
            detail["星级"] = "⭐⭐⭐"
        elif total >= 30:
            detail["星级"] = "⭐⭐"
        else:
            detail["星级"] = "⭐"

        return round(total, 1), detail


# ═══════════════════════════════════════════════
# 批量评估
# ═══════════════════════════════════════════════
def batch_evaluate(funds, delay=API_DELAY, resume_csv=None):
    """批量评估，支持断点续评"""
    ev = FundEvaluatorV4()
    results = []

    # 如果已有CSV，加载
    done_codes = set()
    if resume_csv and os.path.exists(resume_csv):
        existing = pd.read_csv(resume_csv)
        if "code" in existing.columns:
            done_codes = set(existing["code"].astype(str))
            results = existing.to_dict("records")
            print(f"✓ 从 {resume_csv} 载入 {len(results)} 条已有结果")

    total = len(funds)
    for i, (code, name) in enumerate(funds):
        if code in done_codes:
            if (i + 1) % 5 == 0:
                print(f"  跳过 {code} {name} (已有)")
            continue

        df = ev.fetch(code)
        s, detail = ev.score(df)

        result = {
            "code": code,
            "name": name,
            "score": s,
            "star": detail.get("星级", "") if detail else "",
            "ret_score": detail.get("收益分", "") if detail else "",
            "rank_score": detail.get("排名分", "") if detail else "",
            "calmar_score": detail.get("Calmar分", "") if detail else "",
            "dd_score": detail.get("回撤分", "") if detail else "",
            "cycle_score": detail.get("穿越分", "") if detail else "",
            "max_dd": detail.get("最大回撤", "") if detail else "",
        }
        if s is None:
            print(f"✗ {i + 1}/{total} {code} {name} → 失败")
        else:
            print(f"✓ {i + 1}/{total} {code} {name} → {s}分 {detail['星级']}")
        results.append(result)

        # 每10条保存一次
        if (i + 1) % 10 == 0 and resume_csv:
            pd.DataFrame(results).to_csv(resume_csv, index=False, encoding="utf-8-sig")
            print(f"  已保存到 {resume_csv}")

        time.sleep(max(0.5, delay))

    return results


# ═══════════════════════════════════════════════
# 格式化报告
# ═══════════════════════════════════════════════
def format_report(results):
    """生成 markdown 报告章节"""
    # 按分数排序
    valid = [r for r in results if r["score"] is not None]
    valid.sort(key=lambda r: r["score"], reverse=True)

    lines = []
    lines.append("\n\n---\n")
    lines.append("## 十一、主动股混基金 (v4评价)\n")
    lines.append(
        "> 评价方法: v4多维度打分 — 收益(35%) + 排名稳定度(20%) + Calmar风险调整(20%) + 回撤控制(15%) + 穿越周期(10%)"
    )
    lines.append("> 样本: 精选偏股混合型老基金（成立>3年，知名管理人）\n")
    lines.append(
        "| 排名 | 代码 | 名称 | 管理人 | v4总分 | 星级 | 收益分 | 排名分 | Calmar | 回撤分 | 穿越分 | 最大回撤% |"
    )
    lines.append(
        "|------|------|------|--------|--------|------|--------|--------|--------|--------|--------|----------|"
    )

    # 获取管理人信息
    # 简单从 fund_name_em 获取
    try:
        fund_df = ak.fund_name_em()
        fund_df["基金代码"] = fund_df["基金代码"].astype(str).str.zfill(6)
        code_to_mgmt = dict(
            zip(fund_df["基金代码"], fund_df["基金简称"], strict=False)
        )  # just use 简称
        # Actually we need 基金管理人. Let me check columns
        print("fund_df columns:", fund_df.columns.tolist())
    except:
        code_to_mgmt = {}

    mgmt_map = {}
    try:
        fund_df = ak.fund_name_em()
        fund_df["基金代码"] = fund_df["基金代码"].astype(str).str.zfill(6)
        # 如果有基金管理人列就用，否则从简称推断
        if "基金管理人" in fund_df.columns:
            mgmt_map = dict(zip(fund_df["基金代码"], fund_df["基金管理人"], strict=False))
        else:
            mgmt_map = dict(zip(fund_df["基金代码"], fund_df["基金简称"], strict=False))
    except:
        mgmt_map = {}

    def get_mgmt(code):
        # 从 code 推断管理人
        mgmt_prefix = {
            "11": "易方达基金",
            "00": "华夏基金",
            "07": "嘉实基金",
            "16": "富国基金",
            "21": "招商基金",
            "16": "中欧基金",
            "26": "景顺长城基金",
            "20": "南方基金",
            "47": "汇添富基金",
            "34": "兴证全球基金",
            "51": "交银施罗德基金",
            "27": "广发基金",
            "04": "华安基金",
            "18": "银华基金",
            "02": "国泰基金",
            "15": "银河基金",
            "57": "诺德基金",
            "36": "光大保德信基金",
        }
        prefix = code[:2]
        if prefix in mgmt_prefix:
            return mgmt_prefix[prefix]
        return mgmt_map.get(code, "")

    # 排名
    for rank, r in enumerate(valid, 1):
        mgmt = get_mgmt(r["code"])
        lines.append(
            f"| {rank} | {r['code']} | {r['name']} | {mgmt} "
            f"| {r['score']:.1f} | {r['star']} | {r['ret_score']} | {r['rank_score']} "
            f"| {r['calmar_score']} | {r['dd_score']} | {r['cycle_score']} | {r['max_dd']} |"
        )

    # 统计
    scores = [r["score"] for r in valid]
    lines.append("\n**统计摘要**")
    lines.append(f"- 有效样本: {len(valid)}/{len(results)} 只")
    lines.append(
        f"- v4评分: 最高 {max(scores):.1f} | 最低 {min(scores):.1f} | 中位数 {np.median(scores):.1f}"
    )

    # 管理人分组
    mgmt_groups = {}
    for r in valid:
        mgmt = get_mgmt(r["code"])
        mgmt_groups.setdefault(mgmt, []).append(r)

    lines.append("\n### 管理人标杆\n")
    for mgmt in sorted(mgmt_groups.keys()):
        funds = mgmt_groups[mgmt]
        top3 = sorted(funds, key=lambda f: f["score"], reverse=True)[:3]
        names = "、".join([f"{f['name']}({f['score']}分)" for f in top3])
        lines.append(f"- **{mgmt}**: Top3 → {names}")

    # 值得关注
    lines.append("\n### ⭐ 值得关注的主动基金\n")
    for r in valid[:5]:
        lines.append(f"- **{r['name']}({r['code']})**: v4={r['score']}分 {r['star']}")
        lines.append(
            f"  收益{r['ret_score']}+排名{r['rank_score']}+Calmar{r['calmar_score']}+回撤{r['dd_score']}+穿越{r['cycle_score']}"
        )

    # 各维度Top3
    dims = [
        ("收益分", "ret_score"),
        ("排名分", "rank_score"),
        ("Calmar分", "calmar_score"),
        ("回撤分", "dd_score"),
        ("穿越分", "cycle_score"),
    ]
    lines.append("\n### 各维度表现最佳\n")
    for dname, dkey in dims:
        top3 = sorted(
            valid, key=lambda r: r[dkey] if r[dkey] != "" else -1, reverse=True
        )[:3]
        names = "、".join([f"{r['name']}({r[dkey]})" for r in top3])
        lines.append(f"- **{dname}**: {names}")

    # 方法说明
    lines.append("\n### 评价方法 (v4) 说明\n")
    lines.append("| 维度 | 权重 | 评分方式 |")
    lines.append("|------|------|----------|")
    lines.append("| 多周期收益 | 35% | 近1年15%+近3年35%+近5年35%+近6月15%，tanh压缩 |")
    lines.append("| 排名稳定度 | 20% | 近1/3/5年排名均值+低波动奖励，排名越低越好 |")
    lines.append("| Calmar风险调整 | 20% | 年化收益/最大回撤，tahn映射，>1为优秀 |")
    lines.append("| 回撤控制 | 15% | 绝对回撤惩罚，<15%满分，>50%零分 |")
    lines.append("| 穿越周期 | 10% | 2018/2022熊市年的排名表现，前30%为佳 |")
    lines.append("\n> 相比v3/DingTalk方案，v4提升: 长期权重提高(减少短期噪音)、")
    lines.append("> Calmar比率(专业风险调整)、穿越周期加分(反映真实选股能力)。\n")

    return "\n".join(lines)


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    # 先取管理人信息
    print("加载基金列表...")
    try:
        fund_df = ak.fund_name_em()
        fund_df["基金代码"] = fund_df["基金代码"].astype(str).str.zfill(6)
        print(f"共 {len(fund_df)} 只基金")
    except:
        fund_df = None

    print(f"\n开始 v4 评估: {len(CURATED_FUNDS)} 只精选老基金\n")

    results = batch_evaluate(CURATED_FUNDS, delay=API_DELAY, resume_csv=OUTPUT_CSV)

    # 保存最终结果
    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✓ 结果保存到 {OUTPUT_CSV}")

    # 生成报告
    report = format_report(results)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"✓ 报告保存到 {OUTPUT_REPORT}")
    print(report[:500])
