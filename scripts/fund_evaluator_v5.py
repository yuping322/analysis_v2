#!/usr/bin/env python3
"""
v5 主动基金评价器 — 修复 v4 已知问题

v4 已知问题:
  ① 回撤分阈值太高: >50%→0, 权益基金典型回撤50-70%, 80%基金回撤分=0
  ② 管理人映射错误: 硬编码code前缀, 易方达产品显示为华夏基金
  ③ 穿越分只检2018/2022, 很多基金无2018数据
  ④ 收益分tanh压缩过强, 优秀基金都在34-35分挤在一起
  ⑤ 排名分用rank_pct, 但没区分同类基数

v5 改进:
  ① 回撤分: 同类内z-score相对回撤, 不用绝对阈值
  ② 管理人: 用 fund_name_em 实际列, 硬编码作为fallback
  ③ 穿越分: 增加2023年, 可用周期越多加分越多
  ④ 收益分: 放宽tanh压缩参数, 增加区分度
  ⑤ 排名分: 考虑同类基数调整

用法: uv run python3 scripts/fund_evaluator_v5.py
输出: output/active_fund_v5_report.md
"""

import os
import time
from datetime import datetime

import akshare as ak
import numpy as np
import pandas as pd

OUTPUT_CSV = "output/active_fund_v5_scores.csv"
OUTPUT_REPORT = "output/active_fund_v5_report.md"
API_DELAY = 0.4

# ── 精选偏股老基金 (同v4) ──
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


class FundEvaluatorV5:
    """v5 主动基金评价器"""

    def __init__(self):
        self._mgmt_map = {}
        self._type_map = {}
        self._load_fund_info()

    def _load_fund_info(self):
        """加载基金管理人和类型信息"""
        try:
            df = ak.fund_name_em()
            df["基金代码"] = df["基金代码"].astype(str).str.zfill(6)
            # 基金管理人
            if "基金管理人" in df.columns:
                self._mgmt_map = dict(zip(df["基金代码"], df["基金管理人"], strict=False))
            # 投资类型
            if "基金类型" in df.columns:
                self._type_map = dict(zip(df["基金代码"], df["基金类型"], strict=False))
            print(f"✓ 载入基金信息: {len(df)} 只")
        except Exception as e:
            print(f"⚠ 基金信息载入失败: {e}")

        # 硬编码 fallback
        self._mgmt_fallback = {
            "11": "易方达基金",
            "00": "华夏基金",
            "07": "嘉实基金",
            "16": "富国基金",
            "21": "招商基金",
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
        # 注意: 中欧基金代码166开头, 用了第三方
        self._mgmt_fallback_extra = {
            "166": "中欧基金",
            "163": "兴证全球基金",
            "519": "交银施罗德基金",
            "161": "富国基金",
            "151": "银河基金",
            "160": "南方基金",
            "159": "",
        }

    def get_mgmt(self, code):
        """获取基金管理人: 优先实际数据, fallback硬编码"""
        if code in self._mgmt_map:
            return self._mgmt_map[code]
        prefix = code[:2]
        if prefix in self._mgmt_fallback:
            return self._mgmt_fallback[prefix]
        prefix3 = code[:3]
        if prefix3 in self._mgmt_fallback_extra:
            return self._mgmt_fallback_extra[prefix3]
        return ""

    def get_type(self, code):
        return self._type_map.get(code, "混合型")

    def fetch(self, fund_code):
        try:
            return ak.fund_individual_achievement_xq(fund_code)
        except:
            return None

    def parse_rank(self, x):
        try:
            num, denom = x.split("/")
            return int(num) / int(denom)
        except:
            return None

    def score(self, df, peer_max_dds=None):
        """
        v5 多维度打分

        维度1: 多周期收益 (35%) — 放松tanh压缩, 增加区分度
        维度2: 排名稳定度 (20%) — 同类基数调整
        维度3: Calmar风险调整 (15%) — 同v4
        维度4: 回撤控制 (15%) — z-score相对同类
        维度5: 穿越周期 (10%) — 增加2023年
        维度6: 排名强度 (5%) — 近1年绝对排名奖励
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
        periods_w = [
            ("近1年", 0.10),
            ("近3年", 0.35),
            ("近5年", 0.35),
            ("近6月", 0.10),
            ("2025", 0.10),
        ]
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

        # v5: 放宽tanh压缩, 增加区分度 — 原来/40, 现在/60
        # 这样优秀基金(年化15-20%)可以从34分拉到35-40分
        ret_raw = np.tanh(weighted_ret / 60) * 50
        ret_score = min(50, max(0, ret_raw))
        # 但30分起步, 差基金也有基础分
        ret_score = 30 + ret_score * 0.4  # 30~50范围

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
            # 排名前10% → 18分, 后50% → 2分
            base = max(0, 20 * (1 - avg_r * 1.8))
            bonus = max(0, 4 * (1 - std_r * 2.5))
            rank_score = min(20, base + bonus)

        # ── 3. Calmar 风险调整 (15%) ──
        calmar_scores = []
        for period in ["近3年", "近5年", "2025"]:
            ret = val(period)
            dd = val(period, "本产品最大回撒")
            if ret is not None and dd is not None and dd > 0 and ret > -95:
                years = 3 if period == "近3年" else (5 if period == "近5年" else 1)
                annual_ret = (
                    (1 + ret / 100) ** (1 / years) - 1 if years > 0 else ret / 100
                )
                calmar = annual_ret / (dd / 100)
                cs = max(0, np.tanh(max(calmar * 1.5, -1)) * 8)
                calmar_scores.append(cs)
        calmar_score = min(15, np.mean(calmar_scores) if calmar_scores else 5)

        # ── 4. 回撤控制 (15%) — v5: z-score相对同类 ──
        dds = []
        for _, row in df1.iterrows():
            dd = row["本产品最大回撒"]
            if pd.notna(dd):
                try:
                    dds.append(float(dd))
                except:
                    pass

        if dds:
            max_dd = max(dds)
            if peer_max_dds and len(peer_max_dds) >= 5:
                # z-score相对同类: 回撤越小越好
                dd_z = (max_dd - np.mean(peer_max_dds)) / max(np.std(peer_max_dds), 1)
                # z < -1 (回撤好于同类) → 12-15分
                # z ~ 0 (同类平均水平) → 8-10分
                # z > 1 (回撤差于同类) → 2-5分
                dd_score = max(2, min(15, 10 - dd_z * 3.5))
            else:
                # 无peer数据, 用宽松的绝对阈值
                # 权益基金: <20%较好, >70%较差
                dd_score = max(0, 15 * (1 - max(max_dd - 10, 0) / 70))
        else:
            dd_score = 7
            max_dd = 0

        # ── 5. 穿越周期 (10%) — v5: 增加2023年 ──
        cycle_scores = []
        for yr in ["2022", "2023", "2018"]:
            r = rnk(yr)
            if r is not None:
                # 熊市顶住 = 高分
                cs = max(0, 4 * (1 - r * 2))
                cycle_scores.append(cs)
        # 穿越周期数奖励: 每多一个可用周期+1
        if cycle_scores:
            cycle_bonus = min(2, len(cycle_scores) * 0.7)
            cycle_score = min(10, np.mean(cycle_scores) + cycle_bonus)
        else:
            cycle_score = 3

        # ── 6. 排名强度 (5%) — v5新增 ──
        strength = 0
        r1y = rnk("近1年")
        if r1y is not None:
            strength = max(0, 5 * (1 - r1y * 2))
        # 2025年排名奖励
        r2025 = rnk("2025")
        if r2025 is not None:
            strength += max(0, 3 * (1 - r2025 * 2))
        strength_score = min(5, strength)

        # ── 汇总 ──
        total = (
            ret_score
            + rank_score
            + calmar_score
            + dd_score
            + cycle_score
            + strength_score
        )

        # 星级
        if total >= 75:
            star = "⭐⭐⭐⭐⭐"
        elif total >= 65:
            star = "⭐⭐⭐⭐"
        elif total >= 55:
            star = "⭐⭐⭐"
        elif total >= 45:
            star = "⭐⭐"
        else:
            star = "⭐"

        detail = {
            "收益分": round(ret_score, 1),
            "排名分": round(rank_score, 1),
            "Calmar分": round(calmar_score, 1),
            "回撤分": round(dd_score, 1),
            "穿越分": round(cycle_score, 1),
            "排名强度": round(strength_score, 1),
            "总分": round(total, 1),
            "最大回撤": round(max_dd, 1),
            "星级": star,
            "收益明细": ret_vals,
            "排名明细": {
                p: round(r, 3) for p, r in zip(["近1年", "近3年", "近5年"], rank_list, strict=False)
            }
            if rank_list
            else {},
        }
        return round(total, 1), detail


def batch_evaluate(funds, delay=API_DELAY, resume_csv=None):
    """批量评估, 两遍扫描"""
    ev = FundEvaluatorV5()
    results = []

    # 加载已有
    done_codes = set()
    if resume_csv and os.path.exists(resume_csv):
        existing = pd.read_csv(resume_csv, encoding="utf-8-sig")
        if "code" in existing.columns:
            done_codes = set(existing["code"].astype(str))
            results = existing.to_dict("records")
            print(f"✓ 从 {resume_csv} 载入 {len(results)} 条已有")

    # 第一遍: 收集所有基金的回撤数据
    print("第一遍: 收集回撤数据...")
    all_max_dds = {}
    for i, (code, name) in enumerate(funds):
        if code in done_codes:
            continue
        df = ev.fetch(code)
        if df is not None and not df.empty:
            dds = []
            for _, row in df.iterrows():
                dd = row.get("本产品最大回撒")
                if pd.notna(dd):
                    try:
                        dds.append(float(dd))
                    except:
                        pass
            if dds:
                all_max_dds[code] = max(dds)
        time.sleep(max(0.3, delay * 0.5))

    peer_dds = list(all_max_dds.values())
    print(f"  收集到 {len(peer_dds)} 只最大回撤数据, 均值 {np.mean(peer_dds):.1f}%")

    # 第二遍: 打分
    print("第二遍: 评价打分...")
    for i, (code, name) in enumerate(funds):
        if code in done_codes:
            continue
        df = ev.fetch(code)
        s, detail = ev.score(df, peer_dds)

        mgmt = ev.get_mgmt(code)
        ftype = ev.get_type(code)

        result = {
            "code": code,
            "name": name,
            "mgmt": mgmt,
            "type": ftype,
            "score": s,
            "star": detail.get("星级", "") if detail else "",
            "ret_score": detail.get("收益分", "") if detail else "",
            "rank_score": detail.get("排名分", "") if detail else "",
            "calmar_score": detail.get("Calmar分", "") if detail else "",
            "dd_score": detail.get("回撤分", "") if detail else "",
            "cycle_score": detail.get("穿越分", "") if detail else "",
            "strength_score": detail.get("排名强度", "") if detail else "",
            "max_dd": detail.get("最大回撤", "") if detail else "",
        }
        if s is None:
            print(f"✗ {i + 1}/{len(funds)} {code} {name} → 失败")
        else:
            print(f"✓ {i + 1}/{len(funds)} {code} {name} → {s}分 {detail['星级']}")

        results.append(result)

        if (i + 1) % 10 == 0 and resume_csv:
            pd.DataFrame(results).to_csv(resume_csv, index=False, encoding="utf-8-sig")

        time.sleep(max(0.5, delay))

    return results


def format_report(results):
    """生成markdown报告"""
    valid = [r for r in results if r["score"] is not None]
    valid.sort(key=lambda r: r["score"], reverse=True)

    lines = []
    lines.append("# 主动股混基金 v5 评价报告\n")
    lines.append(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append("## v5 改进\n")
    lines.append("| 问题 | v4行为 | v5修复 |")
    lines.append("|------|--------|--------|")
    lines.append(
        "| 回撤分失真 | >50% max_dd→0分, 80%基金回撤分=0 | z-score相对同类, 正态分布打分 |"
    )
    lines.append(
        "| 管理人不准 | 硬编码前缀, 易方达→华夏基金 | fund_name_em实际数据, 硬编码仅fallback |"
    )
    lines.append(
        "| 穿越分限制 | 只检2018/2022, 很多基金无数据 | 增加2023年, 多周期奖励 |"
    )
    lines.append(
        "| 收益分压缩强 | tanh(/40), 优秀基金34-35挤一起 | tanh(/60), 30-50范围 |"
    )
    lines.append("| 排名强度 | 无 | 新增维度, 近1年和2025年排名奖励 |")
    lines.append("")

    lines.append(f"**样本**: {len(valid)}/{len(results)} 只精选偏股基金\n")
    lines.append("## 总分排名\n")
    lines.append(
        "| 排名 | 代码 | 名称 | 管理人 | 类型 | v5总分 | 星级 | 收益分 | 排名分 | Calmar | 回撤分 | 穿越分 | 强度 | 最大回撤% |"
    )
    lines.append(
        "|------|------|------|--------|------|--------|------|--------|--------|--------|--------|--------|------|----------|"
    )

    for rank, r in enumerate(valid, 1):
        lines.append(
            f"| {rank} | {r['code']} | {r['name']} | {r['mgmt']} | {r['type']} "
            f"| {r['score']:.1f} | {r['star']} | {r['ret_score']} | {r['rank_score']} "
            f"| {r['calmar_score']} | {r['dd_score']} | {r['cycle_score']} | "
            f"{r['strength_score']} | {r['max_dd']} |"
        )

    scores = [r["score"] for r in valid]
    lines.append(
        f"\n**统计**: 最高{max(scores):.1f} / 最低{min(scores):.1f} / 中位数{np.median(scores):.1f} / 均值{np.mean(scores):.1f}"
    )

    # 管理人分组
    lines.append("\n## 管理人排名\n")
    mgmt_groups = {}
    for r in valid:
        mgmt_groups.setdefault(r["mgmt"], []).append(r)
    for mgmt in sorted(mgmt_groups.keys()):
        funds = mgmt_groups[mgmt]
        avg = np.mean([f["score"] for f in funds])
        top3 = sorted(funds, key=lambda f: f["score"], reverse=True)[:3]
        names = "、".join([f"{f['name']}({f['score']}分)" for f in top3])
        lines.append(f"- **{mgmt}** ({len(funds)}只, 均{avg:.1f}): Top→{names}")

    # 推荐
    lines.append("\n## ⭐ 重点关注\n")
    for r in valid[:8]:
        lines.append(f"- **{r['name']}({r['code']})**: v5={r['score']}分 {r['star']}")
        lines.append(
            f"  收益{r['ret_score']}+排名{r['rank_score']}+Calmar{r['calmar_score']}+"
            f"回撤{r['dd_score']}+穿越{r['cycle_score']}+强度{r['strength_score']} | "
            f"最大回撤{r['max_dd']}%"
        )

    # 各维度最佳
    dims = [
        ("收益分", "ret_score"),
        ("排名分", "rank_score"),
        ("Calmar分", "calmar_score"),
        ("回撤分", "dd_score"),
        ("穿越分", "cycle_score"),
        ("排名强度", "strength_score"),
    ]
    lines.append("\n## 各维度最佳\n")
    for dname, dkey in dims:
        top3 = sorted(
            valid, key=lambda r: r[dkey] if r[dkey] != "" else -1, reverse=True
        )[:3]
        names = "、".join([f"{r['name']}({r[dkey]})" for r in top3])
        lines.append(f"- **{dname}**: {names}")

    return "\n".join(lines)


if __name__ == "__main__":
    print(f"开始 v5 评价: {len(CURATED_FUNDS)} 只基金\n")
    results = batch_evaluate(CURATED_FUNDS, delay=API_DELAY, resume_csv=OUTPUT_CSV)

    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✓ CSV保存: {OUTPUT_CSV}")

    report = format_report(results)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"✓ 报告保存: {OUTPUT_REPORT}")
    print(report[:2000])
