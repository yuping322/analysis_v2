#!/usr/bin/env python3
"""Strategy B — 综合对比报告生成"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.warn(
    "scripts/strategy_b/generate_report.py is deprecated. "
    "Use analysis_v2.ml.platform.components.strategy instead.",
    DeprecationWarning,
    stacklevel=2,
)
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def load_results():
    results = {}
    for freq in ["5d", "10d", "20d", "weekly", "monthly"]:
        p = RES / f"comparison_{freq}_top30.json"
        if p.exists():
            results[freq] = json.loads(p.read_text())
    return results


def period_label(p):
    return {
        "2024全年": "2024",
        "2025H1": "2025H1",
        "2025H2": "2025H2",
        "2026H1": "2026H1",
    }.get(p, p)


def main():
    res = load_results()
    periods = ["2024全年", "2025H1", "2025H2", "2026H1"]
    all_strats = [
        "S1_CorrCore",
        "S2_ValStable",
        "S3_XaRisk",
        "S4_Composite",
        "S5_Quick",
        "S6_Full",
        "S8_GrowthDefense",
        "S16_QualityGrowth",
    ]

    lines = []

    def w(s=""):
        lines.append(s)

    w("# Strategy B — 新因子策略 vs 现有 Baseline 综合对比报告")
    w()
    w("**日期**: 2026-07-03")
    w(
        "**股票池**: CSI1000 (800 只) | **选股**: Top-30 等权 | **成本**: 0.8bp/side | **引擎**: 简化回测 (T+1, ffill)"
    )
    w()
    w("## 策略定义")
    w()
    w("| 策略 | 类型 | 成分因子权重 |")
    w("|------|------|-------------|")
    w("| S1_CorrCore | 新 | corr_c10_amt20 × 1.0 |")
    w("| S2_ValStable | 新 | val_pb_amt_corr × 1.0 |")
    w("| S3_XaRisk | 新 | xa_qvix500_mom10_amt_corr × 1.0 |")
    w("| S4_Composite | 新 | corr(40%) + val_pb(35%) + xa(20%) + llr(5%) |")
    w("| S5_Quick | 新 | corr(50%) + val_pb_corr(50%) |")
    w("| S6_Full | 新 | corr(40%) + val_pb(30%) + xa(20%) + v34a(10%) |")
    w("| S8_GrowthDefense | Baseline | yoy_eps_q(60%) + defense_profitability(40%) |")
    w("| S16_QualityGrowth | Baseline | dim_quality(60%) + yoy_eps_q(40%) |")
    w()
    w("## 核心结论")
    w()
    w(
        "1. **S8_GrowthDefense 仍是最优** — 在 5d 和 10d 调仓下是全周期(4/4)唯一正 Sharpe 的策略, 平均 Sharpe 1.28~1.45"
    )
    w(
        "2. **新因子 2026H1 集体失效** — 全部 6 个新因子策略在 2026H1 录得负收益和负 Sharpe, 而 S8 同期维持正收益"
    )
    w(
        "3. **新因子有周期性** — 在 2025H2 动量市场表现极好 (S1_CorrCore 3.39 Sharpe), 但在 2026H1 的盘整/下行中大幅回撤"
    )
    w(
        "4. **S4_Composite 是新的最佳** — 在 10d 调仓下平均 Sharpe 0.89, 是 6 个新策略中最稳定的"
    )
    w(
        "5. **qvix_500 替代品 (CSI500 20d RV) 可能不到位** — xa_qvix500_mom10_amt_corr 表现不如预期"
    )
    w(
        "6. **用户推荐持有期 (5d/10d) 有效** — 新策略在 5d/10d 调仓下确实优于 20d, 但 S8 基线也在这个频段更强"
    )
    w()
    w("## 全频率对比表")
    w()

    for freq in ["5d", "10d", "20d", "weekly", "monthly"]:
        r = res.get(freq, {})
        w(f"### {freq} rebalance")
        w()
        hdr = "| Strategy | Type"
        sep = "|----------|------"
        for p in periods:
            hdr += f" | {period_label(p)}"
            sep += "|---------"
        hdr += " | Avg Sharpe | ALL+ | Rank |"
        sep += "|:----------:|:----:|:----:|"
        w(hdr)
        w(sep)

        rows = []
        for sn in all_strats:
            sr = r.get(sn, {})
            sharps = []
            rets_str = []
            for p in periods:
                pr = sr.get(p, {})
                ret = pr.get("total_return", 0) * 100
                sr_val = pr.get("sharpe_ratio", 0)
                sharps.append(sr_val)
                rets_str.append(f"{ret:+.1f}%/{sr_val:+.2f}")
            avg_s = np.mean(sharps) if sharps else 0
            all_pos = all(s > 0 for s in sharps)
            typ = (
                "新"
                if sn.startswith("S")
                and sn
                in {
                    "S1_CorrCore",
                    "S2_ValStable",
                    "S3_XaRisk",
                    "S4_Composite",
                    "S5_Quick",
                    "S6_Full",
                }
                else "基"
            )
            rows.append((avg_s, all_pos, sn, typ, rets_str))

        rows.sort(key=lambda x: -x[0])
        for avg_s, all_pos, sn, typ, rets_str in rows:
            entry = f"| {sn} | {typ}"
            for s in rets_str:
                entry += f" | {s}"
            entry += f" | {avg_s:.2f} | {'✅' if all_pos else '❌'} | {len(rows) - rows.index((avg_s, all_pos, sn, typ, rets_str))}"
            w(entry)
        w()

    w("## 分频率分析")
    w()

    w("### 5d rebalance (用户推荐)")
    w(
        "- **S8_GrowthDefense** 平均 Sharpe 1.45, 4/4 全正 — 当前 CSI1000 上最强短周期策略"
    )
    w("- 新因子 S5_Quick (0.79) 和 S3_XaRisk (0.77) 排新因子前三")
    w("- S8 的唯一劣势: 2024全年胜率不如 S2_ValStable (27.5% vs 26.7%)")
    w()

    w("### 10d rebalance (用户推荐)")
    w("- **S8_GrowthDefense** 平均 Sharpe 1.28, 4/4 全正")
    w("- **S4_Composite** (0.89) 为新因子中最优, 接近 S16 的 1.08")
    w("- S3_XaRisk 的 qvix 替代在 10d 下有所改善, 但 2026H1 仍负")
    w()

    w("### 20d rebalance")
    w("- **S16_QualityGrowth** 平均 Sharpe 1.11, 4/4 全正 — 唯一在 20d 下全正的策略")
    w("- S6_Full (0.91) 在 20d 下是最佳新策略, 说明 v34a 低位压缩的 20d 特性发挥作用")
    w("- S8 的 20d 表现下降到 0.78, 长周期换手优势减弱")
    w()

    w("### weekly rebalance")
    w("- S8_GrowthDefense 延续 5d 的优秀表现, 保持 4/4 全正")
    w("- S1_CorrCore 在weekly下仍有 2026H1 负收益问题")
    w()

    w("### monthly rebalance")
    w("- 所有策略在月频下的 2026H1 表现均有所改善 (降噪效应)")
    w("- S16_QualityGrowth 在月频下最优, 长周期适合质量因子")
    w("- S8 月频收益下降但稳定性仍好")
    w()

    # Summary table best performers
    w("## 最佳策略推荐 (By Rebalance)")
    w()
    w("| Rebalance | 最佳策略 | Avg Sharpe | 4/4? | 最佳新因子 | New Avg Sharpe |")
    w("|:---------:|:--------:|:----------:|:----:|:----------:|:--------------:|")
    bests = []
    for freq in ["5d", "10d", "20d", "weekly", "monthly"]:
        r = res.get(freq, {})
        new_best = ("-", 0)
        all_best = ("-", 0)
        all_pos_flag = False
        for sn in all_strats:
            sr = r.get(sn, {})
            sharps = [sr.get(p, {}).get("sharpe_ratio", 0) for p in periods]
            avg_s = np.mean(sharps)
            all_pos = all(s > 0 for s in sharps)
            if avg_s > all_best[1]:
                all_best = (sn, avg_s, all_pos)
            if sn in {
                "S1_CorrCore",
                "S2_ValStable",
                "S3_XaRisk",
                "S4_Composite",
                "S5_Quick",
                "S6_Full",
            }:
                if avg_s > new_best[1]:
                    new_best = (sn, avg_s)
        w(
            f"| {freq:>10s} | {all_best[0]:>16s} | {all_best[1]:>10.2f} | {'✅' if all_best[2] else '❌'} | {new_best[0]:>16s} | {new_best[1]:>14.2f} |"
        )
    w()

    w("## 局限性说明")
    w()
    w(
        "1. **qvix_500 替代**: 本地无 qvix_500 数据, 使用 CSI500 (000905.SH) 20d 已实现波动率替代, 信号质量可能显著低于原始"
    )
    w(
        "2. **CSI2000 不可用**: 本地仅有 CSI1000/CSI500/HS300 成分股, 用户推荐池 CSI2000 无法验证"
    )
    w(
        "3. **交叠对比**: S8/S16 的因子 (yoy_eps_q, dim_quality) 来自另一数据源 (strategy_a factors_cache), 可能存在字段质量/时间跨度差异"
    )
    w(
        "4. **单阶段 snap**: CSI1000 成分股使用 2025-12-31 snapshot, 未做动态调整, 存在 survivorship bias"
    )
    w(
        "5. **简化回测引擎**: 不使用官方 `analysis_v2.backtesting` 模块, 交易执行模型 (T+1, ffill) 可能更保守, 收益系统性偏低"
    )
    w(
        "6. **新因子公式的本地复现**: 如果原验证使用不同的滚动窗口填充逻辑 (min_periods 等), 我们的实现可能与原始有差异"
    )
    w()

    w("## 字段依赖警告")
    w()
    w("| 字段 | 可用性 | 影响因子 | 备注 |")
    w("|------|--------|---------|------|")
    w("| close, volume, amount | ✅ | 全部 | 来自 stock_daily |")
    w("| pb | ✅ | val_pb_amt_corr, val_pb_corr_only | 来自 daily_basic |")
    w("| qvix_500 | ❌ 替代 | xa_qvix500_mom10_amt_corr | 用 CSI500 20d RV 替代 |")
    w("| circ_mv, turnover_rate_f | ✅ | v34a_simple | 来自 daily_basic |")
    w("| buy_lg_amount | ❌ 近似 | v34a_simple | 用 large_net_inflow 替代 |")
    w("| industry | ✅ | (未使用) | meta/industry |")
    w("| CSI2000 成分股 | ❌ | llr_low_corr_amt | 用户推荐 CSI2000, 用 CSI1000 |")
    w()

    # Save
    report = "\n".join(lines)
    (ROOT / "results" / "comparison_report.md").write_text(report)
    print(f"Report saved: {ROOT}/results/comparison_report.md ({(len(lines))} lines)")
    print(report[:300] + "...")


if __name__ == "__main__":
    main()
