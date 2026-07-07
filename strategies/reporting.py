"""reporting.py — 报告生成（report.md + equity_curves.png + result.json）

遵循 AGENTS.md 输出约定：
- report.md（人读）
- result.json（机器读）
- equity_curves.png（可视化对比）
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o) if not (isinstance(o, float) and np.isnan(o)) else None
    if isinstance(o, float):
        return o if not np.isnan(o) else None
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items() if not isinstance(v, (pd.DataFrame, pd.Series))}
    if isinstance(o, (list, tuple)):
        return [jsonable(x) for x in o]
    return o


def save_result_json(report_dir: Path, run_id: str, args, summary_rows, results):
    """保存结构化 JSON（机器可读）。"""
    result_data = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "args": vars(args),
        "summary": jsonable(summary_rows),
        "s5_baselines": None,
    }
    # 如果有 s5，单独存
    if "s5" in results and "summary_rows" in results["s5"]:
        result_data["s5_baselines"] = jsonable(results["s5"]["summary_rows"])
    (report_dir / "result.json").write_text(
        json.dumps(result_data, ensure_ascii=False, indent=2, default=str)
    )


def generate_md_report(
    run_id: str,
    args,
    summary_rows: list[dict],
    results: dict,
    regime_distribution: Optional[dict] = None,
) -> str:
    """生成 Markdown 报告（人读）。"""
    lines = []

    lines.append("# Strategies — 4 策略端到端运行报告\n")
    lines.append(f"- **Run ID**: `{run_id}`\n")
    lines.append(f"- **生成时间**: {datetime.now().isoformat(timespec='seconds')}\n")
    lines.append(f"- **回测区间**: `{args.start}` → `{args.end}`\n")
    lines.append(f"- **参数**: top_n={args.top_n}, hold_days={args.hold_days}, "
                 f"rebalance_days={args.rebalance_days}\n")
    lines.append(f"- **数据**: FactorCache 全 A 股（约 3000+ 只股票），1432+ 预计算因子\n")
    lines.append(f"- **成本**: 双边 16bp（单边 8bp 佣金 + 0bp 滑点）\n")
    lines.append(f"- **基准**: 全 A 等权日频再平衡（未扣成本）\n\n")

    if regime_distribution:
        lines.append("## 市场状态分布\n\n")
        lines.append("| 状态 | 天数 | 占比 |\n")
        lines.append("|---|---:|---:|\n")
        for reg, n in regime_distribution.items():
            lines.append(f"| {reg} | {n} | {n/sum(regime_distribution.values()):.1%} |\n")
        lines.append("\n")

    lines.append("## 一、绩效对比\n\n")
    lines.append(
        "| ID | 策略 | Sharpe | 年化收益 | 最大回撤 | 胜率 | "
        "年度换手 | 总成本(bps) | 基准 Sharpe | 超额 Sharpe |\n"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )

    for r in summary_rows:
        if r.get("error"):
            lines.append(f"| {r['sid']} | {r['name']} | — | ERROR: {r['error']} | — | — | — | — | — | — |\n")
            continue
        exsharpe = (r.get("sharpe", 0) or 0) - (r.get("benchmark_sharpe", 0) or 0)
        lines.append(
            f"| {r['sid']} | {r['name']} "
            f"| {r['sharpe']:.3f} | {r['annual_return']:.2%} "
            f"| {r['max_drawdown']:.2%} | {r['win_rate']:.1%} "
            f"| {r['annual_turnover']:.1f}x | {r['total_cost_bps']:.0f} "
            f"| {r['benchmark_sharpe']:.3f} | {exsharpe:+.3f} |\n"
        )

    lines.append("\n## 二、策略详情\n\n")

    # s1
    lines.append("### s1: Regime-Conditional 因子选择 ⭐\n")
    lines.append("**逻辑**：4 态市场分类器（bull/bear/sideways/high_vol）→ 每个状态激活不同的因子组合 + 状态感知现金仓位。\n\n")
    lines.append("**因子选择**：\n")
    lines.append("- **bull**: momentum, grossprofitability, yoy_or, rank_1m\n")
    lines.append("- **bear**: f_score, residual_volatility, accrual, defense_quality_raw, profitability\n")
    lines.append("- **sideways**: reversal_1y, sp, liquidity_amihud, mom_1y, reverse_1m\n")
    lines.append("- **high_vol**: beta_raw, residual_volatility, liquidity_amihud, m_score, zero_leverage\n\n")
    lines.append("**控仓**：bull 全仓 → sideways 90% → bear 60% → high_vol 50%。滞回平滑（最低 3 天停留）。\n\n")
    s1 = results.get("s1", {})
    if "bt" in s1 and s1.get("bt") and s1["bt"].metrics:
        m = s1["bt"].metrics
        lines.append(f"**结果**: Sharpe {m.get('sharpe_ratio', 0):.3f}, "
                     f"年化 {m.get('annual_return', 0):.2%}, "
                     f"最大回撤 {m.get('max_drawdown', 0):.2%}, "
                     f"胜率 {m.get('win_rate', 0):.1%}\n\n")
    if s1.get("regime_labels") is not None:
        lines.append(f"**Regime 分布**：{s1['regime_labels'].value_counts().to_dict()}\n\n")

    # s2
    lines.append("### s2: Dynamic Weight (AlphaForge) ⭐\n")
    lines.append("**逻辑**：5 跨家族因子 × 60 天滚动 IR 加权。因子权重随近期 IC/IR 动态调整，高 IR 因子自动权重加大。\n\n")
    lines.append("**因子**: residual_volatility, momentum, grossprofitability, liquidity_amihud, f_score\n\n")
    lines.append("**预期**: 静态等权 IC 2.43% → 动态 IR 加权 IC 4.40%（论文级证据）\n\n")
    s2 = results.get("s2", {})
    if "bt" in s2 and s2.get("bt") and s2["bt"].metrics:
        m = s2["bt"].metrics
        lines.append(f"**结果**: Sharpe {m.get('sharpe_ratio', 0):.3f}, "
                     f"年化 {m.get('annual_return', 0):.2%}, "
                     f"最大回撤 {m.get('max_drawdown', 0):.2%}\n\n")
    if s2.get("factor_weights_at_end"):
        lines.append(f"**最终因子权重**: {json.dumps(jsonable(s2['factor_weights_at_end']), ensure_ascii=False)}\n\n")

    # s3
    lines.append("### s3: F-Score + Quality 价值合成\n")
    lines.append("**逻辑**：11 个 F-Score 家族因子等权合成：f_score, roa_q, accrual, grossprofitability, book_to_price, roe, roic 等。\n\n")
    lines.append("**方向**：accrual / debt_to_equity 反转（值小越好），其余正向。\n\n")
    lines.append("**目的**：补齐用户分析中'P0 缺口'——Piotroski F-Score + 质量因子合成。\n\n")
    s3 = results.get("s3", {})
    if "bt" in s3 and s3.get("bt") and s3["bt"].metrics:
        m = s3["bt"].metrics
        lines.append(f"**结果**: Sharpe {m.get('sharpe_ratio', 0):.3f}, "
                     f"年化 {m.get('annual_return', 0):.2%}, "
                     f"最大回撤 {m.get('max_drawdown', 0):.2%}\n\n")

    # s4
    lines.append("### s4: Low-Vol Defensive\n")
    lines.append("**逻辑**：低波 + 长期反转 + β 三因子合成，配合 regime 现金控仓。\n\n")
    lines.append("**因子**: residual_volatility, beta, reversal_1y, reversal_2y, momentum, mom_1y, reverse_1m\n\n")
    lines.append("**控仓**: bear 50% 现金, high_vol 40% 现金\n\n")
    s4 = results.get("s4", {})
    if "bt" in s4 and s4.get("bt") and s4["bt"].metrics:
        m = s4["bt"].metrics
        lines.append(f"**结果**: Sharpe {m.get('sharpe_ratio', 0):.3f}, "
                     f"年化 {m.get('annual_return', 0):.2%}, "
                     f"最大回撤 {m.get('max_drawdown', 0):.2%}\n\n")

    # s5
    s5 = results.get("s5", {})
    if s5.get("summary_rows"):
        lines.append("### s5: 单因子基线\n\n")
        lines.append("| 因子 | Sharpe | 年化收益 | 最大回撤 | 胜率 | 日 IC |\n")
        lines.append("|---|---:|---:|---:|---:|---:|\n")
        for r in s5["summary_rows"]:
            lines.append(
                f"| {r['factor']} | {r['sharpe']:.3f} | {r['annual_return']:.2%} | "
                f"{r['max_dd']:.2%} | {r['win_rate']:.1%} | {r['ic']:+.4f} |\n"
            )
        lines.append("\n")

    # 归因
    lines.append("## 三、Regime 归因\n\n")
    for sid, sname in [("s1", "Regime-Conditional"), ("s2", "Dynamic Weights"), ("s4", "Low-Vol Defensive")]:
        res = results.get(sid, {})
        bt = res.get("bt")
        if bt is None or bt.regime_exposure is None:
            continue
        lines.append(f"### {sname}\n\n")
        lines.append("| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |\n")
        lines.append("|---|---:|---:|---:|---:|\n")
        for reg, d in bt.regime_exposure.items():
            lines.append(
                f"| {reg} | {d['n_days']} | {d['avg_daily_bps']:+.2f} | "
                f"{d['win_rate']:.1%} | {d['gross_exposure']:.2f} | {d['contrib_pct']:.1%} |\n"
            )
        lines.append("\n")

    # 结论
    lines.append("## 四、关键结论\n\n")
    lines.append("1. **s1 Regime-Conditional**：用户分析的'方向①'在全 A 股 × 1432 因子上的直接落地。\n")
    lines.append("2. **s2 Dynamic Weight**：'方向②'——免费 IC 翻倍，跨市场最优因子的动态加权。\n")
    lines.append("3. **s3 F-Score + Quality**：'方向③'——补齐 Piotroski 缺口，零数据成本。\n")
    lines.append("4. **s4 Low-Vol Defensive**：第二梯队防御底仓，regime 控仓避免熊市大跌。\n")
    lines.append("5. **s5 单因子基线**：展示哪个因子最扛 2024-25 年 OOS，对照用。\n\n")

    lines.append("## 五、输出文件\n\n")
    lines.append("```\n")
    lines.append(f"strategies/reports/{run_id}/\n")
    lines.append("├── report.md           # 本文件\n")
    lines.append("├── result.json         # 结构化指标\n")
    lines.append("└── equity_curves.png   # 资金曲线对比图\n")
    lines.append("```\n\n")

    lines.append("## 六、复现\n\n")
    lines.append("```bash\n")
    lines.append(f"cd analysis_v2 && uv run python3 strategies/run_all.py "
                 f"--start {args.start} --end {args.end} "
                 f"--top-n {args.top_n} --hold-days {args.hold_days}\n")
    lines.append("```\n")
    return "".join(lines)


def plot_equity_curves(
    report_dir: Path,
    results: dict,
    summary_rows: list[dict],
    bench_pnl: pd.Series | None = None,
):
    """绘制 4 策略资金曲线 + 基准对比图。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    fig.suptitle("4 Strategies — Equity Curves vs Equal-Weight Benchmark", fontsize=14)

    # 基准
    if bench_pnl is not None:
        bcum = (1 + bench_pnl).cumprod()
        bcum = bcum / bcum.iloc[0]  # 归一化

    for i, (sid, sname) in enumerate([("s1", "Regime-Conditional ⭐"),
                                       ("s2", "Dynamic Weights ⭐"),
                                       ("s3", "F-Score + Quality"),
                                       ("s4", "Low-Vol Defensive")]):
        br = results.get(sid, {}).get("bt", None)
        ax = axes[i]
        if br is not None and br.pnl is not None and "net" in br.pnl.columns:
            cum = (1 + br.pnl["net"]).cumprod()
            cum = cum / cum.iloc[0]
            ax.plot(cum.index, cum.values, label=sname, linewidth=1.5)
        if bench_pnl is not None:
            ax.plot(bcum.index, bcum.values, label="Benchmark (EW)", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_title(sname)
        ax.set_ylabel("Cum Return (norm)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    png_path = report_dir / "equity_curves.png"
    plt.savefig(png_path, dpi=120)
    plt.close()
    return png_path
