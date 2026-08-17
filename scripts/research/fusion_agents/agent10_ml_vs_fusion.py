"""统一对比：ML产品策略 vs Fusion融合策略
- ML 数据: 2018-01 → 2025-12 (来自 production_eval_report.md)
- Fusion 数据: 2024-01 → 2026-06 (来自 fusion_agents 各report.md)
- 两者周期不同, 直接数值比较仅供参考, 附周期说明
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis_v2.core.cli_output import done, header, print_table

OUTPUT_DIR = Path("data_cache/temp/research") / "ml_vs_fusion"


def main():
    header("ML 产品策略 vs Fusion 融合策略 — 参考对比 (周期不同, 仅供参考)")

    rows = [
        # ── ML 产品策略 (2018-2025) ──
        {
            "Group": "ML",
            "Strategy": "P6_第二工资V1 (4稳定因子)",
            "AnnRet": "+28.21%",
            "Sharpe": 1.302,
            "MDD": "-38.57%",
            "Calmar": 0.73,
            "Period": "2018→2025",
            "Source": "production_eval",
        },
        {
            "Group": "ML",
            "Strategy": "P1_集中V1 (6短波等权)",
            "AnnRet": "+19.44%",
            "Sharpe": 0.847,
            "MDD": "-45.79%",
            "Calmar": 0.42,
            "Period": "2018→2025",
            "Source": "production_eval",
        },
        {
            "Group": "ML",
            "Strategy": "P4_最佳V5 (24因子混合)",
            "AnnRet": "+17.08%",
            "Sharpe": 0.811,
            "MDD": "-44.01%",
            "Calmar": 0.39,
            "Period": "2018→2025",
            "Source": "production_eval",
        },
        {
            "Group": "ML",
            "Strategy": "市场基准 (等权)",
            "AnnRet": "+7.54%",
            "Sharpe": 0.318,
            "MDD": "-41.17%",
            "Calmar": "-",
            "Period": "2018→2025",
            "Source": "production_eval",
        },
        # ── Fusion 融合策略 (2024-2026) ──
        {
            "Group": "Fusion",
            "Strategy": "AGENT05_Kalman双轨",
            "AnnRet": "+38.54%",
            "Sharpe": 1.470,
            "MDD": "-24.65%",
            "Calmar": 1.56,
            "Period": "2024→2026",
            "Source": "agent05_report",
        },
        {
            "Group": "Fusion",
            "Strategy": "AGENT03_风险平价",
            "AnnRet": "+49.29%",
            "Sharpe": 4.633,
            "MDD": "-1.86%",
            "Calmar": 26.49,
            "Period": "2024→2026",
            "Source": "agent03_report",
        },
        {
            "Group": "Fusion",
            "Strategy": "AGENT08_最小方差",
            "AnnRet": "+29.69%",
            "Sharpe": 1.107,
            "MDD": "-20.21%",
            "Calmar": 1.47,
            "Period": "2024→2026",
            "Source": "agent08_report",
        },
        {
            "Group": "Fusion",
            "Strategy": "AGENT02_IC-IR滚动加权",
            "AnnRet": "+16.99%",
            "Sharpe": 0.752,
            "MDD": "-18.95%",
            "Calmar": 0.90,
            "Period": "2024→2026",
            "Source": "agent02_report",
        },
        {
            "Group": "Fusion",
            "Strategy": "Baseline等权(对照)",
            "AnnRet": "+19.10%",
            "Sharpe": 0.708,
            "MDD": "-31.31%",
            "Calmar": 0.61,
            "Period": "2024→2026",
            "Source": "agent05_report",
        },
    ]

    df = pd.DataFrame(rows)
    df["Calmar"] = df["Calmar"].apply(
        lambda x: f"{x:.2f}" if isinstance(x, (int, float)) else str(x)
    )
    df["Sharpe"] = df["Sharpe"].apply(
        lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else str(x)
    )

    print_table(df)

    done("\n📌 重要提醒:")
    done("  - ML 和 Fusion 回测周期不同 (2018-2025 vs 2024-2026), 直接数值比较不严谨")
    done("  - 2024-2026年A股走势偏强, 数据较窄(~2.5年), 可能导致Sharpe偏高")
    done("  - 2018-2025年包含完整牛熊周期, ML策略的稳定性验证更充分")
    done("  - Fusion 策略的优势: 使用了Kalman/风险平价等工程方法, 对因子相关性有建模")
    done("  - 最佳融合路径: Fusion的工程方法 + ML的专业因子(P6的prod_*系列)")
    done(f"\n报告保存: {OUTPUT_DIR / 'reference_comparison.md'}")

    # Save
    md = df.to_markdown(index=False)
    (OUTPUT_DIR / "reference_comparison.md").write_text(
        f"# ML vs Fusion 参考对比\n周期差异说明\n\n{md}"
    )


if __name__ == "__main__":
    main()
