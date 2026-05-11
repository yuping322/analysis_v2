"""
可视化对比脚本：当前方法 vs 滚动回测

生成对比图表：
1. 净值曲线对比
2. IC 序列对比
3. 换手率对比
4. 回撤对比

用法：
    cd autoresearch_ml_joinquant_factor_v2
    python3 v3/scripts/visualize_comparison.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis_v2.core.config import PROJECT_ROOT

_OUTPUT_V3 = PROJECT_ROOT / "output" / "v3"

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sns.set_style("whitegrid")


def load_baseline_data():
    """加载当前基线数据。"""
    # 尝试加载净值数据
    perf_path = _OUTPUT_V3 / "performance_20260424.csv"
    out_dir = _OUTPUT_V3 / "rolling_backtest"

    if not out_dir.exists():
        print(f"⚠️  滚动回测结果目录不存在：{out_dir}")
        return None

    # 找最新的净值文件
    perf_files = sorted(out_dir.glob("rolling_performance_*.csv"))
    if not perf_files:
        print("⚠️  未找到滚动回测净值文件")
        return None

    latest = perf_files[-1]
    print(f"✓ 加载滚动回测数据：{latest.name}")

    df = pd.read_csv(latest)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["method"] = "滚动回测（严格 OOS）"
    return df


load_rolling_data = load_baseline_data


def plot_cumulative_returns(baseline_df, rolling_df, output_path):
    """绘制累计收益曲线对比。"""
    fig, ax = plt.subplots(figsize=(12, 6))

    if baseline_df is not None:
        baseline_df["cumulative"] = (1 + baseline_df["net_return"]).cumprod()
        ax.plot(
            baseline_df["trade_date"],
            baseline_df["cumulative"],
            label="当前基线（有未来信息）",
            linewidth=2,
            alpha=0.8,
        )

    if rolling_df is not None:
        rolling_df["cumulative"] = (1 + rolling_df["net_return"]).cumprod()
        ax.plot(
            rolling_df["trade_date"],
            rolling_df["cumulative"],
            label="滚动回测（严格 OOS）",
            linewidth=2,
            alpha=0.8,
        )

    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("累计收益", fontsize=12)
    ax.set_title("累计收益曲线对比", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✓ 保存图表：{output_path}")
    plt.close()


def plot_turnover_comparison(baseline_df, rolling_df, output_path):
    """绘制换手率对比。"""
    fig, ax = plt.subplots(figsize=(12, 6))

    if baseline_df is not None:
        ax.plot(
            baseline_df["trade_date"],
            baseline_df["turnover"] * 100,
            label="当前基线",
            linewidth=1.5,
            alpha=0.7,
        )

    if rolling_df is not None:
        ax.plot(
            rolling_df["trade_date"],
            rolling_df["turnover"] * 100,
            label="滚动回测",
            linewidth=1.5,
            alpha=0.7,
        )

    # 添加均值线
    if baseline_df is not None:
        base_mean = baseline_df["turnover"].mean() * 100
        ax.axhline(
            base_mean,
            color="C0",
            linestyle="--",
            alpha=0.5,
            label=f"当前基线均值: {base_mean:.1f}%",
        )

    if rolling_df is not None:
        roll_mean = rolling_df["turnover"].mean() * 100
        ax.axhline(
            roll_mean,
            color="C1",
            linestyle="--",
            alpha=0.5,
            label=f"滚动回测均值: {roll_mean:.1f}%",
        )

    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("日换手率 (%)", fontsize=12)
    ax.set_title("换手率对比", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✓ 保存图表：{output_path}")
    plt.close()


def plot_drawdown_comparison(baseline_df, rolling_df, output_path):
    """绘制回撤对比。"""
    fig, ax = plt.subplots(figsize=(12, 6))

    def compute_drawdown(df):
        cumulative = (1 + df["net_return"]).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown

    if baseline_df is not None:
        dd = compute_drawdown(baseline_df)
        ax.fill_between(
            baseline_df["trade_date"], dd * 100, 0, alpha=0.3, label="当前基线"
        )
        ax.plot(baseline_df["trade_date"], dd * 100, linewidth=1.5, alpha=0.8)

    if rolling_df is not None:
        dd = compute_drawdown(rolling_df)
        ax.fill_between(
            rolling_df["trade_date"], dd * 100, 0, alpha=0.3, label="滚动回测"
        )
        ax.plot(rolling_df["trade_date"], dd * 100, linewidth=1.5, alpha=0.8)

    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("回撤 (%)", fontsize=12)
    ax.set_title("回撤对比", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✓ 保存图表：{output_path}")
    plt.close()


def plot_metrics_comparison(baseline_df, rolling_df, output_path):
    """绘制关键指标对比柱状图。"""

    def compute_metrics(df):
        cumulative = (1 + df["net_return"]).cumprod()
        total_return = cumulative.iloc[-1] - 1
        n_days = len(df)
        annual_return = (1 + total_return) ** (252 / n_days) - 1

        sharpe = df["net_return"].mean() / df["net_return"].std() * (252**0.5)

        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_dd = drawdown.min()

        avg_turnover = df["turnover"].mean()

        return {
            "年化收益 (%)": annual_return * 100,
            "Sharpe": sharpe,
            "最大回撤 (%)": max_dd * 100,
            "日均换手 (%)": avg_turnover * 100,
        }

    metrics = {}
    if baseline_df is not None:
        metrics["当前基线"] = compute_metrics(baseline_df)
    if rolling_df is not None:
        metrics["滚动回测"] = compute_metrics(rolling_df)

    if not metrics:
        print("⚠️  无可用数据")
        return

    df_metrics = pd.DataFrame(metrics).T

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, col in enumerate(df_metrics.columns):
        ax = axes[i]
        df_metrics[col].plot(kind="bar", ax=ax, color=["#FF6B6B", "#4ECDC4"])
        ax.set_title(col, fontsize=12, fontweight="bold")
        ax.set_ylabel(col, fontsize=11)
        ax.set_xlabel("")
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", rotation=0)

        # 添加数值标签
        for j, v in enumerate(df_metrics[col]):
            ax.text(j, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✓ 保存图表：{output_path}")
    plt.close()


def main():
    print("\n正在生成对比图表...\n")

    # 加载数据
    baseline_df = load_baseline_data()
    rolling_df = load_rolling_data()

    if baseline_df is None and rolling_df is None:
        print("\n⚠️  无可用数据，请先运行回测")
        print("   1. 滚动回测：python3 v3/pipelines/rolling_backtest.py")
        print("   2. 当前基线：需要 data_cache/temp/v3/performance_20260424.csv\n")

    out_dir = _OUTPUT_V3 / "comparison_charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 生成图表
    print("\n生成图表...")

    plot_cumulative_returns(
        baseline_df, rolling_df, out_dir / "1_cumulative_returns.png"
    )

    plot_turnover_comparison(
        baseline_df, rolling_df, out_dir / "2_turnover_comparison.png"
    )

    plot_drawdown_comparison(
        baseline_df, rolling_df, out_dir / "3_drawdown_comparison.png"
    )

    plot_metrics_comparison(
        baseline_df, rolling_df, out_dir / "4_metrics_comparison.png"
    )

    print(f"\n{'=' * 60}")
    print("✅ 图表生成完成！")
    print(f"{'=' * 60}")
    print(f"\n输出目录：{out_dir}")
    print("  1. 累计收益曲线：1_cumulative_returns.png")
    print("  2. 换手率对比：2_turnover_comparison.png")
    print("  3. 回撤对比：3_drawdown_comparison.png")
    print("  4. 关键指标对比：4_metrics_comparison.png\n")


if __name__ == "__main__":
    main()
