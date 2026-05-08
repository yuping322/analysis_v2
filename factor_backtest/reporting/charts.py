"""
PNG 图表生成
"""
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class ChartReporter:
    """生成回测结果图表"""
    
    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_equity_curves(
        self,
        results: Dict[str, Dict],
        title: str = "Strategy Comparison",
        filename: str = "equity_curves.png",
    ) -> Path:
        """
        绘制多策略净值曲线对比
        
        Parameters
        ----------
        results : Dict[str, Dict]
            {label: {"equity": np.array, "dates": pd.DatetimeIndex}}
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for (label, result), color in zip(results.items(), colors):
            equity = result["equity"]
            dates = result["dates"]
            # 归一化到1
            normalized = equity / equity[0]
            ax.plot(dates, normalized, label=label, color=color, linewidth=1.5)
        
        ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Date")
        ax.set_ylabel("Portfolio Value (Normalized)")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
    
    def plot_cumulative_returns(
        self,
        results: Dict[str, Dict],
        title: str = "Cumulative Return",
        filename: str = "cumulative_returns.png",
    ) -> Path:
        """绘制累计收益曲线"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for (label, result), color in zip(results.items(), colors):
            equity = result["equity"]
            dates = result["dates"]
            cumret = (equity / equity[0] - 1) * 100
            ax.plot(dates, cumret, label=label, color=color, linewidth=1.5)
        
        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return (%)")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
    
    def plot_drawdown(
        self,
        result: Dict,
        label: str = "Strategy",
        filename: str = "drawdown.png",
    ) -> Path:
        """绘制回撤曲线"""
        equity = result["equity"]
        dates = result["dates"]
        
        cummax = np.maximum.accumulate(equity)
        dd = (equity / cummax - 1) * 100
        
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.fill_between(dates, dd, 0, color="red", alpha=0.3)
        ax.plot(dates, dd, color="red", linewidth=1)
        ax.set_title(f"Drawdown - {label}", fontsize=14)
        ax.set_xlabel("Date")
        ax.set_ylabel("Drawdown (%)")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
    
    def plot_holdings(
        self,
        results: Dict[str, Dict],
        filename: str = "holdings.png",
    ) -> Path:
        """绘制持仓数量变化"""
        fig, ax = plt.subplots(figsize=(12, 5))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for (label, result), color in zip(results.items(), colors):
            dates = result["dates"]
            holdings = result.get("daily_holdings", [])
            if holdings:
                ax.plot(dates, holdings, label=label, color=color, linewidth=1.2, alpha=0.7)
        
        ax.set_title("Daily Holdings Count", fontsize=14)
        ax.set_xlabel("Date")
        ax.set_ylabel("# Stocks Held")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
    
    def plot_monthly_returns(
        self,
        daily_rets: pd.Series,
        label: str = "Strategy",
        filename: str = "monthly_returns.png",
    ) -> Path:
        """绘制月度收益柱状图"""
        monthly = daily_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100
        
        fig, ax = plt.subplots(figsize=(14, 5))
        colors = ["green" if v >= 0 else "red" for v in monthly.values]
        ax.bar(range(len(monthly)), monthly.values, color=colors, alpha=0.7)
        
        ax.set_title(f"Monthly Return - {label} (%)", fontsize=14)
        ax.set_xlabel("Month")
        ax.set_ylabel("Return (%)")
        ax.set_xticks(range(len(monthly)))
        ax.set_xticklabels(
            [d.strftime("%Y-%m") for d in monthly.index],
            rotation=45,
            ha="right",
        )
        ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
        ax.grid(True, alpha=0.3, axis="y")
        
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
    
    def plot_monthly_distribution(
        self,
        results: Dict[str, pd.Series],
        filename: str = "monthly_distribution.png",
    ) -> Path:
        """绘制月度收益分布直方图"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for (label, daily_rets), color in zip(results.items(), colors):
            monthly = daily_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100
            ax.hist(monthly.values, bins=8, alpha=0.4, label=label, color=color, edgecolor="black")
        
        ax.set_title("Monthly Return Distribution", fontsize=14)
        ax.set_xlabel("Monthly Return (%)")
        ax.set_ylabel("Frequency")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")
        
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
    
    def plot_metrics_comparison(
        self,
        metrics: Dict[str, Dict],
        filename: str = "metrics_comparison.png",
    ) -> Path:
        """绘制指标对比雷达图/条形图"""
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()
        
        metric_names = [
            ("annual_return", "Annual Return", lambda x: f"{x:.1%}"),
            ("sharpe", "Sharpe Ratio", lambda x: f"{x:.2f}"),
            ("max_drawdown", "Max Drawdown", lambda x: f"{x:.1%}"),
            ("win_rate", "Win Rate", lambda x: f"{x:.1%}"),
            ("volatility", "Volatility", lambda x: f"{x:.1%}"),
            ("calmar", "Calmar Ratio", lambda x: f"{x:.2f}"),
        ]
        
        labels = list(metrics.keys())
        colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
        
        for idx, (key, title, fmt) in enumerate(metric_names):
            ax = axes[idx]
            values = [metrics[label].get(key, 0) for label in labels]
            bars = ax.bar(labels, values, color=colors[:len(labels)], alpha=0.7, edgecolor="black")
            ax.set_title(title, fontsize=12)
            ax.grid(True, alpha=0.3, axis="y")
            
            # 添加数值标签
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    fmt(val),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
    
    def generate_full_report(
        self,
        results: Dict[str, Dict],
        metrics: Dict[str, Dict],
        prefix: str = "",
    ) -> List[Path]:
        """
        生成完整图表报告
        
        Returns
        -------
        List[Path]
            生成的所有图表路径
        """
        paths = []
        
        # 1. 净值曲线
        paths.append(self.plot_equity_curves(
            results,
            title="Portfolio Value Comparison",
            filename=f"{prefix}equity_curves.png" if prefix else "equity_curves.png",
        ))
        
        # 2. 累计收益
        paths.append(self.plot_cumulative_returns(
            results,
            title="Cumulative Return Comparison",
            filename=f"{prefix}cumulative_returns.png" if prefix else "cumulative_returns.png",
        ))
        
        # 3. 持仓数量
        paths.append(self.plot_holdings(
            results,
            filename=f"{prefix}holdings.png" if prefix else "holdings.png",
        ))
        
        # 4. 月度收益分布
        daily_rets_dict = {label: r["daily_rets"] for label, r in results.items()}
        paths.append(self.plot_monthly_distribution(
            daily_rets_dict,
            filename=f"{prefix}monthly_distribution.png" if prefix else "monthly_distribution.png",
        ))
        
        # 5. 指标对比
        paths.append(self.plot_metrics_comparison(
            metrics,
            filename=f"{prefix}metrics_comparison.png" if prefix else "metrics_comparison.png",
        ))
        
        # 6. 每个策略的回撤图
        for label, result in results.items():
            safe_label = label.replace(" ", "_").replace("/", "_")
            paths.append(self.plot_drawdown(
                result,
                label=label,
                filename=f"{prefix}drawdown_{safe_label}.png" if prefix else f"drawdown_{safe_label}.png",
            ))
            
            # 月度收益图
            paths.append(self.plot_monthly_returns(
                result["daily_rets"],
                label=label,
                filename=f"{prefix}monthly_{safe_label}.png" if prefix else f"monthly_{safe_label}.png",
            ))
        
        return paths
