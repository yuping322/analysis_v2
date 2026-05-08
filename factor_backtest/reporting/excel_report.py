"""
Excel 报告生成
导出绩效指标、净值序列、月度收益到 Excel
"""
from pathlib import Path
from typing import Dict, List
import pandas as pd
import numpy as np


class ExcelReporter:
    """生成 Excel 回测报告"""
    
    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate(
        self,
        results: Dict[str, Dict],
        metrics: Dict[str, Dict],
        filename: str = "report.xlsx",
    ) -> Path:
        """
        生成 Excel 报告
        
        Parameters
        ----------
        results : Dict[str, Dict]
            回测结果 {label: {equity, dates, daily_rets, ...}}
        metrics : Dict[str, Dict]
            绩效指标
        filename : str
            输出文件名
            
        Returns
        -------
        Path
            生成的 Excel 文件路径
        """
        output_path = self.output_dir / filename
        
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            # Sheet 1: 绩效指标汇总
            self._write_metrics_sheet(writer, metrics)
            
            # Sheet 2: 净值序列
            self._write_equity_sheet(writer, results)
            
            # Sheet 3: 月度收益
            self._write_monthly_returns_sheet(writer, results)
            
            # Sheet 4: 每日收益
            self._write_daily_returns_sheet(writer, results)
            
            # Sheet 5: 持仓统计
            self._write_holdings_sheet(writer, results)
        
        return output_path
    
    def _write_metrics_sheet(self, writer: pd.ExcelWriter, metrics: Dict[str, Dict]):
        """写入绩效指标表"""
        if not metrics:
            return
        
        # 构建 DataFrame
        data = []
        for label, m in metrics.items():
            row = {"策略": label}
            row.update(m)
            data.append(row)
        
        df = pd.DataFrame(data)
        
        # 调整列顺序
        priority_cols = [
            "策略", "total_return", "annual_return", "sharpe", "sortino",
            "calmar", "max_drawdown", "volatility", "win_rate", "profit_factor",
            "trades", "beta", "alpha", "info_ratio", "correlation",
            "benchmark_return", "excess_return",
        ]
        
        cols = [c for c in priority_cols if c in df.columns]
        cols += [c for c in df.columns if c not in priority_cols]
        df = df[cols]
        
        # 格式化列名
        rename_map = {
            "total_return": "总收益",
            "annual_return": "年化收益",
            "sharpe": "Sharpe",
            "sortino": "Sortino",
            "calmar": "Calmar",
            "max_drawdown": "最大回撤",
            "volatility": "波动率",
            "win_rate": "胜率",
            "profit_factor": "盈亏比",
            "trades": "交易次数",
            "avg_trade_return": "平均收益",
            "std_trade_return": "收益标准差",
            "avg_monthly_trades": "月均交易",
            "beta": "Beta",
            "alpha": "Alpha",
            "info_ratio": "信息比率",
            "correlation": "相关系数",
            "benchmark_return": "基准收益",
            "excess_return": "超额收益",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        
        df.to_excel(writer, sheet_name="绩效指标", index=False)
    
    def _write_equity_sheet(self, writer: pd.ExcelWriter, results: Dict[str, Dict]):
        """写入净值序列"""
        if not results:
            return
        
        # 找到最长的日期序列作为基准
        all_dates = None
        for result in results.values():
            if all_dates is None or len(result["dates"]) > len(all_dates):
                all_dates = result["dates"]
        
        df = pd.DataFrame(index=all_dates)
        
        for label, result in results.items():
            equity = result["equity"]
            dates = result["dates"]
            
            # 对齐日期
            temp = pd.Series(equity, index=dates)
            df[label] = temp.reindex(all_dates)
        
        df.index.name = "日期"
        df.to_excel(writer, sheet_name="净值序列")
    
    def _write_monthly_returns_sheet(self, writer: pd.ExcelWriter, results: Dict[str, Dict]):
        """写入月度收益"""
        if not results:
            return
        
        monthly_data = {}
        
        for label, result in results.items():
            daily_rets = result["daily_rets"]
            monthly = daily_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
            monthly_data[label] = monthly
        
        df = pd.DataFrame(monthly_data)
        df.index = [d.strftime("%Y-%m") for d in df.index]
        df.index.name = "月份"
        
        # 添加汇总行
        df.loc["平均"] = df.mean()
        df.loc["累计"] = (1 + df.iloc[:-2]).prod() - 1 if len(df) > 2 else 0
        
        df.to_excel(writer, sheet_name="月度收益")
    
    def _write_daily_returns_sheet(self, writer: pd.ExcelWriter, results: Dict[str, Dict]):
        """写入每日收益"""
        if not results:
            return
        
        daily_data = {}
        
        for label, result in results.items():
            daily_data[label] = result["daily_rets"]
        
        df = pd.DataFrame(daily_data)
        df.index = [d.strftime("%Y-%m-%d") for d in df.index]
        df.index.name = "日期"
        
        df.to_excel(writer, sheet_name="每日收益")
    
    def _write_holdings_sheet(self, writer: pd.ExcelWriter, results: Dict[str, Dict]):
        """写入持仓统计"""
        if not results:
            return
        
        holdings_data = []
        
        for label, result in results.items():
            holdings = result.get("daily_holdings", [])
            if holdings:
                holdings_data.append({
                    "策略": label,
                    "平均持仓": np.mean(holdings),
                    "最大持仓": np.max(holdings),
                    "最小持仓": np.min(holdings),
                    "中位数持仓": np.median(holdings),
                })
        
        if holdings_data:
            df = pd.DataFrame(holdings_data)
            df.to_excel(writer, sheet_name="持仓统计", index=False)
