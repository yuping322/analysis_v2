"""
高层 API：通用选股因子回测框架
整合所有模块，提供简洁的接口
"""
from pathlib import Path
from typing import Dict, List, Optional, Union
import pandas as pd
import numpy as np
import logging

from .engine.backtest_core import BacktestEngine
from .engine.signal_loader import SignalLoader, SignalLoaderWithFilter
from .engine.portfolio import EqualWeightAllocator
from .metrics.performance import PerformanceMetrics
from .reporting.charts import ChartReporter
from .reporting.html_report import HTMLReporter
from .reporting.excel_report import ExcelReporter

logger = logging.getLogger(__name__)


class BacktestFramework:
    """
    通用选股因子回测框架
    
    使用示例
    --------
    >>> framework = BacktestFramework(
    ...     signal_dir="./signals",
    ...     close_prices=close_df,
    ...     holding_days=5,
    ... )
    >>> results = framework.run()
    >>> framework.generate_reports("./outputs")
    """
    
    def __init__(
        self,
        signal_dir: str,
        close_prices: pd.DataFrame,
        holding_days: int = 5,
        entry_offset: int = 0,
        initial_capital: float = 1_000_000,
        commission_rate: float = 0.0003,
        stamp_tax_rate: float = 0.001,
        min_cash_per_trade: float = 1000,
        symbol_col: str = "股票代码",
        filter_col: Optional[str] = None,
        filter_min: Optional[float] = None,
        filter_top_pct: Optional[float] = None,
    ):
        """
        Parameters
        ----------
        signal_dir : str
            信号 CSV 文件目录
        close_prices : pd.DataFrame
            收盘价矩阵，index=日期, columns=股票代码
        holding_days : int
            持仓天数
        entry_offset : int
            信号日后偏移几天买入
        initial_capital : float
            初始资金
        commission_rate : float
            佣金率
        stamp_tax_rate : float
            印花税率
        min_cash_per_trade : float
            最小交易金额
        symbol_col : str
            CSV 中股票代码列名
        filter_col : str, optional
            过滤列名
        filter_min : float, optional
            过滤最小值
        filter_top_pct : float, optional
            取前 N%（如 0.3 表示 Top 30%）
        """
        self.signal_dir = signal_dir
        self.close = close_prices
        self.holding_days = holding_days
        self.entry_offset = entry_offset
        
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.min_cash_per_trade = min_cash_per_trade
        
        self.symbol_col = symbol_col
        self.filter_col = filter_col
        self.filter_min = filter_min
        self.filter_top_pct = filter_top_pct
        
        self.results = {}
        self.metrics = {}
        
    def run(self) -> Dict[str, Dict]:
        """
        运行回测
        
        Returns
        -------
        Dict[str, Dict]
            回测结果
        """
        logger.info("=" * 60)
        logger.info("  开始回测")
        logger.info("=" * 60)
        
        # 1. 加载信号
        logger.info(f"加载信号: {self.signal_dir}")
        if self.filter_col:
            loader = SignalLoaderWithFilter(
                signal_dir=self.signal_dir,
                symbol_col=self.symbol_col,
                filter_col=self.filter_col,
                filter_min=self.filter_min,
                filter_top_pct=self.filter_top_pct,
            )
        else:
            loader = SignalLoader(
                signal_dir=self.signal_dir,
                symbol_col=self.symbol_col,
            )
        
        signals = loader.load()
        
        if not signals:
            logger.warning("未加载到任何信号，回测结束")
            return {}
        
        logger.info(f"加载完成: {len(signals)} 个交易日")
        
        # 2. 创建资金分配器
        allocator = EqualWeightAllocator(
            initial_capital=self.initial_capital,
            commission_rate=self.commission_rate,
            stamp_tax_rate=self.stamp_tax_rate,
            min_cash_per_trade=self.min_cash_per_trade,
        )
        
        # 3. 创建回测引擎并运行
        engine = BacktestEngine(close_prices=self.close, allocator=allocator)
        
        logger.info(f"参数: 持仓={self.holding_days}天, 偏移={self.entry_offset}天")
        result = engine.run(
            signals=signals,
            holding_days=self.holding_days,
            entry_offset=self.entry_offset,
        )
        
        # 4. 计算绩效指标
        perf = PerformanceMetrics()
        metrics = perf.calculate(
            equity=result["equity"],
            daily_rets=result["daily_rets"],
            batch_returns=result["batch_returns"],
        )
        
        # 计算基准指标
        market_rets = self.close.pct_change(fill_method=None).mean(axis=1).fillna(0)
        benchmark_metrics = perf.calculate_benchmark(result["daily_rets"], market_rets)
        metrics.update(benchmark_metrics)
        
        # 5. 保存结果
        label = f"H{self.holding_days}_O{self.entry_offset}"
        self.results[label] = result
        self.metrics[label] = metrics
        
        # 打印摘要
        logger.info(f"回测完成: {label}")
        logger.info(f"  总收益: {metrics['total_return']:+.2%}")
        logger.info(f"  年化收益: {metrics['annual_return']:+.2%}")
        logger.info(f"  Sharpe: {metrics['sharpe']:.2f}")
        logger.info(f"  最大回撤: {metrics['max_drawdown']:+.2%}")
        logger.info(f"  胜率: {metrics['win_rate']:.1%}")
        logger.info(f"  交易次数: {metrics['trades']}")
        
        return self.results
    
    def run_grid(
        self,
        holding_days_list: List[int] = [3, 5, 10, 20],
        entry_offsets: List[int] = [0, 1],
    ) -> Dict[str, Dict]:
        """
        网格搜索：测试多组参数
        
        Parameters
        ----------
        holding_days_list : List[int]
            持仓天数列表
        entry_offsets : List[int]
            入场偏移列表
            
        Returns
        -------
        Dict[str, Dict]
            所有参数组合的结果
        """
        logger.info("=" * 60)
        logger.info("  开始网格搜索")
        logger.info("=" * 60)
        
        # 加载信号（只加载一次）
        if self.filter_col:
            loader = SignalLoaderWithFilter(
                signal_dir=self.signal_dir,
                symbol_col=self.symbol_col,
                filter_col=self.filter_col,
                filter_min=self.filter_min,
                filter_top_pct=self.filter_top_pct,
            )
        else:
            loader = SignalLoader(
                signal_dir=self.signal_dir,
                symbol_col=self.symbol_col,
            )
        
        signals = loader.load()
        
        if not signals:
            logger.warning("未加载到任何信号")
            return {}
        
        allocator = EqualWeightAllocator(
            initial_capital=self.initial_capital,
            commission_rate=self.commission_rate,
            stamp_tax_rate=self.stamp_tax_rate,
            min_cash_per_trade=self.min_cash_per_trade,
        )
        
        engine = BacktestEngine(close_prices=self.close, allocator=allocator)
        perf = PerformanceMetrics()
        market_rets = self.close.pct_change(fill_method=None).mean(axis=1).fillna(0)
        
        total = len(holding_days_list) * len(entry_offsets)
        count = 0
        
        for hold in holding_days_list:
            for offset in entry_offsets:
                count += 1
                logger.info(f"[{count}/{total}] hold={hold}, offset={offset}")
                
                result = engine.run(
                    signals=signals,
                    holding_days=hold,
                    entry_offset=offset,
                )
                
                metrics = perf.calculate(
                    equity=result["equity"],
                    daily_rets=result["daily_rets"],
                    batch_returns=result["batch_returns"],
                )
                
                benchmark_metrics = perf.calculate_benchmark(
                    result["daily_rets"], market_rets
                )
                metrics.update(benchmark_metrics)
                
                label = f"H{hold}_O{offset}"
                self.results[label] = result
                self.metrics[label] = metrics
        
        logger.info(f"网格搜索完成: {len(self.results)} 组参数")
        return self.results
    
    def generate_reports(
        self,
        output_dir: str = "./outputs",
        prefix: str = "",
    ) -> Dict[str, Path]:
        """
        生成完整报告（PNG + HTML + Excel）
        
        Parameters
        ----------
        output_dir : str
            输出目录
        prefix : str
            文件名前缀
            
        Returns
        -------
        Dict[str, Path]
            生成的文件路径
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        if not self.results:
            logger.warning("没有回测结果，无法生成报告")
            return {}
        
        generated = {}
        
        # 1. PNG 图表
        logger.info("生成 PNG 图表...")
        chart_reporter = ChartReporter(output_dir=output_dir)
        chart_paths = chart_reporter.generate_full_report(
            results=self.results,
            metrics=self.metrics,
            prefix=prefix,
        )
        for path in chart_paths:
            generated[f"chart_{path.stem}"] = path
        
        # 2. HTML 报告
        logger.info("生成 HTML 报告...")
        html_reporter = HTMLReporter(output_dir=output_dir)
        html_path = html_reporter.generate(
            metrics=self.metrics,
            image_paths=chart_paths,
            title="选股因子回测报告",
            filename=f"{prefix}report.html" if prefix else "report.html",
        )
        generated["html_report"] = html_path
        
        # 3. Excel 报告
        logger.info("生成 Excel 报告...")
        excel_reporter = ExcelReporter(output_dir=output_dir)
        excel_path = excel_reporter.generate(
            results=self.results,
            metrics=self.metrics,
            filename=f"{prefix}report.xlsx" if prefix else "report.xlsx",
        )
        generated["excel_report"] = excel_path
        
        logger.info(f"报告生成完成，保存到: {output_dir}")
        return generated
    
    def get_metrics_table(self) -> pd.DataFrame:
        """
        获取绩效指标表格
        
        Returns
        -------
        pd.DataFrame
            指标对比表
        """
        if not self.metrics:
            return pd.DataFrame()
        
        data = []
        for label, m in self.metrics.items():
            row = {"策略": label}
            row.update(m)
            data.append(row)
        
        return pd.DataFrame(data)
    
    def print_summary(self):
        """打印回测摘要"""
        if not self.metrics:
            print("无回测结果")
            return
        
        print("\n" + "=" * 80)
        print(f"{'策略':<15} {'总收益':<10} {'年化':<10} {'Sharpe':<8} {'回撤':<10} {'胜率':<8} {'交易':<6}")
        print("-" * 80)
        
        for label, m in self.metrics.items():
            print(
                f"{label:<15} "
                f"{m.get('total_return', 0):+9.2%} "
                f"{m.get('annual_return', 0):+9.2%} "
                f"{m.get('sharpe', 0):7.2f} "
                f"{m.get('max_drawdown', 0):9.2%} "
                f"{m.get('win_rate', 0):7.1%} "
                f"{m.get('trades', 0):5d}"
            )
        
        print("=" * 80)
