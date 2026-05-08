"""
绩效指标计算
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional


class PerformanceMetrics:
    """计算策略绩效指标"""
    
    @staticmethod
    def calculate(equity: np.ndarray, daily_rets: pd.Series, batch_returns: np.ndarray) -> Dict:
        """
        计算完整绩效指标
        
        Parameters
        ----------
        equity : np.ndarray
            每日净值序列
        daily_rets : pd.Series
            每日收益率
        batch_returns : np.ndarray
            每批交易的平均收益
            
        Returns
        -------
        Dict
            各项指标
        """
        n_days = max(len(daily_rets), 1)
        total_return = (equity[-1] / equity[0]) - 1
        
        # 年化收益
        if total_return > -1:
            annual_return = (1 + total_return) ** (252 / n_days) - 1
        else:
            annual_return = -1.0
        
        # Sharpe
        if daily_rets.std() > 0:
            sharpe = float(np.sqrt(252) * daily_rets.mean() / daily_rets.std())
        else:
            sharpe = 0.0
        
        # Sortino（只惩罚下行波动）
        downside = daily_rets[daily_rets < 0]
        if len(downside) > 0 and downside.std() > 0:
            sortino = float(np.sqrt(252) * daily_rets.mean() / downside.std())
        else:
            sortino = 0.0
        
        # 最大回撤
        cummax = np.maximum.accumulate(equity)
        dd = equity / cummax - 1
        max_dd = float(dd.min())
        
        # Calmar
        if abs(max_dd) > 1e-6:
            calmar = annual_return / abs(max_dd)
        else:
            calmar = np.inf if annual_return > 0 else 0.0
        
        # 胜率
        win_rate = float((batch_returns > 0).mean()) if len(batch_returns) > 0 else 0.0
        
        # 盈亏比
        wins = batch_returns[batch_returns > 0]
        losses = batch_returns[batch_returns < 0]
        profit_factor = (
            float(wins.sum() / abs(losses.sum())) 
            if len(losses) > 0 and losses.sum() != 0 
            else np.inf if len(wins) > 0 else 0.0
        )
        
        # 波动率
        volatility = float(daily_rets.std() * np.sqrt(252))
        
        # 月均交易次数
        avg_monthly_trades = len(batch_returns) / max(n_days / 21, 1)
        
        return {
            "total_return": float(total_return),
            "annual_return": float(annual_return),
            "sharpe": sharpe,
            "sortino": sortino,
            "calmar": calmar,
            "max_drawdown": max_dd,
            "volatility": volatility,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "trades": len(batch_returns),
            "avg_monthly_trades": float(avg_monthly_trades),
            "avg_trade_return": float(batch_returns.mean()),
            "std_trade_return": float(batch_returns.std()),
        }
    
    @staticmethod
    def calculate_benchmark(
        strategy_rets: pd.Series,
        benchmark_rets: pd.Series,
    ) -> Dict:
        """
        计算相对基准指标
        
        Parameters
        ----------
        strategy_rets : pd.Series
            策略每日收益
        benchmark_rets : pd.Series
            基准每日收益
            
        Returns
        -------
        Dict
            Beta, Alpha, 信息比率等
        """
        common = strategy_rets.index.intersection(benchmark_rets.index)
        sr = strategy_rets[common]
        br = benchmark_rets[common]
        
        if len(common) < 2:
            return {
                "beta": 0.0,
                "alpha": 0.0,
                "info_ratio": 0.0,
                "correlation": 0.0,
                "benchmark_return": 0.0,
                "excess_return": 0.0,
            }
        
        # Beta / Alpha
        cov = np.cov(sr, br, ddof=0)[0, 1]
        var = np.var(br, ddof=0)
        beta = cov / var if var > 0 else 0.0
        alpha = sr.mean() - beta * br.mean()
        
        # 信息比率
        excess = sr - br
        excess_std = excess.std()
        info_ratio = (excess.mean() * np.sqrt(252)) / excess_std if excess_std > 0 else 0.0
        
        # 相关系数
        correlation = float(sr.corr(br))
        
        # 基准收益
        benchmark_return = float((1 + br).prod() - 1)
        
        # 超额收益（年化）
        excess_return = float(excess.mean() * 252)
        
        return {
            "beta": float(beta),
            "alpha": float(alpha * 252),  # 年化 Alpha
            "info_ratio": float(info_ratio),
            "correlation": correlation,
            "benchmark_return": benchmark_return,
            "excess_return": excess_return,
        }
    
    @staticmethod
    def monthly_returns(daily_rets: pd.Series) -> pd.Series:
        """计算月度收益"""
        return daily_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    
    @staticmethod
    def annual_returns(daily_rets: pd.Series) -> pd.Series:
        """计算年度收益"""
        return daily_rets.resample("YE").apply(lambda x: (1 + x).prod() - 1)
