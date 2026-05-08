"""
核心回测引擎
逐日跟踪持仓市值，支持信号偏移和自定义持仓周期
"""
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from .portfolio import Portfolio, EqualWeightAllocator, Position


class BacktestEngine:
    """
    通用选股因子回测引擎
    
    支持：
    - 等权买入信号股
    - 自定义持仓天数
    - 信号日偏移（entry_offset）
    - 佣金 + 印花税
    """
    
    def __init__(
        self,
        close_prices: pd.DataFrame,
        allocator: Optional[EqualWeightAllocator] = None,
    ):
        """
        Parameters
        ----------
        close_prices : pd.DataFrame
            收盘价矩阵，index=日期, columns=股票代码
        allocator : EqualWeightAllocator
            资金分配器，默认等权
        """
        self.close = close_prices
        self.dates = close_prices.index
        self.stocks = close_prices.columns
        self.allocator = allocator or EqualWeightAllocator()
    
    def run(
        self,
        signals: Dict[str, List[str]],
        holding_days: int = 5,
        entry_offset: int = 0,
    ) -> Dict:
        """
        运行回测
        
        Parameters
        ----------
        signals : Dict[str, List[str]]
            {date_str: [symbol1, symbol2, ...]}
        holding_days : int
            持仓天数
        entry_offset : int
            信号日后偏移几天买入（0=信号日买入）
            
        Returns
        -------
        Dict
            回测结果
        """
        portfolio = Portfolio(cash=self.allocator.initial_capital)
        signal_items = sorted(signals.items())
        
        equity = []
        daily_holdings = []
        daily_cash = []
        all_batch_returns = []
        avg_stocks_list = []
        
        for dt in self.dates:
            # 1. 卖出到期的持仓
            matured = [p for p in portfolio.positions if p.exit_date <= dt]
            for p in matured:
                try:
                    exit_price = self.close.loc[dt, p.stock]
                    if isinstance(exit_price, pd.Series):
                        exit_price = float(exit_price.iloc[0])
                    if pd.notna(exit_price) and exit_price > 0:
                        portfolio.cash += self.allocator.calculate_sell_proceeds(
                            p.shares, float(exit_price)
                        )
                except (KeyError, IndexError):
                    pass
            
            portfolio.positions = [p for p in portfolio.positions if p.exit_date > dt]
            
            # 2. 买入当日信号
            entries_today = []
            for date_str, stock_codes in signal_items:
                entry_dt = pd.Timestamp(date_str)
                
                # 信号日对齐到交易日
                if entry_dt not in self.dates:
                    future = self.dates[self.dates >= entry_dt]
                    if len(future) == 0:
                        continue
                    entry_dt = future[0]
                
                # 应用偏移
                if entry_offset > 0:
                    entry_idx = self.dates.get_loc(entry_dt) + entry_offset
                    entry_idx = min(entry_idx, len(self.dates) - 1)
                    entry_dt = self.dates[entry_idx]
                
                if entry_dt == dt:
                    avail = [s for s in stock_codes if s in self.stocks]
                    if avail:
                        entries_today.append(avail)
            
            # 合并当日所有信号并去重
            if entries_today:
                all_avail = []
                for avail in entries_today:
                    all_avail.extend(avail)
                all_avail = list(dict.fromkeys(all_avail))
                
                # 获取当日价格
                try:
                    prices = self.close.loc[dt, all_avail]
                except KeyError:
                    prices = pd.Series()
                
                valid = prices.notna() & (prices > 0)
                valid_stocks = [s for s, v in zip(all_avail, valid) if v]
                
                if valid_stocks and portfolio.cash >= self.allocator.min_cash_per_trade:
                    n = len(valid_stocks)
                    avg_stocks_list.append(n)
                    
                    # 计算退出日期
                    idx = self.dates.get_loc(dt)
                    exit_idx = min(idx + holding_days, len(self.dates) - 1)
                    exit_dt = self.dates[exit_idx]
                    
                    # 等权分配买入
                    new_positions = self.allocator.allocate(
                        portfolio=portfolio,
                        stocks=valid_stocks,
                        prices=prices,
                        entry_date=dt,
                        exit_date=exit_dt,
                    )
                    portfolio.positions.extend(new_positions)
                    
                    # 记录这批预期收益（用于统计）
                    if len(valid_stocks) > 0:
                        entry_prices = prices[valid_stocks]
                        exit_prices = self.close.loc[exit_dt, valid_stocks]
                        rets = (exit_prices / entry_prices - 1).dropna()
                        if len(rets) > 0:
                            all_batch_returns.append(float(rets.mean()))
            
            # 3. 计算当日持仓市值
            position_val = 0.0
            for p in portfolio.positions:
                try:
                    price = self.close.loc[dt, p.stock]
                    if isinstance(price, pd.Series):
                        price = float(price.iloc[0]) if len(price) > 0 else np.nan
                    if pd.notna(price) and price > 0:
                        position_val += float(p.shares * price)
                except (KeyError, IndexError):
                    pass
            
            total_value = portfolio.cash + position_val
            equity.append(total_value)
            daily_holdings.append(len(portfolio.positions))
            daily_cash.append(portfolio.cash)
        
        # 构建结果
        equity = np.array(equity, dtype=float)
        equity = np.maximum(equity, 1e-6)  # 避免除零
        
        daily_rets = pd.Series(
            np.diff(equity) / equity[:-1],
            index=self.dates[1:]
        )
        
        return {
            "equity": equity,
            "dates": self.dates,
            "daily_rets": daily_rets,
            "daily_holdings": daily_holdings,
            "daily_cash": daily_cash,
            "portfolio": portfolio,
            "batch_returns": np.array(all_batch_returns) if all_batch_returns else np.array([0.0]),
            "avg_stocks_per_signal": float(np.mean(avg_stocks_list)) if avg_stocks_list else 0.0,
            "trades": len(all_batch_returns),
        }
