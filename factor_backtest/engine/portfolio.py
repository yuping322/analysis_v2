"""
资金管理与持仓跟踪
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import pandas as pd
import numpy as np


@dataclass
class Position:
    """单个持仓"""
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    stock: str
    shares: float
    entry_price: float


@dataclass 
class Portfolio:
    """
    投资组合状态
    """
    cash: float
    positions: List[Position] = field(default_factory=list)
    
    @property
    def total_value(self, price_lookup: Optional[Dict] = None) -> float:
        """计算总市值（含现金）"""
        if price_lookup is None:
            return self.cash
        position_val = sum(
            p.shares * price_lookup.get(p.stock, 0) 
            for p in self.positions
        )
        return self.cash + position_val


class EqualWeightAllocator:
    """
    等权资金分配器
    将可用资金平均分配给所有选中股票
    """
    
    def __init__(
        self,
        initial_capital: float = 1_000_000,
        commission_rate: float = 0.0003,
        stamp_tax_rate: float = 0.001,
        min_cash_per_trade: float = 1000,
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.min_cash_per_trade = min_cash_per_trade
    
    def calculate_shares(self, cash_per_stock: float, price: float) -> float:
        """
        计算可买入股数（扣除买入佣金）
        
        实际可用资金 = cash_per_stock / (1 + commission_rate)
        """
        effective_cash = cash_per_stock / (1 + self.commission_rate)
        return effective_cash / price
    
    def calculate_sell_proceeds(self, shares: float, price: float) -> float:
        """
        计算卖出后所得（扣除佣金 + 印花税）
        """
        gross = shares * price
        return gross * (1 - self.commission_rate - self.stamp_tax_rate)
    
    def allocate(
        self,
        portfolio: Portfolio,
        stocks: List[str],
        prices: pd.Series,
        entry_date: pd.Timestamp,
        exit_date: pd.Timestamp,
    ) -> List[Position]:
        """
        等权分配资金买入股票
        
        Returns
        -------
        List[Position]
            新创建的持仓列表
        """
        if not stocks or portfolio.cash < self.min_cash_per_trade:
            return []
        
        # 过滤有价格且价格>0的股票
        valid_stocks = []
        valid_prices = {}
        for s in stocks:
            if s in prices.index:
                p = prices[s]
                if pd.notna(p) and p > 0:
                    valid_stocks.append(s)
                    valid_prices[s] = float(p)
        
        if not valid_stocks:
            return []
        
        n = len(valid_stocks)
        cash_per_stock = portfolio.cash / n
        
        new_positions = []
        for s in valid_stocks:
            price = valid_prices[s]
            shares = self.calculate_shares(cash_per_stock, price)
            
            pos = Position(
                entry_date=entry_date,
                exit_date=exit_date,
                stock=s,
                shares=shares,
                entry_price=price,
            )
            new_positions.append(pos)
            portfolio.cash -= cash_per_stock  # 扣除分配的现金
        
        return new_positions
