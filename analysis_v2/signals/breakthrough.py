"""
突破信号

检测价格突破支撑/阻力位的信号
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import SignalBase
from ..indicators import hhv, llv
from ..data.fetcher import get_ohlcv


class VolumeBreakoutSignal(SignalBase):
    """
    成交量突破信号
    
    成交量 > 平均成交量 * multiplier 买入
    成交量 < 平均成交量 / multiplier 卖出
    
    使用示例:
        signal = VolumeBreakoutSignal(window=20, multiplier=2)
        result = signal.detect("000001.SZ")
    """
    
    name = "volume_breakout"
    signal_type = "breakthrough"
    description = "成交量突破信号"
    
    def __init__(self, window: int = 20, multiplier: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.multiplier = multiplier
    
    def detect(self, symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
        """检测成交量突破信号"""
        df = get_ohlcv(symbol, end_date=end_date, count=self.window + 10)
        
        if df.empty or len(df) < self.window:
            return pd.DataFrame()
        
        volume = df['volume']
        avg_volume = volume.rolling(window=self.window).mean()
        
        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if 'date' not in df.columns else df['date'].iloc[i]
            
            if pd.isna(avg_volume.iloc[i]) or avg_volume.iloc[i] == 0:
                continue
            
            if volume.iloc[i] > avg_volume.iloc[i] * self.multiplier:
                signals.append({
                    'date': date,
                    'type': 'volume_breakout_up',
                    'direction': 'buy',
                    'strength': min((volume.iloc[i] / avg_volume.iloc[i] - 1) / (self.multiplier - 1), 1.0),
                    'metadata': {
                        'volume': volume.iloc[i],
                        'avg_volume': avg_volume.iloc[i],
                        'ratio': volume.iloc[i] / avg_volume.iloc[i],
                        'window': self.window
                    }
                })
            elif volume.iloc[i] < avg_volume.iloc[i] / self.multiplier:
                signals.append({
                    'date': date,
                    'type': 'volume_breakout_down',
                    'direction': 'sell',
                    'strength': min((1 - volume.iloc[i] / avg_volume.iloc[i]) / (1 - 1 / self.multiplier), 1.0),
                    'metadata': {
                        'volume': volume.iloc[i],
                        'avg_volume': avg_volume.iloc[i],
                        'ratio': volume.iloc[i] / avg_volume.iloc[i],
                        'window': self.window
                    }
                })
        
        return pd.DataFrame(signals)


class BreakoutSignal(SignalBase):
    """
    价格突破信号
    
    检测价格突破N日最高/最低
    
    使用示例:
        signal = BreakoutSignal(window=20)
        result = signal.detect("000001.SZ")
    """
    
    name = "breakout"
    signal_type = "breakthrough"
    description = "价格突破信号"
    
    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.window = window
    
    def detect(self, symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
        """检测突破信号"""
        df = get_ohlcv(symbol, end_date=end_date, count=self.window + 10)
        
        if df.empty or len(df) < self.window:
            return pd.DataFrame()
        
        high = df['high']
        low = df['low']
        close = df['close']
        
        # N日最高最低（不包含当日）
        prev_high = hhv(high.shift(1), self.window)
        prev_low = llv(low.shift(1), self.window)
        
        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if 'date' not in df.columns else df['date'].iloc[i]
            
            # 向上突破
            if close.iloc[i] > prev_high.iloc[i]:
                signals.append({
                    'date': date,
                    'type': 'breakout_up',
                    'direction': 'buy',
                    'strength': 1.0,
                    'metadata': {
                        'breakout_level': prev_high.iloc[i],
                        'current_price': close.iloc[i],
                        'window': self.window
                    }
                })
            
            # 向下突破
            elif close.iloc[i] < prev_low.iloc[i]:
                signals.append({
                    'date': date,
                    'type': 'breakout_down',
                    'direction': 'sell',
                    'strength': 1.0,
                    'metadata': {
                        'breakout_level': prev_low.iloc[i],
                        'current_price': close.iloc[i],
                        'window': self.window
                    }
                })
        
        return pd.DataFrame(signals)


class HighLowSignal(SignalBase):
    """
    创高/新低信号
    
    检测价格创N日新高或新低
    
    使用示例:
        signal = HighLowSignal(window=20)
        result = signal.detect("000001.SZ")
    """
    
    name = "new_high_low"
    signal_type = "breakthrough"
    description = "创N日新高/新低信号"
    
    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.window = window
    
    def detect(self, symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
        df = get_ohlcv(symbol, end_date=end_date, count=self.window + 10)
        
        if df.empty or len(df) < self.window:
            return pd.DataFrame()
        
        high = df['high']
        low = df['low']
        close = df['close']
        
        prev_high = hhv(high.shift(1), self.window)
        prev_low = llv(low.shift(1), self.window)
        
        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if 'date' not in df.columns else df['date'].iloc[i]
            
            if close.iloc[i] >= prev_high.iloc[i]:
                signals.append({
                    'date': date,
                    'type': 'new_high_20' if self.window == 20 else f'new_high_{self.window}',
                    'direction': 'buy',
                    'strength': 1.0,
                    'metadata': {
                        'level': prev_high.iloc[i],
                        'current_price': close.iloc[i],
                        'window': self.window
                    }
                })
            
            if close.iloc[i] <= prev_low.iloc[i]:
                signals.append({
                    'date': date,
                    'type': 'new_low_20' if self.window == 20 else f'new_low_{self.window}',
                    'direction': 'sell',
                    'strength': 1.0,
                    'metadata': {
                        'level': prev_low.iloc[i],
                        'current_price': close.iloc[i],
                        'window': self.window
                    }
                })
        
        return pd.DataFrame(signals)


class VolumeSurgeSignal(SignalBase):
    """
    放量信号
    
    成交量 > 平均成交量 * multiplier
    
    使用示例:
        signal = VolumeSurgeSignal(window=20, multiplier=1.5)
        result = signal.detect("000001.SZ")
    """
    
    name = "volume_surge"
    signal_type = "breakthrough"
    description = "放量信号（成交量突破均量的倍数）"
    
    def __init__(self, window: int = 20, multiplier: float = 1.5, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.multiplier = multiplier
    
    def detect(self, symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
        df = get_ohlcv(symbol, end_date=end_date, count=self.window + 10)
        
        if df.empty or len(df) < self.window:
            return pd.DataFrame()
        
        volume = df['volume']
        avg_volume = volume.rolling(window=self.window).mean()
        
        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if 'date' not in df.columns else df['date'].iloc[i]
            
            if pd.isna(avg_volume.iloc[i]) or avg_volume.iloc[i] == 0:
                continue
            
            if volume.iloc[i] > avg_volume.iloc[i] * self.multiplier:
                ratio = volume.iloc[i] / avg_volume.iloc[i]
                signals.append({
                    'date': date,
                    'type': 'volume_surge',
                    'direction': 'buy',
                    'strength': min((ratio - self.multiplier) / (self.multiplier * 2 - self.multiplier), 1.0),
                    'metadata': {
                        'volume': volume.iloc[i],
                        'avg_volume': avg_volume.iloc[i],
                        'ratio': ratio,
                        'window': self.window,
                        'multiplier': self.multiplier
                    }
                })
        
        return pd.DataFrame(signals)


class VolumeShrinkSignal(SignalBase):
    """
    缩量信号
    
    成交量 < 平均成交量 / multiplier
    
    使用示例:
        signal = VolumeShrinkSignal(window=20, multiplier=2)
        result = signal.detect("000001.SZ")
    """
    
    name = "volume_shrink"
    signal_type = "breakthrough"
    description = "缩量信号（成交量低于均量的比例）"
    
    def __init__(self, window: int = 20, multiplier: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.multiplier = multiplier
    
    def detect(self, symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
        df = get_ohlcv(symbol, end_date=end_date, count=self.window + 10)
        
        if df.empty or len(df) < self.window:
            return pd.DataFrame()
        
        volume = df['volume']
        avg_volume = volume.rolling(window=self.window).mean()
        
        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if 'date' not in df.columns else df['date'].iloc[i]
            
            if pd.isna(avg_volume.iloc[i]) or avg_volume.iloc[i] == 0:
                continue
            
            if volume.iloc[i] < avg_volume.iloc[i] / self.multiplier:
                ratio = volume.iloc[i] / avg_volume.iloc[i]
                signals.append({
                    'date': date,
                    'type': 'volume_shrink',
                    'direction': 'sell',
                    'strength': min((1 - ratio) / (1 - 1 / self.multiplier), 1.0),
                    'metadata': {
                        'volume': volume.iloc[i],
                        'avg_volume': avg_volume.iloc[i],
                        'ratio': ratio,
                        'window': self.window,
                        'multiplier': self.multiplier
                    }
                })
        
        return pd.DataFrame(signals)


class BollingerBreakoutSignal(SignalBase):
    """
    布林带突破信号
    
    检测价格突破布林带上下轨
    
    使用示例:
        signal = BollingerBreakoutSignal(window=20, num_std=2)
        result = signal.detect("000001.SZ")
    """
    
    name = "boll_breakout"
    signal_type = "breakthrough"
    description = "布林带突破信号"
    
    def __init__(self, window: int = 20, num_std: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.num_std = num_std
    
    def detect(self, symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
        """检测布林带突破信号"""
        from ..indicators import boll
        
        df = get_ohlcv(symbol, end_date=end_date, count=self.window + 10)
        
        if df.empty:
            return pd.DataFrame()
        
        close = df['close']
        upper, mid, lower = boll(close, self.window, self.num_std)
        
        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if 'date' not in df.columns else df['date'].iloc[i]
            
            # 突破上轨
            if close.iloc[i] > upper.iloc[i]:
                signals.append({
                    'date': date,
                    'type': 'boll_breakout_up',
                    'direction': 'buy',
                    'strength': (close.iloc[i] - upper.iloc[i]) / upper.iloc[i],
                    'metadata': {
                        'upper': upper.iloc[i],
                        'mid': mid.iloc[i],
                        'lower': lower.iloc[i],
                        'price': close.iloc[i]
                    }
                })
            
            # 突破下轨
            elif close.iloc[i] < lower.iloc[i]:
                signals.append({
                    'date': date,
                    'type': 'boll_breakout_down',
                    'direction': 'sell',
                    'strength': (lower.iloc[i] - close.iloc[i]) / lower.iloc[i],
                    'metadata': {
                        'upper': upper.iloc[i],
                        'mid': mid.iloc[i],
                        'lower': lower.iloc[i],
                        'price': close.iloc[i]
                    }
                })
        
        return pd.DataFrame(signals)