"""
通用选股因子信号加载器
支持按日期分文件的 CSV 格式
"""
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class SignalLoader:
    """
    加载按日期分文件的选股信号
    
    文件命名格式：{prefix}_{date}.csv
    例如：signal_2025-11-22.csv, factor_2025-11-23.csv
    """
    
    def __init__(
        self,
        signal_dir: str,
        symbol_col: str = "股票代码",
        date_format: str = "%Y-%m-%d",
        file_pattern: str = "*.csv",
        encoding: str = "utf-8",
    ):
        """
        Parameters
        ----------
        signal_dir : str
            信号文件所在目录
        symbol_col : str
            CSV 中股票代码列名
        date_format : str
            文件名中日期格式
        file_pattern : str
            文件匹配模式
        encoding : str
            文件编码
        """
        self.signal_dir = Path(signal_dir)
        self.symbol_col = symbol_col
        self.date_format = date_format
        self.file_pattern = file_pattern
        self.encoding = encoding
        
    def load(self) -> Dict[str, List[str]]:
        """
        加载所有信号文件
        
        Returns
        -------
        Dict[str, List[str]]
            {date_str: [symbol1, symbol2, ...]}
        """
        signals = {}
        files = sorted(self.signal_dir.glob(self.file_pattern))
        
        if not files:
            logger.warning(f"未找到信号文件: {self.signal_dir}/{self.file_pattern}")
            return signals
            
        for f in files:
            try:
                date_str = self._extract_date(f.stem)
                df = pd.read_csv(f, encoding=self.encoding)
                
                if self.symbol_col not in df.columns:
                    logger.warning(f"文件 {f.name} 缺少列 '{self.symbol_col}'，跳过")
                    continue
                
                # 清洗股票代码
                df = df[df[self.symbol_col].notna()]
                symbols = [
                    str(c).strip().zfill(6) if str(c).strip().isdigit() else str(c).strip()
                    for c in df[self.symbol_col]
                ]
                # 过滤无效代码
                symbols = [s for s in symbols if len(s) >= 5]
                
                if symbols:
                    signals[date_str] = symbols
                    logger.debug(f"加载 {f.name}: {len(symbols)} 只股票")
                    
            except Exception as e:
                logger.error(f"读取文件 {f.name} 失败: {e}")
                continue
        
        logger.info(f"信号加载完成: {len(signals)} 个交易日")
        return signals
    
    def _extract_date(self, stem: str) -> str:
        """从文件名提取日期"""
        # 支持格式：prefix_2025-11-22, signal_2025-11-22, 2025-11-22_signal
        parts = stem.split("_")
        for part in parts:
            try:
                pd.to_datetime(part, format=self.date_format)
                return part
            except (ValueError, TypeError):
                continue
        # 如果提取失败，返回文件名（用于调试）
        logger.warning(f"无法从文件名 '{stem}' 提取日期")
        return stem


class SignalLoaderWithFilter(SignalLoader):
    """
    带过滤功能的信号加载器
    支持按列值过滤（如市值、因子值等）
    """
    
    def __init__(
        self,
        signal_dir: str,
        symbol_col: str = "股票代码",
        filter_col: Optional[str] = None,
        filter_min: Optional[float] = None,
        filter_top_pct: Optional[float] = None,
        **kwargs
    ):
        super().__init__(signal_dir, symbol_col, **kwargs)
        self.filter_col = filter_col
        self.filter_min = filter_min
        self.filter_top_pct = filter_top_pct
    
    def load(self) -> Dict[str, List[str]]:
        """加载并过滤信号"""
        raw_signals = {}
        files = sorted(self.signal_dir.glob(self.file_pattern))
        
        for f in files:
            try:
                date_str = self._extract_date(f.stem)
                df = pd.read_csv(f, encoding=self.encoding)
                
                if self.symbol_col not in df.columns:
                    continue
                
                df = df[df[self.symbol_col].notna()]
                
                # 应用过滤
                if self.filter_col and self.filter_col in df.columns:
                    df[self.filter_col] = pd.to_numeric(df[self.filter_col], errors="coerce")
                    df = df[df[self.filter_col].notna()]
                    
                    if self.filter_min is not None:
                        df = df[df[self.filter_col] >= self.filter_min]
                    
                    if self.filter_top_pct is not None:
                        thresh = df[self.filter_col].quantile(1 - self.filter_top_pct)
                        df = df[df[self.filter_col] >= thresh]
                
                symbols = [
                    str(c).strip().zfill(6) if str(c).strip().isdigit() else str(c).strip()
                    for c in df[self.symbol_col]
                ]
                symbols = [s for s in symbols if len(s) >= 5]
                
                if symbols:
                    raw_signals[date_str] = symbols
                    
            except Exception as e:
                logger.error(f"读取文件 {f.name} 失败: {e}")
                continue
        
        logger.info(f"信号加载完成: {len(raw_signals)} 个交易日")
        return raw_signals
