"""因子缓存存储 - 读写因子结果文件

输出格式:
    列: date, symbol, factor1, factor2, ..., factorN
    行: 每行一只股票一天的因子值

存储结构:
    data_cache/factors/
    └── YYYY-MM-DD/
        ├── factors.parquet      # 因子矩阵
        └── _meta.json           # 元数据
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .config import FACTOR_CACHE_DIR

logger = logging.getLogger(__name__)


class FactorStore:
    """因子结果存储"""

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = Path(cache_dir) if cache_dir else FACTOR_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def write(self, date: str, data: pd.DataFrame, meta: Optional[dict] = None) -> Path:
        """写入因子结果

        Args:
            date: 日期 YYYY-MM-DD
            data: DataFrame，必须包含 date 和 symbol 列
            meta: 元数据

        Returns:
            写入的文件路径
        """
        date_dir = self.cache_dir / date
        date_dir.mkdir(parents=True, exist_ok=True)

        target = date_dir / "factors.parquet"

        # 原子写入
        tmp = target.with_suffix(".parquet.tmp")
        data.to_parquet(tmp, index=False, compression="snappy")
        tmp.rename(target)

        # 写元数据
        if meta is None:
            meta = {}
        meta["date"] = date
        meta["computed_at"] = datetime.now().isoformat()
        meta["row_count"] = len(data)
        meta["factor_count"] = len([c for c in data.columns if c not in ("date", "symbol")])
        meta["columns"] = list(data.columns)

        meta_path = date_dir / "_meta.json"
        meta_tmp = meta_path.with_suffix(".json.tmp")
        with open(meta_tmp, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        meta_tmp.rename(meta_path)

        logger.info("Wrote factors: %s (%d rows, %d factors)", target, len(data), meta["factor_count"])
        return target

    def read(self, date: str, symbols: Optional[List[str]] = None,
             factors: Optional[List[str]] = None) -> pd.DataFrame:
        """读取因子结果"""
        target = self.cache_dir / date / "factors.parquet"
        if not target.exists():
            return pd.DataFrame()

        df = pd.read_parquet(target)

        if symbols:
            df = df[df["symbol"].isin(symbols)]
        if factors:
            cols = ["date", "symbol"] + [f for f in factors if f in df.columns]
            df = df[[c for c in cols if c in df.columns]]

        return df

    def read_range(self, start: str, end: str,
                   symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """读取日期范围的因子"""
        dates = sorted(d.name for d in self.cache_dir.iterdir()
                      if d.is_dir() and start <= d.name <= end)

        if not dates:
            return pd.DataFrame()

        frames = []
        for date in dates:
            df = self.read(date, symbols=symbols)
            if not df.empty:
                frames.append(df)

        if not frames:
            return pd.DataFrame()

        return pd.concat(frames, ignore_index=True)

    def exists(self, date: str) -> bool:
        return (self.cache_dir / date / "factors.parquet").exists()

    def read_meta(self, date: str) -> Optional[dict]:
        meta_path = self.cache_dir / date / "_meta.json"
        if not meta_path.exists():
            return None
        with open(meta_path) as f:
            return json.load(f)

    def list_dates(self) -> List[str]:
        if not self.cache_dir.exists():
            return []
        return sorted(d.name for d in self.cache_dir.iterdir()
                     if d.is_dir() and d.name[0].isdigit())

    def delete(self, date: str) -> bool:
        date_dir = self.cache_dir / date
        if not date_dir.exists():
            return False
        import shutil
        shutil.rmtree(date_dir)
        logger.info("Deleted factor cache for %s", date)
        return True
