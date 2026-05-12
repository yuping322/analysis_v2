"""因子缓存管理器"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .store import FactorStore

logger = logging.getLogger(__name__)


class FactorCacheManager:
    """因子缓存管理器

    使用方式:
        # 初始化
        manager = FactorCacheManager("/data/factor_cache")

        # 进程A写入
        manager.put_temp("2026-04-25", "technical", data_a)

        # 进程B写入
        manager.put_temp("2026-04-25", "valuation", data_b)

        # 主进程合并
        manager.merge("2026-04-25", "technical", pids=[1234, 5678])
        manager.merge("2026-04-25", "valuation", pids=[1234, 5678])

        # 查询
        df = manager.get("2026-04-25", "technical", symbols=["000001.SZ"])
    """

    def __init__(self, base_dir: str | Path, **store_kwargs):
        self.store = FactorStore(base_dir, **store_kwargs)
        self.base_dir = Path(base_dir)

    # ── 写入 ──────────────────────────────────────────────────────

    def put_temp(
        self, date: str, category: str, data: pd.DataFrame, pid: int | None = None
    ) -> Path:
        """写入临时文件（子进程调用）"""
        return self.store.write_temp(date, category, data, pid)

    def merge(self, date: str, category: str, pids: list[int] | None = None) -> Path:
        """合并临时文件（主进程调用）"""
        return self.store.merge(date, category, pids)

    def put(
        self, date: str, category: str, data: pd.DataFrame, meta: dict | None = None
    ) -> Path:
        """直接写入（委托给 FactorStore.put，带文件锁 + 原子写入）"""
        return self.store.put(date, category, data, meta)

    # ── 读取 ──────────────────────────────────────────────────────

    def get(
        self,
        date: str,
        category: str,
        symbols: list[str] | None = None,
        factors: list[str] | None = None,
        raise_on_error: bool = False,
    ) -> pd.DataFrame:
        """读取因子数据（已废弃，请使用 read() 方法）。"""
        logger.warning(
            "FactorCacheManager.get() is deprecated, use read() instead"
        )
        return self.store.read(date, category, symbols, factors, raise_on_error)

    def get_range(
        self,
        start: str,
        end: str,
        category: str,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        """跨日期读取"""
        return self.store.read_range(start, end, category, symbols)

    # ── 存在性检查 ────────────────────────────────────────────────

    def exists(self, date: str, category: str) -> bool:
        return self.store.exists(date, category)

    def is_complete(self, date: str, categories: list[str]) -> bool:
        return self.store.is_complete(date, categories)

    def is_ready(self, date: str, category: str) -> bool:
        """检查是否可读取（文件存在且元数据完整）"""
        if not self.exists(date, category):
            return False
        meta = self.store.read_meta(date)
        if meta is None:
            logger.warning(
                "is_ready(%s/%s): parquet exists but no _meta.json, marking not ready",
                date,
                category,
            )
            return False
        return meta.get("status") != "failed"

    # ── 元数据 ────────────────────────────────────────────────────

    def write_meta(self, date: str, meta: dict) -> Path:
        return self.store.write_meta(date, meta)

    def read_meta(self, date: str) -> dict | None:
        return self.store.read_meta(date)

    # ── 工具 ──────────────────────────────────────────────────────

    def list_dates(self) -> list[str]:
        return self.store.list_dates()

    def list_categories(self, date: str) -> list[str]:
        return self.store.list_categories(date)

    def cleanup_temps(self, date: str | None = None, max_age_seconds: float = 300.0) -> int:
        return self.store.cleanup_temps(date, max_age_seconds)

    def invalidate(self, date: str, category: str | None = None) -> int:
        """删除指定日期/类别的缓存"""
        date_dir = self.store.get_date_dir(date)
        if not date_dir.exists():
            return 0

        deleted = 0
        if category:
            for f in date_dir.glob(f"{category}.parquet"):
                f.unlink()
                deleted += 1
            for f in date_dir.glob(f"_tmp_*_{category}*"):
                f.unlink()
                deleted += 1
            for f in date_dir.glob(f"_done_*_{category}"):
                f.unlink()
                deleted += 1
        else:
            for f in date_dir.glob("*.parquet"):
                f.unlink()
                deleted += 1
            for f in date_dir.glob("_tmp_*"):
                f.unlink()
                deleted += 1
            for f in date_dir.glob("_done_*"):
                f.unlink()
                deleted += 1
            meta = date_dir / "_meta.json"
            if meta.exists():
                meta.unlink()
                deleted += 1

        logger.info(
            "Invalidated %d files for date=%s category=%s", deleted, date, category
        )
        return deleted

    # ── Delegated store methods ──────────────────────────────────────

    def read(
        self,
        date: str,
        category: str,
        symbols: list[str] | None = None,
        factors: list[str] | None = None,
        raise_on_error: bool = True,
    ) -> pd.DataFrame:
        return self.store.read(date, category, symbols, factors, raise_on_error)

    def read_range(
        self,
        start: str,
        end: str,
        category: str,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        return self.store.read_range(start, end, category, symbols)

    def write_temp(
        self, date: str, category: str, data: pd.DataFrame, pid: int | None = None
    ) -> Path:
        return self.store.write_temp(date, category, data, pid)

    def write(self, date: str, data: pd.DataFrame, meta: dict | None = None) -> Path:
        return self.store.write(date, data, meta)

    def get_date_dir(self, date: str) -> Path:
        return self.store.get_date_dir(date)

    def delete(self, date: str) -> bool:
        return self.store.delete(date)

    def close(self):
        self.store.close()
