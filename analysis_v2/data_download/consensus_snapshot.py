"""共识快照下载器 — 每日分析师一致预期历史快照

只做下载 + 原样落盘：按 symbol 并发拉取 `get_analyst_forecast`，原始结果
（可能每个 symbol 多个年份）直接堆叠写入，不做"取最新年份"这类业务筛选
——那是 `factors/analyst_consensus.py::select_latest_forecast` 的职责，
由使用方在读取时按需调用。

存储为 Hive 风格分区 Parquet：
    data_cache/consensus_snapshots/date=YYYY-MM-DD/analyst_forecast.parquet

用法:
    from analysis_v2.data_download.consensus_snapshot import ConsensusSnapshotDownloader
    downloader = ConsensusSnapshotDownloader()
    downloader.run("2026-07-03")
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from analysis_v2.core.store.normalize import normalize_for_storage
from analysis_v2.data.context import DataSourceContext

from ..core.config import CONSENSUS_SNAPSHOT_DIR

logger = logging.getLogger(__name__)

# 默认并行度
_MAX_WORKERS = 8


class ConsensusSnapshotDownloader:
    """分析师一致预期快照下载器

    属性:
        snapshot_dir: 快照根目录
        max_workers: 并行线程数
    """

    def __init__(
        self,
        snapshot_dir: str | Path | None = None,
        max_workers: int = _MAX_WORKERS,
    ) -> None:
        self.snapshot_dir = Path(snapshot_dir or CONSENSUS_SNAPSHOT_DIR)
        self.max_workers = max_workers
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        date: str,
        symbols: list[str] | None = None,
    ) -> int:
        """下载指定日期的分析师一致预期快照，原始多年份数据原样落盘。

        Args:
            date: 日期 YYYY-MM-DD
            symbols: 股票列表；None 时从全量股票列表读取

        Returns:
            写入的记录行数（一个 symbol 可能有多个年份，不等于 symbol 数）

        Notes:
            - 幂等：当日快照已存在则跳过
            - 容错：单 symbol 失败仅记日志，不影响其他
            - 只做下载 + 落盘，"取最新年份"见
              `factors/analyst_consensus.py::select_latest_forecast`
        """
        # 检查是否已存在
        date_partition = f"date={date}"
        snapshot_path = self.snapshot_dir / date_partition / "analyst_forecast.parquet"
        if snapshot_path.exists():
            logger.info("Snapshot for %s already exists, skipping", date)
            return 0

        if symbols is None:
            symbols = self._load_all_symbols()

        logger.info(
            "Downloading consensus snapshot for %s (%d symbols)...",
            date,
            len(symbols),
        )

        frames: list[pd.DataFrame] = []
        ds = DataSourceContext.get_data_source()

        def _fetch_one(sym: str) -> pd.DataFrame | None:
            try:
                forecast = ds.get_analyst_forecast(sym)
                if forecast is None or forecast.empty:
                    return None
                forecast = forecast.copy()
                forecast["symbol"] = sym
                forecast["date"] = date
                return forecast
            except Exception as e:
                logger.debug("Failed to fetch forecast for %s: %s", sym, e)
                return None

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(_fetch_one, sym): sym for sym in symbols}
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result is not None:
                        frames.append(result)
                except Exception as e:
                    logger.debug("Unexpected error fetching %s: %s", futures[future], e)

        if not frames:
            logger.warning("No consensus data collected for %s", date)
            return 0

        df = pd.concat(frames, ignore_index=True)
        # 写入 Hive 风格分区 Parquet
        (self.snapshot_dir / date_partition).mkdir(parents=True, exist_ok=True)
        normalize_for_storage(df).to_parquet(
            self.snapshot_dir / date_partition / "analyst_forecast.parquet",
            index=False,
        )
        logger.info(
            "Written %d records to consensus_snapshots/%s",
            len(df),
            date_partition,
        )
        return len(df)

    def _load_all_symbols(self) -> list[str]:
        """加载全量股票列表"""
        try:
            from ..core.symbols import get_all_symbols

            return get_all_symbols()
        except Exception:
            from ..core.config import ALL_SYMBOLS_FILE

            if ALL_SYMBOLS_FILE.exists():
                with open(ALL_SYMBOLS_FILE) as f:
                    return [line.strip() for line in f if line.strip()]
            return []

    def snapshot_exists(self, date: str) -> bool:
        """检查指定日期快照是否已存在"""
        date_partition = f"date={date}"
        return (
            self.snapshot_dir / date_partition / "analyst_forecast.parquet"
        ).exists()
