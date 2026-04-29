"""
Data lifecycle management for automatic archiving and retention.

Features:
- Automatic archiving of expired data
- Configurable retention policies per source
- Compression and storage optimization
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import threading
import time

from .storage_base import BaseLakeStorage

logger = logging.getLogger(__name__)


class RetentionPolicy:
    """Retention policy for a data source"""

    def __init__(
        self,
        retention_days: int,
        archive_after_days: Optional[int] = None,
        compress_after_days: Optional[int] = None,
        delete_after_days: Optional[int] = None
    ):
        self.retention_days = retention_days
        self.archive_after_days = archive_after_days or retention_days
        self.compress_after_days = compress_after_days or (retention_days // 2)
        self.delete_after_days = delete_after_days

    def should_archive(self, data_date: datetime) -> bool:
        """Check if data should be archived"""
        cutoff = datetime.now() - timedelta(days=self.archive_after_days)
        return data_date < cutoff

    def should_compress(self, data_date: datetime) -> bool:
        """Check if data should be compressed"""
        cutoff = datetime.now() - timedelta(days=self.compress_after_days)
        return data_date < cutoff

    def should_delete(self, data_date: datetime) -> bool:
        """Check if data should be deleted"""
        if not self.delete_after_days:
            return False
        cutoff = datetime.now() - timedelta(days=self.delete_after_days)
        return data_date < cutoff


class DataLifecycleManager:
    """
    Manages data lifecycle across storage backends.

    Handles:
    - Automatic archiving of expired data
    - Configurable retention policies per source
    - Compression and storage optimization
    """

    def __init__(
        self,
        storage: BaseLakeStorage,
        policies: Optional[Dict[str, RetentionPolicy]] = None,
        archive_path: Optional[Union[str, Path]] = None,
        check_interval_hours: int = 24
    ):
        self.storage = storage
        self.policies = policies or {}
        self.archive_path = Path(archive_path) if archive_path else storage.base_path / "archive"
        self.archive_path.mkdir(parents=True, exist_ok=True)

        self.check_interval_hours = check_interval_hours
        self._running = False
        self._thread = None

    def set_policy(self, source: str, policy: RetentionPolicy):
        """Set retention policy for a source"""
        self.policies[source] = policy

    def get_policy(self, source: str) -> Optional[RetentionPolicy]:
        """Get retention policy for a source"""
        return self.policies.get(source)

    def start_automatic_cleanup(self):
        """Start automatic cleanup in background thread"""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._thread.start()
        logger.info("Started automatic data lifecycle cleanup")

    def stop_automatic_cleanup(self):
        """Stop automatic cleanup"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("Stopped automatic data lifecycle cleanup")

    def _cleanup_loop(self):
        """Main cleanup loop"""
        while self._running:
            try:
                self.run_cleanup()
            except Exception as e:
                logger.error(f"Error in cleanup loop: {e}")

            # Sleep for check interval
            time.sleep(self.check_interval_hours * 3600)

    def run_cleanup(self) -> Dict[str, Any]:
        """
        Run manual cleanup cycle.

        Returns:
            Cleanup results
        """
        results = {
            "timestamp": datetime.now().isoformat(),
            "sources_processed": 0,
            "data_archived": 0,
            "data_compressed": 0,
            "data_deleted": 0,
            "errors": []
        }

        for source, policy in self.policies.items():
            try:
                source_results = self._cleanup_source(source, policy)
                results["sources_processed"] += 1
                results["data_archived"] += source_results.get("archived", 0)
                results["data_compressed"] += source_results.get("compressed", 0)
                results["data_deleted"] += source_results.get("deleted", 0)
            except Exception as e:
                error_msg = f"Error cleaning up {source}: {e}"
                logger.error(error_msg)
                results["errors"].append(error_msg)

        logger.info(f"Cleanup completed: {results}")
        return results

    def _cleanup_source(self, source: str, policy: RetentionPolicy) -> Dict[str, Any]:
        """Clean up a specific source"""
        results = {"archived": 0, "compressed": 0, "deleted": 0}

        # Get data age information
        # This depends on the storage backend
        age_info = self._get_data_age_info(source)

        for data_date, record_count in age_info.items():
            if policy.should_delete(data_date):
                # Delete old data
                deleted_count = self._delete_old_data(source, data_date)
                results["deleted"] += deleted_count
            elif policy.should_archive(data_date):
                # Archive data
                archived_count = self._archive_data(source, data_date)
                results["archived"] += archived_count
            elif policy.should_compress(data_date):
                # Compress data
                compressed_count = self._compress_data(source, data_date)
                results["compressed"] += compressed_count

        return results

    def _get_data_age_info(self, source: str) -> Dict[datetime, int]:
        """Get data age information for a source"""
        # This is a simplified implementation
        # In practice, would query the storage backend for date-based statistics

        # For DuckDB/Iceberg, we could query min/max dates per partition
        # For now, return empty dict - would need storage-specific implementation
        return {}

    def _delete_old_data(self, source: str, data_date: datetime) -> int:
        """Delete data older than retention period"""
        # Implementation depends on storage backend
        # For DuckDB: DELETE FROM table WHERE event_time < cutoff
        # For Iceberg: Could use time-travel to create new snapshot without old data

        logger.info(f"Would delete data for {source} older than {data_date}")
        return 0  # Placeholder

    def _archive_data(self, source: str, data_date: datetime) -> int:
        """Archive data to separate location"""
        # Export data to archive path
        # Could use storage-specific export functionality

        archive_file = self.archive_path / f"{source}_{data_date.strftime('%Y%m%d')}.parquet"

        # Query and save old data
        cutoff_date = data_date + timedelta(days=1)  # Include the full day

        try:
            result = self.storage.query_data(
                source=source,
                time_range=(datetime.min.date(), cutoff_date.date())
            )

            if not result.data.empty:
                result.data.to_parquet(archive_file, index=False)
                logger.info(f"Archived {len(result.data)} records for {source} to {archive_file}")

                # Delete from main storage after archiving
                self._delete_old_data(source, data_date)
                return len(result.data)

        except Exception as e:
            logger.error(f"Failed to archive data for {source}: {e}")

        return 0

    def _compress_data(self, source: str, data_date: datetime) -> int:
        """Compress data in place"""
        # For DuckDB: Could VACUUM and re-compress
        # For Iceberg: Could trigger compaction

        try:
            optimize_result = self.storage.optimize_storage(source)
            logger.info(f"Optimized storage for {source}: {optimize_result}")
            return 1  # Placeholder for affected partitions
        except Exception as e:
            logger.error(f"Failed to compress data for {source}: {e}")
            return 0

    def get_lifecycle_stats(self) -> Dict[str, Any]:
        """Get lifecycle management statistics"""
        stats = {
            "policies": {source: {
                "retention_days": policy.retention_days,
                "archive_after_days": policy.archive_after_days,
                "compress_after_days": policy.compress_after_days,
                "delete_after_days": policy.delete_after_days
            } for source, policy in self.policies.items()},
            "archive_path": str(self.archive_path),
            "archive_size_mb": sum(f.stat().st_size for f in self.archive_path.glob("*.parquet")) / (1024 * 1024) if self.archive_path.exists() else 0,
            "automatic_cleanup_running": self._running
        }

        return stats</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/storage/lifecycle.py