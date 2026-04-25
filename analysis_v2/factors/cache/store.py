"""因子存储层：Parquet 读写 + DuckDB 查询 + 文件锁"""

import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


class FileLock:
    """跨进程文件锁，基于 .lock 文件 + fcntl"""

    def __init__(self, lock_path: str | Path, timeout: float = 30.0):
        self.lock_path = Path(lock_path)
        self.timeout = timeout
        self._lock_file = None

    def acquire(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        while True:
            try:
                self._lock_file = open(self.lock_path, "w")
                import fcntl

                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._lock_file.write(str(os.getpid()))
                self._lock_file.flush()
                return True
            except (IOError, OSError):
                if self._lock_file:
                    self._lock_file.close()
                    self._lock_file = None
                if time.time() - start > self.timeout:
                    logger.error("Failed to acquire lock: %s (timeout)", self.lock_path)
                    return False
                time.sleep(0.1)

    def release(self):
        if self._lock_file:
            import fcntl

            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class FactorStore:
    """因子存储引擎

    写入流程:
        1. 每个进程写自己的临时 parquet 文件 (_tmp_{pid}_{category}.parquet)
        2. 写 .done 标记文件
        3. 主进程收集所有 .done，用 DuckDB 合并为最终文件
        4. 合并时加文件锁，防止多个合并进程冲突

    读取流程:
        DuckDB 只读查询最终 parquet 文件
    """

    def __init__(self, base_dir: str | Path, duckdb_threads: int = 4, duckdb_memory: str = "4GB"):
        self.base_dir = Path(base_dir)
        self.duckdb_threads = duckdb_threads
        self.duckdb_memory = duckdb_memory
        self._local = threading.local()

    # ── 写入 ──────────────────────────────────────────────────────

    def write_temp(self, date: str, category: str, data: pd.DataFrame, pid: int | None = None) -> Path:
        """写入临时 parquet 文件（每个进程独立调用）"""
        if data.empty:
            logger.warning("Empty data for date=%s category=%s, skipping", date, category)
            return Path("")

        date_dir = self.base_dir / date
        date_dir.mkdir(parents=True, exist_ok=True)

        pid = pid or os.getpid()
        tmp_path = date_dir / f"_tmp_{pid}_{category}.parquet"

        # 原子写入：先写 .tmp，再 rename
        atomic_path = tmp_path.with_suffix(".parquet.atomic")
        data.to_parquet(atomic_path, engine="pyarrow", compression="snappy", index=True)
        os.replace(atomic_path, tmp_path)

        # 写 .done 标记
        done_path = date_dir / f"_done_{pid}_{category}"
        done_path.touch()

        logger.info("Wrote temp file: %s (%d rows)", tmp_path, len(data))
        return tmp_path

    def merge(self, date: str, category: str, pids: list[int] | None = None) -> Path:
        """合并临时文件为最终 parquet 文件（主进程调用，加文件锁）"""
        date_dir = self.base_dir / date
        if not date_dir.exists():
            raise FileNotFoundError(f"Date directory not found: {date_dir}")

        # 收集临时文件
        tmp_pattern = f"_tmp_*_{category}.parquet"
        tmp_files = sorted(date_dir.glob(tmp_pattern))

        # 如果指定了 pids，只保留匹配的
        if pids:
            pid_set = set(str(p) for p in pids)
            filtered = []
            for f in tmp_files:
                parts = f.stem.split("_")
                pid = parts[2] if len(parts) >= 3 else parts[1]
                if pid in pid_set:
                    filtered.append(f)
            tmp_files = filtered

        if not tmp_files:
            logger.warning("No temp files found for date=%s category=%s", date, category)
            return Path("")

        # 检查 .done 标记
        done_files = []
        for tf in tmp_files:
            # _tmp_{pid}_{category}.parquet -> stem = _tmp_{pid}_{category}
            parts = tf.stem.split("_")
            pid = parts[2] if len(parts) >= 3 else parts[1]
            done_path = date_dir / f"_done_{pid}_{category}"
            if done_path.exists():
                done_files.append(tf)
            else:
                logger.warning("Missing .done marker for %s", tf)

        if not done_files:
            raise RuntimeError(f"No completed temp files for date={date} category={category}")

        target_path = date_dir / f"{category}.parquet"
        lock_path = date_dir / f"_merge_{category}.lock"

        # 加文件锁，防止并发合并
        with FileLock(lock_path, timeout=60.0) as lock:
            logger.info("Merging %d temp files -> %s", len(done_files), target_path)

            # DuckDB 合并
            conn = self._get_connection()
            paths_str = ", ".join(f"'{f}'" for f in done_files)

            # 先读取第一个文件获取 schema
            first_df = pd.read_parquet(done_files[0])
            columns = list(first_df.columns)
            index_name = first_df.index.name or "index"

            # 使用 DuckDB UNION ALL 合并
            sql = f"""
                COPY (
                    SELECT * FROM read_parquet([{paths_str}], union_by_name=true)
                    ORDER BY "{index_name}"
                ) TO '{target_path}' (FORMAT PARQUET, COMPRESSION 'snappy')
            """

            try:
                conn.execute(sql)
            except Exception as e:
                logger.error("Merge failed: %s", e)
                raise

            # 清理临时文件
            for tf in done_files:
                try:
                    tf.unlink()
                except OSError:
                    pass
                parts = tf.stem.split("_")
                pid = parts[2] if len(parts) >= 3 else parts[1]
                done_path = date_dir / f"_done_{pid}_{category}"
                try:
                    done_path.unlink()
                except OSError:
                    pass

        logger.info("Merge complete: %s", target_path)
        return target_path

    # ── 读取 ──────────────────────────────────────────────────────

    def read(self, date: str, category: str, symbols: list[str] | None = None,
             factors: list[str] | None = None) -> pd.DataFrame:
        """读取因子数据（DuckDB 只读查询）"""
        parquet_path = self.base_dir / date / f"{category}.parquet"
        if not parquet_path.exists():
            return pd.DataFrame()

        conn = self._get_connection()
        cols = ", ".join(f'"{f}"' for f in factors) if factors else "*"
        sql = f'SELECT {cols} FROM read_parquet(\'{parquet_path}\')'

        if symbols:
            index_col = self._get_index_column(conn, parquet_path)
            sym_str = ", ".join(f"'{s}'" for s in symbols)
            sql += f' WHERE "{index_col}" IN ({sym_str})'

        sql += f' ORDER BY "{index_col}"'

        try:
            return conn.execute(sql).fetchdf()
        except Exception as e:
            logger.error("Query failed: %s", e)
            return pd.DataFrame()

    def read_range(self, start: str, end: str, category: str,
                   symbols: list[str] | None = None) -> pd.DataFrame:
        """跨日期读取"""
        date_dirs = sorted(d for d in self.base_dir.iterdir()
                          if d.is_dir() and start <= d.name <= end)

        if not date_dirs:
            return pd.DataFrame()

        paths = [d / f"{category}.parquet" for d in date_dirs if (d / f"{category}.parquet").exists()]
        if not paths:
            return pd.DataFrame()

        conn = self._get_connection()
        paths_str = ", ".join(f"'{p}'" for p in paths)
        sql = f"SELECT * FROM read_parquet([{paths_str}], union_by_name=true)"

        if symbols:
            index_col = self._get_index_column(conn, paths[0])
            sym_str = ", ".join(f"'{s}'" for s in symbols)
            sql += f' WHERE "{index_col}" IN ({sym_str})'

        try:
            return conn.execute(sql).fetchdf()
        except Exception as e:
            logger.error("Range query failed: %s", e)
            return pd.DataFrame()

    # ── 存在性检查 ────────────────────────────────────────────────

    def exists(self, date: str, category: str) -> bool:
        return (self.base_dir / date / f"{category}.parquet").exists()

    def is_complete(self, date: str, categories: list[str]) -> bool:
        return all(self.exists(date, cat) for cat in categories)

    # ── 元数据 ────────────────────────────────────────────────────

    def write_meta(self, date: str, meta: dict) -> Path:
        date_dir = self.base_dir / date
        date_dir.mkdir(parents=True, exist_ok=True)
        meta_path = date_dir / "_meta.json"

        tmp_path = meta_path.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        os.replace(tmp_path, meta_path)

        return meta_path

    def read_meta(self, date: str) -> dict | None:
        meta_path = self.base_dir / date / "_meta.json"
        if not meta_path.exists():
            return None
        with open(meta_path) as f:
            return json.load(f)

    # ── 工具 ──────────────────────────────────────────────────────

    def list_dates(self) -> list[str]:
        if not self.base_dir.exists():
            return []
        return sorted(d.name for d in self.base_dir.iterdir() if d.is_dir() and d.name[0].isdigit())

    def list_categories(self, date: str) -> list[str]:
        date_dir = self.base_dir / date
        if not date_dir.exists():
            return []
        return sorted(f.stem for f in date_dir.glob("*.parquet") if not f.stem.startswith("_"))

    def cleanup_temps(self, date: str | None = None) -> int:
        """清理残留的临时文件"""
        dirs = [self.base_dir / date] if date else [d for d in self.base_dir.iterdir() if d.is_dir()]
        count = 0
        for d in dirs:
            for f in d.glob("_tmp_*"):
                try:
                    f.unlink()
                    count += 1
                except OSError:
                    pass
            for f in d.glob("_done_*"):
                try:
                    f.unlink()
                    count += 1
                except OSError:
                    pass
        if count:
            logger.info("Cleaned up %d temp files", count)
        return count

    # ── 内部方法 ──────────────────────────────────────────────────

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = duckdb.connect(database=":memory:")
            self._local.conn.execute(f"SET threads={self.duckdb_threads}")
            self._local.conn.execute(f"SET memory_limit='{self.duckdb_memory}'")
        return self._local.conn

    def _get_index_column(self, conn: duckdb.DuckDBPyConnection, parquet_path: Path) -> str:
        """获取 parquet 文件的索引列名"""
        # 读取列名
        df = pd.read_parquet(parquet_path)
        idx_name = df.index.name
        if idx_name:
            return idx_name
        # pandas 默认的索引列名
        if "__index_level_0__" in df.columns:
            return "__index_level_0__"
        # 常见索引列名
        for col in ("symbol", "code", "security", "index"):
            if col in df.columns:
                return col
        return df.columns[0] if len(df.columns) > 0 else "index"
