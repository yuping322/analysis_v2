"""因子存储引擎 - Parquet 读写 + DuckDB 查询 + 文件锁

支持两种模式:
1. 多进程模式: 子进程写临时文件 → 主进程 DuckDB 合并
2. 单进程模式: 直接写入 parquet 文件
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd

from analysis_v2.schemas.factor_schemas import FACTOR_BASE_SCHEMA

from ..config import FILE_LOCK_TIMEOUT, MERGE_LOCK_TIMEOUT
from ..field_mapping import normalize_symbols
from ..lock import FileLock, LockTimeoutError
from ..store.normalize import compat_after_read, normalize_for_storage

logger = logging.getLogger(__name__)


def _escape_sql_str(s: str | Path) -> str:
    """Escape single quotes in a string for safe SQL interpolation."""
    return str(s).replace("'", "''")


def _escape_sql_identifier(s: str) -> str:
    """Escape double quotes in an identifier for safe SQL interpolation."""
    return str(s).replace('"', '""')


class FactorStore:
    """因子存储引擎

    多进程写入流程:
        1. 每个进程写自己的临时 parquet 文件 (_tmp_{pid}_{category}.parquet)
        2. 写 .done 标记文件
        3. 主进程收集所有 .done，用 DuckDB 合并为最终文件
        4. 合并时加文件锁，防止多个合并进程冲突

    单进程写入流程:
        直接写入 parquet 文件，原子写入（先写 .tmp 再 rename）

    读取流程:
        DuckDB 只读查询最终 parquet 文件
    """

    def __init__(
        self,
        base_dir: str | Path,
        duckdb_threads: int = 4,
        duckdb_memory: str = "4GB",
    ):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.duckdb_threads = duckdb_threads
        self.duckdb_memory = duckdb_memory
        self._connections: dict[int, duckdb.DuckDBPyConnection] = {}

    _DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

    def _validate_date(self, date: str) -> None:
        if not self._DATE_PATTERN.match(date):
            raise ValueError(f"Invalid date format: {date!r}, expected YYYY-MM-DD")

    def _check_post_upsert_quality(
        self, data: pd.DataFrame, date: str, category: str
    ) -> None:
        """写入后轻量质量检查——仅 log warning，不阻塞写入。"""
        # 1. symbol 覆盖度
        n_symbols = data["symbol"].nunique() if "symbol" in data.columns else 0
        if n_symbols < 10:
            logger.warning(
                "[%s/%s] Coverage: only %d symbols (suspiciously low)",
                date,
                category,
                n_symbols,
            )
        # 2. 关键列 null 比率
        for col in ("close", "volume", "amount", "turnover_rate"):
            if col in data.columns:
                null_ratio = data[col].isna().mean()
                if null_ratio > 0.5:
                    logger.warning(
                        "[%s/%s] %s null ratio = %.0f%%",
                        date,
                        category,
                        col,
                        null_ratio * 100,
                    )
        # 3. 全 NaN 列
        all_nan = [c for c in data.columns if data[c].isna().all()]
        if all_nan:
            logger.warning(
                "[%s/%s] %d all-NaN columns: %s",
                date,
                category,
                len(all_nan),
                all_nan[:5],
            )

    def _date_dir(self, date: str) -> Path:
        """获取日期对应的目录（按年份分层：base_dir/YYYY/YYYY-MM-DD）"""
        self._validate_date(date)
        year = date[:4]
        path = (self.base_dir / year / date).resolve()
        if self.base_dir.resolve() not in path.parents:
            raise ValueError(f"Date path traversal detected: {date}")
        return path

    def get_date_dir(self, date: str) -> Path:
        """公共方法：获取日期对应的目录"""
        return self._date_dir(date)

    # ── 多进程写入 ──────────────────────────────────────────────

    def write_temp(
        self,
        date: str,
        category: str,
        data: pd.DataFrame,
        pid: int | None = None,
        schema: dict[str, str] | None = None,
    ) -> Path:
        """写入临时 parquet 文件（每个进程独立调用）"""
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"Expected pd.DataFrame, got {type(data).__name__}")
        data = normalize_for_storage(data, schema=schema)
        if data.empty:
            logger.warning(
                "Empty data for date=%s category=%s, skipping", date, category
            )
            return Path()

        date_dir = self._date_dir(date)
        date_dir.mkdir(parents=True, exist_ok=True)

        pid = pid or os.getpid()
        tmp_path = date_dir / f"_tmp_{pid}_{category}.parquet"

        atomic_path = tmp_path.with_suffix(".parquet.atomic")
        data.to_parquet(
            atomic_path, engine="pyarrow", compression="snappy", index=False
        )
        os.replace(atomic_path, tmp_path)

        done_path = date_dir / f"_done_{pid}_{category}"
        try:
            done_path.touch()
        except OSError:
            logger.error("Failed to create done marker: %s", done_path)
            tmp_path.unlink(missing_ok=True)
            raise

        logger.info("Wrote temp file: %s (%d rows)", tmp_path, len(data))
        return tmp_path

    def merge(self, date: str, category: str, pids: list[int] | None = None) -> Path:
        """合并临时文件为最终 parquet 文件（主进程调用，加文件锁）"""
        date_dir = self._date_dir(date)
        if not date_dir.exists():
            raise FileNotFoundError(f"Date directory not found: {date_dir}")

        # ─ 收集临时文件 ─
        tmp_pattern = f"_tmp_*_{category}.parquet"
        tmp_files = sorted(date_dir.glob(tmp_pattern))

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
            logger.warning(
                "No temp files found for date=%s category=%s", date, category
            )
            return Path()

        # ─ 收集已完成文件（有 .done 标记或旧文件无标记视为崩溃残留）─
        STALE_THRESHOLD = 120.0
        done_files = []
        found_pids = []
        missing_pids = []
        for tf in tmp_files:
            parts = tf.stem.split("_")
            pid = parts[2] if len(parts) >= 3 else parts[1]
            found_pids.append(pid)
            done_path = date_dir / f"_done_{pid}_{category}"
            if done_path.exists():
                done_files.append(tf)
            else:
                age = time.time() - tf.stat().st_mtime
                if age > STALE_THRESHOLD:
                    logger.warning(
                        "Stale temp file (%.0fs old) without .done marker, "
                        "treating as crashed-process residual: %s",
                        age,
                        tf,
                    )
                    done_files.append(tf)
                else:
                    missing_pids.append(pid)
                    logger.warning(
                        "Temp file %s has no .done marker (age=%.0fs). "
                        "Sub-process may still be running, skipping.",
                        tf,
                        age,
                    )

        if pids:
            # Check for PIDs with no temp file at all (completely missing)
            all_pids_set = set(str(p) for p in pids)
            found_pids_set = set(found_pids)
            completely_missing = all_pids_set - found_pids_set
            if completely_missing:
                logger.error(
                    "Merge for %s/%s: PIDs %s have no temp files. "
                    "Data from these sub-processes will be LOST.",
                    date,
                    category,
                    sorted(completely_missing),
                )
            if missing_pids:
                logger.error(
                    "Merge for %s/%s: PIDs %s missing .done markers. "
                    "Data from these sub-processes will be LOST.",
                    date,
                    category,
                    missing_pids,
                )

        if not done_files:
            raise RuntimeError(
                f"No completed temp files for date={date} category={category}"
            )

        target_path = date_dir / f"{category}.parquet"
        bak_path = date_dir / f"{category}.parquet.bak"
        lock_path = date_dir / f"_merge_{category}.lock"

        with FileLock(
            lock_path, timeout=MERGE_LOCK_TIMEOUT, allowed_base=self.base_dir
        ):
            # ─ 备份已有文件（在锁内，防止并发 merge 竞态）─
            if target_path.exists():
                os.replace(str(target_path), str(bak_path))

            logger.info("Merging %d temp files -> %s", len(done_files), target_path)

            conn = self._get_connection()
            paths_str = ", ".join(f"'{_escape_sql_str(f)}'" for f in done_files)

            index_name = self._get_index_column(conn, done_files[0])
            safe_index = _escape_sql_identifier(index_name)
            safe_target = _escape_sql_str(str(target_path))

            sql = f"""
                COPY (
                    SELECT * FROM read_parquet([{paths_str}], union_by_name=true)
                    ORDER BY "{safe_index}"
                ) TO '{safe_target}' (FORMAT PARQUET, COMPRESSION 'snappy')
            """

            try:
                conn.execute(sql)
                # Validate the output file is readable
                try:
                    safe_target_validate = _escape_sql_str(str(target_path))
                    conn.execute(
                        f"SELECT COUNT(*) FROM read_parquet('{safe_target_validate}')"
                    ).fetchone()
                except Exception as ve:
                    logger.error(
                        "Merge output validation failed for %s/%s: %s is corrupted",
                        date,
                        category,
                        target_path,
                    )
                    target_path.unlink(missing_ok=True)
                    if bak_path.exists():
                        os.replace(str(bak_path), str(target_path))
                    raise RuntimeError(
                        f"Merge produced corrupted output: {target_path}"
                    ) from ve
            except Exception as e:
                logger.error("Merge failed for %s/%s: %s", date, category, e)
                # 删除可能损坏的目标文件，恢复备份
                target_path.unlink(missing_ok=True)
                if bak_path.exists():
                    os.replace(str(bak_path), str(target_path))
                raise

            # ─ 清理临时文件和备份 ─
            bak_path.unlink(missing_ok=True)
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

    # ── 单进程写入 ──────────────────────────────────────────────

    def merge_and_write(
        self,
        date: str,
        new_data: pd.DataFrame,
        meta: dict | None = None,
        on: list[str] | None = None,
        preserve_old: list[str] | None = None,
        force: bool = False,
        category: str = "factors",
        schema: dict[str, str] | None = None,
    ) -> tuple[pd.DataFrame, Path]:
        """原子 merge + write：锁内读已有 → outer merge → 写入。

        整流程在一个文件锁内完成，消除读-改-写竞态。

        Args:
            date: 日期 YYYY-MM-DD
            new_data: 本次新计算数据
            meta: 可选的元数据 dict（写入时传递）
            on: merge 连接键
            preserve_old: 这些列不做 fillna（如主键列）
            force: True 时不读旧文件，直接用 new_data 覆盖
            category: 存储类别，对应 {category}.parquet，默认 "factors"

        Returns:
            (merged_df, file_path)
        """
        if not isinstance(new_data, pd.DataFrame):
            raise TypeError(f"Expected pd.DataFrame, got {type(new_data).__name__}")
        if on is None:
            on = ["date", "symbol"]
        if preserve_old is None:
            preserve_old = ["date", "symbol"]

        date_dir = self._date_dir(date)
        date_dir.mkdir(parents=True, exist_ok=True)

        lock_path = date_dir / f"_write_{category}.lock"
        max_retries = 3
        retry_delay = 1.0

        for attempt in range(max_retries):
            try:
                with FileLock(
                    lock_path, timeout=FILE_LOCK_TIMEOUT, allowed_base=self.base_dir
                ):
                    self._merge_write_inner(
                        date_dir,
                        date,
                        category,
                        new_data,
                        meta,
                        on,
                        preserve_old,
                        force,
                    )
                break
            except LockTimeoutError:
                if attempt < max_retries - 1:
                    logger.warning(
                        "[%s] Lock timeout on %s, retry %d/%d in %.1fs",
                        date,
                        category,
                        attempt + 1,
                        max_retries,
                        retry_delay,
                    )
                    time.sleep(retry_delay)
                    retry_delay *= 2
                else:
                    raise

        return self._merge_write_result

    def _merge_write_inner(
        self,
        date_dir: Path,
        date: str,
        category: str,
        new_data: pd.DataFrame,
        meta: dict | None,
        on: list[str],
        preserve_old: list[str],
        force: bool,
        schema: dict[str, str] | None = None,
    ) -> None:
        new_data = normalize_for_storage(new_data, primary_key=on, schema=schema)
        existing_path = date_dir / f"{category}.parquet"
        if existing_path.exists() and not force:
            try:
                old_df = compat_after_read(
                    pd.read_parquet(existing_path),
                    primary_key=on,
                    schema=schema,
                )
            except Exception as e:
                logger.error(
                    "[%s] Failed to read existing parquet (may be corrupted): %s",
                    date,
                    e,
                )
                corrupted_path = (
                    date_dir / f"{category}.corrupted.{int(time.time())}.parquet"
                )
                os.replace(str(existing_path), str(corrupted_path))
                logger.warning(
                    "[%s] Renamed corrupted file to %s, will overwrite with new data",
                    date,
                    corrupted_path,
                )
                old_df = pd.DataFrame(columns=preserve_old or ["date", "symbol"])
            merged = old_df.merge(new_data, on=on, how="outer", suffixes=("_old", ""))
            for col in old_df.columns:
                if col in preserve_old:
                    continue
                if col not in on and col not in new_data.columns:
                    old_col = f"{col}_old"
                    if old_col in merged.columns:
                        merged[col] = merged[old_col]
                        merged.drop(columns=[old_col], inplace=True)
            for col in new_data.columns:
                if col in preserve_old:
                    continue
                if col not in on:
                    old_col = f"{col}_old"
                    if old_col in merged.columns:
                        merged[col] = merged[col].fillna(merged[old_col])
                        merged.drop(columns=[old_col], inplace=True)
            data = merged
        else:
            data = new_data

        nan_cols = [
            c for c in data.columns if c not in preserve_old and data[c].isna().all()
        ]
        if nan_cols:
            data = data.drop(columns=nan_cols)
            logger.info(
                "[%s] Dropped %d all-NaN columns: %s",
                date,
                len(nan_cols),
                nan_cols[:5],
            )

        data = normalize_for_storage(data, primary_key=on, schema=schema)

        target = date_dir / f"{category}.parquet"
        tmp = date_dir / f"{category}.{uuid.uuid4().hex}.parquet.tmp"
        data.to_parquet(tmp, index=False, compression="snappy")
        os.replace(tmp, target)

        # Post-upsert quality gate
        self._check_post_upsert_quality(data, date, category)

        if meta is None:
            meta = {}
        meta["date"] = date
        meta["computed_at"] = datetime.now().isoformat()
        meta["row_count"] = len(data)
        factor_columns = [
            c
            for c in data.columns
            if c not in ("date", "symbol") and not c.startswith("raw_")
        ]
        meta["factor_count"] = len(factor_columns)
        meta["raw_data_columns"] = len(
            [c for c in data.columns if c.startswith("raw_")]
        )
        meta["columns"] = list(data.columns)
        meta["version"] = "2.0.0"

        if factor_columns:
            import hashlib

            col_str = "|".join(sorted(factor_columns))
            meta["columns_hash"] = hashlib.md5(col_str.encode()).hexdigest()[:16]

        meta_suffix = category if category != "factors" else None
        if meta_suffix:
            meta_path = date_dir / f"_meta_{meta_suffix}.json"
            meta_tmp = date_dir / f"_meta_{meta_suffix}.{uuid.uuid4().hex}.json.tmp"
        else:
            meta_path = date_dir / "_meta.json"
            meta_tmp = date_dir / f"_meta.{uuid.uuid4().hex}.json.tmp"
        with open(meta_tmp, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        os.replace(meta_tmp, meta_path)

        logger.info(
            "[WRITE] %s -> %s.parquet (%d rows, %d cols, pid=%d, ts=%s)",
            date,
            category,
            len(data),
            len(data.columns),
            os.getpid(),
            datetime.now().isoformat(),
        )
        self._merge_write_result = (data, target)

    def write(self, date: str, data: pd.DataFrame, meta: dict | None = None) -> Path:
        """直接写入因子结果。

        委托给 merge_and_write 以确保原子性 + 列保护 + 文件锁。
        如需强制覆盖请使用 force=True 调用 merge_and_write。
        """
        _, path = self.merge_and_write(date, data, meta=meta)
        return path

    def _write_impl(
        self, date_dir: Path, date: str, data: pd.DataFrame, meta: dict | None = None
    ) -> Path:
        lock_path = date_dir / "_write_factors.lock"
        with FileLock(lock_path, timeout=FILE_LOCK_TIMEOUT, allowed_base=self.base_dir):
            target = date_dir / "factors.parquet"

            data = normalize_for_storage(
                data,
                primary_key=["symbol", "date"],
                schema=FACTOR_BASE_SCHEMA,
                preserve_extra=True,
            )

            tmp = date_dir / f"factors.{uuid.uuid4().hex}.parquet.tmp"
            data.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, target)

        if meta is None:
            meta = {}
            meta["date"] = date
            meta["computed_at"] = datetime.now().isoformat()
        meta["row_count"] = len(data)
        factor_columns = [
            c
            for c in data.columns
            if c not in ("date", "symbol") and not c.startswith("raw_")
        ]
        meta["factor_count"] = len(factor_columns)
        meta["raw_data_columns"] = len(
            [c for c in data.columns if c.startswith("raw_")]
        )
        meta["columns"] = list(data.columns)
        meta["version"] = "2.0.0"

        # 添加简化的列哈希（用于检测变化）
        if factor_columns:
            import hashlib

            col_str = "|".join(sorted(factor_columns))
            meta["columns_hash"] = hashlib.md5(col_str.encode()).hexdigest()[:16]

        meta_path = date_dir / "_meta.json"
        meta_tmp = date_dir / f"_meta.{uuid.uuid4().hex}.json.tmp"
        with open(meta_tmp, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        os.replace(meta_tmp, meta_path)

        logger.info(
            "Wrote factors: %s (%d rows, %d factors)",
            target,
            len(data),
            meta["factor_count"],
        )
        return target

    # ── 直接写入（带 category）──────────────────────────────────

    def put(
        self,
        date: str,
        category: str,
        data: pd.DataFrame,
        meta: dict | None = None,
        schema: dict[str, str] | None = None,
    ) -> Path:
        """直接写入（带 category，原子写入 + 文件锁）"""
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"Expected pd.DataFrame, got {type(data).__name__}")
        date_dir = self._date_dir(date)
        date_dir.mkdir(parents=True, exist_ok=True)

        lock_path = date_dir / f"_write_{category}.lock"
        with FileLock(lock_path, timeout=FILE_LOCK_TIMEOUT, allowed_base=self.base_dir):
            target_path = date_dir / f"{category}.parquet"
            tmp = date_dir / f"{category}.{uuid.uuid4().hex}.parquet.tmp"
            data = normalize_for_storage(data, schema=schema)
            data.to_parquet(tmp, engine="pyarrow", compression="snappy", index=False)
            os.replace(tmp, target_path)

            full_meta = {
                "date": date,
                "computed_at": datetime.now().isoformat(),
                "row_count": len(data),
                "columns": list(data.columns),
            }
            factor_columns = [
                c
                for c in data.columns
                if c not in ("date", "symbol") and not c.startswith("raw_")
            ]
            full_meta["factor_count"] = len(factor_columns)
            full_meta["raw_data_columns"] = len(
                [c for c in data.columns if c.startswith("raw_")]
            )
            full_meta["version"] = "2.0.0"
            if factor_columns:
                import hashlib

                col_str = "|".join(sorted(factor_columns))
                full_meta["columns_hash"] = hashlib.md5(col_str.encode()).hexdigest()[
                    :16
                ]
            if meta:
                full_meta.update(meta)

            self.write_meta(date, full_meta)
            return target_path

    # ── 读取 ────────────────────────────────────────────────────

    def read(
        self,
        date: str,
        category: str,
        symbols: list[str] | None = None,
        factors: list[str] | None = None,
        raise_on_error: bool = True,
    ) -> pd.DataFrame:
        """读取因子数据（DuckDB 只读查询）

        Args:
            raise_on_error: True 时抛异常，False 时返回空 DataFrame
        """
        parquet_path = self._date_dir(date) / f"{category}.parquet"
        if not parquet_path.exists():
            return pd.DataFrame()

        conn = self._get_connection()
        safe_path = _escape_sql_str(str(parquet_path))
        safe_cols = (
            ", ".join(
                f'"{str(f).replace(chr(34), chr(34) + chr(34))}"' for f in factors
            )
            if factors
            else "*"
        )
        sql = f"SELECT {safe_cols} FROM read_parquet('{safe_path}')"

        try:
            if symbols:
                index_col = self._get_index_column(conn, parquet_path)
                safe_index = _escape_sql_identifier(index_col)
                placeholders = ", ".join("?" * len(symbols))
                sql += f' WHERE "{safe_index}" IN ({placeholders})'
                sql += f' ORDER BY "{safe_index}"'
                result = conn.execute(sql, symbols).fetchdf()
            else:
                result = conn.execute(sql).fetchdf()
            return compat_after_read(
                result, primary_key=["symbol", "date"], schema=FACTOR_BASE_SCHEMA
            )
        except Exception as e:
            logger.error("Query failed for %s/%s: %s", date, category, e, exc_info=True)
            if raise_on_error:
                raise
            return pd.DataFrame()

    def read_multi(
        self,
        date: str,
        priority: list[str] | None = None,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        """按优先级读取多个 parquet 文件，后面的文件覆盖前面的同名列。

        Args:
            date: 日期 YYYY-MM-DD
            priority: 文件名优先级列表（低→高），如 ["factors.parquet", "factors_v2.parquet"]。
                      后面的文件中同名列的值会覆盖前面的。
                      默认使用 config 中的 FACTOR_READ_ORDER。
            symbols: 可选的 symbol 过滤列表

        Returns:
            合并后的 DataFrame
        """
        from ..config import FACTOR_READ_ORDER

        if priority is None:
            priority = FACTOR_READ_ORDER

        date_dir = self._date_dir(date)
        if not date_dir.exists():
            return pd.DataFrame()

        all_cols: dict[str, pd.DataFrame] = {}
        base_frames: list[pd.DataFrame] = []
        global_frames: list[pd.DataFrame] = []  # symbol-less macro files

        # 从高优先级到低优先级遍历，高优先级的列先入 dict
        for fname in reversed(priority):
            path = date_dir / fname
            if not path.exists():
                continue
            try:
                df = compat_after_read(
                    pd.read_parquet(path),
                    primary_key=["symbol", "date"],
                    schema=FACTOR_BASE_SCHEMA,
                )
            except Exception as e:
                logger.warning("read_multi: failed to read %s: %s", path, e)
                continue

            if "symbol" not in df.columns:
                # 全局因子文件（无 symbol 列）：暂存，等在所有 per-symbol 文件合并完成后再广播
                global_frames.append(df)
                continue

            base_frames.append(df[["date", "symbol"]])

            for col in df.columns:
                if col in ("date", "symbol"):
                    continue
                if col not in all_cols:
                    all_cols[col] = df[["date", "symbol", col]].copy()

        # Also read any factors_*.parquet files that were NOT in the priority list.
        # This handles naming convention mismatches like factors_strategy_a.parquet
        # vs strategy_a.parquet (standalone scripts write the former, FactorStore.put the latter).
        priority_fnames = set(f for f in priority if (date_dir / f).exists())
        for fp in sorted(date_dir.glob("factors_*.parquet")):
            if fp.name in priority_fnames:
                continue  # Already read above
            try:
                df = compat_after_read(
                    pd.read_parquet(fp),
                    primary_key=["symbol", "date"],
                    schema=FACTOR_BASE_SCHEMA,
                )
            except Exception as e:
                logger.warning("read_multi glob: failed to read %s: %s", fp, e)
                continue
            if "symbol" not in df.columns:
                global_frames.append(df)
                continue
            base_frames.append(df[["date", "symbol"]])
            for col in df.columns:
                if col in ("date", "symbol"):
                    continue
                if col not in all_cols:
                    all_cols[col] = df[["date", "symbol", col]].copy()

        if not base_frames and not global_frames:
            return pd.DataFrame()

        # 构建基础 date-symbol 矩阵
        if base_frames:
            result = pd.concat(base_frames).drop_duplicates()
        else:
            # 仅有全局因子文件，无 per-symbol 文件 → 创建哑 symbol 占位行
            result = pd.DataFrame({"date": [date], "symbol": [""]})

        # 合并 per-symbol 因子列
        for coldf in all_cols.values():
            result = result.merge(coldf, on=["date", "symbol"], how="left")

        # 广播全局因子（无 symbol 列的文件）到所有 symbol
        symbols_in_result = (
            result["symbol"].unique().tolist() if "symbol" in result.columns else [""]
        )
        for gf in reversed(global_frames):
            for col in gf.columns:
                if col in ("date",):
                    continue
                if col in all_cols:
                    # 高优先级文件已有该列，跳过（priority 已在 reversed 循环中保证）
                    continue
                val = gf[col].iloc[0] if len(gf) > 0 else None
                if pd.notna(val):
                    result[col] = val

        if symbols:
            # 标准化 symbols 格式
            symbols_set = normalize_symbols(symbols)
            result = result[result["symbol"].isin(symbols_set)]

        return result

    def read_range(
        self,
        start: str,
        end: str,
        category: str,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        """跨日期读取"""
        if not self.base_dir.exists():
            return pd.DataFrame()

        date_dirs = []
        for year_dir in self.base_dir.iterdir():
            if (
                year_dir.is_dir()
                and year_dir.name.isdigit()
                and len(year_dir.name) == 4
            ):
                for d in year_dir.iterdir():
                    if d.is_dir() and start <= d.name <= end:
                        date_dirs.append(d)
        date_dirs.sort(key=lambda d: d.name)

        if not date_dirs:
            return pd.DataFrame()

        paths = [
            d / f"{category}.parquet"
            for d in date_dirs
            if (d / f"{category}.parquet").exists()
        ]
        if not paths:
            return pd.DataFrame()

        conn = self._get_connection()
        paths_str = ", ".join(f"'{_escape_sql_str(p)}'" for p in paths)
        sql = f"SELECT * FROM read_parquet([{paths_str}], union_by_name=true)"

        try:
            if symbols:
                index_col = self._get_index_column(conn, paths[0])
                safe_index = _escape_sql_identifier(index_col)
                placeholders = ", ".join("?" * len(symbols))
                sql += f' WHERE "{safe_index}" IN ({placeholders})'
                result = conn.execute(sql, symbols).fetchdf()
            else:
                result = conn.execute(sql).fetchdf()
            return compat_after_read(
                result, primary_key=["symbol", "date"], schema=FACTOR_BASE_SCHEMA
            )
        except Exception as e:
            logger.error("Range query failed: %s", e)
            return pd.DataFrame()

    # ── 存在性检查 ──────────────────────────────────────────────

    def exists(self, date: str, category: str = "factors") -> bool:
        try:
            return (self._date_dir(date) / f"{category}.parquet").exists()
        except (ValueError, TypeError):
            return False

    def is_complete(self, date: str, categories: list[str]) -> bool:
        return all(self.exists(date, cat) for cat in categories)

    def is_ready(self, date: str, category: str = "factors") -> bool:
        """检查是否可读取（文件存在且元数据完整）"""
        if not self.exists(date, category):
            return False
        meta = self.read_meta(date)

        if meta is None:
            logger.warning(
                "is_ready(%s/%s): parquet exists but no _meta.json, marking not ready",
                date,
                category,
            )
            return False
        return meta.get("status") != "failed"

    # ── 元数据 ──────────────────────────────────────────────────

    def write_meta(self, date: str, meta: dict) -> Path:
        date_dir = self._date_dir(date)
        date_dir.mkdir(parents=True, exist_ok=True)
        meta_path = date_dir / "_meta.json"

        tmp_path = meta_path.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        os.replace(tmp_path, meta_path)

        return meta_path

    def read_meta(self, date: str) -> dict | None:
        meta_path = self._date_dir(date) / "_meta.json"
        if not meta_path.exists():
            return None
        with open(meta_path) as f:
            return json.load(f)

    # ── 工具 ────────────────────────────────────────────────────

    def list_dates(self) -> list[str]:
        if not self.base_dir.exists():
            return []
        dates = []
        for year_dir in self.base_dir.iterdir():
            if (
                year_dir.is_dir()
                and year_dir.name.isdigit()
                and len(year_dir.name) == 4
            ):
                for d in year_dir.iterdir():
                    if d.is_dir() and d.name[0].isdigit():
                        dates.append(d.name)
        return sorted(dates)

    def list_categories(self, date: str) -> list[str]:
        date_dir = self._date_dir(date)
        if not date_dir.exists():
            return []
        return sorted(
            f.stem for f in date_dir.glob("*.parquet") if not f.stem.startswith("_")
        )

    def cleanup_temps(
        self, date: str | None = None, max_age_seconds: float = 300.0
    ) -> int:
        """清理残留的临时文件

        Args:
            max_age_seconds: 只清理超过此秒数的临时文件，防止误删正在运行的子进程文件
        """
        if date:
            dirs = [self._date_dir(date)]
        else:
            dirs = []
            for year_dir in self.base_dir.iterdir():
                if (
                    year_dir.is_dir()
                    and year_dir.name.isdigit()
                    and len(year_dir.name) == 4
                ):
                    for d in year_dir.iterdir():
                        if d.is_dir():
                            dirs.append(d)
        count = 0
        now = time.time()
        cleanup_patterns = [
            "_tmp_*",
            "_done_*",
            "*.parquet.tmp",
            "*.json.tmp",
            "*.parquet.bak",
            "_merge_*.lock",
            "_write_*.lock",
            "*.parquet.corrupted.*",
        ]
        for d in dirs:
            for pattern in cleanup_patterns:
                for f in d.glob(pattern):
                    try:
                        if now - f.stat().st_mtime > max_age_seconds:
                            f.unlink()
                            count += 1
                            logger.debug("Cleaned up temp file: %s", f)
                    except OSError:
                        pass
        if count:
            logger.info(
                "Cleaned up %d temp files (max_age=%.0fs)", count, max_age_seconds
            )
        return count

    def delete(self, date: str) -> bool:
        """删除指定日期的缓存"""
        date_dir = self._date_dir(date)
        if not date_dir.exists():
            return False
        import shutil

        shutil.rmtree(date_dir)
        logger.info("Deleted factor cache for %s", date)
        return True

    def invalidate(self, date: str, category: str | None = None) -> int:
        """删除指定日期/类别的缓存"""
        date_dir = self._date_dir(date)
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

    # ── 内部方法 ────────────────────────────────────────────────

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        tid = threading.get_ident()
        conn = self._connections.get(tid)
        if conn is None:
            conn = duckdb.connect(database=":memory:")
            conn.execute(f"SET threads={self.duckdb_threads}")
            conn.execute(f"SET memory_limit='{self.duckdb_memory}'")
            self._connections[tid] = conn
        return conn

    def _close_connection(self) -> None:
        tid = threading.get_ident()
        conn = self._connections.pop(tid, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _get_index_column(
        self, conn: duckdb.DuckDBPyConnection, parquet_path: Path
    ) -> str:
        """获取 parquet 文件的索引列名（仅读取元数据，不加载数据）"""
        safe_path = _escape_sql_str(str(parquet_path))
        result = conn.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{safe_path}')"
        ).fetchall()
        columns = [row[0] for row in result]
        # 优先使用已知的索引列名
        for col in ("symbol", "code", "security", "index"):
            if col in columns:
                return col
        # 检查是否有 __index_level_0__ 列（pandas 写入时带索引）
        if "__index_level_0__" in columns:
            return "__index_level_0__"
        return columns[0] if columns else "index"

    def close(self) -> None:
        """Close all DuckDB connections across all threads."""
        for tid, conn in list(self._connections.items()):
            try:
                conn.close()
            except Exception as e:
                logger.debug(
                    "close: DuckDB connection close failed for thread %s: %s", tid, e
                )
        self._connections.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception as e:
            logger.debug("__del__: cleanup failed: %s", e)

    def __enter__(self) -> FactorStore:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> Literal[False]:
        self.close()
        return False
