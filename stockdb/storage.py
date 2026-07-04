"""StockDB 存储层：LevelDB + msgpack。"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import msgpack

from stockdb._core import (
    DEFAULT_DB_PATH,
    IDX_PREFIX,
    IDX_SEP,
    decode_key,
    encode_key,
)
from stockdb.query import (
    iter_prefix_matches,
    parse_k1,
    parse_k2,
)

logger = logging.getLogger(__name__)


class _LocalPipeline:
    """本地批量操作管道。"""

    def __init__(self, db: StockDB):
        self.db = db
        self.ops: list[tuple[str, str, str, str]] = []

    def mget(self, table: str, k1: str, k2: str = "*") -> _LocalPipeline:
        self.ops.append(("get", table, k1, k2))
        return self

    def mvals(self, table: str, k1: str, k2: str = "*") -> _LocalPipeline:
        self.ops.append(("vals", table, k1, k2))
        return self

    def __call__(self) -> list[Any]:
        return [
            self.db.get_one(op[1], op[2], op[3]) if op[0] == "get" else self.db.vals(op[1], op[2], op[3])
            for op in self.ops
        ]

    def __iter__(self):
        return iter(self())

    def __await__(self):
        async def _async_wrapper():
            return self()
        return _async_wrapper().__await__()


class StockDB:
    """K-V 存储封装，兼容闭源 StockDB 的 key 设计。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        import leveldb

        self.path = Path(db_path)
        self._remove_stale_lock()
        self._db = leveldb.LevelDB(str(self.path))
        self._lock = threading.RLock()

    def _remove_stale_lock(self) -> None:
        lock = self.path / "LOCK"
        if lock.exists():
            try:
                lock.unlink()
            except OSError:
                pass

    # ----------------- 序列化 -----------------
    @staticmethod
    def _encode(value: Any) -> bytes:
        return msgpack.packb(value, use_bin_type=True)

    @staticmethod
    def _decode(raw: bytes | bytearray | None) -> Any:
        if raw is None:
            return None
        return msgpack.unpackb(bytes(raw), raw=False, strict_map_key=False)

    # ----------------- 基础 K-V -----------------
    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._db.Put(encode_key(key), self._encode(value))

    def get(self, *args: Any) -> Any | None:
        """
        支持两种调用：
            get("日k:600633:20260625")
            get("日k", "600633", "20260625")
        """
        if len(args) == 1 and isinstance(args[0], str) and args[0].count(":") >= 2:
            return self._get_single(args[0])
        if len(args) == 3:
            return self.get_one(args[0], args[1], args[2])
        if len(args) == 2:
            return self.get_one(args[0], args[1])
        if len(args) == 1:
            return self._get_single(args[0])
        raise ValueError("get() takes 1-3 arguments")

    def _get_single(self, key: str) -> Any | None:
        try:
            raw = self._db.Get(encode_key(key))
        except KeyError:
            return None
        if raw is None:
            return None
        return self._decode(raw)

    def vals(self, table: str, k1: str = "all:", k2: str = "*") -> list[Any]:
        """查询 value 列表。"""
        code_pattern = parse_k1(k1)
        q = parse_k2(k2)
        prefix = encode_key(f"{table}:")
        results: list[tuple[str, Any]] = []
        for ks, raw in iter_prefix_matches(self._db, prefix, table, code_pattern, q):
            results.append((ks, self._decode(raw)))
        results.sort(key=lambda x: x[0], reverse=q.desc)
        return [v for _, v in results]

    def pipe(self) -> _LocalPipeline:
        return _LocalPipeline(self)

    def get_one(self, table: str, k1: str, k2: str | None = None) -> Any | None:
        if k2:
            key = f"{table}:{self._strip_key_prefix(k1)}:{self._strip_key_prefix(k2)}"
        else:
            key = f"{table}:{self._strip_key_prefix(k1)}"
        return self.get(key)

    def len(self, table: str, k1: str = "all:", k2: str = "*") -> int:
        return len(self.keys(table, k1, k2))

    def keys(self, table: str, k1: str = "all:", k2: str = "*") -> list[str]:
        code_pattern = parse_k1(k1)
        q = parse_k2(k2)
        prefix = encode_key(f"{table}:")
        result: list[str] = []
        for ks, _ in iter_prefix_matches(self._db, prefix, table, code_pattern, q):
            result.append(ks)
        result.sort(reverse=q.desc)
        return result

    def delete(self, key: str) -> None:
        with self._lock:
            self._db.Delete(encode_key(key))

    def iter_prefix(self, prefix: str) -> list[tuple[str, Any]]:
        results: list[tuple[str, Any]] = []
        prefix_bytes = encode_key(prefix)
        for key, value in self._db.RangeIter(key_from=prefix_bytes):
            ks = decode_key(key)
            if not ks.startswith(prefix):
                break
            results.append((ks, self._decode(bytes(value))))
        return results

    def iter_all(self) -> list[tuple[str, Any]]:
        results: list[tuple[str, Any]] = []
        for key, value in self._db.RangeIter():
            ks = decode_key(key)
            results.append((ks, self._decode(bytes(value))))
        return results

    @staticmethod
    def _strip_key_prefix(s: str) -> str:
        if s.startswith("key:"):
            return s[4:]
        return s

    # ----------------- 批量写入 -----------------
    def put_many(self, items: dict[str, Any]) -> None:
        import leveldb

        with self._lock:
            batch = leveldb.WriteBatch()
            for key, value in items.items():
                batch.Put(encode_key(key), self._encode(value))
            self._db.Write(batch, sync=False)

    # ----------------- 索引管理 -----------------
    def build_index(self, table: str) -> None:
        """为表重建二级索引 kidx:表:k1:code\x1f完整key。"""
        prefix = f"{table}:"
        batch_items: dict[str, bytes] = {}
        for key, _ in self.iter_prefix(prefix):
            parts = key.split(":")
            if len(parts) != 3:
                continue
            _, code, _ = parts
            idx_key = f"{IDX_PREFIX}:{table}:k1:{code}{IDX_SEP}{key}"
            batch_items[idx_key] = b""
        if batch_items:
            self.put_many(batch_items)
        logger.info("built index for %s: %d entries", table, len(batch_items))

    def list_tables(self) -> dict[str, int]:
        tables: dict[str, int] = {}
        for key, _ in self.iter_all():
            if key.startswith(IDX_PREFIX + ":"):
                continue
            parts = key.split(":")
            table = parts[0] if parts else key[:20]
            tables[table] = tables.get(table, 0) + 1
        return tables

    def close(self) -> None:
        pass


def init(db_path: str | Path = DEFAULT_DB_PATH) -> StockDB:
    return StockDB(db_path)
