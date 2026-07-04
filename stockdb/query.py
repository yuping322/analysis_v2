"""StockDB 查询表达式解析。

支持闭源版全部 k1/k2 语法：
    k1: key:600633 | 600633 | 6* | all:
    k2: * | all: | key:20260625 | 20260625 | fwd:start,end | start<end | start>end
"""
from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryRange:
    start: str | None
    end: str | None
    desc: bool


@dataclass(frozen=True)
class KeySpec:
    code_pattern: str | None  # None 表示 all
    date_range: QueryRange


_K1_RE = re.compile(r"^key:(.+)$")
_K2_KEY_RE = re.compile(r"^key:(.+)$")
_K2_FWD_RE = re.compile(r"^fwd:([^,]+)(?:,(.+))?$")
_K2_RANGE_RE = re.compile(r"^([^\u003c\u003e]+)([\u003c\u003e])([^\u003c\u003e]+)$")


def parse_k1(k1: str) -> str | None:
    """返回 code 的 fnmatch 通配模式；None 表示全部。"""
    k1 = k1.strip()
    if not k1 or k1 == "all:" or k1 == "*":
        return None
    m = _K1_RE.match(k1)
    if m:
        return m.group(1)
    return k1


def parse_k2(k2: str) -> QueryRange:
    """解析 k2 范围表达式。"""
    k2 = k2.strip()
    if not k2 or k2 == "*" or k2 == "all:":
        return QueryRange(None, None, False)

    m = _K2_KEY_RE.match(k2)
    if m:
        v = m.group(1)
        return QueryRange(v, v, False)

    m = _K2_FWD_RE.match(k2)
    if m:
        start, end = m.group(1), m.group(2)
        return QueryRange(start, end, False)

    m = _K2_RANGE_RE.match(k2)
    if m:
        left, op, right = m.group(1), m.group(2), m.group(3)
        if op == "<":
            return QueryRange(left, right, False)
        return QueryRange(right, left, True)

    # 默认按精确 key
    return QueryRange(k2, k2, False)


def match_key(key: str, table: str, code_pattern: str | None, q: QueryRange) -> bool:
    """判断 key 是否符合 table + code 模式 + 日期范围。"""
    if not key.startswith(f"{table}:"):
        return False
    parts = key.split(":")
    if len(parts) != 3:
        return False
    _, code, date = parts
    if code_pattern is not None and not fnmatch.fnmatch(code, code_pattern):
        return False
    if q.start is not None and date < q.start:
        return False
    if q.end is not None and date > q.end:
        return False
    return True


def sorted_results(keys: list[str], desc: bool) -> list[str]:
    return sorted(keys, reverse=desc)


def parse_table_key(table_key: str) -> tuple[str, str, str]:
    """把 '日k:600633:20260625' 解析为 (table, code, date)。"""
    parts = table_key.split(":")
    if len(parts) != 3:
        raise ValueError(f"invalid table key: {table_key}")
    return parts[0], parts[1], parts[2]


def iter_prefix_matches(
    db,
    prefix: bytes,
    table: str,
    code_pattern: str | None,
    q: QueryRange,
) -> Iterator[tuple[str, bytes]]:
    """使用底层 RangeIter 按前缀扫描并过滤。"""
    for key, value in db.RangeIter(key_from=prefix):
        ks = key.decode("utf-8", errors="replace")
        if not ks.startswith(table + ":"):
            break
        parts = ks.split(":")
        if len(parts) != 3:
            continue
        _, code, date = parts
        if code_pattern is not None and not fnmatch.fnmatch(code, code_pattern):
            continue
        if q.start is not None and date < q.start:
            continue
        if q.end is not None and date > q.end:
            continue
        yield ks, bytes(value)
