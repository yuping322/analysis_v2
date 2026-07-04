"""核心工具与常量。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Final

DEFAULT_PORT: Final[int] = 7899
DEFAULT_HOST: Final[str] = "127.0.0.1"
DEFAULT_DB_PATH: Final[Path] = Path("data")

# key 分隔符：闭源版实际存储的 key 形如 日k:code:date / 分钟k:code:datetime
KEY_SEP: Final[str] = ":"

# 索引键前缀与分隔符（与闭源版一致：kidx:表:k1:code\x1f完整key）
IDX_PREFIX: Final[str] = "kidx"
IDX_SEP: Final[str] = "\x1f"


def encode_key(key: str | bytes) -> bytes:
    return key.encode("utf-8") if isinstance(key, str) else key


def decode_key(key: bytes | bytearray) -> str:
    return bytes(key).decode("utf-8", errors="replace")


def ensure_int_date(date_val: int | str) -> int:
    return int(date_val)


def normalize_code(raw: str) -> str:
    return (
        str(raw or "")
        .strip()
        .lower()
        .replace("sz", "")
        .replace("sh", "")
        .replace(".", "")
    )


def is_valid_code(code: str) -> bool:
    return len(code) == 6 and code.isdigit()


def stringify_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        import json

        return json.dumps(value, ensure_ascii=False)
    return str(value)
