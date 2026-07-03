"""CLI 输出格式工具 — 表格/标题/摘要的统一打印入口。

提供 header()、section()、print_table()、summary()、done() 五个函数，
所有 CLI 命令统一使用它们替代裸 print()，保证输出风格一致。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.core.cli_utils import _print_table


def header(title: str, char: str = "=", width: int = 64) -> None:
    """打印段落标题，两侧用字符装饰，居中显示 title。"""
    pad = width - len(title) - 4
    left = pad // 2
    right = pad - left
    print()
    print(char * width)
    print(f"{char * left}  {title}  {char * right}")
    print(char * width)


def subheader(title: str) -> None:
    """打印小标题（灰色虚线分割）。"""
    print(f"\n  {title}")
    print(f"  {'─' * 40}")


def print_table(df: pd.DataFrame, title: str | None = None) -> None:
    """打印带可选标题的表格；空表时提示无数据。"""
    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        print("  （无数据）")
        return
    if title:
        print(f"\n  {title}")
    _print_table(df)


def summary(items: dict[str, Any], title: str | None = None) -> None:
    """打印键值对摘要，可选标题。"""
    if title:
        print(f"\n  {title}")
    for k, v in items.items():
        label = k.replace("_", " ").title()
        print(f"    {label}: {v}")


def done(msg: str = "完成") -> None:
    """打印完成标记。"""
    print(f"  ✓ {msg}")


def progress(current: int, total: int, label: str = "") -> str:
    """返回进度前缀字符串，统一用于循环中。"""
    base = f"  [{current}/{total}]"
    return f"{base} {label} " if label else f"{base} "


def kv(key: str, value: Any, indent: int = 2) -> None:
    """一行键值对，自动格式化。"""
    pad = " " * indent
    print(f"{pad}{key}: {value}")
