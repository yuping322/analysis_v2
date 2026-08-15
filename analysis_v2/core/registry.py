"""
Thread-safe Registry base class.

Each domain creates its own subclass with a dedicated ``_items`` dict::

    class FactorRegistry(Registry):
        _items: dict[str, FactorBase] = {}

        @classmethod
        def register(cls, name_or_cls, ...):
            ...

Subclasses automatically get ``get``, ``list``, ``has``, ``clear``.
"""

from __future__ import annotations

import threading
from typing import Any, ClassVar


class _RegistryMeta(type):
    """让 ``len(SomeRegistry)`` / ``"k" in SomeRegistry`` 在**类**上可用。

    ``__len__``/``__contains__`` 写成 ``@classmethod`` 是不生效的：Python 的
    特殊方法查找走 ``type(obj)``，对类对象而言那是元类，不是类自身，所以
    ``"k" in FactorRegistry`` 会 ``TypeError: argument of type 'type' is not
    iterable``。注册表全部以类方法形式使用（从不实例化），因此把这两个 dunder
    放到元类上才是它们本来的意图。
    """

    def __len__(cls) -> int:
        return len(cls.list())  # type: ignore[attr-defined]

    def __contains__(cls, name: str) -> bool:
        return bool(cls.has(name))  # type: ignore[attr-defined]


class Registry(metaclass=_RegistryMeta):
    """线程安全的注册表基类。

    子类只需定义自己的 ``_items`` 即可复用 register/get/list/has/clear。

    每个子类的 ``_items`` 是独立的 class attribute（Python 属性解析隔离），
    不会跨注册表污染。
    """

    _items: ClassVar[dict[str, Any]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def register(cls, name: str, item: Any) -> Any:
        with cls._lock:
            cls._items[name] = item
        return item

    @classmethod
    def get(cls, name: str) -> Any | None:
        with cls._lock:
            return cls._items.get(name)

    @classmethod
    def list(cls) -> list[str]:
        with cls._lock:
            return list(cls._items.keys())

    @classmethod
    def has(cls, name: str) -> bool:
        with cls._lock:
            return name in cls._items

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._items.clear()

