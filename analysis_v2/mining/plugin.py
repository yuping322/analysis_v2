"""Plugin 注册器 — 轻量接口契约。

Plugin 是一个 Python 函数，签名约定：
    def produce(panel, **kwargs) -> pd.DataFrame | None
        - panel:    PanelContextView
        - kwargs:   来自 register_plugin 默认参数 + 调用方 overrides
        - 返回:     宽表因子 (date × symbol)，或 None（表示本次未产出）

注册方式：
    from analysis_v2.mining.plugin import register_plugin

    @register_plugin("ts_ema_macd", direction="01_time_series",
                     description="20/60 EMA 距离",
                     ema_fast=20, ema_slow=60, return_horizon=5)
    def produce(panel, ema_fast=20, ema_slow=60, return_horizon=5):
        close = panel.column_wide("close")
        f = (ema(close, ema_fast) - ema(close, ema_slow)) / ema(close, ema_slow)
        ...
        return f

调用方式（手动）：
    from analysis_v2.mining.plugin import run_plugin
    factor = run_plugin("ts_ema_macd", panel, ema_fast=10)

自动加载：
    from analysis_v2.mining.plugin import auto_discover
    n = auto_discover("analysis_v2.plugins")  # 扫描目录并 import 触发注册
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import pathlib
import sys
from typing import Any, Callable, Iterable

logger = logging.getLogger("analysis_v2.plugin")

# Phase 2 桥接: 同时进入 FactorRegistry, 完整迁移后会删除
from analysis_v2.factors.base import FactorRegistry  # noqa: E402
from analysis_v2.factors.panel_base import PanelFactorBase  # noqa: E402


class _PluginEntry:
    """插件条目，存储函数 + 元数据。"""

    __slots__ = ("fn", "name", "direction", "description", "params", "source_path")

    def __init__(
        self,
        fn: Callable,
        name: str,
        direction: str,
        description: str,
        params: dict[str, Any],
        source_path: str = "",
    ):
        self.fn = fn
        self.name = name
        self.direction = direction
        self.description = description
        self.params = params
        self.source_path = source_path

    def __repr__(self) -> str:
        return f"<Plugin {self.name} dir={self.direction!r} params={list(self.params)}>"


_PLUGINS: dict[str, _PluginEntry] = {}


def register_plugin(
    name: str,
    direction: str = "",
    description: str = "",
    **default_params: Any,
) -> Callable:
    """装饰器：把一个函数注册成 plugin。

    Args:
        name: 唯一 plugin 名
        direction: 方向标签（建议 "01_time_series" / "03_gnn" / ...）
        description: 简要说明
        **default_params: 默认参数，会传给 fn
    """
    def deco(fn: Callable) -> Callable:
        if name in _PLUGINS:
            logger.warning("Plugin '%s' already registered, overwriting", name)
        try:
            source_path = str(pathlib.Path(fn.__code__.co_filename).resolve())
        except Exception:  # noqa: BLE001
            source_path = ""
        entry = _PluginEntry(
            fn=fn,
            name=name,
            direction=direction,
            description=description,
            params=dict(default_params),
            source_path=source_path,
        )
        _PLUGINS[name] = entry
        fn._plugin_entry = entry  # 保留 metadata

        # ── Phase 2 桥接: 动态构造 PanelFactorBase 子类并注册到 FactorRegistry ──
        # category 从 direction 解析: "01_time_series" -> "time_series"
        if "_" in direction:
            category = direction.split("_", 1)[-1]
        elif direction:
            category = direction
        else:
            category = "legacy_plugin"

        def _produce(self, panel, **kwargs):
            merged = {**default_params, **kwargs}
            return fn(panel, **merged)

        legacy_cls = type(
            f"{name}_LegacyPlugin",
            (PanelFactorBase,),
            {
                "name": name,
                "category": category,
                "description": description,
                "group": direction,
                "produce": _produce,
            },
        )
        try:
            FactorRegistry.register(name, legacy_cls, aliases=None)
        except Exception as exc:  # noqa: BLE001
            logger.debug("FactorRegistry.register(%s) skipped: %s", name, exc)

        logger.debug("Registered plugin '%s' (direction=%s)", name, direction)
        return fn
    return deco


def get_plugin(name: str) -> Callable:
    """获取已注册的 plugin 函数。"""
    if name not in _PLUGINS:
        raise KeyError(
            f"Plugin '{name}' not found. Available: {sorted(_PLUGINS.keys())}"
        )
    return _PLUGINS[name].fn


def get_plugin_entry(name: str) -> _PluginEntry:
    if name not in _PLUGINS:
        raise KeyError(
            f"Plugin '{name}' not found. Available: {sorted(_PLUGINS.keys())}"
        )
    return _PLUGINS[name]


def list_plugins(direction: str | None = None) -> list[str]:
    """列出已注册的 plugin 名称。"""
    if direction is None:
        return sorted(_PLUGINS.keys())
    return sorted(
        name for name, e in _PLUGINS.items() if e.direction == direction
    )


def list_plugin_directions() -> list[str]:
    """列出所有 plugin 方向（去重，按字母序）。"""
    return sorted({e.direction for e in _PLUGINS.values() if e.direction})


def plugin_count() -> int:
    return len(_PLUGINS)


def list_plugin_entries(direction: str | None = None) -> list[_PluginEntry]:
    items = list(_PLUGINS.values())
    if direction is not None:
        items = [e for e in items if e.direction == direction]
    return sorted(items, key=lambda e: e.name)


def run_plugin(name: str, panel, **overrides: Any) -> Any:
    """运行一个 plugin。

    Phase 2 桥接: 优先走 FactorRegistry (PanelFactorBase.compute_batch(panel_view=...)),
    若未注册 (ValueError) 则 fallback 到 _PLUGINS 旧路径。
    """
    try:
        factor = FactorRegistry.get(name)
        if isinstance(factor, PanelFactorBase):
            return factor.compute_batch(panel_view=panel, **overrides)
    except ValueError:
        pass
    entry = get_plugin_entry(name)
    params = {**entry.params, **overrides}
    return entry.fn(panel, **params)


def unregister_plugin(name: str) -> bool:
    """注销 plugin（用于测试隔离）。"""
    return _PLUGINS.pop(name, None) is not None


def reset_plugins() -> None:
    """清空所有 plugin 注册（用于测试）。"""
    _PLUGINS.clear()


# ════════════════════════════════════════════════════════════════════════════
# 自动发现
# ════════════════════════════════════════════════════════════════════════════


def _try_import(module_name: str) -> bool:
    """尝试 import 一个模块，失败返回 False。"""
    try:
        importlib.import_module(module_name)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("Skip import %s: %s", module_name, exc)
        return False


def auto_discover(directory: str | pathlib.Path) -> int:
    """遍历目录下 .py 文件并 import，触发 @register_plugin。

    Args:
        directory: 包含 plugin 文件的目录（绝对路径或相对 cwd）

    Returns:
        新加载的 plugin 数量
    """
    directory = pathlib.Path(directory).resolve()
    if not directory.exists():
        logger.warning("Plugin directory does not exist: %s", directory)
        return 0
    n_before = len(_PLUGINS)

    # 推断包名 — 假设 plugins 在 analysis_v2/plugins 下
    # 1) 先尝试作为 analysis_v2.plugins.<stem> 导入
    # 2) 失败时尝试以 file path 形式加载
    stem = directory.name
    parent_stem = directory.parent.name

    # 顶层 .py
    for f in sorted(directory.glob("*.py")):
        if f.name.startswith("_") or f.name in ("controllib.py", "plugin.py", "__init__.py"):
            continue
        if not _try_import_variants(f, directory, stem, parent_stem):
            continue

    # 子目录（每个子目录代表一个方向；下划线开头视为私有，跳过）
    for sub in sorted(directory.iterdir()):
        if not sub.is_dir() or sub.name == "__pycache__":
            continue
        if sub.name.startswith("_") and sub.name != "_examples":
            # _examples 是公开的 examples 目录（约定）
            continue
        for f in sorted(sub.glob("*.py")):
            if f.name.startswith("_") or f.name == "__init__.py":
                continue
            if not _try_import_variants(f, sub, sub.name, directory.name):
                continue

    n_after = len(_PLUGINS)
    logger.info(
        "auto_discover(%s): loaded %d plugins (total %d)",
        directory, n_after - n_before, n_after,
    )
    return n_after - n_before


def _try_import_variants(
    f: pathlib.Path,
    pkg_dir: pathlib.Path,
    *name_hints: str,
) -> bool:
    """加载 plugin 文件并触发 @register_plugin。

    关键：每次都用 unique name + spec_from_file_location 重新执行模块代码，
    否则 importlib.import_module 走缓存路径不会重新触发装饰器，
    reset_plugins() 后就注册不上了。
    """
    import uuid as _uuid
    stem = f.stem

    # 形式 1：unique name 文件路径（每次重新执行）— 首选
    unique_name = f"_plugin_runtime_{stem}_{_uuid.uuid4().hex[:12]}"
    spec = importlib.util.spec_from_file_location(unique_name, str(f))
    if spec and spec.loader:
        try:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[unique_name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            return True
        except Exception as exc:  # noqa: BLE001
            import traceback as _tb
            logger.debug("File import failed for %s:\n%s", f, _tb.format_exc())
            # 不 return，继续尝试 named import

    # 形式 2：named import 兜底（如果 spec 失败）
    candidates: list[str] = []
    candidates.append(f"analysis_v2.plugins.{stem}")
    if len(name_hints) >= 1:
        candidates.append(f"analysis_v2.plugins.{name_hints[0]}.{stem}")
    if len(name_hints) >= 2:
        candidates.append(f"analysis_v2.plugins.{name_hints[1]}.{name_hints[0]}.{stem}")

    seen: set[str] = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if _try_import(c):
            return True
    return False


__all__ = [
    "register_plugin",
    "get_plugin",
    "get_plugin_entry",
    "list_plugins",
    "list_plugin_directions",
    "list_plugin_entries",
    "plugin_count",
    "run_plugin",
    "unregister_plugin",
    "reset_plugins",
    "auto_discover",
]
