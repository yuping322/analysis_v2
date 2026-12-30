"""数据源上下文管理（`DataSourceContext`）与实时行情 Mixin 协议
（`RealTimeMixin`）——P6-A3 从 `analysis_v2/data/abstract_data_source.py`
迁出。

迁移理由：`DataSourceContext` 被 77 处非旧栈生产代码引用（`factors/`、
`signals/`、`timing_engine/`、`cli_commands/` 等），但它本身跟旧栈
`AbstractDataSource` 的耦合很浅——无默认数据源时的兜底已经是
`data.build_production_view()`（P5 读取切换），不是旧栈
`AutoDataSource`。继续让它住在 98KB 的 `abstract_data_source.py` 里，会
让"删除旧栈"这件事被这一个类的 77 处引用永久卡住。`core/` 是 Layer 0，
`data`/`data_download` 都在它之上，搬到这里是唯一不违反 CLAUDE.md 单向
依赖规则（Layer N → Layer N-1）的位置。

数据源句柄的类型引用只在 `TYPE_CHECKING` 下（配合模块顶部
`from __future__ import annotations`），不产生运行时循环依赖——运行时
`DataSourceContext` 从不检查类型，只接受鸭子类型的实例。2026-08-13 起标注
写作 `core/types.py::DataSourceLike`（原为旧栈 `AbstractDataSource`）。

迁出后 `abstract_data_source.py` 一度保留 re-export 以免 77 处引用点跟着改；
该文件已于 2026-08-13 物理删除，引用点统一改指
`from analysis_v2.data.context import DataSourceContext`（或
`from analysis_v2.data import DataSourceContext`，后者仍在转手本模块）。

**过渡期技术债（如实标记，不是本次要解决的范围）**：`get_data_source()`
的懒加载兜底仍然函数体内部 lazy import
`analysis_v2.data.session_cache.SessionDataSource`——`session_cache.py`
本身对旧栈四个计划删除的文件零依赖（P6-A4 已核实），这处引用不阻塞
删除计划，属于可选整理。`create_realtime_source()` 的 mootdx 分支已经
在 P6-Mootdx 期间改成 `data_v2.sources.mootdx.MootdxLiveSource`，不再
引用旧栈 `mootdx_adapter.py`。`get_commercial_symbols` 也已经在 P6-A4
期间跟着 `stock_pools` 一起搬进 `data/stock_pools.py`。见
`tests/test_architecture.py::ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES`
里这个文件的条目。
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.core.factor_cache import FactorCache

if TYPE_CHECKING:
    from collections.abc import Callable

    from analysis_v2.core.types import DataSourceLike as AbstractDataSource

    from . import View


class RealTimeMixin:
    """第十四类：实时行情推送

    提供逐笔成交、实时快照的订阅/取消订阅接口。
    这是一个可选 Mixin，非默认实现。数据源适配器可以选择性地继承它。
    """

    def connect(self) -> bool:
        """建立实时数据连接"""
        msg = "Real-time not supported by this data source"
        raise NotImplementedError(msg)

    def disconnect(self) -> None:
        """断开实时数据连接"""
        msg = "Real-time not supported by this data source"
        raise NotImplementedError(msg)

    def is_connected(self) -> bool:
        """检查实时连接状态"""
        return False

    def subscribe_ticks(
        self,
        symbols: list[str],
        on_tick: Callable[[str, pd.DataFrame], None],
    ) -> None:
        """订阅逐笔成交数据"""
        msg = "Real-time not supported by this data source"
        raise NotImplementedError(msg)

    def subscribe_quotes(
        self,
        symbols: list[str],
        on_quote: Callable[[str, pd.DataFrame], None],
    ) -> None:
        """订阅实时快照（5档行情）"""
        msg = "Real-time not supported by this data source"
        raise NotImplementedError(msg)

    def unsubscribe(self, symbols: list[str] | None = None) -> None:
        """取消订阅"""
        msg = "Real-time not supported by this data source"
        raise NotImplementedError(msg)


class DataSourceContext:
    """数据源上下文管理器

    管理每个线程独立的数据源实例。
    - 主线程 set_data_source 时记录全局默认值
    - 子线程首次 get 时自动创建 SessionDataSource（懒加载工厂）
    - 子线程随后可通过 set 切换自己的数据源，互不干扰

    懒加载工厂：
    - 通过 set_session_factory() 设置 factory 函数
    - factory 返回 (base_ds, symbols, end_date) 元组
    - SessionDataSource 由工厂内部自动创建并缓存
    """

    _global_default: AbstractDataSource | View | None = None
    _global_lock = threading.Lock()
    _local = threading.local()
    _default_session_factory: (
        Callable[[], tuple[AbstractDataSource | View, list[str], str]] | None
    ) = None

    @classmethod
    def set_data_source(cls, data_source: AbstractDataSource | View) -> None:
        """设置当前线程的数据源实例。"""
        cls._local._data_source = data_source
        if threading.current_thread() is threading.main_thread():
            with cls._global_lock:
                cls._global_default = data_source

    @classmethod
    def is_initialized(cls) -> bool:
        """检查数据源是否已显式初始化。

        Returns:
            True 如果当前线程已设置数据源或全局默认值已配置
        """
        ds = getattr(cls._local, "_data_source", None)
        if ds is not None:
            return True
        with cls._global_lock:
            return cls._global_default is not None

    @classmethod
    def get_data_source(cls) -> AbstractDataSource | View:
        """获取当前线程的数据源实例。

        优先级：
        1. 当前线程已设置的数据源
        2. 全局默认值（主线程 set 后被子线程继承）
        3. 懒加载 SessionDataSource（通过 set_session_factory 设置工厂）
        4. 回退 `data_v2.build_production_view()`（P5 读取切换，2026-08-06；
           原来回退 `AutoDataSource`——用户明确决定不保留联网兜底，一次做好，
           这条全局默认值也一并切，不留旧路径）
        """
        ds = getattr(cls._local, "_data_source", None)
        if ds is not None:
            return ds
        # 子线程首次访问时使用主线程设置的全局默认源
        with cls._global_lock:
            g_ds = cls._global_default
        if g_ds is not None:
            cls._local._data_source = g_ds
            return cls._local._data_source
        # 懒加载 SessionDataSource（通过工厂自动创建）
        if cls._default_session_factory is not None:
            from .session_cache import SessionDataSource

            base_ds, symbols, end_date = cls._default_session_factory()
            cls._local._data_source = SessionDataSource(
                base_ds, symbols, end_date=end_date
            )
            with cls._global_lock:
                cls._global_default = cls._local._data_source
            return cls._local._data_source
        # 无默认源时自动创建 View（P5：只读本地缓存，不联网）
        from . import build_production_view

        cls._local._data_source = build_production_view()
        with cls._global_lock:
            cls._global_default = cls._local._data_source
        return cls._local._data_source

    @classmethod
    def set_session_factory(
        cls,
        factory: Callable[[], tuple[AbstractDataSource | View, list[str], str]] | None,
    ) -> None:
        """设置 SessionDataSource 懒加载工厂。

        factory 应返回 (base_ds, symbols, end_date) 元组，
        SessionDataSource(base_ds, symbols, end_date=date) 由工厂内部创建。

        用法:
            DataSourceContext.set_session_factory(my_factory)

        设置后，首次调用 get_data_source() 且无已设数据源时，
        会通过 factory 自动创建 SessionDataSource 并缓存。
        """
        cls._default_session_factory = factory

    @classmethod
    def reset(cls) -> None:
        """Release the thread's source, including any default it published."""
        source = getattr(cls._local, "_data_source", None)
        if hasattr(cls._local, "_data_source"):
            del cls._local._data_source
        if threading.current_thread() is threading.main_thread():
            with cls._global_lock:
                if cls._global_default is source:
                    cls._global_default = None

    @classmethod
    def create_realtime_source(cls, source: str = "mootdx", **kwargs: Any) -> Any:
        """创建支持实时行情的数据源实例。

        Args:
            source: 数据源名称（当前仅 "mootdx" 支持）
            **kwargs: 传递给构造函数的参数

        Returns:
            实现了 RealTimeMixin 的数据源实例

        Raises:
            DataSourceUnavailableError: 数据源不存在或不支持实时行情
        """
        if source == "mootdx":
            from .sources.mootdx import MootdxLiveSource

            ds = MootdxLiveSource(**kwargs)
        else:
            from analysis_v2.core.exceptions import (
                DataSourceUnavailableError,
            )

            msg = f"数据源 '{source}' 不存在或不支持实时行情。当前仅 'mootdx' 可用"
            raise DataSourceUnavailableError(msg)

        if not isinstance(ds, RealTimeMixin):
            from analysis_v2.core.exceptions import (
                DataSourceUnavailableError,
            )

            msg = f"数据源 '{source}' 未实现 RealTimeMixin，无法提供实时行情"
            raise DataSourceUnavailableError(msg)
        return ds

    @classmethod
    @contextmanager
    def temporary_data_source(cls, data_source: AbstractDataSource) -> Any:
        """临时切换数据源（上下文管理器），退出时自动恢复。

        用法:
            with DataSourceContext.temporary_data_source(my_ds):
                ...  # 此范围内使用 my_ds
        """
        original = getattr(cls._local, "_data_source", None)
        try:
            cls.set_data_source(data_source)
            yield
        finally:
            if original is not None:
                cls.set_data_source(original)
            else:
                cls.reset()


def _default_session_factory_impl() -> tuple[AbstractDataSource | View, list[str], str]:
    """默认懒加载工厂：使用 commercial symbols + 今日日期。

    P5 读取切换（2026-08-06）：`base_ds` 原来是 `AutoDataSource`，现在改成
    `data_v2.build_production_view()`——这是 `get_data_source()` 无显式
    数据源时命中最多的真实默认路径（`SessionDataSource` 懒加载工厂），
    不能漏改，否则"全局默认值切到 View"只是名义上的。

    P6-A4（2026-08-07）：`get_commercial_symbols` 必须显式传
    `source=base_ds`，不能让它自己走 `DataSourceContext.get_data_source()`
    ——这个函数本身就是 `get_data_source()` 在没有已缓存数据源时的懒加载
    兜底，此刻 `_local._data_source`/`_global_default` 都还没写入，
    `get_commercial_symbols()` 内部再调用一次 `get_data_source()` 会重新
    命中这同一个工厂函数，死循环（`stock_pools.py` 搬进 `core/` 之前，
    这条路径靠 `analysis_v2.data.__getattr__` 的 `_GETTING_ATTR` 重入
    保护挡住、退化成一个不会无限递归的 AttributeError；直接用
    `DataSourceContext` 之后不再经过那层保护，必须显式断开）。
    """
    from . import build_production_view
    from .stock_pools import get_commercial_symbols

    base_ds = build_production_view()
    symbols = get_commercial_symbols(source=base_ds)
    end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
    return base_ds, symbols, end_date


# 自动初始化默认工厂
DataSourceContext.set_session_factory(_default_session_factory_impl)
FactorCache.set_source_getter(DataSourceContext.get_data_source)
