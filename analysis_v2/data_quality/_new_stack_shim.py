"""把新栈 `data/sources/` 的 Source 包成 data_quality 期待的旧 adapter 形状。

## 为什么需要这一层

`data_quality/` 的多源交叉对拍（`compare`/`trust`/`validation`/`spot_check`）
是按旧栈 adapter 的接口写的：拿一个对象，调它的 `get_stock_daily(symbol,
start_date=..., end_date=...)` 这类**按方法名区分表**的接口。

新栈 Source 的接口形状不同——`fetch(table, start, end, symbols)`，**表名是
参数**，一个方法覆盖全部表。旧栈 adapter 于 2026-08-12 全部退役后，
`sources.py::_discover_adapters()`（扫 `data/*_adapter.py`）就再也发现不到
akshare/tushare，交叉对拍只剩 1 个源（newsnow，还不是行情源），功能实际失效。

两种接线方式：改写全部 QA 调用点去适配 `fetch()`，或者加一层薄适配把新栈
包成旧形状。选后者——QA 侧有 5 个模块、十几处调用点，`ComparisonConfig`
的 `method` 字段还被当成注册键用（`compare_sources_cli` 的 `ALL_CONFIGS`、
`source_registry._METHOD_QA_PREFERRED`），改写面远大于这一层的成本，而
对拍逻辑本身跟取数接口无关。

## 方法名 → 表名怎么来的

不是这里手写映射表，而是复用 `schemas` 契约层已有的
`CacheTable.provider_method`——"这张表由哪个数据源方法产出"本来就声明在那里
（`schemas/contracts/*.py`），这里只是把它反过来查。所以新增一张表时这一层
不需要跟着改。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


def _method_to_table() -> dict[str, str]:
    """`provider_method` → 表名。由 schemas 契约层派生，不手写。"""
    from analysis_v2.schemas import TABLES  # noqa: PLC0415

    out: dict[str, str] = {}
    for name, table in TABLES.list_all().items():
        if table.provider_method:
            # 同一个方法名对应多张表时保留第一个（按表名排序稳定）——QA 对拍
            # 只关心"这个方法能不能取到数"，不做多表聚合。
            out.setdefault(table.provider_method, name)
    return out


class _SourceAdapter:
    """把一个新栈 Source 包成"有一堆 get_xxx 方法"的对象。

    只实现 QA 路径实际用到的形状：`is_available()` + 按 `provider_method`
    动态生成的取数方法。不是通用适配器，也不打算长成一个——新栈的正式接口
    是 `fetch(table, ...)`，这里只服务于 data_quality 的历史调用形状。
    """

    def __init__(self, name: str, source: Any) -> None:
        self.name = name
        self._source = source

    def is_available(self) -> bool:
        probe = getattr(self._source, "validate_token", None)
        if probe is None:
            return True
        try:
            probe()
        except Exception as e:  # 探针失败即视为不可用，原因记日志
            logger.debug("%s unavailable: %s", self.name, e)
            return False
        return True

    def __getattr__(self, method: str) -> Callable[..., pd.DataFrame]:
        if not method.startswith("get_"):
            raise AttributeError(method)
        table = _method_to_table().get(method)
        if table is None:
            # 抛 NotImplementedError 而不是 AttributeError：`fetch_from_sources`
            # 把前者记成 "Not implemented"（该源不支持这张表，正常情况），把
            # 后者当成内部错误。语义上这里确实是前者。
            msg = f"{self.name}: 没有表声明 provider_method={method!r}"
            raise NotImplementedError(msg)

        def _call(
            symbol: str | None = None,
            *,
            start_date: str | None = None,
            end_date: str | None = None,
            adjust: str | None = None,
            **_ignored: Any,
        ) -> pd.DataFrame:
            # `count=` 是旧 adapter 的"取最近 N 条"参数，新栈只按日期区间取数。
            # 静默吃掉（**_ignored）而不是报错：QA 调用点普遍同时传 start/end
            # 和 count，日期区间已经足够定位数据，多传的 count 不影响正确性。
            symbols = [symbol] if symbol else None
            df = self._source.fetch(table, start_date, end_date, symbols, adjust)
            return df if df is not None else pd.DataFrame()

        _call.__name__ = method
        return _call


def build_new_stack_sources() -> dict[str, Callable[[], Any]]:
    """新栈可用源的构造器表：`{源名: () -> _SourceAdapter}`。

    构造器是惰性的（返回 lambda 而不是实例）——与 `sources.py` 里旧栈
    `_list_available_adapters()` 的约定一致，且 TushareSource 构造时会读
    token，不该在"列出可用源"这一步就触发。
    """
    from analysis_v2.data.sources.akshare import (  # noqa: PLC0415
        AKShareSinaSource,
    )
    from analysis_v2.data.sources.tushare import TushareSource  # noqa: PLC0415

    return {
        "akshare": lambda: _SourceAdapter("akshare", AKShareSinaSource()),
        "tushare": lambda: _SourceAdapter("tushare", TushareSource()),
    }
