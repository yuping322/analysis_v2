"""data_v2 唯一基础设施文件：DomainMixin 基类 + TableDef 驱动的只读 view 装配。

一张表的 schema、主键、分区列只在 `schemas/contracts/<domain>.py` 的
`TableDef` 里描述一次；本文件不重新定义表结构，也不维护表名列表。
`domains/<domain>.py` 只放默认装配覆盖不了的例外（自定义 `get_<table>`）。

见 docs/design/data_v2_and_data_download_v2_20260803.md §3、
docs/design/table_contract_dispatch_consolidation_20260902.md（2026-09-02
派发收敛：装配期歧义校验 + 解析结果缓存）。

`View.__getattr__` 按四段顺序解析 `get_*` 方法名，谁先命中谁赢：
  1. `_overrides`——domains/<domain>.py 里 mixin 类体的同名方法
     （`_flatten_overrides` 在装配时摊平，重名直接抛错，不再是运行时
     线性探测取第一个）
  2. `TableDef.name` 直配——`get_<table.name>`
  3. `_provider_method_index`——`TableDef.provider_method` 的兜底解析，
     仅当该 provider_method 唯一对应一张表时才登记（一对多的名字，如三张
     financial 表共用的 get_financial，必须落在第 1 段的显式覆盖里，
     不进这个兜底索引，见 `_INTENTIONAL_SHADOWS`）
  4. `_operation_defs`——没有本地表意义、原样转发给 `live_source` 的方法
`_assert_unambiguous_dispatch` 在装配时校验第 1 段与第 4 段不重叠、
第 3 段内部不重复，把"查找顺序前面的段悄悄赢了、后面的声明变成死代码"
这类问题从运行时隐患变成装配期报错。

依赖边界：本文件只依赖 `..core.store` 和 `..schemas.base`，不 import
`analysis_v2.data`（那是本包要取代的旧栈，import 它会带回其 pandas +
全部 adapter 的 eager-import 问题——正是 P0.1/P0.3 绕开的坑）。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..core.store.manager import StoreManager
from ..schemas.base import (
    CacheTable,
    OperationDef,
    TableDef,
    TableRegistry,
    resolve_provider_method,
    table_def_to_cache_table,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import pandas as pd

logger = logging.getLogger(__name__)


@runtime_checkable
class LiveSource(Protocol):
    """`OperationDef`（没有本地表意义的方法，如实时新闻/热度榜）的转发
    目标。`View` 本身不决定这些方法具体怎么联网——具体实现由调用方注入
    （见 `build_view`/`build_production_view` 的 `live_source` 参数），
    保持 `mixin.py` 对 `analysis_v2.data` 零依赖，哪怕是懒加载也不引入。
    生产环境的默认实现在 `data/production.py::_NewStackLiveSource`，
    转发给 `data/sources/live_operations.py::NewStackLiveOperations`，
    不在这里——收敛在唯一一个文件里，将来实现变化不用动 `View`/`mixin.py`。
    """

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any: ...


def _symbol_variants(sym: str) -> list[str]:
    """symbol 输入变体归一化：000001.SZ / sz000001 / 000001 互相匹配存储里
    实际写入的任意一种格式。纯字符串逻辑，不依赖 pandas。照抄
    `data/storage.py::_symbol_variants` 的归一化规则——这条规则本身跟旧栈
    的类型/adapter 无关，只是同一份规则眼下要在两边各留一份，直到旧栈
    整体退役（见 CLAUDE.md 依赖边界：本文件不 import analysis_v2.data）。
    """
    if not sym:
        return []
    variants = [sym]
    if "." in sym:
        code, suffix = sym.split(".", maxsplit=1)
        variants.extend(
            [
                code,
                f"sz{code}",
                f"sh{code}",
                f"SZ{code}",
                f"SH{code}",
                f"{code}.{suffix.upper()}",
                f"{code}.{suffix.lower()}",
            ]
        )
    elif sym.isdigit() and len(sym) == 6:
        variants.extend(
            [
                f"sz{sym}",
                f"sh{sym}",
                f"SZ{sym}",
                f"SH{sym}",
                f"{sym}.SZ",
                f"{sym}.SH",
                f"{sym}.sz",
                f"{sym}.sh",
            ]
        )
    seen: set[str] = set()
    out: list[str] = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _index_code_variants(code: str) -> list[str]:
    """指数代码变体归一化，照抄 `data/storage.py::_index_code_variants`。"""
    if not code:
        return []
    if "." in code:
        code_upper = code.upper()
        return [code_upper, code_upper.replace(".SH", ".SZ").replace(".SZ", ".SH")]
    return [code, f"{code}.SH", f"{code}.SZ"]


def _etf_code_variants(code: str) -> list[str]:
    """ETF 代码变体归一化，照抄 `data/storage.py::_etf_code_variants`。"""
    if not code:
        return []
    if "." in code:
        c, suffix = code.split(".", maxsplit=1)
        return [code, f"{c}.{suffix.upper()}", f"{c}.{suffix.lower()}", c]
    return [code, f"{code}.SH", f"{code}.SZ"]


def _infer_exchange_suffix(code: str) -> str:
    """按 6 位股票代码推断交易所后缀，照抄
    `data/storage.py::_infer_exchange_suffix`。"""
    code = str(code).strip().upper()
    if "." in code:
        return code
    if code.startswith(("8", "4", "92")):
        return f"{code}.BJ"
    if code.startswith(("6", "9")):
        return f"{code}.SH"
    if code.startswith(("0", "3")):
        return f"{code}.SZ"
    return code


def _warn_if_never_downloaded(manager: StoreManager, td: TableDef) -> None:
    """空结果时区分"这张表本地压根没数据"和"这次查询范围恰好没数据"两种
    情况，只对前者给提示——后者（比如未来日期、刚上市股票的历史区间）是
    正常的空结果，不该每次都打警告。"""
    has_any = (
        bool(manager.list_partitions(td.name))
        if td.partition_by
        else manager.exists(td.name)
    )
    if not has_any:
        logger.warning(
            "本地没有表 %s 的任何数据，请先运行 `analysis-v2 data sync` "
            "下载该表（或用 `analysis-v2 data sync --dry-run --tables %s` "
            "确认该表是否在可下载清单里）。",
            td.name,
            td.name,
        )


class DomainMixin:
    """一个领域的例外集合：按需覆盖 `get_<table>`。

    不含任何 schema、不注册表名——`View` 按 `TableDef.name` 找方法，
    mixin 类体里有同名方法就用它，没有就用默认实现。新增一张能用默认
    实现的表，这个类完全不用改。
    """


# 有意保留的一对多重名：名字 → 理由。往这里加必须写清楚为什么这不是笔误。
# 见 docs/design/table_contract_dispatch_consolidation_20260902.md Step 2。
_INTENTIONAL_SHADOWS: frozenset[str] = frozenset(
    {
        "get_financial",  # financial_income/balance/cashflow 三张表共用
        # provider_method="get_financial"，由 FinancialDataMixin.get_financial
        # 按 table= 参数在运行时分派到其中一张——真实的一对多，不是笔误。
        # 通用三参 _default_reader 无法表达"选哪张表"，所以这个名字必须
        # 由 domains/ 的显式覆盖处理，不能进 _provider_method_index 兜底
        # （兜底解析是先到先得，会静默取到 financial_balance，见
        # 2026-09-02 实测：View._provider_method_index["get_financial"]
        # 在没有 FinancialDataMixin 覆盖时会静默解析到 financial_balance
        # 而不是 financial_income）。
    }
)


def _flatten_overrides(mixins: Sequence[type[DomainMixin]]) -> dict[str, Any]:
    """把多个 mixin 类体的 `get_*` 方法摊平成一张表，重名直接抛错。

    旧实现是 `View.__getattr__` 里对 `self._mixins` 做线性探测、取第一个
    命中的类——静默先到先得，重名是无声的行为丢失（且从未发生过，实测
    跨 11 个 mixin 类零重名，见设计文档 Step 0 的基线）。摊平成字典既是
    把探测从 O(mixins 数) 降到 O(1)，也是把"重名"从可能的隐患变成装配期
    立即报错。

    读 `cls.__dict__` 而不是 `getattr`，是为了保持与旧 `__getattr__` 完全
    一致的绑定语义：`UnimplementedDataMixin` 里 `get_xxx = _empty` 是普通
    函数、`get_supported_markets` 是 staticmethod 对象，两者都要靠调用点的
    `.__get__(self)` 完成绑定，`getattr(cls, name)` 会提前绑定成 unbound
    形式，改变语义。
    """
    out: dict[str, Any] = {}
    owner: dict[str, str] = {}
    for cls in mixins:
        for name, fn in cls.__dict__.items():
            if not name.startswith("get_"):
                continue
            if name in out and owner[name] != cls.__name__:
                msg = (
                    f"{name!r} 在 {owner[name]} 和 {cls.__name__} 里都有定义。"
                    f"domains/ 覆盖必须唯一——旧实现是静默取第一个，任何一次"
                    f"重名都是无声的行为丢失。"
                )
                raise ValueError(msg)
            out[name] = fn
            owner[name] = cls.__name__
    return out


def _assert_unambiguous_dispatch(
    table_defs: Sequence[TableDef],
    overrides: dict[str, Any],
    operation_defs: dict[str, OperationDef],
) -> None:
    """装配期校验：同一个方法名不能同时被两套独立的派发机制声明。

    两条真实历史事故都是这个模式："查找顺序里排在前面的那段悄悄赢了，
    排在后面的声明变成死代码"：
    - `get_esg_rating` 曾被 `UnimplementedDataMixin` 的空壳抢先命中，永远
      拿到空结果而不是真实数据（见 domains/unimplemented.py 模块 docstring）；
    - 2026-09-02 复核发现同型的 8 处存量（见设计文档 Step 1），已裁决删除
      对应的 `OperationDef` 声明——本函数把"不能再发生"钉成装配期断言。
    """
    problems: list[str] = []

    for name in sorted(set(overrides) & set(operation_defs)):
        if name in _INTENTIONAL_SHADOWS:
            continue
        problems.append(
            f"{name!r} 同时是 domains/ 覆盖和 OperationDef 声明——mixin 永远赢，"
            f"OperationDef 声明是死的（这正是 get_esg_rating 曾经静默返回空"
            f"结果的那个 bug 的同型重现）。裁决：要么删掉 OperationDef 声明，"
            f"要么删掉 domains/ 里的覆盖。"
        )

    by_pm: dict[str, list[str]] = {}
    for td in table_defs:
        pm = resolve_provider_method(td)
        if pm:
            by_pm.setdefault(pm, []).append(td.name)
    for pm, names in sorted(by_pm.items()):
        if len(names) > 1 and pm not in _INTENTIONAL_SHADOWS:
            problems.append(
                f"provider_method={pm!r} 被 {len(names)} 张表共用"
                f"（{', '.join(sorted(names))}）——兜底解析是先到先得，会"
                f"静默取到其中任意一张。要么给这个名字加 domains/ 覆盖并"
                f"登记进 _INTENTIONAL_SHADOWS，要么改掉重复的 provider_method。"
            )

    if problems:
        raise ValueError("View 装配存在歧义派发：\n  " + "\n  ".join(problems))


def _build_entity_where(entity_col: str, symbol: str | Sequence[str]) -> Any:
    if entity_col != "symbol":
        return symbol
    symbols = [symbol] if isinstance(symbol, str) else list(symbol)
    variants: list[str] = []
    for s in symbols:
        variants.extend(_symbol_variants(s))
    return list(dict.fromkeys(variants))


def _build_default_where(
    td: TableDef,
    symbol: str | Sequence[str] | None,
    start_date: str | None,
    end_date: str | None,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    date_col = td.partition_by
    entity_col = td.storage_entity_col
    extra_filter_cols = [c for c in td.primary_key if c not in (entity_col, date_col)]
    where: dict[str, Any] = {}
    if entity_col and symbol is not None:
        where[entity_col] = _build_entity_where(entity_col, symbol)
    if date_col:
        date = kwargs.pop("date", None)
        if date and not start_date and not end_date:
            start_date = end_date = date
        if end_date:
            where[date_col] = (None, end_date)
        if start_date:
            where[date_col] = (start_date, end_date) if end_date else (start_date, None)
    for col in extra_filter_cols:
        val = kwargs.pop(col, None)
        if val is not None:
            where[col] = val
    return where


def _finish_default_read(
    df: pd.DataFrame,
    td: TableDef,
    date_col: str | None,
    entity_col: str | None,
    count: int | None,
) -> pd.DataFrame:
    dedup_cols = [c for c in td.primary_key if c in df.columns]
    sort_col = date_col if date_col and date_col in df.columns else None
    if sort_col:
        df = df.sort_values(sort_col)
    if dedup_cols:
        df = df.drop_duplicates(subset=dedup_cols, keep="last")

    if count:
        if entity_col and entity_col in df.columns:
            df = df.groupby(entity_col, sort=False, group_keys=False).tail(count)
        else:
            df = df.tail(count)

    if sort_col:
        import pandas as pd

        df = df.set_index(pd.to_datetime(df[sort_col]))
    return df


def _fetch_live_raw(
    table_name: str,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
) -> pd.DataFrame:
    """尝试用 `data/sources/` 里的真实 Source 发起一次实时请求（供应商
    原样字段，未 transform）。目前只有 `TushareSource` 实现了 `fetch()`，
    覆盖 `stock_minute` 等少数表；`TushareSource.fetch()` 对不认识的表名
    同步抛 `ValueError`（不产生任何网络请求），这里用它来判断"这张表还没
    接实时源"而不是"这次请求失败了"——只吞 `ValueError`，其它异常（真的
    发起了请求但失败）原样往外抛，不能悄悄吞掉。

    没有可用实时源时返回空表 + 打日志，不是异常——跟 `_warn_if_never_downloaded`
    对本地表"没数据"的语义保持一致：调用方看到的是"这次没拿到"，不是崩溃。
    """
    import pandas as pd

    from .sources.tushare import TushareSource

    try:
        return TushareSource().fetch(table_name, start, end, symbols)
    except ValueError:
        logger.warning(
            "表 %s 声明了实时访问（access=live/live_cached），但 "
            "data/sources/ 目前没有实现它的 fetch()，无法取到真实数据，"
            "返回空结果。",
            table_name,
        )
        return pd.DataFrame()


def _live_reader(td: TableDef) -> Callable[..., pd.DataFrame]:
    """`access="live"` 的默认实现：每次调用都是一次真实请求，不落本地、
    不读本地——这张表结构上就没有"本地有没有"的概念（比如实时快照）。
    """

    def reader(
        self: View,
        symbol: str | Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        symbols = [symbol] if isinstance(symbol, str) else symbol
        raw = _fetch_live_raw(td.name, start_date, end_date, symbols)
        if raw.empty:
            return raw
        return td.transform(raw) if td.transform is not None else raw

    return reader


def _live_cached_reader(td: TableDef) -> Callable[..., pd.DataFrame]:
    """`access="live_cached"` 的默认实现：本地有就直接读本地（跟
    `access="local"` 完全一样的读法）；miss 时发起一次真实请求，用
    `core.store.writer.write_table` 写穿回本地存储再读一遍——这样
    同一个 (symbol, date) 只会真正打一次上游，后续查询走本地。

    只对"标准三参形状"（symbol/start_date/end_date）负责——`stock_minute`
    这类历史上就是 `(symbol, date, freq)` 单点查询形状的表，仍然需要
    `domains/` 里的专门覆盖（复用这里的 `_fetch_live_raw`/写穿逻辑，只是
    入参形状不同），不能指望这个通用函数覆盖非标准签名。
    """
    date_col = td.partition_by
    entity_col = td.storage_entity_col

    def reader(
        self: View,
        symbol: str | Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        where = _build_default_where(td, symbol, start_date, end_date, kwargs)
        df = self.manager.read(td.name, where=where)
        if not df.empty:
            return _finish_default_read(df, td, date_col, entity_col, count)

        from ..core.store.writer import write_table

        symbols = [symbol] if isinstance(symbol, str) else symbol
        raw = _fetch_live_raw(td.name, start_date, end_date, symbols)
        write_table(self.manager, td, raw)

        df = self.manager.read(td.name, where=where)
        if df.empty:
            return df
        return _finish_default_read(df, td, date_col, entity_col, count)

    return reader


def _default_reader(td: TableDef) -> Callable[..., pd.DataFrame]:
    """由 TableDef 生成的默认只读实现，对应 storage.py::_make_storage_reader
    的同构逻辑（唯一每表变量是 partition_by/storage_entity_col/primary_key，
    均已在 TableDef 里）。

    去重用 td.primary_key 本身，不是猜 (entity_col, date_col) 两列——
    stock_daily 的主键是 [symbol, date, adjust]，只按 symbol+date 去重会把
    三种复权坍缩成一行（P2 用真实数据验证 fetch_stock_daily 时抓到的真实
    bug，见 docs/plans/data_v2_migration_plan_20260803.md P2 执行记录）。

    `**kwargs` 里除 `count`/`date` 外，凡是名字出现在 primary_key 里的（如
    stock_daily 的 adjust、stock_minute 的 freq）都当等值过滤加进 where——
    不用为每张表手写同一段 kwarg-to-where 样板，新表只要主键里含这一列就
    自动生效。`adjust` 没显式传时不做默认值（旧 `get_stock_daily` 默认
    "qfq"这类逐表差异属于领域知识，交给 `domains/` 里的具体覆盖处理，不
    在这个通用函数里硬编码）。
    """

    date_col = td.partition_by
    entity_col = td.storage_entity_col

    def reader(
        self: View,
        symbol: str | Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        where = _build_default_where(td, symbol, start_date, end_date, kwargs)
        df = self.manager.read(td.name, where=where)
        if df.empty:
            _warn_if_never_downloaded(self.manager, td)
            return df
        return _finish_default_read(df, td, date_col, entity_col, count)

    return reader


def _reader_for(td: TableDef) -> Callable[..., pd.DataFrame]:
    """按 `td.access` 挑选默认读实现——三选一，`domains/` 里的具体覆盖
    （mixin 类体同名方法）优先级永远更高，这里只是查不到覆盖时的兜底。
    """
    if td.access == "live":
        return _live_reader(td)
    if td.access == "live_cached":
        return _live_cached_reader(td)
    return _default_reader(td)


def _operation_live_reader(op: OperationDef) -> Callable[..., Any]:
    """`OperationDef`（没有本地表意义的方法，如实时新闻/热度榜）的默认
    实现：原样转发给注入的 `LiveSource.call()`——不是"本地读兜底联网"，
    是这类方法结构上就只有联网这一种活法（旧栈里它们从未有过本地表，
    `StorageDataSource` 对它们要么直接手写联网、要么落到基类
    `NotImplementedError`）。没有配置 `live_source` 时抛出清楚的
    `RuntimeError`，不是 `AttributeError`——方法本身是"能解析"的，只是
    这个 `View` 实例没接实时源。
    """

    def reader(self: View, *args: Any, **kwargs: Any) -> Any:
        if self._live_source is None:
            msg = (
                f"{op.method!r} 没有本地表可读，需要给 build_view()/"
                f"build_production_view() 传 live_source 参数才能调用。"
                f"当前这个 View 没有配置 live_source。"
            )
            raise RuntimeError(msg)
        return self._live_source.call(op.method, *args, **kwargs)

    return reader


class View:
    """TableDef 驱动的只读装配：不联网、不写文件。

    `manager` 公开是有意的：下载引擎（data_download_v2）和本 view 需要共享
    同一个 StoreManager（同一 base_dir、同一份分区锁），调用方各自 build 一次
    manager 后分别喂给下载和读取——`View` 本身不会调用 manager 的写方法。
    """

    def __init__(
        self,
        table_defs: Iterable[TableDef],
        manager: StoreManager,
        mixins: Sequence[type[DomainMixin]] = (),
        operation_defs: Iterable[OperationDef] = (),
        live_source: LiveSource | None = None,
    ) -> None:
        # 必须最先赋值：__getattr__ 在 __init__ 完成之前就可能被触发
        # （比如被 pickle/copy 探测 `__reduce__` 之类的 dunder），读到
        # 这个属性时它必须已经存在，否则会递归回 __getattr__ 本身。
        self._resolved_cache: dict[str, Any] = {}
        self._table_defs: dict[str, TableDef] = {td.name: td for td in table_defs}
        self.manager = manager
        self._live_source = live_source
        self._overrides = _flatten_overrides(mixins)
        # provider_method（TableDef.provider_method 或其派生值）→ TableDef。
        # 旧栈 `storage.py::_auto_generate_storage_readers` 就是按这个名字
        # 装配方法，不是按 `get_<table.name>` 字符串拼接——两者只在多数表上
        # 碰巧一致（如 adj_factor → get_adj_factor），但不总是（如
        # north_holdings 表的 provider_method 是 get_north_money_holdings）。
        # `__getattr__` 先查 domains 覆盖（历史行为，保留），查不到再查表名，
        # 兜底同一批默认三参形状的表。
        _pm_tables: dict[str, list[TableDef]] = {}
        for td in self._table_defs.values():
            pm = resolve_provider_method(td)
            if pm:
                _pm_tables.setdefault(pm, []).append(td)
        # 一对多的 provider_method（如三张 financial 表共用 get_financial）
        # 不进兜底索引：通用三参 reader 无法表达"选哪张表"，这类名字必须由
        # domains/ 的显式覆盖处理。剔掉之后，覆盖一旦被删就是清晰的
        # AttributeError，不是静默解析到列表里任意一张（见 _INTENTIONAL_SHADOWS
        # 的 get_financial 注释与 2026-09-02 的实测）。
        self._provider_method_index: dict[str, TableDef] = {
            pm: tds[0] for pm, tds in _pm_tables.items() if len(tds) == 1
        }
        # 没有本地表意义的方法（实时新闻/热度榜等）——method 名 → OperationDef。
        # 不需要为每个方法手写转发壳子，见 _operation_live_reader。
        self._operation_defs: dict[str, OperationDef] = {
            op.method: op for op in operation_defs
        }
        _assert_unambiguous_dispatch(
            list(self._table_defs.values()), self._overrides, self._operation_defs
        )

    def _resolve(self, name: str) -> Any:
        """四段查找，顺序与旧 `__getattr__` 完全一致，只是从"每次调用都线性
        扫描 11 个 mixin 类 + 现造一个新闭包"变成字典查找——`_reader_for(td)`
        本身仍然每次重新生成闭包，但只在缓存未命中（即每个方法名第一次被
        访问）时才调用一次，见 `__getattr__` 里的 `_resolved_cache`。
        """
        override = self._overrides.get(name)
        if override is not None:
            return override
        table_name = name[len("get_") :]
        td = self._table_defs.get(table_name) or self._provider_method_index.get(name)
        if td is not None:
            return _reader_for(td)
        op = self._operation_defs.get(name)
        if op is not None:
            return _operation_live_reader(op)
        raise AttributeError(name)

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("get_"):
            raise AttributeError(name)
        fn = self._resolved_cache.get(name)
        if fn is None:
            fn = self._resolved_cache[name] = self._resolve(name)
        return fn.__get__(self)

    def __dir__(self) -> list[str]:
        return sorted(
            {
                *super().__dir__(),
                *self._overrides,
                *(f"get_{name}" for name in self._table_defs),
                *self._provider_method_index,
                *self._operation_defs,
            }
        )


def _cache_tables_registry(table_defs: Iterable[TableDef]) -> TableRegistry:
    registry = TableRegistry()
    for td in table_defs:
        cache_table: CacheTable = table_def_to_cache_table(
            td, resolve_provider_method(td)
        )
        registry.register(cache_table)
    return registry


def build_view(
    table_defs: Iterable[TableDef],
    base_dir: str | Path,
    mixins: Sequence[type[DomainMixin]] = (),
    operation_defs: Iterable[OperationDef] = (),
    live_source: LiveSource | None = None,
) -> View:
    """把一组 TableDef 装配成只读 view。`base_dir` 由调用方显式传入
    （不读取 core/config.py 的生产路径常量），双跑/测试期各自指向隔离目录。
    `live_source` 不传时，`OperationDef` 方法能解析但调用会抛
    `RuntimeError`（见 `_operation_live_reader`）——测试/双跑场景通常不需要
    真的联网，不传更安全；生产装配见 `production.py::build_production_view`。
    """
    table_defs = list(table_defs)
    registry = _cache_tables_registry(table_defs)
    manager = StoreManager(Path(base_dir), table_registry=registry)
    return View(table_defs, manager, mixins, operation_defs, live_source)
