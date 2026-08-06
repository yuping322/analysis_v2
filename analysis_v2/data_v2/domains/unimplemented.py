"""旧栈里本来就没有真实实现的方法——集中在一处，而不是分散到各域文件里各放
一个空壳方法。分两类，都照抄旧 `data/storage.py` 里对应方法的字面行为：

1. 一直返回空 DataFrame（旧代码写的就是 `return pd.DataFrame()`，不是本次
   迁移引入的缺口）：get_below_net_asset_stat/get_dividend_plan/
   get_management_holdings/get_peer_comparison/
   get_stock_comment/get_technical_ranking。

   `get_esg_rating` P6 期间发现被错误分进了这一类：`AutoDataSource().
   get_esg_rating()` 实际上是 `akshare_adapter.py::AKShareDataSource.
   get_esg_rating` 的真实网络实现（5 个新浪 ESG 接口），不是"从没实现过"，
   `schemas/contracts/esg.py` 也把它声明成了 `OperationDef`——放在这里
   当空壳会让它在 `View` 上被 `UnimplementedDataMixin` 抢先命中（mixin
   查找先于 `OperationDef` 分发，见 `mixin.py::View.__getattr__`），永远
   拿到空结果而不是真实数据，是本文件模块级 docstring 描述之外的一个真实
   静默返回空 bug。已移出，改走 `OperationDef` 通用分发 → `NewStackLiveOperations.
   _get_esg_rating`（见 `data_v2/sources/live_operations.py`）。
2. 一直抛 `NotImplementedError`（旧代码写的就是"这张表数据还没存"，或
   `docs/plans/data_layer_workplan_20260729.md` 附录 B.4 记录的"抽象层
   本来就没声明过"）：get_convert_bond_list/get_etf_list/get_fund_list/
   get_fund_portfolio/get_lof_list/get_fund_share/
   get_limit_up_pool_detailed。

   `get_stock_list` P6 期间同样发现分类错误并移出：`AutoDataSource().
   get_stock_list()` 在 `tushare_adapter.py::TushareDataSource` 上有真实
   实现（`pro.stock_basic(list_status="L")`），是
   `cli_commands/data.py::_cmd_refresh_symbols`（"从远端刷新股票列表"）
   唯一还没切到 `View` 的硬骨头调用点的阻塞点。已加 `OperationDef`
   声明（`schemas/contracts/auxiliary.py`）+ 新栈实现
   （`data_v2/sources/live_operations.py::NewStackLiveOperations.
   _get_stock_list` → `TushareSource.fetch_stock_list`），`_cmd_refresh_symbols`
   随之切到 `View`。

另有两个"可选实现，默认给一个固定值"的基类方法一并照抄：
get_index_implied_vol（默认空表）、get_supported_markets（默认
`["A"]`）。

保留这些方法是为了让调用方在 `View` 上调用它们时得到跟旧栈完全一致的行为
（空结果或异常），而不是意外的 `AttributeError`——见
docs/plans/data_v2_migration_plan_20260803.md P5「保证所有的方法都可以切
过来」。这些表本身没有任何本地数据、也没有下载路径，`View` 无法也不需要
比旧栈做得更多。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin

if TYPE_CHECKING:
    import pandas as pd


def _empty(*_args: Any, **_kwargs: Any) -> pd.DataFrame:
    import pandas as pd  # noqa: PLC0415

    return pd.DataFrame()


def _not_implemented(table_label: str) -> Any:
    def _raise(*_args: Any, **_kwargs: Any) -> pd.DataFrame:
        msg = f"{table_label} data not stored yet"
        raise NotImplementedError(msg)

    return _raise


class UnimplementedDataMixin(DomainMixin):
    """旧栈里从未真正实现过的方法，原样保留其"无数据"行为。"""

    get_below_net_asset_stat = _empty
    get_dividend_plan = _empty
    get_management_holdings = _empty
    get_peer_comparison = _empty
    get_stock_comment = _empty
    get_technical_ranking = _empty

    get_convert_bond_list = _not_implemented("Convertible bond")
    get_etf_list = _not_implemented("ETF")
    get_fund_list = _not_implemented("Fund list")
    get_fund_portfolio = _not_implemented("Fund portfolio")
    get_lof_list = _not_implemented("LOF")
    get_fund_share = _not_implemented("Fund share")
    get_limit_up_pool_detailed = _not_implemented("Limit-up pool detailed")

    get_index_implied_vol = _empty

    @staticmethod
    def get_supported_markets(*_args: Any, **_kwargs: Any) -> list[str]:
        return ["A"]
