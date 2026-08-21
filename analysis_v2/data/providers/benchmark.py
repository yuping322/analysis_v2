"""IndexWeights — 新增 `BenchmarkProvider` 协议的实现（T5）。

协议定义（与既有三个 PIT 协议同构）加在 `analysis_v2/strategies/
context.py`：

    class BenchmarkProvider(Protocol):
        def weights(self, date, index_code) -> pd.Series: ...
        def buckets(self, date, index_code) -> pd.Series: ...

本文件是 Layer 0 实现，不 import `analysis_v2.strategies`（单向依赖
规则，见 CLAUDE.md）——`IndexWeights` 通过 `@runtime_checkable` Protocol
的结构化匹配满足该协议，不需要显式继承。

`weights()`：`index_weight` 表按 (index_code, date) 精确匹配，命中即
真实快照；不命中抛 `ProviderDataMissing`（同 `universe.py`）。

`buckets()` 语义（任务文档 §3.3）：
  中证全指（index_code 为 csi_all 别名或 000985.SH）→ 四分类
    {csi300, csi500, csi1000, other}（other = 中证全指成分中不在前三者
    的部分）
  其他任意指数 → 退化为二值 {in, out}，out 相对 `AShareUniverse` 的
    "all" 股票池（因此依赖 stock_info，可能连带抛出其 ProviderDataMissing）
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.exceptions import ProviderDataMissing

from ._store import ReadableStore, default_store, to_date_str
from .universe import INDEX_CODE_ALIASES, AShareUniverse

_CSI_ALL_CODE = "000985.SH"
_CSI_ALL_ALIASES = {"csi_all", "000985", _CSI_ALL_CODE}
_CSI_SUB_INDEX_CODES = {
    "csi300": INDEX_CODE_ALIASES["csi300"],
    "csi500": INDEX_CODE_ALIASES["csi500"],
    "csi1000": INDEX_CODE_ALIASES["csi1000"],
}


class IndexWeights:
    """As-of 指数成分权重 / 分桶查询（`BenchmarkProvider` 实现）。"""

    def __init__(
        self,
        store: ReadableStore | None = None,
        universe: AShareUniverse | None = None,
    ) -> None:
        self._store = store or default_store()
        self._universe = universe or AShareUniverse(store=self._store)

    def weights(self, date: pd.Timestamp, index_code: str) -> pd.Series:
        d = pd.Timestamp(date)
        code = _resolve_index_code(index_code)
        df = self._store.read(
            "index_weight", where={"index_code": code, "date": to_date_str(d)}
        )
        if df.empty:
            raise ProviderDataMissing(
                f"index_weight 在 index_code={code} date={d.date()} 无快照——"
                "超出数据覆盖范围或非交易日"
            )
        s = df.set_index("symbol")["weight"]
        s.index.name = "symbol"
        return s

    def buckets(self, date: pd.Timestamp, index_code: str) -> pd.Series:
        d = pd.Timestamp(date)
        if index_code in _CSI_ALL_ALIASES:
            return self._csi_all_buckets(d)
        return self._binary_buckets(d, index_code)

    def _csi_all_buckets(self, d: pd.Timestamp) -> pd.Series:
        all_members = self.weights(d, _CSI_ALL_CODE).index
        sub_members = {
            name: set(self.weights(d, code).index)
            for name, code in _CSI_SUB_INDEX_CODES.items()
        }
        labels: dict[str, str] = {}
        for symbol in all_members:
            labels[symbol] = next(
                (name for name, members in sub_members.items() if symbol in members),
                "other",
            )
        result = pd.Series(labels, name="bucket")
        result.index.name = "symbol"
        return result

    def _binary_buckets(self, d: pd.Timestamp, index_code: str) -> pd.Series:
        members = set(self.weights(d, index_code).index)
        universe = self._universe.members(d, "all")
        labels = {s: ("in" if s in members else "out") for s in universe | members}
        result = pd.Series(labels, name="bucket")
        result.index.name = "symbol"
        return result


def _resolve_index_code(index_code: str) -> str:
    if index_code in _CSI_ALL_ALIASES:
        return _CSI_ALL_CODE
    return INDEX_CODE_ALIASES.get(index_code, index_code)


__all__ = ["IndexWeights"]
