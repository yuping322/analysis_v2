"""投资者关注/情绪明细因子 — 机构参与度 / 关注指数

覆盖 docs/factors/data_factor_roadmap.md B7"投资者关注/情绪明细"中的
机构参与度、投资者关注度两项。数据源为东方财富"千股千评"
（``ak.stock_comment_em()``），修复过程见
``analysis_v2/data/akshare_adapter.py::get_stock_comment``（该接口不接受
symbol/date 参数、只返回全市场最新交易日快照，此前误传 symbol 导致恒为空）。

重要限制（与 esg.py 同类问题，务必读完再使用）：
akshare 该接口不支持历史查询——每次调用只能拿到"当前最新交易日"的全市场快照，
不存在按日期回溯的方式。本模块因此复用 esg.py 建立的"快照广播"模式：单次拉取
最新截面值，广播到 [start_date, end_date] 请求区间的每个交易日——**不是真实的
历史时间序列**，不能用于"机构参与度/关注度随时间变化"的时序分析，仅适合作为
截面排序（如"当前机构参与度最高的股票"）使用。要支持真实历史回测，需要每日
运行 sync 持续落盘积累（当前未做，因为该接口无 symbol/date 参数，不适合套用
标准 CacheTable per-symbol 拉取模式，需要专门的全市场快照落盘 handler，留待后续）。

因子:
    - institution_participation_degree: 机构参与度（千股千评"机构参与度"字段）
    - stock_attention_index: 投资者关注指数（千股千评"关注指数"字段）
"""

from __future__ import annotations

import pandas as pd

from .base import FactorBase, FactorRegistry
from .esg import _broadcast_snapshot


def _fetch_comment_snapshot() -> pd.DataFrame:
    """拉取千股千评全市场快照（不做本地缓存，单次调用成本低）。"""
    from ..data.abstract_data_source import DataSourceContext

    try:
        ds = DataSourceContext.get_data_source()
        if ds is None:
            return pd.DataFrame()
        raw = ds.get_stock_comment()
        if raw is None or raw.empty or "symbol" not in raw.columns:
            return pd.DataFrame()
        return raw
    except Exception:
        return pd.DataFrame()


class _StockCommentSnapshotFactor(FactorBase):
    """千股千评单列快照因子共享基类 — 单次快照广播（非真实历史序列，见模块docstring）。"""

    category = "sentiment"
    cross_sectional = True
    needs_backfill = True
    min_history = 1
    _comment_column = ""

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        return df[symbol]

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        raw = _fetch_comment_snapshot()
        if raw.empty or self._comment_column not in raw.columns:
            return pd.DataFrame()
        raw = raw.dropna(subset=["symbol"]).copy()
        raw["symbol"] = raw["symbol"].astype(str).str.zfill(6)
        values = pd.to_numeric(raw[self._comment_column], errors="coerce")
        value_by_symbol = dict(zip(raw["symbol"], values, strict=False))
        norm_symbols = {s: s[-6:] if len(s) >= 6 else s for s in symbols}
        by_norm = {
            sym: value_by_symbol.get(norm)
            for sym, norm in norm_symbols.items()
        }
        return _broadcast_snapshot(by_norm, symbols, start_date, end_date)


@FactorRegistry.register(
    "institution_participation_degree",
    aliases=["INSTITUTION_PARTICIPATION_DEGREE", "机构参与度"],
)
class InstitutionParticipationDegreeFactor(_StockCommentSnapshotFactor):
    """机构参与度（千股千评）。"""

    name = "institution_participation_degree"
    description = "机构参与度 — 东方财富千股千评机构资金参与强度评分快照"
    _comment_column = "institution_participation"


@FactorRegistry.register(
    "stock_attention_index", aliases=["STOCK_ATTENTION_INDEX", "关注指数", "投资者关注指数"]
)
class StockAttentionIndexFactor(_StockCommentSnapshotFactor):
    """投资者关注指数（千股千评）。"""

    name = "stock_attention_index"
    description = "投资者关注指数 — 东方财富千股千评关注度评分快照"
    _comment_column = "attention_index"
