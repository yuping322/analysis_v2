"""股东结构因子 — 户均持股 / 前十大股东集中度 / 机构持股比例

三个 akshare 数据域此前完全未被任何因子消费（`get_shareholder_data` 的
avg_hold_shares 分量、`get_top_shareholders`、`get_institution_holdings`）——
数据层已在 akshare_adapter.py 实现，仅缺消费它们的因子。

因子:
    - shareholder_avg_holding_ratio: 户均持股比例(=1/股东户数的等价代理)
    - top3_shareholder_concentration: 前十大股东中前三大集中度
    - shareholder_herfindahl: 前十大股东持股 HHI 指数
    - institution_ownership_ratio: 机构持股比例
    - institution_holder_count: 机构持股家数
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry


class _SingleSymbolBatchMixin:
    """compute_batch 默认实现：逐 symbol 调用 compute() 后拼接（低频快照数据，非向量化场景）。"""

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        series_list = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if s is not None and not s.empty:
                series_list.append(s.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "shareholder_avg_holding_ratio",
    aliases=["SHAREHOLDER_AVG_HOLDING_RATIO", "户均持股比例"],
)
class ShareholderAvgHoldingRatioFactor(_SingleSymbolBatchMixin, FactorBase):
    """户均持股比例 = 户均持股数量 / 总股本。"""

    name = "shareholder_avg_holding_ratio"
    category = "sentiment"
    description = "户均持股比例 = 户均持股数量/总股本，越高代表筹码越集中"
    detail = (
        "数据来源：get_shareholder_data(symbol) → avg_hold_shares, total_shares\n"
        "构造/计算方法：户均持股比例 = avg_hold_shares / total_shares\n"
        "经济含义：与 shareholder_count_change（户数变化率）互补——户数变化率反映"
        '动量，本因子反映筹码集中度的"水平值"；比例越高代表单个股东平均持有的'
        "流通盘比例越大，筹码越集中，通常伴随更低的流动性和更高的价格弹性\n"
        "缺失处理：avg_hold_shares/total_shares 缺失或总股本非正时返回NaN"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_shareholder_data(symbol, end_date=end_date)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        if "avg_hold_shares" not in df.columns or "total_shares" not in df.columns:
            return pd.Series(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = df["avg_hold_shares"] / df["total_shares"].replace(0, np.nan)
        count = kwargs.get("count")
        if count:
            result = result.tail(count)
        return result


@FactorRegistry.register(
    "top3_shareholder_concentration",
    aliases=["TOP3_SHAREHOLDER_CONCENTRATION", "前三大股东集中度"],
)
class Top3ShareholderConcentrationFactor(_SingleSymbolBatchMixin, FactorBase):
    """前十大股东中前三大持股集中度（合计持股比例）。"""

    name = "top3_shareholder_concentration"
    category = "sentiment"
    description = "前三大股东合计持股比例（取前十大股东榜单中排名前三）"
    detail = (
        "数据来源：get_top_shareholders(symbol) → shareholder_name/hold_ratio"
        "（东方财富前十大股东，按更新日期分组，每期取 hold_ratio 前3名求和）\n"
        "构造/计算方法：对每个披露期，按 hold_ratio 降序取前3名求和\n"
        "经济含义：股权集中度的经典代理。集中度越高，大股东控制力越强，"
        "可能伴随更强的治理约束（利益绑定）也可能伴随更弱的中小股东保护，"
        "文献中与股价波动率、流动性均有稳定关系\n"
        "缺失处理：无前十大股东数据或字段缺失时返回NaN"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_top_shareholders(symbol, end_date=end_date)
        if df is None or df.empty or "hold_ratio" not in df.columns:
            return pd.Series(dtype=float)
        result = (
            df.groupby(df.index)["hold_ratio"]
            .apply(lambda s: s.sort_values(ascending=False).head(3).sum())
        )
        count = kwargs.get("count")
        if count:
            result = result.tail(count)
        return result


@FactorRegistry.register(
    "shareholder_herfindahl", aliases=["SHAREHOLDER_HERFINDAHL", "股东集中度HHI"]
)
class ShareholderHerfindahlFactor(_SingleSymbolBatchMixin, FactorBase):
    """前十大股东持股 Herfindahl-Hirschman 集中度指数。"""

    name = "shareholder_herfindahl"
    category = "sentiment"
    description = "前十大股东持股 HHI = Σ(持股比例%)²，越高越集中"
    detail = (
        "数据来源：get_top_shareholders(symbol) → hold_ratio\n"
        "构造/计算方法：对每个披露期，HHI = Σ hold_ratio_i²（hold_ratio 为百分比数值，"
        "如15代表15%，因此HHI量级约在几十到几千之间，同 chip_ckdw 等筹码集中度因子"
        "口径不同，仅十大股东范围内计算，不代表全部流通盘）\n"
        "经济含义：比 Top3 集中度更完整地刻画十大股东内部的持股分布形态——"
        "同样是前三大合计60%，一人独大60%和三人各20%的HHI差异很大\n"
        "缺失处理：无前十大股东数据或字段缺失时返回NaN"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_top_shareholders(symbol, end_date=end_date)
        if df is None or df.empty or "hold_ratio" not in df.columns:
            return pd.Series(dtype=float)
        result = df.groupby(df.index)["hold_ratio"].apply(
            lambda s: (s.dropna() ** 2).sum() if not s.dropna().empty else np.nan
        )
        count = kwargs.get("count")
        if count:
            result = result.tail(count)
        return result


@FactorRegistry.register(
    "institution_ownership_ratio",
    aliases=["INSTITUTION_OWNERSHIP_RATIO", "机构持股比例"],
)
class InstitutionOwnershipRatioFactor(_SingleSymbolBatchMixin, FactorBase):
    """机构投资者持股比例。"""

    name = "institution_ownership_ratio"
    category = "sentiment"
    description = "机构投资者持股比例（基金持有人口径）"
    detail = (
        "数据来源：get_institution_holdings(symbol) → inst_hold_ratio\n"
        "构造/计算方法：直接取披露期的 inst_hold_ratio\n"
        '经济含义：机构持股比例是"聪明钱"认可度的直接代理，机构增持通常被'
        "解读为基本面信号，机构集中减持则常预示风险\n"
        "缺失处理：字段缺失时返回NaN"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_institution_holdings(symbol, end_date=end_date)
        if df is None or df.empty or "inst_hold_ratio" not in df.columns:
            return pd.Series(dtype=float)
        result = df["inst_hold_ratio"]
        count = kwargs.get("count")
        if count:
            result = result.tail(count)
        return result


@FactorRegistry.register(
    "institution_holder_count", aliases=["INSTITUTION_HOLDER_COUNT", "机构持股家数"]
)
class InstitutionHolderCountFactor(_SingleSymbolBatchMixin, FactorBase):
    """持有该股票的机构数量。"""

    name = "institution_holder_count"
    category = "sentiment"
    description = "披露期内持有该股票的机构数量"
    detail = (
        "数据来源：get_institution_holdings(symbol) → inst_count\n"
        "构造/计算方法：直接取披露期的 inst_count\n"
        "经济含义：机构参与广度，家数越多代表机构认可面越广（区别于"
        'institution_ownership_ratio 衡量的持股"深度"）\n'
        "缺失处理：字段缺失时返回NaN"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_institution_holdings(symbol, end_date=end_date)
        if df is None or df.empty or "inst_count" not in df.columns:
            return pd.Series(dtype=float)
        result = df["inst_count"]
        count = kwargs.get("count")
        if count:
            result = result.tail(count)
        return result
