"""ESG 因子 — 综合评分 / 环境E / 社会S / 治理G 分项 / 多源分歧度

数据源：``View.get_esg_rating(source)``，目前仅 akshare 落实现（5个新浪
ESG接口：sina/msci/rft/zd/hz，见 ``analysis_v2/data/akshare_adapter.py::_ESG_MAP``）。

重要限制（务必读完再使用）：
1. ESG评级是全市场低频快照（新浪等评级机构按季/年更新），不是按日变化的行情类
   数据。本模块每次 ``compute_batch()`` 调用只拉取一次"最新快照"，并把同一组
   截面值广播到整个请求日期区间——**不是真实的ESG历史时间序列**，用于研究截面
   排序尚可，不能用于"ESG评分随时间变化"的时序分析。
2. akshare 各源真实返回的列名未在本次开发环境验证（网络出口对
   ``global.finance.sina.com.cn`` 等域名受限，见
   ``akshare_adapter.py::get_esg_rating`` 中 ``_ESG_COL_MAP`` 的核实提醒）。
   若真实列名与归纳的 ``_ESG_COL_MAP`` 不完全匹配，本模块因子会优雅返回 NaN
   （不会抛异常），接入真实数据后建议先跑一次
   ``build_production_view().get_esg_rating("sina")`` 核对实际列名。
3. 因子清单中的"碳排放强度""ESG评级变动"未实现：前者不在 ESGMixin 文档化的返回
   列契约中（无证据表明任一源提供逐股碳排放强度原始值）；后者需要历史ESG快照
   的累积对比，当前落地方式（每次拉取最新快照）无法支持，需要先有跨时间点的
   ESG快照落盘历史后才能实现，此处不假装实现。

因子:
    - esg_score: ESG综合评分（新浪源快照）
    - esg_env_score: 环境(E)分项评分
    - esg_social_score: 社会(S)分项评分
    - esg_gov_score: 治理(G)分项评分
    - esg_dispersion: 多家评级机构ESG综合得分的标准差（分歧度）
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..data_v2 import build_production_view
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_ESG_SOURCES = ("sina", "msci", "rft", "zd", "hz")


def _fetch_esg_snapshot(source: str = "sina") -> pd.DataFrame:
    """拉取单一ESG源的全市场快照（不做本地缓存，单次调用成本低）。

    P6 硬骨头替代方案（2026-08-06）：ESG 评级没有对应的本地 TableDef/
    缓存表（107 张表里没有 esg_rating），`get_esg_rating` 是声明成
    `OperationDef` 的没有本地表意义的方法——`View` 对这类方法走真正的
    实时拉取（`data_v2/sources/live_operations.py::
    NewStackLiveOperations._get_esg_rating`），不是"旧栈的联网兜底"，
    因此可以安全切到 `build_production_view()`。（P5 期间这里保留
    `AutoDataSource` 是因为 `data_v2/domains/unimplemented.py` 当时错误
    地把 `get_esg_rating` 分类成"恒空壳"，切了会导致因子永远拿到空数据
    ——该分类错误已在 P6 修复，见 `unimplemented.py` 的更新说明。）
    """
    try:
        df = build_production_view().get_esg_rating(source=source)
        if df is None or df.empty or "symbol" not in df.columns:
            return pd.DataFrame()
        return df
    except Exception as e:
        logger.debug("ESG snapshot fetch failed for source=%s: %s", source, e)
        return pd.DataFrame()


def _broadcast_snapshot(
    value_by_symbol: dict[str, float],
    symbols: list[str],
    start_date: str | None,
    end_date: str | None,
) -> pd.DataFrame:
    """把 {symbol: 单值} 的截面快照广播到 [start_date, end_date] 的交易日网格。"""
    end_dt = pd.Timestamp(end_date) if end_date else pd.Timestamp.today()
    start_dt = (
        pd.Timestamp(start_date) if start_date else end_dt - pd.Timedelta(days=250)
    )
    if start_dt > end_dt:
        start_dt = end_dt - pd.Timedelta(days=250)
    dates = pd.date_range(start_dt, end_dt, freq="B")
    if len(dates) == 0:
        dates = pd.DatetimeIndex([end_dt])
    data = {
        sym: pd.Series(value_by_symbol.get(sym, np.nan), index=dates)
        for sym in symbols
    }
    return pd.DataFrame(data)


class _EsgSnapshotFactor(FactorBase):
    """单源ESG分项因子共享基类 — 单次快照广播（非真实历史序列，见模块docstring）。"""

    category = "esg"
    cross_sectional = True
    needs_backfill = True
    min_history = 1
    _esg_column = ""
    _esg_source = "sina"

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
        raw = _fetch_esg_snapshot(self._esg_source)
        if raw.empty or self._esg_column not in raw.columns:
            return pd.DataFrame()
        raw = raw.dropna(subset=["symbol"]).copy()
        raw["symbol"] = raw["symbol"].astype(str).str.lower().str.strip()
        values = pd.to_numeric(raw[self._esg_column], errors="coerce")
        value_by_symbol = dict(zip(raw["symbol"], values, strict=False))
        return _broadcast_snapshot(value_by_symbol, symbols, start_date, end_date)


@FactorRegistry.register("esg_score", aliases=["ESG_SCORE", "ESG综合评分"])
class EsgScoreFactor(_EsgSnapshotFactor):
    """ESG综合评分。"""

    name = "esg_score"
    description = "ESG综合评分（新浪源快照，全市场低频数据，非真实日频时间序列）"
    _esg_column = "esg_score"
    detail = (
        "数据来源：View.get_esg_rating(source='sina')\n"
        "构造/计算方法：单次拉取全市场ESG快照，取 esg_score 列，"
        "广播到请求日期区间（见模块docstring的重要限制说明）\n"
        "经济含义：ESG综合表现，用于截面筛选/排序\n"
        "缺失处理：网络不可用/列名未命中/该股无覆盖时返回 NaN"
    )


@FactorRegistry.register("esg_env_score", aliases=["ESG_ENV_SCORE", "环境E评分"])
class EsgEnvScoreFactor(_EsgSnapshotFactor):
    """环境(E)分项评分。"""

    name = "esg_env_score"
    description = "环境(E)分项评分（新浪源快照，非真实日频时间序列）"
    _esg_column = "env_score"
    detail = (
        "数据来源：View.get_esg_rating(source='sina')\n"
        "构造/计算方法：单次拉取全市场ESG快照，取 env_score 列，广播到请求日期区间\n"
        "缺失处理：同 esg_score"
    )


@FactorRegistry.register("esg_social_score", aliases=["ESG_SOCIAL_SCORE", "社会S评分"])
class EsgSocialScoreFactor(_EsgSnapshotFactor):
    """社会(S)分项评分。"""

    name = "esg_social_score"
    description = "社会(S)分项评分（新浪源快照，非真实日频时间序列）"
    _esg_column = "social_score"
    detail = (
        "数据来源：View.get_esg_rating(source='sina')\n"
        "构造/计算方法：单次拉取全市场ESG快照，取 social_score 列，广播到请求日期区间\n"
        "缺失处理：同 esg_score"
    )


@FactorRegistry.register("esg_gov_score", aliases=["ESG_GOV_SCORE", "治理G评分"])
class EsgGovScoreFactor(_EsgSnapshotFactor):
    """治理(G)分项评分。"""

    name = "esg_gov_score"
    description = "治理(G)分项评分（新浪源快照，非真实日频时间序列）"
    _esg_column = "gov_score"
    detail = (
        "数据来源：View.get_esg_rating(source='sina')\n"
        "构造/计算方法：单次拉取全市场ESG快照，取 gov_score 列，广播到请求日期区间\n"
        "缺失处理：同 esg_score"
    )


@FactorRegistry.register("esg_dispersion", aliases=["ESG_DISPERSION", "ESG分歧度"])
class EsgDispersionFactor(FactorBase):
    """ESG分歧度 — 不同评级机构对同一标的ESG综合评分的标准差。"""

    name = "esg_dispersion"
    category = "esg"
    description = "ESG分歧度 = 多家评级机构ESG综合得分的标准差（越高分歧越大）"
    cross_sectional = True
    needs_backfill = True
    min_history = 1
    detail = (
        "数据来源：View.get_esg_rating(source) 遍历 sina/msci/rft/zd/hz "
        "五个源\n"
        "构造/计算方法：每个源单次拉取全市场快照的 esg_score 列，"
        "同一股票在≥2个源都有覆盖时取标准差，广播到请求日期区间\n"
        "经济含义：分歧度越高，市场对该标的ESG表现的认知越不一致\n"
        "缺失处理：覆盖源数<2时返回 NaN；任一源网络不可用时该源被跳过（不报错）"
    )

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
        per_source_scores: dict[str, list[float]] = {}
        for src in _ESG_SOURCES:
            raw = _fetch_esg_snapshot(src)
            if raw.empty or "esg_score" not in raw.columns:
                continue
            raw = raw.dropna(subset=["symbol"]).copy()
            raw["symbol"] = raw["symbol"].astype(str).str.lower().str.strip()
            vals = pd.to_numeric(raw["esg_score"], errors="coerce")
            for sym, v in zip(raw["symbol"], vals, strict=False):
                if pd.notna(v):
                    per_source_scores.setdefault(sym, []).append(float(v))
        value_by_symbol = {
            sym: (float(np.std(vals)) if len(vals) >= 2 else np.nan)
            for sym, vals in per_source_scores.items()
        }
        return _broadcast_snapshot(value_by_symbol, symbols, start_date, end_date)
