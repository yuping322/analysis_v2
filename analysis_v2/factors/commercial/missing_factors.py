"""
补齐 3 个阻塞因子:
  - price_no_fq:   不复权价格 (原始发行价, 无前复权调整)
  - is_limit:      涨跌停标记
  - market_leverage: 非流动负债/(非流动负债+市值) — 补齐 non_current_liabilities

数据源说明:
  - stock_daily 中 adjust='none' 行即为不复权价
  - daily/limit_data/ 包含涨跌停标记
  - balance sheet 有 total_liabilities, current_liabilities, 但缺 non_current_liabilities
    用 total_liabilities - current_liabilities 近似
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.core.utils import safe_divide
from analysis_v2.factor_batch.panel_utils import _get_group_labels
from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.factor_batch.panel_utils import _get_group_labels


def _get_balance_with_non_current(
    data_source, symbol: str, end_date: str | None = None
):
    """获取资产负债表, 自动补齐 non_current_liabilities 字段"""
    balance = data_source.get_financial(symbol, table="balance", period="quarterly")
    if balance.empty:
        return pd.DataFrame()

    # 字段映射
    field_map = {
        "资产总计": "total_assets",
        "负债合计": "total_liabilities",
        "股东权益合计": "total_equity",
        "所有者权益合计": "total_equity",
        "流动资产合计": "current_assets",
        "流动资产": "current_assets",
        "流动负债合计": "current_liabilities",
        "流动负债": "current_liabilities",
        "存货": "inventory",
        "应收账款": "accounts_receivable",
        "货币资金": "cash_equivalents",
        "长期借款": "long_term_debt",
        "应付债券": "bonds_payable",
    }
    for old, new in field_map.items():
        if old in balance.columns:
            mapped = pd.to_numeric(balance[old], errors="coerce")
            if new in balance.columns:
                balance[new] = balance[new].fillna(mapped)
            else:
                balance[new] = mapped

    # 补齐 non_current_liabilities: 总负债 - 流动负债
    tl = balance.get("total_liabilities", balance.get("负债合计"))
    cl = balance.get("current_liabilities", balance.get("流动负债合计"))
    if tl is not None and cl is not None:
        tl_s = pd.to_numeric(tl, errors="coerce")
        cl_s = pd.to_numeric(cl, errors="coerce")
        balance["non_current_liabilities"] = (tl_s - cl_s).clip(lower=0)

    return balance.sort_index()


def _get_valuation(data_source, symbol: str, end_date: str | None = None):
    """获取估值数据"""
    val = data_source.get_valuation(symbol, end_date=end_date)
    if val.empty:
        return pd.DataFrame()
    if "market_cap" in val.columns:
        val["market_cap"] = pd.to_numeric(val["market_cap"], errors="coerce")
    return val.sort_index()


# ================================================================
# 1. price_no_fq: 不复权价格
# ================================================================
@FactorRegistry.register("price_no_fq", aliases=["不复权价格", "原始价格"])
class PriceNoFQFactor(FactorBase):
    """不复权价格 — 读取 stock_daily 中 adjust='none' 行的 close"""

    name = "price_no_fq"
    category = "technical"
    description = "不复权价格: stock_daily adjust=none close"
    detail = (
        "数据来源：股票日线数据（stock_daily），adjust='none' 行的 close 字段\n"
        "构造/计算方法：直接读取不复权收盘价\n"
        "经济含义：反映股票真实的历史价格，未经复权处理\n"
        "符号处理/解读：绝对价格水平，结合历史走势判断高低\n"
        "缺失处理：数据为空时返回空序列\n"
        "使用场景/局限：适合技术分析历史走势；不适合跨时间序列比较"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count, adjust="none"
        )
        if df.empty:
            return pd.Series(dtype=float)
        close = pd.to_numeric(df["close"], errors="coerce")
        close.index = (
            pd.to_datetime(df["date"]) if "date" in df.columns else close.index
        )
        if end_date:
            close = close[close.index <= pd.Timestamp(end_date)]
        return close


# ================================================================
# 2. is_limit: 涨跌停标记
# ================================================================
@FactorRegistry.register("is_limit", aliases=["涨跌停", "limit_status"])
class IsLimitFactor(FactorBase):
    """涨跌停标记 — 优先 get_limit_list(), 回退到价格涨幅阈值检测"""

    name = "is_limit"
    category = "technical"
    description = "涨跌停标记: 1=涨跌停, 0=正常"
    detail = (
        "数据来源：涨跌停数据（limit_data/limit_list）+ 日线 OHLCV\n"
        "构造/计算方法：\n"
        "  1. 优先通过 get_limit_list() 获取涨跌停日期标记\n"
        "  2. 回退方案（无涨跌停数据时）：\n"
        "     根据股票代码前缀确定涨跌停阈值:\n"
        "     - 主板 (60xxxx/00xxxx): ±10%\n"
        "     - 科创板 (688xxx/689xxx): ±20%\n"
        "     - 创业板 (300xxx/301xxx): ±20%\n"
        "     - ST/*ST: ±5%\n"
        "     - 北交所 (8x/4x): ±30%\n"
        "     close/prev_close - 1 达到阈值 → is_limit=1\n"
        "经济含义：标记股票是否达到涨跌停限制，反映极端波动\n"
        "符号处理/解读：1表示涨跌停，0表示正常；连续涨跌停表明强烈市场情绪\n"
        "缺失处理：无数据时返回全0序列\n"
        "使用场景/局限：涨跌停后次日可能有惯性；ST股票涨跌停幅度不同"
    )

    @staticmethod
    def _get_limit_pct(symbol: str) -> float:
        """根据股票代码前缀确定涨跌停阈值"""
        code = symbol.split(".", maxsplit=1)[0] if "." in symbol else symbol
        if not code:
            return 0.10
        # 科创板: 688xxx, 689xxx
        if code.startswith("688") or code.startswith("689"):
            return 0.20
        # 创业板: 300xxx, 301xxx
        if code.startswith("300") or code.startswith("301"):
            return 0.20
        # 北交所: 8x 开头, 4x 开头
        if code.startswith("8") or code.startswith("4"):
            return 0.30
        # 主板默认 10%
        return 0.10

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """批量计算涨跌停标记，利用共享 PanelContext 实现纯向量化。"""
        if _ctx is None:
            return super().compute_batch(
                symbols,
                end_date=end_date,
                serial=serial,
                start_date=start_date,
                **kwargs,
            )
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            0,
            **kwargs,
        )
        panel = ctx.daily
        if panel.empty:
            return pd.DataFrame()

        close = panel["close"].values.astype(float, copy=False)
        gl = _get_group_labels(panel)
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        result_arr = np.full(len(panel), np.nan, dtype=float)
        sym_arr = panel["symbol"].values

        # group boundaries (sorted by symbol, so groups are contiguous)
        change = np.where(np.diff(gl) != 0)[0] + 1
        bounds = np.concatenate([[0], change, [len(gl)]])

        for g in range(ng):
            s, e = bounds[g], bounds[g + 1]
            g_close = close[s:e]
            if len(g_close) < 2:
                continue
            prev = np.roll(g_close, 1)
            prev[0] = np.nan
            denom = np.where(prev == 0, np.nan, prev)
            pct = (g_close - prev) / denom
            sym = sym_arr[s]
            limit_pct = self._get_limit_pct(sym)
            is_limit = (np.abs(pct) >= limit_pct - 0.001) & (~np.isnan(pct))
            result_arr[s:e] = is_limit.astype(float)

        return vec_to_wide(result_arr, ctx, symbols, start_date, self.name, **kwargs)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            count = kwargs.get("count", 60)
            # 多取一天用于计算前一日收盘价
            df = self.data_source.get_stock_daily(
                symbol, end_date=end_date, count=count + 1
            )
            if df.empty:
                return pd.Series(dtype=float)

            dates = pd.to_datetime(df["date"])
            close = pd.to_numeric(df["close"], errors="coerce")
            close.index = dates
            result = pd.Series(0.0, index=dates, dtype=float)
            if len(result) == 0:
                return pd.Series(dtype=float)

            # 1. 优先使用涨跌停数据表
            limit_df = self.data_source.get_limit_list(symbol, end_date=end_date)
            if limit_df is not None and not limit_df.empty:
                limit_dates = pd.to_datetime(
                    limit_df[
                        "trade_date" if "trade_date" in limit_df.columns else "date"
                    ]
                )
                result.loc[result.index.isin(limit_dates)] = 1.0

            # 2. 回退方案: 价格涨幅阈值检测（补齐数据库未覆盖的日期）
            try:
                prev_close = close.shift(1)
                pct_change = (close - prev_close) / prev_close.replace(0, np.nan)
                limit_pct = self._get_limit_pct(symbol)
                # 涨停: 涨幅 >= 阈值 - 0.001 (浮点容差)
                limit_up = (pct_change >= limit_pct - 0.001) & (~pct_change.isna())
                # 跌停: 跌幅 <= -阈值 + 0.001
                limit_down = (pct_change <= -limit_pct + 0.001) & (~pct_change.isna())
                # 回退只填充未被数据表标记的日期
                unmatched = result == 0.0
                result.loc[
                    unmatched & result.index.isin(close[limit_up | limit_down].index)
                ] = 1.0
            except Exception:
                pass

            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]
            result = result.tail(count)
            return result
        except Exception:
            return pd.Series(dtype=float)


# ================================================================
# 3. market_leverage: 非流动负债/(非流动负债+市值)
# ================================================================
@FactorRegistry.register("market_leverage", aliases=["市场杠杆", "MLEV_alt"])
class MarketLeverageFactor(FactorBase):
    """市场杠杆 — 非流动负债/(非流动负债+总市值)

    non_current_liabilities 从 balance sheet 通过 total_liabilities - current_liabilities 近似
    """

    name = "market_leverage"
    category = "financial"
    description = (
        "市场杠杆: non_current_liabilities / (non_current_liabilities + market_cap)"
    )
    detail = (
        "数据来源：资产负债表（balance）、估值数据（valuation）\n"
        "构造/计算方法：非流动负债 / (非流动负债 + 总市值)\n"
        "经济含义：衡量企业杠杆水平，反映债务融资与市值的比例\n"
        "符号处理/解读：比值越高杠杆越高；金融类公司该比值普遍较高\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：适合评估财务风险；行业差异大，需对比行业平均"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = _get_balance_with_non_current(self.data_source, symbol, end_date)
        if balance.empty or "non_current_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        ncl = balance["non_current_liabilities"].astype(float)

        valuation = _get_valuation(self.data_source, symbol, end_date)
        if valuation.empty or "market_cap" not in valuation.columns:
            mcap = pd.Series(np.nan, index=ncl.index)
        else:
            mcap = valuation["market_cap"].astype(float)
            mcap = mcap.reindex(ncl.index, method="ffill")

        common = ncl.index.intersection(mcap.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        ncl = ncl.loc[common]
        mcap = mcap.loc[common]
        result = safe_divide(ncl, ncl + mcap)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result
