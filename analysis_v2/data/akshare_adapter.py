"""AKShare 数据源实现

基于 AKShare 开源库的数据源适配器，
对接东方财富、新浪、同花顺、巨潮资讯等多数据源。
"""

import logging
import time
from typing import Optional, List, Dict

import pandas as pd
import akshare as ak

from .abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    FinancialTable,
    ReportPeriod,
    MinuteFreq,
    IndustryLevel,
)
from ..core.utils import safe_divide
from ..core.field_mapping import require_columns, get_optional_columns, VOLUME_ALIASES

logger = logging.getLogger(__name__)


RETRYABLE_EXCEPTIONS = (
    ConnectionError,
    TimeoutError,
    OSError,
)

def _classify_error(e: Exception) -> str:
    """分类错误类型

    Returns:
        "retryable" - 网络超时等可重试错误
        "api_error" - API接口变更或数据格式错误
        "unknown" - 其他未知错误
    """
    if isinstance(e, RETRYABLE_EXCEPTIONS):
        return "retryable"
    elif isinstance(e, (KeyError, ValueError, TypeError, IndexError)):
        return "api_error"
    else:
        return "unknown"


def _log_api_error(action: str, e: Exception, level: str = "error") -> None:
    """分类并记录API错误

    Args:
        action: 操作描述 (如 "get_stock_daily for 000001")
        e: 异常对象
        level: 默认日志级别 (retryable用warning, api_error用error)
    """
    error_type = _classify_error(e)
    if error_type == "retryable":
        logger.warning("%s failed (retryable, %s): %s", action, type(e).__name__, e)
    elif error_type == "api_error":
        logger.error("%s failed (api_error, %s): %s", action, type(e).__name__, e)
    else:
        log_fn = logger.error if level == "error" else logger.warning
        log_fn("%s failed (unknown, %s): %s", action, type(e).__name__, e)


class AKShareDataSource(AbstractDataSource):
    """AKShare 数据源实现

    多数据源策略：
    - 股票日线：新浪 API (主) + 腾讯 API (备用)
    - 指数日线：腾讯 API (stock_zh_index_daily_tx)
    - 分时数据：腾讯 API (stock_zh_a_minute)
    - 行业数据：同花顺
    - 股票信息：巨潮资讯
    - 行情快照：新浪 API

    数据源字段说明：
    - 新浪API返回: volume(股), amount(元) - 完整数据
    - 腾讯API返回: 只有amount(万元)，volume通过 amount/close 推算
    """

    def __init__(self):
        """初始化适配器"""
        self._available = True

    def is_available(self) -> bool:
        """检查数据源是否可用"""
        return self._available

    def _require_available(self):
        """检查数据源是否可用，不可用则抛出异常"""
        if not self._available:
            raise RuntimeError("akshare is not available, please install it: pip install akshare")

    def _estimate_start_date(self, count: int) -> Optional[str]:
        """用实际交易日历估算回溯起始日期，替代 BDay 估算。

        先尝试从 get_trading_calendar 获取交易日历，按 count*2 取起始日期；
        若日历不可用，回退到 pd.offsets.BDay。
        """
        end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
        try:
            cal = self.get_trading_calendar(end_date=end_date)
            if len(cal) > 0:
                target_count = count * 2
                if len(cal) >= target_count:
                    return cal[-target_count].strftime("%Y-%m-%d")
                elif len(cal) > 0:
                    return cal[0].strftime("%Y-%m-%d")
        except Exception:
            pass
        start_dt = pd.Timestamp(end_date) - pd.offsets.BDay(count * 2)
        return start_dt.strftime("%Y-%m-%d")

    def _warn_non_trading_day(self, date_str: str) -> None:
        """校验日期是否为交易日，非交易日则记 warning"""
        try:
            dt = pd.Timestamp(date_str)
            cal = self.get_trading_calendar(
                start_date=(dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                end_date=(dt + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
            )
            if len(cal) > 0 and dt not in cal:
                # 查找最近的交易日
                nearest = min(cal, key=lambda d: abs((d - dt).days)) if len(cal) else None
                nearest_str = nearest.strftime("%Y-%m-%d") if nearest is not None else "unknown"
                logger.warning(
                    f"end_date={date_str} is not a trading day, "
                    f"using nearest trading day data (nearest: {nearest_str})"
                )
        except Exception as e:
            logger.debug("_warn_non_trading_day: calendar check failed for %s: %s", date_str, e)

    # ==================== 辅助方法 ====================

    def _normalize_symbol(self, symbol: str) -> str:
        """标准化股票代码：去掉交易所后缀"""
        if "." in symbol:
            return symbol.split(".")[0]
        return symbol

    def _normalize_date(self, date: str) -> str:
        """标准化日期格式：YYYY-MM-DD -> YYYYMMDD"""
        if date is None:
            return None
        return date.replace("-", "")

    def _get_market_code(self, symbol: str) -> str:
        """获取市场代码：6开头=sh，其他=sz"""
        code = self._normalize_symbol(symbol)
        if code.startswith("6"):
            return "sh"
        return "sz"

    def _normalize_df_columns(self, df: pd.DataFrame, col_map: Dict[str, str]) -> pd.DataFrame:
        """标准化 DataFrame 列名"""
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        return df

    def _set_datetime_index(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        """将指定日期列设为 DatetimeIndex"""
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.set_index(date_col)
        df.index = pd.DatetimeIndex(df.index)
        return df.sort_index()

    def _to_numeric_cols(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """将指定列转换为数值类型"""
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    # ==================== 腾讯 API ====================

    def _fetch_tx_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """通过腾讯 API 获取日线数据（备用数据源）

        腾讯 API 返回字段: date, open, close, high, low, amount
        - amount: 成交额，单位是 万元
        - 无 volume (成交量) 字段

        注意：由于腾讯API没有成交量，我们通过 amount / close 推算 volume
        推算公式: volume ≈ amount(万元) * 10000 / close(元) = amount * 10000 / close 股
        这与成交额 = 成交量 * 成交单价 的关系是等价的

        Returns:
            DataFrame with columns: date(index), open, high, low, close, volume, amount
        """
        try:
            code = self._normalize_symbol(symbol)
            prefix = "sh" if code.startswith("6") else "sz"
            tx_symbol = f"{prefix}{code}"

            ak_adjust = "" if adjust == "none" else adjust

            df = ak.stock_zh_a_hist_tx(
                symbol=tx_symbol,
                start_date=self._normalize_date(start_date) if start_date else "19000101",
                end_date=self._normalize_date(end_date) if end_date else "20500101",
                adjust=ak_adjust,
            )

            if df is None or df.empty:
                return pd.DataFrame()

            if "amount" not in df.columns:
                logger.warning(f"腾讯API返回数据缺少amount字段: {symbol}")
                return pd.DataFrame()

            df = df.rename(columns={
                "date": "date",
                "open": "open",
                "close": "close",
                "high": "high",
                "low": "low",
            })

            # 腾讯API的amount单位是万元，转换为元
            # 同时推算volume: volume = amount / close 股 (使用safe_divide避免除零)
            df["amount"] = df["amount"] * 10000  # 万元 -> 元
            df["volume"] = safe_divide(df["amount"], df["close"]).fillna(0).astype(int)

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df.sort_index()
        except Exception as e:
            error_type = _classify_error(e)
            if error_type == "retryable":
                logger.warning(f"_fetch_tx_daily failed for {symbol} (retryable): {e}")
            else:
                logger.error(f"_fetch_tx_daily failed for {symbol} ({error_type}): {e}")
            return pd.DataFrame()

    def _fetch_sina_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """通过新浪 API 获取日线数据（主数据源）

        新浪 API 返回字段: date, open, high, low, close, volume, amount
        - volume: 成交量，单位是 股
        - amount: 成交额，单位是 元

        新浪API提供完整的OHLCVA数据，优先使用此数据源。

        Returns:
            DataFrame with columns: date(index), open, high, low, close, volume, amount
        """
        try:
            code = self._normalize_symbol(symbol)
            prefix = "sh" if code.startswith("6") else "sz"
            sina_symbol = f"{prefix}{code}"

            # 新浪API复权参数: qfq=前复权, hfq=后复权, 空=不复权
            adj_map = {"qfq": "qfq", "hfq": "hfq", "none": ""}
            adj = adj_map.get(adjust, "qfq")

            df = ak.stock_zh_a_daily(symbol=sina_symbol, adjust=adj)

            if df is None or df.empty:
                return pd.DataFrame()

            # 新浪API返回：date, open, high, low, close, volume, amount, outstanding_share, turnover
            # 只保留标准OHLCVA列，过滤掉额外列
            standard_cols = ["open", "high", "low", "close", "volume", "amount", "turnover"]
            extra_cols = [col for col in df.columns if col not in standard_cols and col != "date"]
            if extra_cols:
                df = df.drop(columns=extra_cols)

            # 确保列类型正确
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount", "turnover"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            df = df.rename(columns={"turnover": "turnover_rate"})

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"_fetch_sina_daily for {symbol}", e)
            return pd.DataFrame()

    def _fetch_tx_minute(
        self,
        symbol: str,
        date: str,
        freq: MinuteFreq = "5min",
    ) -> pd.DataFrame:
        """通过腾讯 API 获取分时数据"""
        try:
            code = self._normalize_symbol(symbol)
            prefix = "sh" if code.startswith("6") else "sz"
            tx_symbol = f"{prefix}{code}"

            freq_map = {"1min": "1", "5min": "5", "15min": "15", "30min": "30", "60min": "60"}
            period = freq_map.get(freq, "5")

            df = ak.stock_zh_a_minute(symbol=tx_symbol, period=period, adjust="")

            if df is None or df.empty:
                return pd.DataFrame()

            df = df.rename(columns={
                "day": "date",
                "open": "open",
                "close": "close",
                "high": "high",
                "low": "low",
                "volume": "volume",
                "amount": "amount",
            })

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount"])

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"_fetch_tx_minute for {symbol}", e)
            return pd.DataFrame()

    def _fetch_tx_index_daily(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        """通过腾讯 API 获取指数日线数据（备用）

        腾讯指数API返回: date, open, close, high, low, amount
        - amount: 成交额，单位是 万元
        - 无 volume (成交量) 字段

        指数的 volume 需要推算：volume = amount / close
        """
        try:
            code = self._normalize_symbol(symbol)
            prefix = "sh" if code.startswith("000") else "sz"
            tx_symbol = f"{prefix}{code}"

            df = ak.stock_zh_index_daily_tx(symbol=tx_symbol)

            if df is None or df.empty:
                return pd.DataFrame()

            df = df.rename(columns={
                "date": "date",
                "open": "open",
                "close": "close",
                "high": "high",
                "low": "low",
            })

            # 腾讯API的amount单位是万元，转换为元
            # 指数的 volume 推算：volume = amount / close (点数换算)
            df["amount"] = df["amount"] * 10000  # 万元 -> 元
            df["volume"] = safe_divide(df["amount"], df["close"]).fillna(0).astype(int)

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount"])

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"_fetch_tx_index_daily for {symbol}", e)
            return pd.DataFrame()

    # ==================== 1. 行情数据 ====================

    def get_stock_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame:
        """获取单只股票的日线行情数据

        优先使用新浪API（完整OHLCVA数据），腾讯API作为备用。
        新浪返回: date, open, high, low, close, volume, amount
        - volume: 成交量(股)
        - amount: 成交额(元)
        """
        self._require_available()
        try:
            if count is not None and start_date is None and end_date is None:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
                start_date = self._estimate_start_date(count)

            if end_date is not None:
                self._warn_non_trading_day(end_date)

            df = self._fetch_sina_daily(symbol, start_date, end_date, adjust)

            if df.empty:
                logger.warning(f"新浪API获取失败，尝试腾讯API备用: {symbol}")
                df = self._fetch_tx_daily(symbol, start_date, end_date, adjust)

            if count is not None and not df.empty:
                df = df.tail(count)

            require_columns(df, "open", "high", "low", "close", "amount")
            vol_col = get_optional_columns(df, list(VOLUME_ALIASES))
            if vol_col is not None and vol_col != "volume":
                df = df.rename(columns={vol_col: "volume"})

            return df
        except Exception as e:
            _log_api_error(f"get_stock_daily for {symbol}", e)
            return pd.DataFrame()

    def get_stock_daily_batch(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> Dict[str, pd.DataFrame]:
        """批量获取多只股票的日线行情数据"""
        result = {}
        for symbol in symbols:
            try:
                result[symbol] = self.get_stock_daily(symbol, start_date, end_date, count, adjust)
                time.sleep(0.1)
            except Exception as e:
                _log_api_error(f"get_stock_daily_batch for {symbol}", e)
                result[symbol] = pd.DataFrame()
        return result

    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: MinuteFreq = "5min",
    ) -> pd.DataFrame:
        """获取单只股票的分时行情数据

        使用腾讯 API。
        """
        self._require_available()
        try:
            df = self._fetch_tx_minute(symbol, date, freq)

            if df is None or df.empty:
                return pd.DataFrame()

            return df
        except Exception as e:
            _log_api_error(f"get_stock_minute for {symbol} on {date}", e)
            return pd.DataFrame()

    def get_call_auction(
        self,
        symbol: str,
        date: str,
    ) -> pd.DataFrame:
        """获取单只股票的集合竞价数据

        Note: AKShare 不支持集合竞价数据，返回空 DataFrame。
        """
        logger.warning(f"AKShare does not support call auction data for {symbol} on {date}")
        return pd.DataFrame()

    # ==================== 2. 估值数据 ====================

    def get_valuation(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的估值数据

        使用 stock_value_em 获取 PE/PB/PS/PCF/市值等指标。
        """
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            df = ak.stock_value_em(symbol=ak_symbol)

            if df is None or df.empty:
                logger.warning(f"AKShare stock_value_em 返回空数据: {symbol}")
                return pd.DataFrame()

            col_map = {
                "数据日期": "date",
                "总市值": "market_cap",
                "流通市值": "circulating_market_cap",
                "PE(TTM)": "pe_ratio",
                "市净率": "pb_ratio",
                "市销率": "ps_ratio",
                "市现率": "pcf_ratio",
            }

            df = self._normalize_df_columns(df, col_map)
            keep_cols = [c for c in col_map.values() if c in df.columns]
            if "date" not in keep_cols:
                return pd.DataFrame()
            df = df[keep_cols]
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap", "circulating_market_cap"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            if df.empty:
                return pd.DataFrame()

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"get_valuation for {symbol}", e)
            return pd.DataFrame()

    def get_valuation_batch(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """批量获取多只股票的估值数据"""
        import threading
        result = {}
        lock = threading.Lock()

        def fetch_one(symbol: str):
            try:
                df = self.get_valuation(symbol, start_date, end_date)
                with lock:
                    result[symbol] = df
            except Exception as e:
                _log_api_error(f"get_valuation_batch for {symbol}", e)
                with lock:
                    result[symbol] = pd.DataFrame()

        threads = []
        for symbol in symbols:
            t = threading.Thread(target=fetch_one, args=(symbol,))
            t.start()
            threads.append(t)
            time.sleep(0.05)

        for t in threads:
            t.join()

        return result

    def get_index_valuation(
        self,
        index_symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取指数的估值数据

        使用 stock_index_pe_lg + stock_index_pb_lg 合并获取指数 PE/PB。
        """
        self._require_available()
        try:
            norm_symbol = self._normalize_symbol(index_symbol)

            # 常见指数代码 -> 中文名称映射
            index_name_map = {
                "000300": "沪深300",
                "000016": "上证50",
                "000905": "中证500",
                "000852": "中证1000",
                "399006": "创业板指",
                "000001": "上证指数",
            }
            index_name = index_name_map.get(norm_symbol, norm_symbol)

            # 获取 PE 数据
            try:
                df_pe = ak.stock_index_pe_lg(symbol=index_name)
            except Exception as e:
                logger.warning(f"AKShare stock_index_pe_lg 失败: {index_name}, {e}")
                df_pe = pd.DataFrame()

            # 获取 PB 数据
            try:
                df_pb = ak.stock_index_pb_lg(symbol=index_name)
            except Exception as e:
                logger.warning(f"AKShare stock_index_pb_lg 失败: {index_name}, {e}")
                df_pb = pd.DataFrame()

            if df_pe.empty and df_pb.empty:
                logger.warning(f"AKShare get_index_valuation 返回空数据: {index_symbol}")
                return pd.DataFrame()

            result = pd.DataFrame()

            if not df_pe.empty:
                col_map_pe = {"日期": "date", "滚动市盈率": "pe"}
                df_pe = self._normalize_df_columns(df_pe, col_map_pe)
                if "date" in df_pe.columns and "pe" in df_pe.columns:
                    result = df_pe[["date", "pe"]].copy()

            if not df_pb.empty:
                col_map_pb = {"日期": "date", "市净率": "pb"}
                df_pb = self._normalize_df_columns(df_pb, col_map_pb)
                if "date" in df_pb.columns and "pb" in df_pb.columns:
                    df_pb = df_pb[["date", "pb"]].copy()
                    if result.empty:
                        result = df_pb
                    else:
                        result = result.merge(df_pb, on="date", how="outer")

            if result.empty:
                return pd.DataFrame()

            result = result.drop_duplicates(subset=["date"], keep="last")
            result = self._set_datetime_index(result, "date")
            result = self._to_numeric_cols(result, ["pe", "pb"])

            if start_date:
                result = result[result.index >= pd.Timestamp(start_date)]
            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]

            if result.empty:
                return pd.DataFrame()

            return result.sort_index()
        except Exception as e:
            _log_api_error(f"get_index_valuation for {index_symbol}", e)
            return pd.DataFrame()

    # ==================== 3. 财务数据 ====================

    def get_financial(
        self,
        symbol: str,
        table: FinancialTable,
        period: ReportPeriod = "quarterly",
    ) -> pd.DataFrame:
        """获取单只股票的财务报表数据

        使用 stock_financial_report_sina 获取三大报表。
        """
        self._require_available()
        try:
            norm_symbol = self._normalize_symbol(symbol)

            # 转换股票代码格式: 60开头 -> sh, 其他 -> sz
            if norm_symbol.startswith("6"):
                sina_symbol = f"sh{norm_symbol}"
            else:
                sina_symbol = f"sz{norm_symbol}"

            # 报表类型映射
            table_map = {
                "income": "利润表",
                "balance": "资产负债表",
                "cashflow": "现金流量表",
            }
            sina_table = table_map.get(table)
            if sina_table is None:
                logger.error(f"未知的财务报表类型: {table}")
                return pd.DataFrame()

            df = ak.stock_financial_report_sina(stock=sina_symbol, symbol=sina_table)

            if df is None or df.empty:
                logger.warning(f"AKShare stock_financial_report_sina 返回空数据: {symbol}, {table}")
                return pd.DataFrame()

            # 使用报告日作为 index
            if "报告日" in df.columns:
                df = df.rename(columns={"报告日": "date"})
                df = self._set_datetime_index(df, "date")

            # 根据 period 过滤
            if period == "annual":
                # 只保留年报数据（12月31日）
                df = df[df.index.month == 12]
            elif period == "ttm":
                # TTM 返回最近4个季度
                df = df.tail(4)

            if df.empty:
                return pd.DataFrame()

            # 数值类型转换（排除非数值列）
            exclude_cols = {"数据源", "是否审计", "公告日期", "币种", "类型", "更新日期"}
            for col in df.columns:
                if col not in exclude_cols:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            # 字段标准化映射
            if table == "income":
                field_map = {
                    "净利润": "net_profit",
                    "归属于母公司股东的净利润": "net_profit_parent",
                    "归母净利润": "net_profit_parent",
                    "营业总收入": "total_revenue",
                    "营业收入": "operating_revenue",
                    "利润总额": "total_profit",
                    "营业利润": "operating_profit",
                    "营业成本": "operating_cost",
                    "销售费用": "sale_expense",
                    "管理费用": "admin_expense",
                    "财务费用": "financial_expense",
                    "资产减值损失": "asset_impairment_loss",
                    "所得税费用": "income_tax_expense",
                    "利息支出": "interest_expense",
                    "每股收益": "eps",
                    "扣除非经常性损益后的净利润": "adjusted_net_profit",
                }
                for old, new in field_map.items():
                    if old in df.columns:
                        df[new] = df[old]
            elif table == "balance":
                field_map = {
                    "资产总计": "total_assets",
                    "负债合计": "total_liabilities",
                    "股东权益合计": "total_equity",
                    "所有者权益合计": "total_equity",
                    "归属于母公司股东权益合计": "equity_parent",
                    "流动资产合计": "current_assets",
                    "流动资产": "current_assets",
                    "流动负债合计": "current_liabilities",
                    "流动负债": "current_liabilities",
                    "存货": "inventory",
                    "应收账款": "accounts_receivable",
                    "应付账款": "accounts_payable",
                    "应收票据": "notes_receivable",
                    "应付票据": "notes_payable",
                    "预收账款": "advance_receipts",
                    "合同负债": "contract_liability",
                    "非流动负债合计": "non_current_liabilities",
                    "非流动负债": "non_current_liabilities",
                    "非流动资产合计": "non_current_assets",
                    "预付账款": "prepayments",
                    "长期借款": "long_term_debt",
                    "应付债券": "bonds_payable",
                    "货币资金": "cash_equivalents",
                    "固定资产": "fixed_assets",
                    "总股本": "total_shares",
                    "实收资本(或股本)": "total_shares",
                }
                for old, new in field_map.items():
                    if old in df.columns:
                        df[new] = df[old]
            elif table == "cashflow":
                field_map = {
                    "经营活动产生的现金流量净额": "net_operate_cash_flow",
                    "销售商品、提供劳务收到的现金": "goods_service_cash",
                }
                for old, new in field_map.items():
                    if old in df.columns:
                        df[new] = df[old]

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"get_financial for {symbol}, table={table}", e)
            return pd.DataFrame()

    def get_finance_indicators(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的财务指标数据

        使用 stock_financial_analysis_indicator 获取 ROE/ROA/毛利率等指标。
        """
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            # 确定起始年份
            start_year = "2015"
            if start_date:
                start_year = pd.Timestamp(start_date).strftime('%Y')

            df = ak.stock_financial_analysis_indicator(symbol=ak_symbol, start_year=start_year)

            if df is None or df.empty:
                logger.warning(f"AKShare stock_financial_analysis_indicator 返回空数据: {symbol}")
                return pd.DataFrame()

            col_map = {
                "日期": "date",
                "净资产收益率(%)": "roe",
                "总资产利润率(%)": "roa",
                "销售毛利率(%)": "gross_profit_margin",
                "销售净利率(%)": "net_profit_margin",
                "资产负债率(%)": "debt_to_asset",
                "流动比率": "current_ratio",
                "速动比率": "quick_ratio",
                "总资产周转率(次)": "asset_turnover",
                "存货周转率(次)": "inventory_turnover",
                "应收账款周转率(次)": "receivables_turnover",
            }

            df = self._normalize_df_columns(df, col_map)
            keep_cols = [c for c in col_map.values() if c in df.columns]
            if "date" not in keep_cols:
                if "date" in df.columns:
                    keep_cols = ["date"] + keep_cols
                else:
                    logger.warning(f"AKShare get_finance_indicators 缺少日期列: {symbol}")
                    return pd.DataFrame()
            df = df[keep_cols]
            df = self._set_datetime_index(df, "date")

            pct_cols = ["roe", "roa", "gross_profit_margin", "net_profit_margin", "debt_to_asset"]
            df = self._to_numeric_cols(df, pct_cols + ["current_ratio", "quick_ratio", "asset_turnover", "inventory_turnover", "receivables_turnover"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            if df.empty:
                return pd.DataFrame()

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"get_finance_indicators for {symbol}", e)
            return pd.DataFrame()

    def get_dividend(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        """获取单只股票的分红送转数据

        使用 stock_history_dividend_detail 获取分红送转详情。
        """
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            df = ak.stock_history_dividend_detail(symbol=ak_symbol, indicator="分红")

            if df is None or df.empty:
                logger.warning(f"AKShare stock_history_dividend_detail 返回空数据: {symbol}")
                return pd.DataFrame()

            col_map = {
                "除权除息日": "date",
                "派息": "cash_dividend",
                "送股": "stock_dividend",
                "转增": "stock_split",
            }

            df = self._normalize_df_columns(df, col_map)
            keep_cols = [c for c in col_map.values() if c in df.columns]
            if "date" not in keep_cols:
                if "date" in df.columns:
                    keep_cols = ["date"] + keep_cols
                else:
                    logger.warning(f"AKShare get_dividend 缺少日期列: {symbol}")
                    return pd.DataFrame()
            df = df[keep_cols]

            # 过滤掉没有除权除息日的记录
            if "date" in df.columns:
                df = df.dropna(subset=["date"])
                df = self._set_datetime_index(df, "date")

            if df.empty:
                return pd.DataFrame()

            # 去重（保留最新）
            df = df[~df.index.duplicated(keep="last")]
            df = self._to_numeric_cols(df, ["cash_dividend", "stock_dividend", "stock_split"])

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"get_dividend for {symbol}", e)
            return pd.DataFrame()

    # ==================== 4. 指数与行业数据 ====================

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        """获取指数的日线行情数据

        使用新浪 API (stock_zh_index_daily)。
        """
        self._require_available()
        try:
            if count is not None and start_date is None and end_date is None:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
                start_date = self._estimate_start_date(count)

            if end_date is not None:
                self._warn_non_trading_day(end_date)

            ak_symbol = self._normalize_symbol(symbol)
            prefix = "sh" if ak_symbol.startswith("000") else "sz"
            df = ak.stock_zh_index_daily(symbol=f"{prefix}{ak_symbol}")

            if df is None or df.empty:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]
            if count is not None:
                df = df.tail(count)

            return df
        except Exception as e:
            _log_api_error(f"get_index_daily for {symbol}", e)
            return pd.DataFrame()

    def get_index_components(
        self,
        index_symbol: str,
        date: str,
    ) -> List[str]:
        """获取指数在指定日期的成分股列表"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(index_symbol)

            df = ak.index_stock_cons(symbol=ak_symbol)

            if df is None or df.empty:
                return []

            code_col = None
            for col in df.columns:
                if "代码" in col or "code" in col.lower() or "symbol" in col.lower():
                    code_col = col
                    break

            if code_col is None:
                return []

            codes = df[code_col].tolist()
            return [self._normalize_symbol(c) if isinstance(c, str) and "." in c else str(c) for c in codes]
        except Exception as e:
            _log_api_error(f"get_index_components for {index_symbol}", e)
            return []

    def get_industry_daily(
        self,
        industry_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取行业指数的日线行情数据

        使用同花顺行业数据源。
        """
        self._require_available()
        try:
            # 使用同花顺行业列表
            df_names = ak.stock_board_industry_name_ths()

            if df_names is None or df_names.empty:
                return pd.DataFrame()

            # 匹配行业名称
            name_col = "name" if "name" in df_names.columns else df_names.columns[0]
            matched = df_names[df_names[name_col] == industry_name]
            if matched.empty:
                # 模糊匹配
                for _, row in df_names.iterrows():
                    if industry_name in str(row[name_col]):
                        matched = pd.DataFrame([row])
                        break

            if matched.empty:
                return pd.DataFrame()

            # 获取行业历史数据
            df_hist = ak.stock_board_industry_index_ths(
                symbol=industry_name,
                start_date=self._normalize_date(start_date) if start_date else "20200101",
                end_date=self._normalize_date(end_date) if end_date else "20500101",
            )

            if df_hist is None or df_hist.empty:
                return pd.DataFrame()

            col_map = {
                "date": "date",
                "日期": "date",
                "open": "open",
                "开盘": "open",
                "high": "high",
                "最高": "high",
                "low": "low",
                "最低": "low",
                "close": "close",
                "收盘": "close",
                "volume": "volume",
                "成交量": "volume",
                "amount": "amount",
                "成交额": "amount",
                "change_pct": "change_pct",
                "涨跌幅": "change_pct",
            }

            df_hist = self._normalize_df_columns(df_hist, col_map)
            if "date" in df_hist.columns:
                df_hist = self._set_datetime_index(df_hist, "date")
            df_hist = self._to_numeric_cols(df_hist, ["open", "high", "low", "close", "volume", "amount", "change_pct"])

            if start_date:
                df_hist = df_hist[df_hist.index >= pd.Timestamp(start_date)]
            if end_date:
                df_hist = df_hist[df_hist.index <= pd.Timestamp(end_date)]

            return df_hist
        except Exception as e:
            _log_api_error(f"get_industry_daily for {industry_name}", e)
            return pd.DataFrame()

    def get_industry_list(
        self,
        level: IndustryLevel = "sw_l1",
    ) -> List[str]:
        """获取行业分类列表

        使用同花顺行业分类。
        """
        self._require_available()
        try:
            df = ak.stock_board_industry_name_ths()

            if df is None or df.empty:
                return []

            name_col = "name" if "name" in df.columns else df.columns[0]
            return df[name_col].dropna().unique().tolist()
        except Exception as e:
            _log_api_error(f"get_industry_list for level={level}", e)
            return []

    def get_industry_classification(
        self,
        symbols: List[str],
        level: IndustryLevel = "sw_l1",
    ) -> pd.DataFrame:
        """获取股票的行业分类信息

        使用巨潮资讯 stock_profile_cninfo。
        """
        self._require_available()
        try:
            rows = []
            for symbol in symbols:
                ak_symbol = self._normalize_symbol(symbol)
                try:
                    info = ak.stock_profile_cninfo(symbol=ak_symbol)

                    if info is not None and not info.empty:
                        industry = None
                        company_name = None
                        for col in info.columns:
                            if "行业" in col:
                                industry = str(info[col].iloc[0]) if pd.notna(info[col].iloc[0]) else None
                            elif "公司" in col and "名称" in col:
                                company_name = str(info[col].iloc[0]) if pd.notna(info[col].iloc[0]) else None

                        rows.append({
                            "symbol": symbol,
                            "industry": industry,
                            "industry_code": None,
                            "name": company_name,
                        })
                except Exception as e:
                    _log_api_error(f"stock_profile_cninfo for {symbol}", e)
                    rows.append({
                        "symbol": symbol,
                        "industry": None,
                        "industry_code": None,
                        "name": None,
                    })

                time.sleep(0.1)

            return pd.DataFrame(rows)
        except Exception as e:
            _log_api_error("get_industry_classification", e)
            return pd.DataFrame()

    # ==================== 5. 宏观与情绪数据 ====================

    def get_bond_yield(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取国债收益率曲线数据"""
        self._require_available()
        try:
            df = ak.bond_zh_us_rate()

            if df is None or df.empty:
                return pd.DataFrame()

            # 兼容不同版本的列名
            col_map = {
                "日期": "date",
                "1年": "yield_1y",
                "5年": "yield_5y",
                "10年": "yield_10y",
                "30年": "yield_30y",
                "中国国债收益率1年": "yield_1y",
                "中国国债收益率2年": "yield_2y",
                "中国国债收益率5年": "yield_5y",
                "中国国债收益率10年": "yield_10y",
                "中国国债收益率30年": "yield_30y",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            yield_cols = [c for c in ["yield_1y", "yield_2y", "yield_5y", "yield_10y", "yield_30y"] if c in df.columns]
            df = self._to_numeric_cols(df, yield_cols)

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            _log_api_error("get_bond_yield", e)
            return pd.DataFrame()

    def get_market_spot(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的全市场行情快照

        使用新浪 API (stock_zh_a_spot)。
        """
        self._require_available()
        try:
            df = ak.stock_zh_a_spot()

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "code": "symbol",
                "代码": "symbol",
                "name": "name",
                "名称": "name",
                "trade": "close",
                "最新价": "close",
                "pricechange": "change_pct",
                "涨跌幅": "change_pct",
                "volume": "volume",
                "成交量": "volume",
                "amount": "amount",
                "成交额": "amount",
                "mktcap": "market_cap",
                "总市值": "market_cap",
                "nmc": "circulating_market_cap",
                "流通市值": "circulating_market_cap",
                "pe": "pe_ratio",
                "市盈率-动态": "pe_ratio",
                "pb": "pb_ratio",
                "市净率": "pb_ratio",
                "turnoverratio": "turnover_rate",
                "换手率": "turnover_rate",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._to_numeric_cols(df, ["close", "change_pct", "volume", "amount", "market_cap", "pe_ratio", "pb_ratio", "turnover_rate"])

            if "symbol" in df.columns:
                df = df.set_index("symbol")

            return df
        except Exception as e:
            _log_api_error(f"get_market_spot for {date}", e)
            return pd.DataFrame()

    def get_money_flow(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的资金流向数据"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            market = "sh" if ak_symbol.startswith("6") else "sz"

            df = ak.stock_individual_fund_flow(stock=ak_symbol, market=market)

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "日期": "date",
                "主力净流入-净额": "net_inflow",
                "小单净流入-净额": "net_inflow_small",
                "中单净流入-净额": "net_inflow_medium",
                "大单净流入-净额": "net_inflow_large",
                "超大单净流入-净额": "net_inflow_super",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["net_inflow", "net_inflow_small", "net_inflow_medium", "net_inflow_large", "net_inflow_super"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            _log_api_error(f"get_money_flow for {symbol}", e)
            return pd.DataFrame()

    def get_north_money(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取北向资金的每日净流入数据"""
        self._require_available()
        try:
            df = ak.stock_hsgt_hist_em(symbol="北向资金")

            if df is None or df.empty:
                return pd.DataFrame()

            # 兼容列名
            col_map = {
                "日期": "date",
                "当日净流入": "net_inflow",
                "当日成交净买额": "net_inflow",
                "当日买入额": "buy_amount",
                "买入成交额": "buy_amount",
                "当日卖出额": "sell_amount",
                "卖出成交额": "sell_amount",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["net_inflow", "buy_amount", "sell_amount"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            _log_api_error("get_north_money", e)
            return pd.DataFrame()

    def get_north_money_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取北向资金对单只股票的持仓数据"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            df = ak.stock_hsgt_individual_em(symbol=ak_symbol)

            if df is None or df.empty:
                return pd.DataFrame()

            # 兼容列名（实际列名可能不同）
            col_map = {
                "持股日期": "date",
                "日期": "date",
                "持股数量": "hold_shares",
                "持股市值": "hold_amount",
                "持股数量占A股百分比": "hold_ratio",
                "持股比例": "hold_ratio",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["hold_shares", "hold_ratio", "hold_amount"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            _log_api_error(f"get_north_money_holdings for {symbol}", e)
            return pd.DataFrame()

    # ==================== 6. 辅助数据 ====================

    def get_trading_calendar(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DatetimeIndex:
        """获取交易日历"""
        self._require_available()
        try:
            df = ak.tool_trade_date_hist_sina()

            if df is None or df.empty:
                return pd.DatetimeIndex([])

            date_col = None
            for col in df.columns:
                if "日期" in col or "date" in col.lower() or "trade" in col.lower():
                    date_col = col
                    break

            if date_col is None:
                date_col = df.columns[0]

            dates = pd.to_datetime(df[date_col])
            dates = dates.sort_values()

            if start_date:
                dates = dates[dates >= pd.Timestamp(start_date)]
            if end_date:
                dates = dates[dates <= pd.Timestamp(end_date)]

            return pd.DatetimeIndex(dates)
        except Exception as e:
            _log_api_error("get_trading_calendar", e)
            return pd.DatetimeIndex([])

    def get_stock_info(
        self,
        symbol: str,
    ) -> Dict:
        """获取单只股票的基本信息

        使用巨潮资讯 stock_profile_cninfo。
        """
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            info_df = ak.stock_profile_cninfo(symbol=ak_symbol)

            if info_df is None or info_df.empty:
                return {}

            info_dict = {}
            for col in info_df.columns:
                value = info_df[col].iloc[0] if len(info_df) > 0 else None
                if value is None or pd.isna(value):
                    continue

                if "公司" in col and "名称" in col:
                    info_dict["name"] = str(value)
                elif "行业" in col:
                    info_dict["industry"] = str(value)
                elif "上市" in col and "日期" in col:
                    info_dict["list_date"] = str(value)
                elif "退市" in col or "delist" in col.lower():
                    info_dict["delist_date"] = str(value)
                elif "ST" in col or "特殊" in col:
                    info_dict["special_name"] = str(value)

            info_dict.setdefault("name", None)
            info_dict.setdefault("industry", None)
            info_dict.setdefault("list_date", None)
            info_dict.setdefault("delist_date", None)
            info_dict.setdefault("special_name", None)

            return info_dict
        except Exception as e:
            _log_api_error(f"get_stock_info for {symbol}", e)
            return {}

    def get_ah_premium(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取AH股溢价数据

        使用 ak.ah_market 获取AH股溢价数据。
        """
        self._require_available()
        try:
            df = ak.ah_market()
            if df is None or df.empty:
                return pd.DataFrame()
            col_map = {
                "序号": "index",
                "代码": "symbol",
                "名称": "name",
                "最新价": "a_price",
                "涨跌幅": "change_pct",
                "今开": "open",
                "最高": "high",
                "最低": "low",
                "昨收": "prev_close",
                "H股代码": "h_symbol",
                "H股名称": "h_name",
                "H股最新价": "h_price",
                "H股涨跌幅": "h_change_pct",
                "H股昨收": "h_prev_close",
            }
            existing_cols = {k: v for k, v in col_map.items() if k in df.columns}
            df = df.rename(columns=existing_cols)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
                df.index = pd.DatetimeIndex(df.index)
                df = df.sort_index()
            return df
        except Exception as e:
            _log_api_error(f"get_ah_premium for {symbol}", e)
            return pd.DataFrame()

    def get_margin_trading(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的融资融券数据

        使用 stock_margin_sse / stock_margin_szse。
        """
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            is_sh = ak_symbol.startswith("6")

            # 获取日期范围内的数据
            if start_date and end_date:
                dates = pd.bdate_range(start=start_date, end=end_date)
            elif start_date:
                dates = pd.bdate_range(start=start_date, periods=60)
            elif end_date:
                dates = pd.bdate_range(end=end_date, periods=60)
            else:
                dates = pd.bdate_range(end=pd.Timestamp.today(), periods=30)

            all_data = []
            for d in dates[-20:]:  # 最近20个交易日
                date_str = d.strftime("%Y%m%d")
                try:
                    if is_sh:
                        df = ak.stock_margin_sse(start_date=date_str, end_date=date_str)
                    else:
                        df = ak.stock_margin_szse(date=date_str)

                    if df is not None and not df.empty:
                        all_data.append(df)
                except Exception as e:
                    logger.debug("get_margin_trading: daily data fetch failed for %s on %s: %s", symbol, date_str, e)
                    continue

                time.sleep(0.1)

            if not all_data:
                return pd.DataFrame()

            df = pd.concat(all_data, ignore_index=True)

            # 兼容列名
            col_map = {
                "信用交易日期": "date",
                "日期": "date",
                "融资余额": "margin_balance",
                "融资买入额": "margin_buy",
                "融资偿还额": "margin_repay",
                "融券余量": "short_balance",
                "融券卖出量": "short_sell",
            }

            df = self._normalize_df_columns(df, col_map)
            if "date" in df.columns:
                df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["margin_balance", "margin_buy", "margin_repay", "short_balance", "short_sell"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            _log_api_error(f"get_margin_trading for {symbol}", e)
            return pd.DataFrame()

    def get_analyst_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取分析师盈利预测数据（一致预期）"""
        self._require_available()
        try:
            norm_symbol = self._normalize_symbol(symbol)
            df = ak.stock_profit_forecast_ths(symbol=norm_symbol)

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "年度": "year",
                "预测机构数": "num_analysts",
                "均值": "eps_mean",
                "最小值": "eps_min",
                "最大值": "eps_max",
            }
            df = self._normalize_df_columns(df, col_map)
            # THS 返回的是年度预测列表。为了符合时间序列要求，
            # 我们将预测发布时间设为今天（通常用于最新的横截面分析）
            df["date"] = pd.Timestamp.today().normalize()
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["year", "num_analysts", "eps_mean", "eps_min", "eps_max"])
            return df
        except Exception as e:
            _log_api_error(f"get_analyst_forecast for {symbol}", e)
            return pd.DataFrame()

    def get_shareholder_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取股东人数及户均持股数据"""
        self._require_available()
        try:
            norm_symbol = self._normalize_symbol(symbol)
            df = ak.stock_zh_a_gdhs(symbol=norm_symbol)

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "数据日期": "date",
                "股东人数": "num_shareholders",
                "股东人数-较上期变化": "num_shareholders_change",
                "户均持股数": "avg_hold_shares",
            }
            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")

            if "num_shareholders_change" in df.columns:
                df["num_shareholders_change"] = (
                    df["num_shareholders_change"]
                    .astype(str)
                    .str.replace("%", "")
                    .replace("nan", "0")
                )

            df = self._to_numeric_cols(
                df, ["num_shareholders", "num_shareholders_change", "avg_hold_shares"]
            )

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"get_shareholder_data for {symbol}", e)
            return pd.DataFrame()

    def get_macro_indicator(
        self,
        indicator_type: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取宏观经济指标数据"""
        self._require_available()
        try:
            if indicator_type.lower() == "shibor":
                df = ak.macro_china_shibor_all()
                date_col = "日期"
                val_col = "O/N-定价"  # 隔夜利率定价
            elif indicator_type.lower() == "cpi":
                df = ak.macro_china_cpi()
                date_col = "月份"
                val_col = "当前值"
            else:
                logger.warning(f"Unsupported macro indicator: {indicator_type}")
                return pd.DataFrame()

            if df is None or df.empty:
                return pd.DataFrame()

            df = df.rename(columns={date_col: "date", val_col: indicator_type})
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, [indicator_type])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df.sort_index()
        except Exception as e:
            _log_api_error(f"get_macro_indicator for {indicator_type}", e)
            return pd.DataFrame()



    # ==================== 7. 交易事件 ====================

    def get_dragon_tiger_list(self, date: str) -> pd.DataFrame:
        """获取龙虎榜明细"""
        self._require_available()
        try:
            df = ak.stock_lhb_detail_em(start_date=date, end_date=date)
            if df is None or df.empty:
                return pd.DataFrame()
            col_map = {
                "代码": "code", "序号": "index", "名称": "name",
                "最新价": "close", "涨跌幅": "change_pct",
                "换手率": "turnover_rate", "成交额": "amount",
                "龙虎榜净买额": "net_inflow", "买入额": "buy_amount",
                "卖出额": "sell_amount", "上榜原因": "reason",
            }
            df = self._normalize_df_columns(df, col_map)
            return df
        except Exception as e:
            _log_api_error(f"get_dragon_tiger_list for {date}", e)
            return pd.DataFrame()

    def get_dragon_tiger_summary(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """龙虎榜统计"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            df = ak.stock_lhb_stock_statistic_em(symbol=ak_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_dragon_tiger_summary for {symbol}", e)
            return pd.DataFrame()

    def get_limit_up_pool(self, date: str) -> pd.DataFrame:
        """涨停股池"""
        self._require_available()
        try:
            fmt_date = date.replace("-", "")
            df = ak.stock_zt_pool_em(date=fmt_date)
            if df is None or df.empty:
                return pd.DataFrame()
            col_map = {
                "代码": "code", "名称": "name", "最新价": "close",
                "涨跌幅": "change_pct", "连板数": "limit_count",
                "封板资金": "limit_amount", "首次封板时间": "first_limit_time",
                "最后封板时间": "last_limit_time", "涨停统计": "reason",
            }
            df = self._normalize_df_columns(df, col_map)
            return df
        except Exception as e:
            _log_api_error(f"get_limit_up_pool for {date}", e)
            return pd.DataFrame()

    def get_limit_down_pool(self, date: str) -> pd.DataFrame:
        """跌停股池"""
        self._require_available()
        try:
            fmt_date = date.replace("-", "")
            df = ak.stock_zt_pool_dtgc_em(date=fmt_date)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_limit_down_pool for {date}", e)
            return pd.DataFrame()

    def get_limit_stats(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """涨跌停统计"""
        self._require_available()
        try:
            if end_date:
                fmt_date = end_date.replace("-", "")
            else:
                fmt_date = pd.Timestamp.today().strftime("%Y%m%d")
            df = ak.stock_zt_pool_previous_em(date=fmt_date)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_limit_stats", e)
            return pd.DataFrame()

    def get_limit_list(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """个股涨跌停历史列表"""
        self._require_available()
        try:
            # AKShare 无直接个股涨跌停历史 API，使用 stock_zt_pool_previous_em 间接获取
            # 获取日期范围
            if start_date and end_date:
                dates = pd.bdate_range(start=start_date, end=end_date)
            elif start_date:
                dates = pd.bdate_range(start=start_date, periods=60)
            elif end_date:
                dates = pd.bdate_range(end=end_date, periods=60)
            else:
                dates = pd.bdate_range(end=pd.Timestamp.today(), periods=30)

            symbol_code = self._normalize_symbol(symbol)
            all_data = []
            for d in dates[-30:]:  # 最近30个交易日
                date_str = d.strftime("%Y%m%d")
                try:
                    df = ak.stock_zt_pool_em(date=date_str)
                    if df is not None and not df.empty:
                        if "代码" in df.columns:
                            df = df[df["代码"] == symbol_code]
                            if not df.empty:
                                df["date"] = d.strftime("%Y-%m-%d")
                                df["limit_type"] = "涨停"
                                all_data.append(df)
                except Exception:
                    continue
                try:
                    df = ak.stock_zt_pool_dtgc_em(date=date_str)
                    if df is not None and not df.empty:
                        if "代码" in df.columns:
                            df = df[df["代码"] == symbol_code]
                            if not df.empty:
                                df["date"] = d.strftime("%Y-%m-%d")
                                df["limit_type"] = "跌停"
                                all_data.append(df)
                except Exception:
                    continue

            if not all_data:
                return pd.DataFrame()
            return pd.concat(all_data, ignore_index=True)
        except Exception as e:
            _log_api_error(f"get_limit_list for {symbol}", e)
            return pd.DataFrame()

    def get_block_deal(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """大宗交易 - 个股"""
        self._require_available()
        try:
            sd = self._normalize_date(start_date) if start_date else None
            ed = self._normalize_date(end_date) if end_date else None
            # stock_dzjy_mrtj: 大宗交易每日统计，按日期范围获取
            df = ak.stock_dzjy_mrtj(start_date=sd, end_date=ed)
            if df is None or df.empty:
                return pd.DataFrame()
            # 按 symbol 过滤
            symbol_code = self._normalize_symbol(symbol)
            if "代码" in df.columns:
                df = df[df["代码"] == symbol_code]
            elif "SECURITY_CODE" in df.columns:
                df = df[df["SECURITY_CODE"] == symbol_code]
            return df
        except Exception as e:
            _log_api_error(f"get_block_deal for {symbol}", e)
            return pd.DataFrame()

    def get_block_deal_summary(self, date: str) -> pd.DataFrame:
        """大宗交易汇总"""
        self._require_available()
        try:
            nd = self._normalize_date(date)
            # stock_dzjy_sctj: 大宗交易统计汇总
            df = ak.stock_dzjy_sctj()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_block_deal_summary for {date}", e)
            return pd.DataFrame()

    # ==================== 8. 公司事件 ====================

    def get_equity_pledge(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """股权质押 - 个股明细"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            # 使用 per-stock 版本
            df = ak.stock_gpzy_individual_pledge_ratio_detail_em(symbol=ak_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_equity_pledge for {symbol}", e)
            return pd.DataFrame()

    def get_restricted_release(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """限售解禁"""
        self._require_available()
        try:
            sd = self._normalize_date(start_date) if start_date else ""
            ed = self._normalize_date(end_date) if end_date else ""
            df = ak.stock_restricted_release_detail_em(start_date=sd, end_date=ed)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_restricted_release", e)
            return pd.DataFrame()

    def get_goodwill_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """商誉数据"""
        self._require_available()
        try:
            # stock_sy_em 需要日期参数，默认最近一期
            date_str = self._normalize_date(end_date) if end_date else ""
            df = ak.stock_sy_em(date=date_str) if date_str else ak.stock_sy_em()
            if df is None or df.empty:
                return pd.DataFrame()
            symbol_code = self._normalize_symbol(symbol)
            if "代码" in df.columns:
                df = df[df["代码"] == symbol_code]
            elif "SECURITY_CODE" in df.columns:
                df = df[df["SECURITY_CODE"] == symbol_code]
            return df
        except Exception as e:
            _log_api_error(f"get_goodwill_data for {symbol}", e)
            return pd.DataFrame()

    def get_repurchase_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """股票回购"""
        self._require_available()
        try:
            # stock_repurchase_em 不支持 symbol 参数，返回全量数据
            df = ak.stock_repurchase_em()
            if df is None or df.empty:
                return pd.DataFrame()
            # 按 symbol 过滤
            symbol_code = self._normalize_symbol(symbol)
            if "代码" in df.columns:
                df = df[df["代码"] == symbol_code]
            elif "SECURITY_CODE" in df.columns:
                df = df[df["SECURITY_CODE"] == symbol_code]
            return df
        except Exception as e:
            _log_api_error(f"get_repurchase_data for {symbol}", e)
            return pd.DataFrame()

    def get_performance_forecast(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """业绩预告"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            # stock_profit_forecast_em 返回全部股票盈利预测
            df = ak.stock_profit_forecast_em(symbol=ak_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_performance_forecast for {symbol}", e)
            return pd.DataFrame()

    def get_performance_express(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """业绩快报"""
        self._require_available()
        try:
            # stock_yjkb_em 需要日期参数
            date_str = self._normalize_date(end_date) if end_date else ""
            df = ak.stock_yjkb_em(date=date_str) if date_str else ak.stock_yjkb_em()
            if df is None or df.empty:
                return pd.DataFrame()
            symbol_code = self._normalize_symbol(symbol)
            if "代码" in df.columns:
                df = df[df["代码"] == symbol_code]
            elif "SECURITY_CODE" in df.columns:
                df = df[df["SECURITY_CODE"] == symbol_code]
            return df
        except Exception as e:
            _log_api_error(f"get_performance_express for {symbol}", e)
            return pd.DataFrame()

    def get_institutional_research(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """机构调研"""
        self._require_available()
        try:
            # stock_jgdy_tj_em 使用日期参数，不支持 symbol 过滤
            date_str = self._normalize_date(start_date) if start_date else "20240101"
            df = ak.stock_jgdy_tj_em(date=date_str)
            if df is None or df.empty:
                return pd.DataFrame()
            # 按 symbol 过滤
            symbol_code = self._normalize_symbol(symbol)
            if "代码" in df.columns:
                df = df[df["代码"] == symbol_code]
            elif "SECURITY_CODE" in df.columns:
                df = df[df["SECURITY_CODE"] == symbol_code]
            return df
        except Exception as e:
            _log_api_error(f"get_institutional_research for {symbol}", e)
            return pd.DataFrame()

    # ==================== 9. 板块与概念 ====================

    def get_concept_list(self) -> pd.DataFrame:
        """概念板块列表"""
        self._require_available()
        try:
            df = ak.stock_board_concept_name_em()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_concept_list", e)
            return pd.DataFrame()

    def get_concept_constituents(self, concept_code: str) -> pd.DataFrame:
        """概念成分股"""
        self._require_available()
        try:
            df = ak.stock_board_concept_cons_em(symbol=concept_code)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_concept_constituents for {concept_code}", e)
            return pd.DataFrame()

    def get_stock_industry(self, symbol: str) -> Dict:
        """个股行业信息"""
        info = self.get_stock_info(symbol)
        # 补充概念信息
        info["concept"] = []
        return info

    def get_name_history(self, symbol: str) -> pd.DataFrame:
        """股票更名历史"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            df = ak.stock_info_change_name(symbol=ak_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_name_history for {symbol}", e)
            return pd.DataFrame()

    def get_st_stocks(self) -> List[str]:
        """ST股票列表"""
        self._require_available()
        try:
            df = ak.stock_zh_a_spot()
            if df is None or df.empty:
                return []
            # 筛选名称中包含ST的股票
            name_col = None
            for col in df.columns:
                if "名称" in col:
                    name_col = col
                    break
            if name_col is None:
                return []
            st_df = df[df[name_col].str.contains("ST", na=False)]
            code_col = None
            for col in st_df.columns:
                if "代码" in col:
                    code_col = col
                    break
            if code_col is None:
                return []
            return st_df[code_col].tolist()
        except Exception as e:
            _log_api_error("get_st_stocks", e)
            return []

    # ==================== 10. 基金与可转债 ====================

    def get_etf_list(self) -> pd.DataFrame:
        """ETF列表"""
        self._require_available()
        try:
            df = ak.fund_etf_category_sina()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_etf_list", e)
            return pd.DataFrame()

    def get_etf_hist(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """ETF历史行情"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            df = ak.fund_etf_hist_sina(symbol=ak_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount"])
            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]
            return df
        except Exception as e:
            _log_api_error(f"get_etf_hist for {symbol}", e)
            return pd.DataFrame()

    def get_fund_nav(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """基金净值历史"""
        self._require_available()
        try:
            df = ak.fund_open_fund_info_em(symbol=symbol, indicator="单位净值走势")
            if df is None or df.empty:
                return pd.DataFrame()
            col_map = {"净值日期": "date", "单位净值": "nav", "累计净值": "acc_nav", "日增长率": "change_pct"}
            df = self._normalize_df_columns(df, col_map)
            if "date" in df.columns:
                df = self._set_datetime_index(df, "date")
            return df
        except Exception as e:
            _log_api_error(f"get_fund_nav for {symbol}", e)
            return pd.DataFrame()

    def get_convert_bond_list(self) -> pd.DataFrame:
        """可转债列表"""
        self._require_available()
        try:
            df = ak.bond_cb_jsl()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_convert_bond_list", e)
            return pd.DataFrame()

    def get_convert_bond_hist(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """可转债历史行情"""
        self._require_available()
        try:
            symbol_code = self._normalize_symbol(symbol)
            df = ak.bond_cb_adj_logs_jsl(symbol=symbol_code)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_convert_bond_hist for {symbol}", e)
            return pd.DataFrame()

    def get_fund_portfolio(self, fund_code: str) -> pd.DataFrame:
        """基金持仓"""
        self._require_available()
        try:
            date_str = "2024"  # 默认最新年
            df = ak.fund_portfolio_hold_em(symbol=fund_code, date=date_str)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_fund_portfolio for {fund_code}", e)
            return pd.DataFrame()

    def get_lof_list(self) -> pd.DataFrame:
        """LOF基金列表"""
        self._require_available()
        try:
            df = ak.fund_lof_spot_em()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_lof_list", e)
            return pd.DataFrame()

    # ==================== 11. 宏观扩展 ====================

    def get_cpi_data(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """CPI数据"""
        return self.get_macro_indicator("cpi", start_date, end_date)

    def get_ppi_data(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """PPI数据"""
        self._require_available()
        try:
            df = ak.macro_china_ppi()
            if df is None or df.empty:
                return pd.DataFrame()
            col_map = {"月份": "date", "今月": "ppi_yoy", "去年同月": "ppi_base"}
            df = self._normalize_df_columns(df, col_map)
            if "date" in df.columns:
                df = self._set_datetime_index(df, "date")
            return df
        except Exception as e:
            _log_api_error("get_ppi_data", e)
            return pd.DataFrame()

    def get_pmi_index(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """PMI指数"""
        self._require_available()
        try:
            df = ak.macro_china_pmi()
            if df is None or df.empty:
                return pd.DataFrame()
            col_map = {"月份": "date", "统计数据": "pmi"}
            df = self._normalize_df_columns(df, col_map)
            if "date" in df.columns:
                df = self._set_datetime_index(df, "date")
            return df
        except Exception as e:
            _log_api_error("get_pmi_index", e)
            return pd.DataFrame()

    def get_m2_supply(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """M2货币供应量"""
        self._require_available()
        try:
            df = ak.macro_china_money_supply()
            if df is None or df.empty:
                return pd.DataFrame()
            col_map = {"月份": "date", "M2(亿元)": "m2", "M1(亿元)": "m1", "M0(亿元)": "m0"}
            df = self._normalize_df_columns(df, col_map)
            if "date" in df.columns:
                df = self._set_datetime_index(df, "date")
            return df
        except Exception as e:
            _log_api_error("get_m2_supply", e)
            return pd.DataFrame()

    def get_gdp(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """GDP数据"""
        self._require_available()
        try:
            df = ak.macro_china_gdp()
            if df is None or df.empty:
                return pd.DataFrame()
            col_map = {"季度": "date", "绝对值(亿元)": "gdp", "同比增长": "gdp_yoy"}
            df = self._normalize_df_columns(df, col_map)
            if "date" in df.columns:
                df = self._set_datetime_index(df, "date")
            return df
        except Exception as e:
            _log_api_error("get_gdp", e)
            return pd.DataFrame()

    def get_gold_price(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """黄金价格"""
        self._require_available()
        try:
            df = ak.macro_china_fx_gold()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_gold_price", e)
            return pd.DataFrame()

    def get_crude_oil(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """原油价格"""
        self._require_available()
        try:
            df = ak.macro_china_oil_price_em()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_crude_oil", e)
            return pd.DataFrame()

    def get_shibor_rate(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """Shibor利率"""
        return self.get_macro_indicator("shibor", start_date, end_date)

    def get_social_financing(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """社会融资规模"""
        self._require_available()
        try:
            df = ak.macro_china_new_financial_credit()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_social_financing", e)
            return pd.DataFrame()

    def get_foreign_trade(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """外贸数据"""
        self._require_available()
        try:
            df = ak.macro_china_trade_balance()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_foreign_trade", e)
            return pd.DataFrame()

    def get_currency_exchange_rate(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """汇率数据"""
        self._require_available()
        try:
            df = ak.macro_china_exchange_rate()
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error("get_currency_exchange_rate", e)
            return pd.DataFrame()

    def get_macro_series(self, indicators: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """批量宏观数据"""
        result = pd.DataFrame()
        for indicator in indicators:
            try:
                df = self.get_macro_indicator(indicator, start_date, end_date)
                if df is not None and not df.empty:
                    if result.empty:
                        result = df
                    else:
                        result = result.join(df, how="outer")
            except Exception:
                pass
        return result

    # ==================== 12. 股东深度 ====================

    def get_top_shareholders(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """前十大股东"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            df = ak.stock_gdfx_free_holding_detail_em(symbol=ak_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_top_shareholders for {symbol}", e)
            return pd.DataFrame()

    def get_top10_float_shareholders(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """前十大流通股东"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            df = ak.stock_gdfx_free_top_10_em(symbol=ak_symbol)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_top10_float_shareholders for {symbol}", e)
            return pd.DataFrame()

    def get_institution_holdings(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """机构持仓"""
        self._require_available()
        try:
            symbol_code = self._normalize_symbol(symbol)
            date_str = "20240331"  # 默认最新季度
            df = ak.stock_report_fund_hold(symbol="机构持仓", date=date_str)
            if df is None or df.empty:
                return pd.DataFrame()
            # 按 symbol 过滤
            if "代码" in df.columns:
                df = df[df["代码"] == symbol_code]
            elif "SECURITY_CODE" in df.columns:
                df = df[df["SECURITY_CODE"] == symbol_code]
            return df
        except Exception as e:
            _log_api_error(f"get_institution_holdings for {symbol}", e)
            return pd.DataFrame()

    def get_shareholder_changes(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """股东增减持"""
        self._require_available()
        try:
            symbol_code = self._normalize_symbol(symbol)
            df = ak.stock_shareholder_change_ths(symbol=symbol_code)
            if df is None or df.empty:
                return pd.DataFrame()
            return df
        except Exception as e:
            _log_api_error(f"get_shareholder_changes for {symbol}", e)
            return pd.DataFrame()



def init_akshare_data_source() -> None:
    """初始化 AKShare 数据源"""
    from .abstract_data_source import DataSourceContext
    DataSourceContext.set_data_source(AKShareDataSource())
