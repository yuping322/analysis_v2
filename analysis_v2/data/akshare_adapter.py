"""AKShare 数据源实现

基于 AKShare 开源库的数据源适配器，
对接东方财富等公开数据源。
"""

import logging
import time
from typing import Optional, List, Dict

import pandas as pd
import akshare as ak

from ..core.interface import (
    AbstractDataSource,
    AdjustType,
    FinancialTable,
    ReportPeriod,
    MinuteFreq,
    IndustryLevel,
)

logger = logging.getLogger(__name__)


class AKShareDataSource(AbstractDataSource):
    """AKShare 数据源实现"""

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

    # ==================== 1. 行情数据 ====================

    def get_stock_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame:
        """获取单只股票的日线行情数据"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            if count is not None and start_date is None and end_date is None:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
                start_dt = pd.Timestamp(end_date) - pd.offsets.BDay(count * 2)
                start_date = start_dt.strftime("%Y-%m-%d")

            ak_start = self._normalize_date(start_date) if start_date else ""
            ak_end = self._normalize_date(end_date) if end_date else ""
            ak_adjust = adjust if adjust != "none" else ""

            df = ak.stock_zh_a_hist(
                symbol=ak_symbol,
                period="daily",
                start_date=ak_start,
                end_date=ak_end,
                adjust=ak_adjust,
            )

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "日期": "date",
                "开盘": "open",
                "最高": "high",
                "最低": "low",
                "收盘": "close",
                "成交量": "volume",
                "成交额": "amount",
                "换手率": "turnover_rate",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount", "turnover_rate"])

            if count is not None:
                df = df.tail(count)

            return df
        except Exception as e:
            logger.error(f"get_stock_daily failed for {symbol}: {e}")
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
                logger.error(f"get_stock_daily_batch failed for {symbol}: {e}")
                result[symbol] = pd.DataFrame()
        return result

    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: MinuteFreq = "5min",
    ) -> pd.DataFrame:
        """获取单只股票的分时行情数据"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)
            freq_map = {"1min": "1", "5min": "5", "15min": "15", "30min": "30", "60min": "60"}
            ak_period = freq_map.get(freq, "5")
            ak_date = self._normalize_date(date)

            df = ak.stock_zh_a_hist_min_em(
                symbol=ak_symbol,
                period=ak_period,
                start_date=f"{ak_date} 09:30:00",
                end_date=f"{ak_date} 15:00:00",
                adjust="",
            )

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "时间": "date",
                "开盘": "open",
                "最高": "high",
                "最低": "low",
                "收盘": "close",
                "成交量": "volume",
                "成交额": "amount",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount"])
            return df
        except Exception as e:
            logger.error(f"get_stock_minute failed for {symbol} on {date}: {e}")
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
            logger.error(f"get_valuation failed for {symbol}: {e}")
            return pd.DataFrame()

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
            logger.error(f"get_index_valuation failed for {index_symbol}: {e}")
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

            return df.sort_index()
        except Exception as e:
            logger.error(f"get_financial failed for {symbol}, table={table}: {e}")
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
                start_year = start_date[:4]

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
            logger.error(f"get_finance_indicators failed for {symbol}: {e}")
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
            logger.error(f"get_dividend failed for {symbol}: {e}")
            return pd.DataFrame()

    # ==================== 4. 指数与行业数据 ====================

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        """获取指数的日线行情数据"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            if count is not None and start_date is None and end_date is None:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
                start_dt = pd.Timestamp(end_date) - pd.offsets.BDay(count * 2)
                start_date = start_dt.strftime("%Y-%m-%d")

            ak_start = self._normalize_date(start_date) if start_date else ""
            ak_end = self._normalize_date(end_date) if end_date else ""

            prefix = "sh" if ak_symbol.startswith("000") else "sz"
            df = ak.stock_zh_index_daily_em(symbol=f"{prefix}{ak_symbol}")

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "volume": "volume",
                "amount": "amount",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]
            if count is not None:
                df = df.tail(count)

            return df
        except Exception as e:
            logger.error(f"get_index_daily failed for {symbol}: {e}")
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
            logger.error(f"get_index_components failed for {index_symbol}: {e}")
            return []

    def get_industry_daily(
        self,
        industry_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取行业指数的日线行情数据"""
        self._require_available()
        try:
            df = ak.stock_board_industry_name_em()

            if df is None or df.empty:
                return pd.DataFrame()

            name_col = None
            for col in df.columns:
                if "名称" in col or "name" in col.lower():
                    name_col = col
                    break

            if name_col is None:
                return pd.DataFrame()

            matched = df[df[name_col] == industry_name]
            if matched.empty:
                return pd.DataFrame()

            col_map = {
                "日期": "date",
                "开盘": "open",
                "最高": "high",
                "最低": "low",
                "收盘": "close",
                "成交量": "volume",
                "成交额": "amount",
                "涨跌幅": "change_pct",
            }

            result = self._normalize_df_columns(matched, col_map)
            if "date" in result.columns:
                result = self._set_datetime_index(result, "date")
            result = self._to_numeric_cols(result, ["open", "high", "low", "close", "volume", "amount", "change_pct"])

            if start_date:
                result = result[result.index >= pd.Timestamp(start_date)]
            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]

            return result
        except Exception as e:
            logger.error(f"get_industry_daily failed for {industry_name}: {e}")
            return pd.DataFrame()

    def get_industry_list(
        self,
        level: IndustryLevel = "sw_l1",
    ) -> List[str]:
        """获取行业分类列表"""
        self._require_available()
        try:
            if level == "sw_l1":
                df = ak.stock_board_industry_name_em()
            elif level == "sw_l2":
                df = ak.stock_board_industry_cons_em(symbol="全部")
            else:
                df = ak.stock_board_industry_name_em()

            if df is None or df.empty:
                return []

            name_col = None
            for col in df.columns:
                if "名称" in col or "name" in col.lower() or "板块" in col:
                    name_col = col
                    break

            if name_col is None:
                return []

            return df[name_col].dropna().unique().tolist()
        except Exception as e:
            logger.error(f"get_industry_list failed for level={level}: {e}")
            return []

    def get_industry_classification(
        self,
        symbols: List[str],
        level: IndustryLevel = "sw_l1",
    ) -> pd.DataFrame:
        """获取股票的行业分类信息"""
        self._require_available()
        try:
            rows = []
            for symbol in symbols:
                ak_symbol = self._normalize_symbol(symbol)
                info = ak.stock_individual_info_em(symbol=ak_symbol)

                if info is not None and not info.empty:
                    industry = None
                    industry_code = None
                    for _, row in info.iterrows():
                        item = str(row.iloc[0]) if len(row) > 0 else ""
                        value = str(row.iloc[1]) if len(row) > 1 else ""
                        if "行业" in item:
                            industry = value
                        elif "代码" in item:
                            industry_code = value

                    rows.append({
                        "symbol": symbol,
                        "industry": industry,
                        "industry_code": industry_code,
                    })

                time.sleep(0.1)

            return pd.DataFrame(rows)
        except Exception as e:
            logger.error(f"get_industry_classification failed: {e}")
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

            col_map = {
                "日期": "date",
                "1年": "yield_1y",
                "5年": "yield_5y",
                "10年": "yield_10y",
                "30年": "yield_30y",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["yield_1y", "yield_5y", "yield_10y", "yield_30y"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            logger.error(f"get_bond_yield failed: {e}")
            return pd.DataFrame()

    def get_market_spot(
        self,
        date: str,
    ) -> pd.DataFrame:
        """获取指定日期的全市场行情快照"""
        self._require_available()
        try:
            df = ak.stock_zh_a_spot_em()

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "代码": "symbol",
                "名称": "name",
                "最新价": "close",
                "涨跌幅": "change_pct",
                "成交量": "volume",
                "成交额": "amount",
                "总市值": "market_cap",
                "市盈率-动态": "pe_ratio",
                "市净率": "pb_ratio",
                "换手率": "turnover_rate",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._to_numeric_cols(df, ["close", "change_pct", "volume", "amount", "market_cap", "pe_ratio", "pb_ratio", "turnover_rate"])

            if "symbol" in df.columns:
                df = df.set_index("symbol")

            return df
        except Exception as e:
            logger.error(f"get_market_spot failed for {date}: {e}")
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

            df = ak.stock_individual_fund_flow(stock="沪深", symbol=ak_symbol)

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
            logger.error(f"get_money_flow failed for {symbol}: {e}")
            return pd.DataFrame()

    def get_north_money(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取北向资金的每日净流入数据"""
        self._require_available()
        try:
            df = ak.stock_hsgt_north_net_flow_in_em(symbol="北上")

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "日期": "date",
                "当日净流入": "net_inflow",
                "当日买入额": "buy_amount",
                "当日卖出额": "sell_amount",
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
            logger.error(f"get_north_money failed: {e}")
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

            col_map = {
                "日期": "date",
                "持股数量": "hold_shares",
                "持股比例": "hold_ratio",
                "持股市值": "hold_amount",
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
            logger.error(f"get_north_money_holdings failed for {symbol}: {e}")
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
            logger.error(f"get_trading_calendar failed: {e}")
            return pd.DatetimeIndex([])

    def get_stock_info(
        self,
        symbol: str,
    ) -> Dict:
        """获取单只股票的基本信息"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            info_df = ak.stock_individual_info_em(symbol=ak_symbol)

            if info_df is None or info_df.empty:
                return {}

            info_dict = {}
            for _, row in info_df.iterrows():
                item = str(row.iloc[0]) if len(row) > 0 else ""
                value = row.iloc[1] if len(row) > 1 else None

                if "名称" in item or "name" in item.lower():
                    info_dict["name"] = str(value) if value is not None else None
                elif "行业" in item or "industry" in item.lower():
                    info_dict["industry"] = str(value) if value is not None else None
                elif "上市" in item or "list" in item.lower():
                    info_dict["list_date"] = str(value) if value is not None else None
                elif "退市" in item or "delist" in item.lower():
                    info_dict["delist_date"] = str(value) if value is not None else None
                elif "ST" in item or "特殊" in item or "special" in item.lower():
                    info_dict["special_name"] = str(value) if value is not None else None

            info_dict.setdefault("name", None)
            info_dict.setdefault("industry", None)
            info_dict.setdefault("list_date", None)
            info_dict.setdefault("delist_date", None)
            info_dict.setdefault("special_name", None)

            return info_dict
        except Exception as e:
            logger.error(f"get_stock_info failed for {symbol}: {e}")
            return {}

    def get_margin_trading(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的融资融券数据"""
        self._require_available()
        try:
            ak_symbol = self._normalize_symbol(symbol)

            df = ak.stock_margin_detail_em(symbol=ak_symbol)

            if df is None or df.empty:
                return pd.DataFrame()

            col_map = {
                "日期": "date",
                "融资余额": "margin_balance",
                "融资买入额": "margin_buy",
                "融资偿还额": "margin_repay",
                "融券余量": "short_balance",
                "融券卖出量": "short_sell",
            }

            df = self._normalize_df_columns(df, col_map)
            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["margin_balance", "margin_buy", "margin_repay", "short_balance", "short_sell"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            logger.error(f"get_margin_trading failed for {symbol}: {e}")
            return pd.DataFrame()


def init_akshare_data_source() -> None:
    """初始化 AKShare 数据源"""
    from ..core.interface import DataSourceContext
    DataSourceContext.set_data_source(AKShareDataSource())
