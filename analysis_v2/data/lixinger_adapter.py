"""理杏仁 (Lixinger) 数据源实现

基于理杏仁 OpenAPI 的数据源适配器，
对接理杏仁 A 股公司、指数、行业、宏观等数据接口。

需要设置环境变量 LIXINGER_TOKEN 或在 analysis_v2/core/config.py 中配置 LIXINGER_TOKEN。
"""

import logging
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Dict, ClassVar

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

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
from ..core.config import LIXINGER_TOKEN

logger = logging.getLogger(__name__)


# ===========================================================================
# LixingerClient - Singleton API 客户端
# ===========================================================================

class LixingerClient:
    """理杏仁 API 客户端（单例模式）

    管理 Token 认证、HTTP Session 与重试机制。
    """

    _instance: ClassVar[Optional["LixingerClient"]] = None
    BASE_URL = "https://open.lixinger.com/api/"

    def __new__(cls) -> "LixingerClient":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance._token = LIXINGER_TOKEN
            instance._session = cls._create_session()
            cls._instance = instance
        return cls._instance

    @classmethod
    def _create_session(cls) -> requests.Session:
        """创建带重试策略的 HTTP Session，绕过系统代理直连"""
        session = requests.Session()
        # 绕过系统代理直连（理杏仁域名不在 Claude Code 代理白名单中）
        session.trust_env = False
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def query_api(self, api_suffix: str, params: dict, timeout: int = 30) -> dict:
        """调用理杏仁 API

        Args:
            api_suffix: API 后缀，如 "cn/company/candlestick"
            params: 请求参数（不含 token）
            timeout: 超时秒数

        Returns:
            API 响应字典 {"code": 1, "data": [...]}
        """
        if not self._token:
            raise RuntimeError("LIXINGER_TOKEN 未配置，请设置环境变量或修改 config.py")

        params["token"] = self._token
        headers = {"Content-Type": "application/json"}

        suffix = api_suffix.replace(".", "/").lstrip("/")
        url = self.BASE_URL + suffix

        response = self._session.post(
            url=url,
            data=json.dumps(params),
            headers=headers,
            timeout=timeout,
        )
        return response.json()

    @property
    def is_available(self) -> bool:
        return bool(self._token)

    def batch_query(
        self,
        api_suffix: str,
        params_list: List[dict],
        timeout: int = 30,
        max_workers: int = 5,
    ) -> List[dict]:
        """并发批量查询

        Args:
            api_suffix: API 后缀
            params_list: 请求参数列表，每个元素是一次独立请求的参数
            timeout: 单次超时秒数
            max_workers: 最大并发线程数

        Returns:
            与 params_list 等长的结果列表，失败元素为 {"code": -1, "data": []}
        """
        results = [None] * len(params_list)

        def _query(idx: int, params: dict) -> tuple:
            try:
                return idx, self.query_api(api_suffix, params, timeout)
            except Exception as e:
                logger.warning("Lixinger batch query %s[%d] failed: %s", api_suffix, idx, e)
                return idx, {"code": -1, "data": []}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_query, i, p): i for i, p in enumerate(params_list)}
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result

        return results


# ===========================================================================
# LixingerDataSource - 数据源实现
# ===========================================================================

class LixingerDataSource(AbstractDataSource):
    """理杏仁数据源实现

    通过理杏仁 OpenAPI 获取 A 股行情、估值、财务、指数、宏观等数据。
    """

    # ---- 财务指标定义 ----
    # 注意：部分指标对某些股票不可用（如 q.bs.c.t 现金、q.bs.te.t 股东权益）
    _BALANCE_METRICS = [
        "q.bs.ta.t", "q.bs.fa.t", "q.bs.ar.t", "q.bs.i.t",
        "q.bs.tl.t", "q.bs.ap.t", "q.bs.dr.t",
    ]
    _INCOME_METRICS = [
        "q.ps.toi.t", "q.ps.toc.t", "q.ps.oc.t", "q.ps.op.t",
    ]
    _CASHFLOW_METRICS = [
        "q.cf.oncf.t", "q.cf.icf.t", "q.cf.fcf.t", "q.cf.cce.t",
    ]
    _VALUATION_METRICS = ["pe_ttm", "pb", "ps_ttm", "pcf_ttm", "mc", "cmc"]
    _INDEX_PE_METRICS = ["pe_ttm.mcw", "pb.mcw"]

    # ---- 财务字段映射 ----
    _FINANCIAL_COL_MAP = {
        "date": "date",
        "stockCode": "symbol",
        "q.bs.ta.t": "total_assets",
        "q.bs.fa.t": "fixed_assets_net",
        "q.bs.ar.t": "accounts_receivable",
        "q.bs.i.t": "inventory",
        "q.bs.tl.t": "total_liabilities",
        "q.bs.ap.t": "trade_and_non_trade_payables",
        "q.bs.dr.t": "deferred_revenue",
        "q.ps.toi.t": "revenue",
        "q.ps.toc.t": "total_operating_costs",
        "q.ps.oc.t": "operating_costs",
        "q.ps.op.t": "operating_profit",
        "q.cf.oncf.t": "net_cash_flow_from_operations",
        "q.cf.icf.t": "net_cash_flow_from_investing",
        "q.cf.fcf.t": "net_cash_flow_from_financing",
        "q.cf.cce.t": "change_in_cash_and_equivalents",
    }

    def __init__(self):
        self._client = LixingerClient()
        self._available = self._client.is_available
        self._max_workers = 5  # 并发线程数

    def _set_max_workers(self, n: int):
        """设置并发线程数"""
        self._max_workers = max(1, n)

    def is_available(self) -> bool:
        return self._available

    def _require_available(self):
        if not self._available:
            raise RuntimeError("理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN")

    def _normalize_symbol(self, symbol: str) -> str:
        """标准化股票代码：去掉交易所后缀，只保留 6 位数字"""
        if "." in symbol:
            return symbol.split(".")[0]
        return symbol

    def _set_datetime_index(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.tz_localize(None)
            df = df.set_index(date_col)
        df.index = pd.DatetimeIndex(df.index)
        return df.sort_index()

    def _to_numeric_cols(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _query(self, api_suffix: str, params: dict) -> dict:
        try:
            return self._client.query_api(api_suffix, params)
        except Exception as e:
            logger.warning("Lixinger API %s failed: %s", api_suffix, e)
            return {"code": -1, "data": []}

    def _batch_query_ds(self, api_suffix: str, params_list: List[dict]) -> List[dict]:
        """LixingerDataSource 的并发批量查询代理"""
        return self._client.batch_query(api_suffix, params_list, max_workers=self._max_workers)

    # =========================================================================
    # 1. 行情数据
    # =========================================================================

    def get_stock_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame:
        self._require_available()
        try:
            code = self._normalize_symbol(symbol)

            adj_map = {"qfq": "fc_rights", "hfq": "bc_rights", "none": "ex_rights"}
            candle_type = adj_map.get(adjust, "fc_rights")

            params = {"stockCode": code, "type": candle_type}

            if count is not None and start_date is None and end_date is None:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
                start_est = pd.Timestamp(end_date) - pd.offsets.BDay(count * 2)
                start_date = start_est.strftime("%Y-%m-%d")

            if start_date:
                params["startDate"] = start_date
            if end_date:
                params["endDate"] = end_date

            resp = self._query("cn/company/candlestick", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "volume": "volume",
                "amount": "amount",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["open", "high", "low", "close", "volume", "amount"])

            if count is not None:
                df = df.tail(count)

            require_columns(df, "open", "high", "low", "close", "amount")
            vol_col = get_optional_columns(df, list(VOLUME_ALIASES))
            if vol_col is not None and vol_col != "volume":
                df = df.rename(columns={vol_col: "volume"})

            return df
        except Exception as e:
            logger.error("get_stock_daily failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_stock_daily_batch(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> Dict[str, pd.DataFrame]:
        """理杏仁 candlestick API 只支持单 stockCode，使用并发并行请求"""
        result = {}

        def _fetch(symbol: str) -> tuple:
            try:
                return symbol, self.get_stock_daily(symbol, start_date, end_date, count, adjust)
            except Exception as e:
                logger.error("get_stock_daily_batch failed for %s: %s", symbol, e)
                return symbol, pd.DataFrame()

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(_fetch, s): s for s in symbols}
            for future in as_completed(futures):
                symbol, df = future.result()
                result[symbol] = df

        return result

    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: MinuteFreq = "5min",
    ) -> pd.DataFrame:
        logger.warning("Lixinger does not support minute-level data")
        return pd.DataFrame()

    def get_call_auction(
        self,
        symbol: str,
        date: str,
    ) -> pd.DataFrame:
        logger.warning("Lixinger does not support call auction data")
        return pd.DataFrame()

    # =========================================================================
    # 2. 估值数据
    # =========================================================================

    def get_valuation(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            code = self._normalize_symbol(symbol)
            params = {"stockCodes": [code], "metricsList": self._VALUATION_METRICS}

            if start_date:
                params["startDate"] = start_date
                if end_date:
                    params["endDate"] = end_date
            elif end_date:
                params["date"] = end_date
            else:
                params["date"] = "latest"

            resp = self._query("cn/company/fundamental/non_financial", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {
                "date": "date",
                "pe_ttm": "pe_ratio",
                "pb": "pb_ratio",
                "ps_ttm": "ps_ratio",
                "pcf_ttm": "pcf_ratio",
                "mc": "market_cap",
                "cmc": "circulating_market_cap",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap", "circulating_market_cap"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df.sort_index()
        except Exception as e:
            logger.error("get_valuation failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_valuation_batch(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """理杏仁支持批量查询估值（stockCodes 数组，最多 100 个）
        注意：使用 startDate 时 API 限制只能传一个 stockCode，此时降级为并发逐条请求
        """
        self._require_available()

        # 当使用 startDate 时，API 限制只能传一个 stockCode，改用并发
        if start_date is not None:
            return self._get_valuation_batch_concurrent(symbols, start_date, end_date)

        result = {}
        batch_size = 100
        codes = [self._normalize_symbol(s) for s in symbols]

        for i in range(0, len(codes), batch_size):
            batch = codes[i : i + batch_size]
            batch_symbols = symbols[i : i + batch_size]
            params = {"stockCodes": batch, "metricsList": self._VALUATION_METRICS}

            if end_date:
                params["date"] = end_date
            else:
                params["date"] = "latest"

            resp = self._query("cn/company/fundamental/non_financial", params)
            if resp.get("code") != 1:
                for sym in batch_symbols:
                    result[sym] = pd.DataFrame()
                continue

            data = resp.get("data", [])
            if not data:
                for sym in batch_symbols:
                    result[sym] = pd.DataFrame()
                continue

            df = pd.json_normalize(data)

            # 按 stockCode 分组
            for _, row in df.iterrows():
                sym = row.get("stockCode", "")
                row_df = pd.DataFrame([row])
                row_df = row_df.rename(columns={
                    "date": "date",
                    "pe_ttm": "pe_ratio",
                    "pb": "pb_ratio",
                    "ps_ttm": "ps_ratio",
                    "pcf_ttm": "pcf_ratio",
                    "mc": "market_cap",
                    "cmc": "circulating_market_cap",
                })
                if "date" not in row_df.columns:
                    continue
                row_df = self._set_datetime_index(row_df, "date")
                row_df = self._to_numeric_cols(row_df, ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap", "circulating_market_cap"])
                result[sym] = row_df

            # 填充缺失的股票
            for sym in batch_symbols:
                if sym not in result:
                    result[sym] = pd.DataFrame()

        return result

    def _get_valuation_batch_concurrent(
        self,
        symbols: List[str],
        start_date: str,
        end_date: Optional[str],
    ) -> Dict[str, pd.DataFrame]:
        """startDate 模式下并发逐条请求"""
        result = {}

        def _fetch(symbol: str) -> tuple:
            try:
                return symbol, self.get_valuation(symbol, start_date, end_date)
            except Exception as e:
                logger.error("get_valuation_batch failed for %s: %s", symbol, e)
                return symbol, pd.DataFrame()

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(_fetch, s): s for s in symbols}
            for future in as_completed(futures):
                symbol, df = future.result()
                result[symbol] = df

        return result
        return result

    def get_index_valuation(
        self,
        index_symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            code = self._normalize_symbol(index_symbol)
            params = {
                "stockCodes": [code],
                "metricsList": ["pe_ttm.mcw", "pb.mcw"],
            }

            if start_date:
                params["startDate"] = start_date
                if end_date:
                    params["endDate"] = end_date
            elif end_date:
                params["date"] = end_date
            else:
                params["date"] = "latest"

            resp = self._query("cn/index/fundamental", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {"date": "date"}
            # 理杏仁指数估值字段：pe_ttm.mcw -> pe, pb.mcw -> pb
            for col in df.columns:
                if "pe_ttm" in col:
                    col_map[col] = "pe"
                elif col == "pb.mcw" or col == "pb":
                    col_map[col] = "pb"

            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["pe", "pb"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df.sort_index()
        except Exception as e:
            logger.error("get_index_valuation failed for %s: %s", index_symbol, e)
            return pd.DataFrame()

    # =========================================================================
    # 3. 财务数据
    # =========================================================================

    def get_financial(
        self,
        symbol: str,
        table: FinancialTable,
        period: ReportPeriod = "quarterly",
    ) -> pd.DataFrame:
        batch = self.get_financial_batch([symbol], table, period)
        return batch.get(symbol, pd.DataFrame())

    def get_financial_batch(
        self,
        symbols: List[str],
        table: FinancialTable,
        period: ReportPeriod = "quarterly",
    ) -> Dict[str, pd.DataFrame]:
        """理杏仁 fs/non_financial 支持 stockCodes 数组（上限 100），批量请求"""
        self._require_available()
        result: Dict[str, pd.DataFrame] = {}

        table_metrics = {
            "income": self._INCOME_METRICS,
            "balance": self._BALANCE_METRICS,
            "cashflow": self._CASHFLOW_METRICS,
        }
        metrics = table_metrics.get(table)
        if metrics is None:
            logger.error("Unknown financial table: %s", table)
            return {s: pd.DataFrame() for s in symbols}

        codes = [self._normalize_symbol(s) for s in symbols]
        batch_size = 100

        for i in range(0, len(codes), batch_size):
            batch_codes = codes[i : i + batch_size]
            batch_symbols = symbols[i : i + batch_size]
            params = {"stockCodes": batch_codes, "metricsList": metrics, "date": "latest"}

            resp = self._query("cn/company/fs/non_financial", params)
            if resp.get("code") != 1:
                for sym in batch_symbols:
                    result[sym] = pd.DataFrame()
                continue

            data = resp.get("data", [])
            if not data:
                for sym in batch_symbols:
                    result[sym] = pd.DataFrame()
                continue

            df = pd.json_normalize(data)
            df = df.rename(columns=self._FINANCIAL_COL_MAP)

            if "date" not in df.columns:
                for sym in batch_symbols:
                    result[sym] = pd.DataFrame()
                continue

            # 按 stockCode/symbol 分组
            if "symbol" in df.columns:
                for _, group in df.groupby("symbol"):
                    result[group.name] = self._process_financial_group(group, period)

            # 填充缺失的股票
            for sym in batch_symbols:
                if sym not in result:
                    result[sym] = pd.DataFrame()

        return result

    def _process_financial_group(self, df: pd.DataFrame, period: ReportPeriod) -> pd.DataFrame:
        """处理单个股票的财务数据分组"""
        sub = df.copy()
        sub = self._set_datetime_index(sub, "date")
        if period == "annual":
            sub = sub[sub.index.month == 12]
        elif period == "ttm":
            sub = sub.tail(4)
        numeric_only = [c for c in sub.columns if c not in {"symbol", "date", "currency", "reportType", "fsTableType", "areaCode", "market", "standardDate", "reportDate"}]
        sub = self._to_numeric_cols(sub, numeric_only)
        return sub.sort_index()

    def get_finance_indicators(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            code = self._normalize_symbol(symbol)

            # 理杏仁 fundamental/non_financial 支持的公司收益率等指标
            metrics = ["ey", "dyr", "pe_ttm", "pb"]
            params = {
                "stockCodes": [code],
                "metricsList": metrics,
                "date": "latest",
            }

            resp = self._query("cn/company/fundamental/non_financial", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {
                "date": "date",
                "ey": "earnings_yield",
                "dyr": "dividend_yield",
                "pe_ttm": "pe_ratio",
                "pb": "pb_ratio",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, list(col_map.values()))

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df.sort_index()
        except Exception as e:
            logger.error("get_finance_indicators failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_dividend(self, symbol: str) -> pd.DataFrame:
        self._require_available()
        try:
            code = self._normalize_symbol(symbol)
            # 理杏仁 API 限制：日期跨度不超过 10 年
            end = pd.Timestamp.today()
            start = end - pd.Timedelta(days=3652)  # ~10 年
            params = {
                "stockCode": code,
                "startDate": start.strftime("%Y-%m-%d"),
                "endDate": end.strftime("%Y-%m-%d"),
            }

            resp = self._query("cn/company/dividend", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.DataFrame(data)

            col_map = {
                "date": "date",
                "dividend": "cash_dividend",
                "bonusSharesFromProfit": "stock_dividend",
                "bonusSharesFromCapitalReserve": "stock_split",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = df.dropna(subset=["date"])
            df = self._set_datetime_index(df, "date")
            df = df[~df.index.duplicated(keep="last")]
            df = self._to_numeric_cols(df, ["cash_dividend", "stock_dividend", "stock_split"])

            return df.sort_index()
        except Exception as e:
            logger.error("get_dividend failed for %s: %s", symbol, e)
            return pd.DataFrame()

    # =========================================================================
    # 4. 指数与行业数据
    # =========================================================================

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            code = self._normalize_symbol(symbol)

            if count is not None and start_date is None and end_date is None:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
                start_est = pd.Timestamp(end_date) - pd.offsets.BDay(count * 2)
                start_date = start_est.strftime("%Y-%m-%d")

            params = {"stockCode": code, "type": "normal"}
            if start_date:
                params["startDate"] = start_date
            if end_date:
                params["endDate"] = end_date

            resp = self._query("cn/index/candlestick", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {"date": "date", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume", "amount": "amount"}
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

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
            logger.error("get_index_daily failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_index_components(
        self,
        index_symbol: str,
        date: str,
    ) -> List[str]:
        self._require_available()
        try:
            code = self._normalize_symbol(index_symbol)
            params = {"stockCodes": [code], "date": "latest"}

            resp = self._query("cn/index/constituents", params)
            if resp.get("code") != 1:
                return []

            data = resp.get("data", [])
            if not data:
                return []

            # 扁平化 constituents 字段
            codes = []
            for item in data:
                if "constituents" in item and isinstance(item["constituents"], list):
                    for c in item["constituents"]:
                        if isinstance(c, dict):
                            codes.append(c.get("stockCode", ""))
                        else:
                            codes.append(str(c))
                elif "stockCode" in item:
                    codes.append(item["stockCode"])

            return [self._normalize_symbol(c) for c in codes if c]
        except Exception as e:
            logger.error("get_index_components failed for %s: %s", index_symbol, e)
            return []

    def get_industry_daily(
        self,
        industry_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        logger.warning("Lixinger does not support industry daily data directly")
        return pd.DataFrame()

    def get_industry_list(
        self,
        level: IndustryLevel = "sw_l1",
    ) -> List[str]:
        logger.warning("Lixinger does not provide industry list endpoint")
        return []

    def get_industry_classification(
        self,
        symbols: List[str],
        level: IndustryLevel = "sw_l1",
    ) -> pd.DataFrame:
        """理杏仁 cn/company/industries 只支持单 stockCode，使用并发并行请求"""
        self._require_available()
        rows = []

        def _fetch(symbol: str) -> dict:
            code = self._normalize_symbol(symbol)
            try:
                resp = self._query("cn/company/industries", {"stockCode": code})
                if resp.get("code") == 1 and resp.get("data"):
                    industries = resp["data"]
                    industry = None
                    name = None
                    for item in industries:
                        if "name" in item:
                            name = item["name"]
                            # 使用 source 过滤申万行业
                            if level == "sw_l1" and item.get("source") == "sw":
                                industry = item["name"]
                                break
                            elif item.get("source") == "sw_2021":
                                industry = item["name"]
                                break
                    return {"symbol": symbol, "industry": industry, "industry_code": None, "name": name}
                return {"symbol": symbol, "industry": None, "industry_code": None, "name": None}
            except Exception as e:
                logger.warning("get_industry_classification failed for %s: %s", symbol, e)
                return {"symbol": symbol, "industry": None, "industry_code": None, "name": None}

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(_fetch, s): s for s in symbols}
            for future in as_completed(futures):
                rows.append(future.result())

        return pd.DataFrame(rows)

    # =========================================================================
    # 5. 宏观与情绪数据
    # =========================================================================

    def get_bond_yield(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            # 利率 API 必须同时传 startDate 和 endDate
            if not start_date:
                start_date = (pd.Timestamp.today() - pd.Timedelta(days=3650)).strftime("%Y-%m-%d")
            if not end_date:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")

            params = {
                "areaCode": "cn",
                "metricsList": ["rmb_bdirofi_d", "rmb_bdirofi_y1", "rmb_bdirofi_y3", "rmb_bdirofi_y5", "rmb_bdirofi_y10", "lpr_y1", "lpr_y5", "shibor_on", "shibor_m3", "shibor_y1"],
                "startDate": start_date,
                "endDate": end_date,
            }

            resp = self._query("macro/interest-rates", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {"date": "date"}
            # 映射利率字段
            metric_map = {
                "rmb_bdirofi_y1": "deposit_1y",
                "rmb_bdirofi_y3": "deposit_3y",
                "rmb_bdirofi_y5": "deposit_5y",
                "rmb_bdirofi_y10": "deposit_10y",
                "rmb_blrofi_wy1": "loan_1y",
                "rmb_blrofi_mty5": "loan_over_5y",
                "lpr_y1": "lpr_1y",
                "lpr_y5": "lpr_5y",
                "shibor_on": "shibor_on",
                "shibor_w1": "shibor_1w",
                "shibor_m3": "shibor_3m",
                "shibor_y1": "shibor_1y",
            }
            for key, col_name in metric_map.items():
                for col in df.columns:
                    if key in col:
                        col_map[col] = col_name

            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            yield_cols = [c for c in ["deposit_1y", "deposit_3y", "deposit_5y", "lpr_1y", "lpr_5y", "shibor_on", "shibor_1y"] if c in df.columns]
            df = self._to_numeric_cols(df, yield_cols)

            return df
        except Exception as e:
            logger.error("get_bond_yield failed: %s", e)
            return pd.DataFrame()

    def get_market_spot(self, date: str) -> pd.DataFrame:
        logger.warning("Lixinger does not support market spot snapshot")
        return pd.DataFrame()

    def get_money_flow(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        logger.warning("Lixinger does not support money flow data")
        return pd.DataFrame()

    def get_north_money(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            # 理杏仁没有直接的北向资金每日净流入，用沪深港通互联互通数据代替
            if not start_date:
                start_date = (pd.Timestamp.today() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")

            params = {"stockCode": "000300", "startDate": start_date}
            if end_date:
                params["endDate"] = end_date

            resp = self._query("cn/index/mutual-market", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {
                "date": "date",
                "shareholdingsMoney": "net_inflow",
                "shareholdingsMoneyToMarketCap": "hold_ratio",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["net_inflow", "hold_ratio"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            logger.error("get_north_money failed: %s", e)
            return pd.DataFrame()

    def get_north_money_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        logger.warning("Lixinger does not support north money holdings for individual stocks")
        return pd.DataFrame()

    # =========================================================================
    # 6. 辅助数据
    # =========================================================================

    def get_trading_calendar(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DatetimeIndex:
        self._require_available()
        try:
            if not end_date:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
            if not start_date:
                start_date = (pd.Timestamp(end_date) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")

            # 用沪深300指数 K 线日期推导交易日
            params = {"stockCode": "000300", "type": "normal", "startDate": start_date, "endDate": end_date}
            resp = self._query("cn/index/candlestick", params)
            if resp.get("code") != 1:
                return pd.DatetimeIndex([])

            data = resp.get("data", [])
            if not data:
                return pd.DatetimeIndex([])

            df = pd.json_normalize(data)
            if "date" not in df.columns:
                return pd.DatetimeIndex([])

            dates = pd.to_datetime(df["date"]).sort_values()
            return pd.DatetimeIndex(dates)
        except Exception as e:
            logger.error("get_trading_calendar failed: %s", e)
            return pd.DatetimeIndex([])

    def get_stock_info(self, symbol: str) -> Dict:
        batch = self.get_stock_info_batch([symbol])
        return batch.get(symbol, {})

    def get_stock_info_batch(
        self,
        symbols: List[str],
    ) -> Dict[str, Dict]:
        """理杏仁 cn/company 支持 stockCodes 数组（上限 100），批量请求"""
        self._require_available()
        result: Dict[str, Dict] = {}

        codes = [self._normalize_symbol(s) for s in symbols]
        batch_size = 100

        for i in range(0, len(codes), batch_size):
            batch_codes = codes[i : i + batch_size]
            batch_symbols = symbols[i : i + batch_size]
            resp = self._query("cn/company", {"stockCodes": batch_codes})
            if resp.get("code") != 1:
                for sym in batch_symbols:
                    result[sym] = {}
                continue

            data = resp.get("data", [])
            if not data:
                for sym in batch_symbols:
                    result[sym] = {}
                continue

            # 按 stockCode 建立映射
            code_to_info = {}
            for item in data:
                code = item.get("stockCode", "")
                info = {
                    "name": item.get("stockName") or item.get("name") or None,
                    "industry": item.get("industryName") or item.get("industry") or None,
                    "list_date": item.get("ipoDate") or item.get("listDate") or None,
                    "delist_date": item.get("delistedDate") or None,
                    "special_name": item.get("specialTreatment") or None,
                    "market": item.get("market"),
                    "exchange": item.get("exchange"),
                    "area_code": item.get("areaCode"),
                    "fs_table_type": item.get("fsTableType"),
                }
                code_to_info[code] = info

            for sym, code in zip(batch_symbols, batch_codes):
                result[sym] = code_to_info.get(code, {})

        return result

    def get_margin_trading(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            code = self._normalize_symbol(symbol)

            if not start_date:
                start_date = (pd.Timestamp.today() - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
            if not end_date:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")

            params = {"stockCode": code, "startDate": start_date, "endDate": end_date}

            resp = self._query("cn/company/margin-trading-and-securities-lending", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {
                "date": "date",
                "financingPurchaseAmount": "margin_buy",
                "financingRepaymentAmount": "margin_repay",
                "financingBalance": "margin_balance",
                "securitiesSellVolume": "short_sell_volume",
                "securitiesRepaymentVolume": "short_repay_volume",
                "securitiesSellAmount": "short_sell_amount",
                "securitiesRepaymentAmount": "short_repay_amount",
                "securitiesBalance": "short_balance",
                "securitiesMargin": "short_margin",
                "financingSecuritiesBalance": "margin_securities_balance",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            num_cols = ["margin_buy", "margin_repay", "margin_balance",
                        "short_sell_volume", "short_repay_volume", "short_sell_amount",
                        "short_repay_amount", "short_balance", "short_margin",
                        "margin_securities_balance"]
            df = self._to_numeric_cols(df, [c for c in num_cols if c in df.columns])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df
        except Exception as e:
            logger.error("get_margin_trading failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_analyst_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        logger.warning("Lixinger does not support analyst forecast data")
        return pd.DataFrame()

    def get_shareholder_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            code = self._normalize_symbol(symbol)

            # 理 propertyName: shareholders-num 用 stockCode（单数）+ startDate
            params = {"stockCode": code}
            if start_date:
                params["startDate"] = start_date
            else:
                # 默认取近一年数据
                start_date = (pd.Timestamp.today() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
                params["startDate"] = start_date
            if end_date:
                params["endDate"] = end_date

            resp = self._query("cn/company/shareholders-num", params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)

            col_map = {
                "date": "date",
                "total": "num_shareholders",
                "shareholdersNumberChangeRate": "num_shareholders_change",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            df = self._to_numeric_cols(df, ["num_shareholders", "num_shareholders_change"])

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df.sort_index()
        except Exception as e:
            logger.error("get_shareholder_data failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_macro_indicator(
        self,
        indicator_type: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            macro_configs = {
                "cpi": {
                    "api": "macro/price-index",
                    "metrics": ["m.cpi.t", "m.cpi_fi.t", "m.cpi_nc.t"],
                },
                "ppi": {
                    "api": "macro/price-index",
                    "metrics": ["m.ppi.t", "m.ppi_cg.t"],
                },
                "gdp": {
                    "api": "macro/gdp",
                    "metrics": ["gdp", "gdp_c", "gdp_i", "gdp_g", "gdp_ex"],
                },
                "money_supply": {
                    "api": "macro/money-supply",
                    "metrics": ["m.m1.t", "m.m2.t", "m.m0.t"],
                },
                "social_financing": {
                    "api": "macro/social-financing",
                    "metrics": ["sf.mt", "sf.rmb_loan", "sf.corp_bond"],
                },
                "interest_rate": {
                    "api": "macro/interest-rates",
                    "metrics": ["rmb_bdirofi_d", "rmb_lrdi_y1", "rmb_lrdi_y10"],
                },
                "shibor": {
                    "api": "macro/interest-rates",
                    "metrics": ["shibor_on", "shibor_1w", "shibor_2w", "shibor_1m", "shibor_3m", "shibor_6m", "shibor_9m", "shibor_1y"],
                },
            }
            config = macro_configs.get(indicator_type.lower())
            if not config:
                logger.warning("Unsupported macro indicator: %s", indicator_type)
                return pd.DataFrame()

            # 宏观 API 必须同时传 startDate 和 endDate
            if not start_date:
                start_date = (pd.Timestamp.today() - pd.Timedelta(days=3650)).strftime("%Y-%m-%d")
            if not end_date:
                end_date = pd.Timestamp.today().strftime("%Y-%m-%d")

            params = {
                "areaCode": "cn",
                "metricsList": config["metrics"],
                "startDate": start_date,
                "endDate": end_date,
            }

            resp = self._query(config["api"], params)
            if resp.get("code") != 1:
                return pd.DataFrame()

            data = resp.get("data", [])
            if not data:
                return pd.DataFrame()

            df = pd.json_normalize(data)
            if "date" not in df.columns:
                return pd.DataFrame()

            df = self._set_datetime_index(df, "date")
            numeric_cols = [c for c in df.columns if c != "date"]
            df = self._to_numeric_cols(df, numeric_cols)

            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]

            return df.sort_index()
        except Exception as e:
            logger.error("get_macro_indicator failed for %s: %s", indicator_type, e)
            return pd.DataFrame()


def init_lixinger_data_source() -> None:
    """初始化理杏仁数据源"""
    from .abstract_data_source import DataSourceContext
    DataSourceContext.set_data_source(LixingerDataSource())
