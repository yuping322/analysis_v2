"""批量数据加载器 - 并行加载数据到 Router 缓存

load_all() 并行调用 DataSourceContext 的 get_xxx() 方法，
Router 自动缓存结果，后面因子计算 / format_raw_data() 都命中缓存。
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import pandas as pd

from ..data.abstract_data_source import DataSourceContext
from .config import LOOKBACK_DAYS, INDICES

logger = logging.getLogger(__name__)


class DataLoader:
    """批量数据并行加载器 — 只做并行触发，不存数据"""

    _CORE_SOURCES = frozenset({"daily", "valuation", "index_daily"})

    def __init__(self, max_workers: int = 16):
        self._loaded = False
        self._max_workers = max_workers
        self._failed_sources: List[str] = []

    @property
    def has_data(self) -> bool:
        if not self._loaded:
            return False
        if self._failed_sources:
            logger.warning(
                "has_data: core data sources failed: %s",
                ", ".join(self._failed_sources),
            )
            return False
        return True

    def _parallel_map(self, func, items, desc="", max_workers=None) -> List:
        n = max_workers or self._max_workers
        results = []
        with ThreadPoolExecutor(max_workers=min(n, len(items))) as ex:
            futures = {ex.submit(func, item): item for item in items}
            for future in as_completed(futures):
                item = futures[future]
                try:
                    results.append(future.result())
                except Exception as e:
                    logger.debug("Parallel %s failed for %s: %s", desc, item, e)
        return results

    def _ds(self):
        return DataSourceContext.get_data_source()

    def load_all(self, date: str, symbols: List[str]) -> None:
        """并行加载全部数据，Router 自动缓存结果"""
        logger.info("Loading all data sources for date=%s, symbols=%d", date, len(symbols))

        data_sources = [
            ("trading_calendar", lambda: self._load_trading_calendar()),
            ("daily", lambda: self._load_daily(symbols, date)),
            ("valuation", lambda: self._load_valuation(date, symbols)),
            ("index_daily", lambda: self._load_index_daily()),
            ("index_components", lambda: self._load_index_components(date)),
            ("money_flow", lambda: self._load_money_flow(symbols)),
            ("north_money", lambda: self._load_north_money()),
            ("north_holdings", lambda: self._load_north_holdings(symbols)),
            ("industry", lambda: self._load_industry(symbols)),
            ("financial", lambda: self._load_financial(symbols)),
            ("finance_indicators", lambda: self._load_finance_indicators(symbols)),
            ("dividend", lambda: self._load_dividend(symbols)),
            ("stock_info", lambda: self._load_stock_info(symbols)),
            ("bond_yield", lambda: self._load_bond_yield()),
            ("shareholder", lambda: self._load_shareholder_data(symbols)),
            ("analyst_forecast", lambda: self._load_analyst_forecast(symbols)),
            ("macro", lambda: self._load_macro_indicator()),
        ]

        total_sources = len(data_sources)
        max_workers = min(len(data_sources), 8)
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            name_map = {}
            for name, loader_fn in data_sources:
                name_map[ex.submit(loader_fn)] = name
            for future in as_completed(name_map):
                name = name_map[future]
                completed += 1
                try:
                    future.result()
                    logger.info("[%d/%d] %s loaded", completed, total_sources, name)
                except Exception as e:
                    logger.warning("[%d/%d] %s failed: %s", completed, total_sources, name, e)
                    if name in self._CORE_SOURCES:
                        self._failed_sources.append(name)

        self._loaded = True
        logger.info("Data loading complete: %d sources preloaded", total_sources)

    # =========================================================================
    # 内部加载方法 — 全部走 ds.get_xxx()，Router 自动回填缓存
    # =========================================================================

    def _load_daily(self, symbols: List[str], date: str, adjust: str = "qfq") -> None:
        # count=400 覆盖 LOOKBACK_DAYS(300) + 因子额外缓冲(50)
        if adjust != 'qfq':
            logger.warning('DataLoader ignores adjust=%s, always returns qfq data', adjust)
        try:
            self._ds().get_stock_daily(symbols, end_date=date, count=400, adjust="qfq")
        except Exception as e:
            logger.error("Failed to load daily data: %s", e)
            raise

    def _load_valuation(self, date: str, symbols: List[str]) -> None:
        try:
            self._ds().get_valuation(symbols, end_date=date)
        except Exception as e:
            logger.error("Failed to load valuation data: %s", e)
            raise

    def _load_index_daily(self) -> None:
        failures = []
        for idx in INDICES:
            try:
                self._ds().get_index_daily(idx, count=LOOKBACK_DAYS)
            except Exception as e:
                logger.debug("Failed to load index %s: %s", idx, e)
                failures.append(idx)
        if failures and len(failures) == len(INDICES):
            raise RuntimeError(f"All index daily loads failed: {failures}")

    def _load_index_components(self, date: str) -> None:
        for idx in INDICES:
            try:
                self._ds().get_index_components(idx, date)
            except Exception as e:
                logger.debug("Failed to load index components for %s: %s", idx, e)

    def _load_money_flow(self, symbols: List[str]) -> None:
        def _load_one(symbol):
            self._ds().get_money_flow(symbol)
        self._parallel_map(_load_one, symbols, "money_flow")

    def _load_shareholder_data(self, symbols: List[str]) -> None:
        def _load_one(symbol):
            self._ds().get_shareholder_data(symbol)
        self._parallel_map(_load_one, symbols, "shareholder")

    def _load_analyst_forecast(self, symbols: List[str]) -> None:
        def _load_one(symbol):
            self._ds().get_analyst_forecast(symbol)
        self._parallel_map(_load_one, symbols, "analyst_forecast")

    def _load_north_money(self) -> None:
        try:
            self._ds().get_north_money()
        except Exception as e:
            logger.warning("Failed to load north money: %s", e)

    def _load_north_holdings(self, symbols: List[str]) -> None:
        # Router 优先走 akshare/eastmoney，最后才走 tushare（限流 2次/分钟）
        # 改为并行加载，适配主流数据源
        self._parallel_map(
            lambda symbol: self._ds().get_north_money_holdings(symbol),
            symbols, "north_holdings",
        )

    def _load_industry(self, symbols: List[str]) -> None:
        try:
            self._ds().get_industry_classification(symbols)
        except Exception as e:
            logger.warning("Failed to load industry classification: %s", e)

    def _load_financial(self, symbols: List[str]) -> None:
        tables = ["income", "balance", "cashflow"]
        def _load_one(symbol):
            for table in tables:
                try:
                    self._ds().get_financial(symbol, table=table, period="quarterly")
                except Exception as e:
                    logger.debug("Failed to load financial %s for %s: %s", table, symbol, e)
        self._parallel_map(_load_one, symbols, "financial")

    def _load_finance_indicators(self, symbols: List[str]) -> None:
        def _load_one(symbol):
            self._ds().get_finance_indicators(symbol)
        self._parallel_map(_load_one, symbols, "finance_indicators")

    def _load_dividend(self, symbols: List[str]) -> None:
        def _load_one(symbol):
            self._ds().get_dividend(symbol)
        self._parallel_map(_load_one, symbols, "dividend")

    def _load_stock_info(self, symbols: List[str]) -> None:
        def _load_one(symbol):
            self._ds().get_stock_info(symbol)
        self._parallel_map(_load_one, symbols, "stock_info")

    def _load_bond_yield(self) -> None:
        try:
            self._ds().get_bond_yield()
        except Exception as e:
            logger.warning("Failed to load bond yield: %s", e)

    def _load_macro_indicator(self) -> None:
        try:
            self._ds().get_macro_indicator("shibor")
            self._ds().get_macro_indicator("cpi")
        except Exception as e:
            logger.warning("Failed to load macro indicator: %s", e)

    def _load_trading_calendar(self) -> None:
        try:
            self._ds().get_trading_calendar()
        except Exception as e:
            logger.warning("Failed to load trading calendar: %s", e)


# =============================================================================
# 独立函数：格式化原始数据（用于因子结果文件中的 raw_ 列）
# 直接调 ds.get_xxx()，Router 缓存全命中
# =============================================================================

def format_raw_data(date: str, symbols: List[str]) -> pd.DataFrame:
    """获取全部历史数据并拉平成列，用于因子结果文件中的 raw_ 前缀列

    所有列名以 raw_ 开头，以示与因子列区分。
    依赖 DataLoader 已预热 Router 缓存。
    """
    from .config import FLATTEN_CONFIG
    ds = DataSourceContext.get_data_source()
    rows = []

    for symbol in symbols:
        row = {"date": date, "symbol": symbol}
        cfg = FLATTEN_CONFIG

        # 1. 日线行情
        if cfg.get("daily", {}).get("enabled"):
            daily_cfg = cfg["daily"]
            try:
                daily = ds.get_stock_daily(symbol, end_date=date, count=400, adjust="qfq")
                if not daily.empty:
                    for i, (_, series) in enumerate(daily.tail(daily_cfg["max_lag"]).iterrows()):
                        for field in daily_cfg["fields"]:
                            if field in series.index:
                                row[f"raw_daily_{field}_lag{i}"] = series[field]
            except Exception:
                pass

        # 2. 估值数据
        if cfg.get("valuation", {}).get("enabled"):
            val_cfg = cfg["valuation"]
            try:
                valuation = ds.get_valuation(symbol, end_date=date)
                if not valuation.empty:
                    for i, (_, series) in enumerate(valuation.tail(val_cfg["max_lag"]).iterrows()):
                        for field in val_cfg["fields"]:
                            if field in series.index:
                                row[f"raw_valuation_{field}_lag{i}"] = series[field]
            except Exception:
                pass

        # 3. 财务指标
        if cfg.get("finance_indicators", {}).get("enabled"):
            fin_cfg = cfg["finance_indicators"]
            try:
                fin_ind = ds.get_finance_indicators(symbol)
                if not fin_ind.empty:
                    latest = fin_ind.iloc[-1]
                    for field in fin_cfg["fields"]:
                        if field in latest.index:
                            row[f"raw_finance_indicators_{field}_latest"] = latest[field]
            except Exception:
                pass

        # 4. 资金流向
        if cfg.get("money_flow", {}).get("enabled"):
            mf_cfg = cfg["money_flow"]
            try:
                money_flow = ds.get_money_flow(symbol)
                if not money_flow.empty:
                    for i, (_, series) in enumerate(money_flow.tail(mf_cfg["max_lag"]).iterrows()):
                        for field in mf_cfg["fields"]:
                            if field in series.index:
                                row[f"raw_money_flow_{field}_lag{i}"] = series[field]
            except Exception:
                pass

        # 5. 北向持股
        if cfg.get("north_holdings", {}).get("enabled"):
            nh_cfg = cfg["north_holdings"]
            try:
                north = ds.get_north_money_holdings(symbol)
                if not north.empty:
                    latest = north.iloc[-1]
                    for field in nh_cfg["fields"]:
                        if field in latest.index:
                            row[f"raw_north_holdings_{field}_latest"] = latest[field]
            except Exception:
                pass

        # 6. 行业分类
        if cfg.get("industry", {}).get("enabled"):
            ind_cfg = cfg["industry"]
            try:
                industry = ds.get_industry_classification(symbol)
                if not industry.empty:
                    for field in ind_cfg["fields"]:
                        if field in industry.columns:
                            row[f"raw_industry_{field}"] = industry.iloc[0][field]
            except Exception:
                pass

        # 7. 股东信息
        if cfg.get("shareholder", {}).get("enabled"):
            sh_cfg = cfg["shareholder"]
            try:
                shareholder = ds.get_shareholder_data(symbol)
                if not shareholder.empty:
                    latest = shareholder.iloc[-1]
                    for field in sh_cfg["fields"]:
                        if field in latest.index:
                            row[f"raw_shareholder_{field}_latest"] = latest[field]
            except Exception:
                pass

        # 8. 分析师预测
        if cfg.get("analyst_forecast", {}).get("enabled"):
            af_cfg = cfg["analyst_forecast"]
            try:
                analyst = ds.get_analyst_forecast(symbol)
                if not analyst.empty:
                    latest = analyst.iloc[-1]
                    for field in af_cfg["fields"]:
                        if field in latest.index:
                            row[f"raw_analyst_{field}_latest"] = latest[field]
            except Exception:
                pass

        # 9. 财务报表 - 利润表
        if cfg.get("financial_income", {}).get("enabled"):
            fi_cfg = cfg["financial_income"]
            try:
                financial = ds.get_financial(symbol, table="income")
                if not financial.empty:
                    latest = financial.iloc[-1]
                    for field in fi_cfg["fields"]:
                        if field in latest.index:
                            row[f"raw_financial_income_{field}_latest"] = latest[field]
            except Exception:
                pass

        # 10. 财务报表 - 资产负债表
        if cfg.get("financial_balance", {}).get("enabled"):
            fb_cfg = cfg["financial_balance"]
            try:
                financial_bal = ds.get_financial(symbol, table="balance")
                if not financial_bal.empty:
                    latest = financial_bal.iloc[-1]
                    for field in fb_cfg["fields"]:
                        if field in latest.index:
                            row[f"raw_financial_balance_{field}_latest"] = latest[field]
            except Exception:
                pass

        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)
