"""
Mock 数据源适配器

用于测试和开发环境，生成符合真实数据分布的随机数据。
所有方法都继承自 AbstractDataSource 并实现全部抽象方法。
"""
from typing import List, Optional, Dict, Literal
from datetime import datetime, timedelta
import hashlib
import numpy as np
import pandas as pd

from ..core.interface import AbstractDataSource, FinancialTable, ReportPeriod

# 申万行业分类
SW_L1_INDUSTRIES = [
    "农林牧渔", "基础化工", "钢铁", "有色金属", "电子", "家用电器",
    "食品饮料", "纺织服饰", "轻工制造", "医药生物", "公用事业",
    "交通运输", "房地产", "商贸零售", "社会服务", "银行", "非银金融",
    "综合", "建筑材料", "建筑装饰", "电力设备", "国防军工", "计算机",
    "传媒", "通信", "煤炭", "石油石化", "环保", "美容护理", "机械设备",
    "汽车", "纺织",
]

SW_L2_INDUSTRIES = [
    "种植业", "渔业", "化学原料", "化学制品", "钢铁", "工业金属",
    "贵金属", "半导体", "光学光电子", "白色家电", "黑色家电",
    "白酒", "食品加工", "服装家纺", "化学制药", "生物制品",
    "电力", "燃气", "港口航运", "房地产开发", "零售", "酒店餐饮",
    "银行", "证券", "保险", "水泥制造", "装修装饰", "光伏设备",
    "电池", "军工装备", "软件开发", "互联网服务", "通信设备",
    "煤炭开采", "石油开采", "环境治理", "美容护理", "通用设备",
    "汽车零部件", "汽车整车",
]

SW_L3_INDUSTRIES = [
    "粮食种植", "海洋捕捞", "氮肥", "纯碱", "普钢", "铜",
    "黄金", "集成电路", "LED", "空调", "彩电", "高端白酒",
    "肉制品", "男装", "化学原料药", "疫苗", "火力发电",
    "天然气", "港口", "住宅开发", "百货零售", "旅游酒店",
    "国有银行", "股份制银行", "券商", "寿险", "水泥",
    "装修工程", "光伏组件", "锂电池",
]


class MockDataSource(AbstractDataSource):
    """Mock 数据源，生成随机但合理的数据用于测试"""

    STOCK_NAMES = [
        "平安银行", "万科A", "国农科技", "世纪星源", "深振业A", "全新好",
        "神州高铁", "中国宝安", "深物业A", "南玻A", "国投资本", "小天鹅A",
        "五粮液", "泸州老窖", "古井贡酒", "顺鑫农业", "索菲亚", "洋河股份",
        "立讯精密", "歌尔股份", "蓝思科技", "比亚迪", "长安汽车", "长城汽车",
        "上汽集团", "广汽集团", "北汽蓝谷", "江淮汽车", "一汽解放", "东风汽车",
        "工商银行", "建设银行", "农业银行", "中国银行", "交通银行", "招商银行",
        "中信银行", "民生银行", "兴业银行", "浦发银行", "光大银行", "华夏银行",
        "中国石油", "中国石化", "中国神华", "中煤能源", "陕西煤业", "兖州煤业",
        "贵州茅台", "伊利股份", "海天味业", "青岛啤酒", "重庆啤酒", "绝味食品",
        "恒瑞医药", "复星医药", "药明康德", "迈瑞医疗", "智飞生物", "长春高新",
        "万科B", "格力电器", "美的集团", "海尔智家", "老板电器", "苏泊尔",
        "中兴通讯", "海康威视", "大华股份", "科大讯飞", "京东方A", "TCL科技",
        "三一重工", "中联重科", "徐工机械", "柳工", "中国中车", "中铁工业",
        "中国建筑", "中国铁建", "中国中铁", "中国交建", "中国电建", "中国能建",
        "中信证券", "海通证券", "广发证券", "申万宏源", "华泰证券", "招商证券",
        "中国平安", "中国人寿", "中国太保", "新华保险", "中国人保", "天茂集团",
        "长江电力", "华能国际", "国电电力", "大唐发电", "华电国际", "国投电力",
        "保利发展", "招商蛇口", "金地集团", "华侨城A", "金融街", "首开股份",
    ]

    def __init__(self, seed: int = 42):
        self._rng = np.random.RandomState(seed)

    def _hash_to_int(self, key: str) -> int:
        """将字符串哈希为正整数，保证确定性"""
        return int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)

    def is_available(self) -> bool:
        return True

    def _get_trading_dates(self, start_date: Optional[str], end_date: Optional[str]) -> pd.DatetimeIndex:
        if start_date is None:
            start_date = "2020-01-01"
        if end_date is None:
            end_date = "2026-12-31"
        all_dates = pd.bdate_range(start=start_date, end=end_date)
        return pd.DatetimeIndex(all_dates)

    # ==================== 1. 行情数据 ====================

    def get_stock_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: Literal["qfq", "hfq", "none"] = "qfq",
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        base_price = self._rng.uniform(10, 100)
        returns = self._rng.normal(0.0003, 0.02, n)
        prices = base_price * np.exp(np.cumsum(returns))

        open_prices = prices * (1 + self._rng.normal(0, 0.005, n))
        high_prices = np.maximum(open_prices, prices) * (1 + self._rng.uniform(0, 0.02, n))
        low_prices = np.minimum(open_prices, prices) * (1 - self._rng.uniform(0, 0.02, n))
        volume = self._rng.uniform(1e5, 1e7, n).astype(int)
        amount = volume * prices
        turnover_rate = self._rng.uniform(0.005, 0.15, n)

        df = pd.DataFrame({
            "open": open_prices,
            "high": high_prices,
            "low": low_prices,
            "close": prices,
            "volume": volume,
            "amount": amount,
            "turnover_rate": turnover_rate,
        }, index=dates)

        if count is not None:
            df = df.tail(count)

        return df

    def get_stock_daily_batch(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: Literal["qfq", "hfq", "none"] = "qfq",
    ) -> Dict[str, pd.DataFrame]:
        return {s: self.get_stock_daily(s, start_date, end_date, count, adjust) for s in symbols}

    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: Literal["1min", "5min", "15min", "30min", "60min"] = "1min",
    ) -> pd.DataFrame:
        base_time = pd.Timestamp(date) + pd.Timedelta(hours=9, minutes=30)
        if freq == "1min":
            n = 240
            delta = timedelta(minutes=1)
        elif freq == "5min":
            n = 48
            delta = timedelta(minutes=5)
        elif freq == "15min":
            n = 16
            delta = timedelta(minutes=15)
        elif freq == "30min":
            n = 8
            delta = timedelta(minutes=30)
        else:
            n = 4
            delta = timedelta(minutes=60)

        times = [base_time + i * delta for i in range(n)]
        base_price = self._rng.uniform(10, 100)
        prices = base_price + np.cumsum(self._rng.normal(0, 0.1, n))
        volume = self._rng.uniform(1e3, 1e5, n).astype(int)
        amount = volume * prices

        return pd.DataFrame({
            "open": prices,
            "high": prices + self._rng.uniform(0, 0.5, n),
            "low": prices - self._rng.uniform(0, 0.5, n),
            "close": prices,
            "volume": volume,
            "amount": amount,
        }, index=pd.DatetimeIndex(times))

    def get_call_auction(
        self,
        symbol: str,
        date: str,
    ) -> pd.DataFrame:
        times = pd.date_range(f"{date} 09:15:00", periods=30, freq="30s")
        price = self._rng.uniform(10, 100)
        prices = price + np.cumsum(self._rng.normal(0, 0.05, 30))
        return pd.DataFrame({
            "price": prices,
            "volume": self._rng.uniform(1e3, 1e5, 30).astype(int),
            "amount": self._rng.uniform(1e5, 1e7, 30),
            "bid_volume": self._rng.uniform(1e3, 1e5, 30).astype(int),
            "ask_volume": self._rng.uniform(1e3, 1e5, 30).astype(int),
        }, index=times)

    # ==================== 2. 估值数据 ====================

    def get_valuation(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        market_cap = self._rng.uniform(1e9, 5e11, n)
        pe = self._rng.uniform(5, 80, n)
        pb = self._rng.uniform(0.5, 10, n)
        ps = self._rng.uniform(0.5, 15, n)
        pcf = self._rng.uniform(5, 50, n)
        circulating_cap = market_cap * self._rng.uniform(0.3, 1.0, n)

        return pd.DataFrame({
            "pe_ratio": pe,
            "pb_ratio": pb,
            "ps_ratio": ps,
            "pcf_ratio": pcf,
            "market_cap": market_cap,
            "circulating_market_cap": circulating_cap,
        }, index=pd.DatetimeIndex(dates))

    def get_index_valuation(
        self,
        index_symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        pe = self._rng.uniform(8, 30, n)
        pb = self._rng.uniform(0.8, 5, n)

        return pd.DataFrame({"pe": pe, "pb": pb}, index=pd.DatetimeIndex(dates))

    # ==================== 3. 财务数据 ====================

    def get_financial(
        self,
        symbol: str,
        table: FinancialTable,
        period: ReportPeriod = "quarterly",
    ) -> pd.DataFrame:
        n = 20
        dates = pd.date_range("2021-01-01", periods=n, freq="QE")

        if table == "income":
            return pd.DataFrame({
                "revenue": self._rng.uniform(1e8, 1e11, n),
                "cost_of_goods": self._rng.uniform(5e7, 5e10, n),
                "operating_profit": self._rng.uniform(1e7, 1e10, n),
                "net_profit": self._rng.uniform(5e6, 5e9, n),
                "net_profit_attributable": self._rng.uniform(5e6, 5e9, n),
                "eps": self._rng.uniform(0.1, 5, n),
            }, index=dates)
        elif table == "balance":
            return pd.DataFrame({
                "total_assets": self._rng.uniform(1e9, 1e12, n),
                "total_liabilities": self._rng.uniform(5e8, 5e11, n),
                "total_equity": self._rng.uniform(5e8, 5e11, n),
                "cash_and_equivalents": self._rng.uniform(1e7, 1e10, n),
                "accounts_receivable": self._rng.uniform(1e7, 1e10, n),
                "inventory": self._rng.uniform(1e7, 1e10, n),
                "fixed_assets": self._rng.uniform(1e8, 1e11, n),
            }, index=dates)
        else:
            return pd.DataFrame({
                "operating_cash_flow": self._rng.uniform(1e7, 1e10, n),
                "investing_cash_flow": self._rng.uniform(-1e10, 1e9, n),
                "financing_cash_flow": self._rng.uniform(-1e9, 1e10, n),
                "free_cash_flow": self._rng.uniform(1e7, 1e10, n),
            }, index=dates)

    def get_finance_indicators(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        if start_date and end_date:
            dates = pd.date_range(start=start_date, end=end_date, freq="QE")
        elif start_date:
            dates = pd.date_range(start=start_date, periods=20, freq="QE")
        elif end_date:
            dates = pd.date_range(end=end_date, periods=20, freq="QE")
        else:
            dates = pd.date_range(end=pd.Timestamp.now(), periods=20, freq="QE")

        n = len(dates)
        return pd.DataFrame({
            "roe": self._rng.uniform(5, 30, n),
            "roa": self._rng.uniform(3, 15, n),
            "gross_profit_margin": self._rng.uniform(10, 80, n),
            "net_profit_margin": self._rng.uniform(5, 50, n),
            "debt_to_asset": self._rng.uniform(20, 80, n),
            "current_ratio": self._rng.uniform(0.8, 3.0, n),
            "quick_ratio": self._rng.uniform(0.5, 2.0, n),
            "asset_turnover": self._rng.uniform(0.3, 2.0, n),
            "inventory_turnover": self._rng.uniform(3, 15, n),
            "receivables_turnover": self._rng.uniform(4, 20, n),
        }, index=pd.DatetimeIndex(dates))

    def get_dividend(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        n = 10
        dates = pd.date_range("2016-01-01", periods=n, freq="YE")
        return pd.DataFrame({
            "cash_dividend": self._rng.uniform(0.05, 2.0, n),
            "stock_dividend": self._rng.uniform(0, 0.5, n),
            "stock_split": self._rng.uniform(0, 1.0, n),
            "dividend_yield": self._rng.uniform(0.005, 0.08, n),
        }, index=dates)

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        """获取指数的日线行情数据（Mock）

        指数点位 2000-6000，成交量 10亿-100亿
        """
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        # 使用 symbol 作为种子，保证同一指数每次返回相同数据
        seed = self._hash_to_int(symbol + "index_daily")
        rng = np.random.RandomState(seed)
        base = rng.uniform(3000, 4500)
        returns = rng.normal(0.0002, 0.012, n)
        closes = base * np.exp(np.cumsum(returns))
        closes = np.clip(closes, 2000, 6000)

        opens = closes * (1 + rng.normal(0, 0.003, n))
        highs = np.maximum(opens, closes) * (1 + rng.uniform(0, 0.01, n))
        lows = np.minimum(opens, closes) * (1 - rng.uniform(0, 0.01, n))
        # 成交量 10亿-100亿
        volume = rng.uniform(1e9, 1e10, n).astype(int)
        amount = volume * closes

        df = pd.DataFrame({
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volume,
            "amount": amount,
        }, index=dates)

        if count is not None:
            df = df.tail(count)

        return df

    # ==================== 3. 财务数据 ====================

    def get_financial(
        self,
        symbol: str,
        table: FinancialTable,
        period: ReportPeriod = "quarterly",
    ) -> pd.DataFrame:
        """获取单只股票的财务报表数据（Mock）"""
        if period == "quarterly":
            n = 20
            dates = pd.date_range(end=datetime.now().strftime("%Y-%m-%d"), periods=n, freq="QE")
        else:
            n = 10
            dates = pd.date_range(end=datetime.now().strftime("%Y-%m-%d"), periods=n, freq="YE")

        seed = self._hash_to_int(symbol + "financial")
        rng = np.random.RandomState(seed)

        base_revenue = rng.uniform(1e8, 5e10)
        revenue_growth = rng.uniform(-0.05, 0.25, n)
        revenues = base_revenue * np.cumprod(1 + revenue_growth)

        if table == "income":
            cost_ratio = rng.uniform(0.55, 0.80)
            costs = revenues * cost_ratio
            operating_profit = revenues * rng.uniform(0.08, 0.25, n)
            total_profit = operating_profit * rng.uniform(0.95, 1.05, n)
            net_profit = total_profit * rng.uniform(0.75, 0.85, n)
            shares = rng.uniform(1e8, 5e9)
            eps = net_profit / shares

            return pd.DataFrame({
                "营业收入": revenues,
                "营业成本": costs,
                "营业利润": operating_profit,
                "利润总额": total_profit,
                "净利润": net_profit,
                "每股收益": eps,
            }, index=pd.DatetimeIndex(dates))

        elif table == "balance":
            total_assets = revenues * rng.uniform(1.5, 4.0, n)
            current_asset_ratio = rng.uniform(0.4, 0.7, n)
            current_assets = total_assets * current_asset_ratio
            non_current_assets = total_assets - current_assets
            debt_ratio = rng.uniform(0.3, 0.7, n)
            total_debt = total_assets * debt_ratio
            current_debt_ratio = rng.uniform(0.5, 0.8, n)
            current_debt = total_debt * current_debt_ratio
            equity = total_assets - total_debt

            return pd.DataFrame({
                "资产总计": total_assets,
                "流动资产": current_assets,
                "非流动资产": non_current_assets,
                "负债总计": total_debt,
                "流动负债": current_debt,
                "股东权益": equity,
            }, index=pd.DatetimeIndex(dates))

        elif table == "cashflow":
            operating_cf = revenues * rng.uniform(0.05, 0.20, n)
            investing_cf = -revenues * rng.uniform(0.02, 0.15, n)
            financing_cf = rng.uniform(-1e8, 1e8, n)
            net_cf = operating_cf + investing_cf + financing_cf

            return pd.DataFrame({
                "经营活动现金流": operating_cf,
                "投资活动现金流": investing_cf,
                "筹资活动现金流": financing_cf,
                "现金流净增加额": net_cf,
            }, index=pd.DatetimeIndex(dates))

        else:
            raise ValueError(f"Unknown financial table: {table}")

    def get_finance_indicators(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取单只股票的财务指标数据（Mock）"""
        if start_date and end_date:
            dates = pd.date_range(start=start_date, end=end_date, freq="QE")
        elif start_date:
            dates = pd.date_range(start=start_date, periods=20, freq="QE")
        elif end_date:
            dates = pd.date_range(end=end_date, periods=20, freq="QE")
        else:
            dates = pd.date_range(end=datetime.now().strftime("%Y-%m-%d"), periods=20, freq="QE")

        n = len(dates)

        return pd.DataFrame({
            "roe": self._rng.uniform(5, 30, n),
            "roa": self._rng.uniform(3, 15, n),
            "gross_profit_margin": self._rng.uniform(10, 80, n),
            "net_profit_margin": self._rng.uniform(5, 50, n),
            "debt_to_asset": self._rng.uniform(20, 80, n),
            "current_ratio": self._rng.uniform(0.8, 3.0, n),
            "quick_ratio": self._rng.uniform(0.5, 2.0, n),
            "asset_turnover": self._rng.uniform(0.3, 2.0, n),
            "inventory_turnover": self._rng.uniform(3, 15, n),
            "receivables_turnover": self._rng.uniform(4, 20, n),
        }, index=pd.DatetimeIndex(dates))

    def get_dividend(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        """获取单只股票的分红送转数据（Mock）"""
        dates = []
        mid_year_options = [(6, 15), (6, 20), (6, 25), (7, 5), (7, 10)]
        end_year_options = [(12, 10), (12, 15), (12, 20)]
        for year in range(2015, 2026):
            idx = self._rng.randint(0, len(mid_year_options))
            m, d = mid_year_options[idx]
            dates.append(pd.Timestamp(year, m, d))
            if self._rng.random() > 0.5:
                idx2 = self._rng.randint(0, len(end_year_options))
                m2, d2 = end_year_options[idx2]
                dates.append(pd.Timestamp(year, m2, d2))

        dates = sorted(dates)
        n = len(dates)

        stock_div_choices = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.5])
        split_choices = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.5])

        return pd.DataFrame({
            "cash_dividend": self._rng.uniform(0.1, 2.0, n),
            "stock_dividend": stock_div_choices[self._rng.randint(0, len(stock_div_choices), n)],
            "stock_split": split_choices[self._rng.randint(0, len(split_choices), n)],
        }, index=pd.DatetimeIndex(dates))

    def get_index_components(
        self,
        index_symbol: str,
        date: Optional[str] = None,
    ) -> List[str]:
        """获取指数在指定日期的成分股列表（Mock）

        根据 index_symbol 生成 30-300 只股票
        000/600/601/603/605 开头为 XSHG，002/300 开头为 XSHE
        """
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        seed = self._hash_to_int(index_symbol + date + "components")
        rng = np.random.RandomState(seed)
        n = rng.randint(30, 301)

        xshg_prefixes = ["000", "600", "601", "603", "605"]
        xshe_prefixes = ["002", "300"]

        codes = []
        for _ in range(n):
            if rng.random() < 0.6:
                prefix = xshg_prefixes[rng.randint(0, len(xshg_prefixes))]
                exchange = "XSHG"
            else:
                prefix = xshe_prefixes[rng.randint(0, len(xshe_prefixes))]
                exchange = "XSHE"
            code_num = rng.randint(0, 1000)
            codes.append(f"{prefix}{code_num:03d}.{exchange}")

        return list(set(codes))

    def get_industry_daily(
        self,
        industry_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取行业指数的日线行情数据（Mock）

        点位 800-3000，包含 change_pct 列
        """
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        seed = self._hash_to_int(industry_name + "industry_daily")
        rng = np.random.RandomState(seed)
        base = rng.uniform(1200, 2200)
        returns = rng.normal(0.0002, 0.015, n)
        closes = base * np.exp(np.cumsum(returns))
        closes = np.clip(closes, 800, 3000)

        opens = closes * (1 + rng.normal(0, 0.003, n))
        highs = np.maximum(opens, closes) * (1 + rng.uniform(0, 0.01, n))
        lows = np.minimum(opens, closes) * (1 - rng.uniform(0, 0.01, n))
        volume = rng.uniform(1e7, 1e9, n).astype(int)
        amount = volume * closes

        # 计算涨跌幅
        change_pct = np.zeros(n)
        for i in range(1, n):
            change_pct[i] = (closes[i] - closes[i - 1]) / closes[i - 1] * 100

        df = pd.DataFrame({
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volume,
            "amount": amount,
            "change_pct": change_pct,
        }, index=dates)

        return df

    def get_industry_list(
        self,
        level: Literal["sw_l1", "sw_l2", "sw_l3"] = "sw_l1",
    ) -> List[str]:
        """获取行业分类列表（Mock）

        sw_l1: 32 个一级行业
        sw_l2: 40 个二级行业
        sw_l3: 30 个三级行业
        """
        if level == "sw_l1":
            return list(SW_L1_INDUSTRIES)
        elif level == "sw_l2":
            return list(SW_L2_INDUSTRIES)
        else:
            return list(SW_L3_INDUSTRIES)

    def get_industry_classification(
        self,
        symbols: Optional[List[str]] = None,
        level: Literal["sw_l1", "sw_l2", "sw_l3"] = "sw_l1",
    ) -> pd.DataFrame:
        """获取股票的行业分类信息（Mock）

        同一股票在不同调用中返回相同行业
        行业代码格式如 "801010"（申万行业代码）
        """
        industries = self.get_industry_list(level)
        industry_codes = [f"801{(i + 1):03d}" for i in range(len(industries))]

        if symbols is None:
            seed = self._hash_to_int("default_symbols" + level)
            rng = np.random.RandomState(seed)
            symbols = []
            for _ in range(100):
                if rng.random() < 0.6:
                    prefix = rng.choice(["000", "600", "601", "603", "605"])
                    exchange = "XSHG"
                else:
                    prefix = rng.choice(["002", "300"])
                    exchange = "XSHE"
                symbols.append(f"{prefix}{rng.randint(0, 1000):03d}.{exchange}")

        data = []
        for symbol in symbols:
            # 使用 symbol + level 作为种子，保证同一股票返回相同行业
            seed = self._hash_to_int(symbol + level)
            idx = seed % len(industries)
            data.append({
                "symbol": symbol,
                "industry": industries[idx],
                "industry_code": industry_codes[idx],
            })

        return pd.DataFrame(data)

    # ==================== 5. 宏观与情绪数据 ====================

    def get_bond_yield(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        base_1y = self._rng.uniform(1.8, 2.5)
        base_5y = base_1y + self._rng.uniform(0.5, 1.0)
        base_10y = base_5y + self._rng.uniform(0.3, 0.7)
        base_30y = base_10y + self._rng.uniform(0.3, 0.6)

        def random_walk(base, n, volatility=0.002):
            shocks = self._rng.normal(0, volatility, n)
            return base + np.cumsum(shocks)

        yield_1y = random_walk(base_1y, n)
        yield_5y = random_walk(base_5y, n)
        yield_10y = random_walk(base_10y, n)
        yield_30y = random_walk(base_30y, n)

        yield_1y = np.clip(yield_1y, 1.5, 3.0)
        yield_5y = np.clip(yield_5y, 2.0, 3.5)
        yield_10y = np.clip(yield_10y, 2.5, 4.0)
        yield_30y = np.clip(yield_30y, 3.0, 4.5)

        for i in range(n):
            if yield_5y[i] <= yield_1y[i]:
                yield_5y[i] = yield_1y[i] + 0.1
            if yield_10y[i] <= yield_5y[i]:
                yield_10y[i] = yield_5y[i] + 0.1
            if yield_30y[i] <= yield_10y[i]:
                yield_30y[i] = yield_10y[i] + 0.1

        return pd.DataFrame({
            "yield_1y": yield_1y,
            "yield_5y": yield_5y,
            "yield_10y": yield_10y,
            "yield_30y": yield_30y,
        }, index=pd.DatetimeIndex(dates))

    def get_market_spot(
        self,
        date: Optional[str] = None,
    ) -> pd.DataFrame:
        n = 100
        symbols = [f"{self._rng.integers(100000, 999999)}.{self._rng.choice(['XSHE', 'XSHG'])}" for _ in range(n)]
        names = list(self._rng.choice(self.STOCK_NAMES, n, replace=True))

        close = self._rng.uniform(3, 200, n)
        change_pct = self._rng.uniform(-0.10, 0.10, n)
        volume = self._rng.uniform(1e4, 5e7, n).astype(int)
        amount = volume * close
        market_cap = self._rng.uniform(1e9, 5e11, n)
        pe_ratio = self._rng.uniform(5, 100, n)
        pb_ratio = self._rng.uniform(0.5, 15, n)
        turnover_rate = self._rng.uniform(0.001, 0.15, n)

        return pd.DataFrame({
            "name": names,
            "close": close,
            "change_pct": change_pct,
            "volume": volume,
            "amount": amount,
            "market_cap": market_cap,
            "pe_ratio": pe_ratio,
            "pb_ratio": pb_ratio,
            "turnover_rate": turnover_rate,
        }, index=symbols)

    def get_money_flow(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        net_inflow = self._rng.uniform(-1e9, 1e9, n)

        weights = self._rng.dirichlet([1, 1, 1, 1], size=n)
        weights = weights - 0.25
        weights = weights / np.sum(np.abs(weights), axis=1, keepdims=True) * 0.5 + 0.25

        net_inflow_small = net_inflow * weights[:, 0]
        net_inflow_medium = net_inflow * weights[:, 1]
        net_inflow_large = net_inflow * weights[:, 2]
        net_inflow_super = net_inflow - net_inflow_small - net_inflow_medium - net_inflow_large

        return pd.DataFrame({
            "net_inflow": net_inflow,
            "net_inflow_small": net_inflow_small,
            "net_inflow_medium": net_inflow_medium,
            "net_inflow_large": net_inflow_large,
            "net_inflow_super": net_inflow_super,
        }, index=pd.DatetimeIndex(dates))

    def get_north_money(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        net_inflow = self._rng.uniform(-1e9, 1e9, n)
        buy_amount = self._rng.uniform(2e9, 8e9, n)
        sell_amount = buy_amount - net_inflow
        sell_amount = np.clip(sell_amount, 2e9, 8e9)
        net_inflow = buy_amount - sell_amount

        return pd.DataFrame({
            "net_inflow": net_inflow,
            "buy_amount": buy_amount,
            "sell_amount": sell_amount,
        }, index=pd.DatetimeIndex(dates))

    def get_north_money_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        hold_shares = self._rng.uniform(1e6, 5e8, n)
        hold_ratio = self._rng.uniform(0.001, 0.15, n)
        hold_amount = self._rng.uniform(1e8, 5e10, n)

        return pd.DataFrame({
            "hold_shares": hold_shares,
            "hold_ratio": hold_ratio,
            "hold_amount": hold_amount,
        }, index=pd.DatetimeIndex(dates))

    # ==================== 6. 辅助数据 ====================

    def get_trading_calendar(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DatetimeIndex:
        return self._get_trading_dates(start_date, end_date)

    def get_stock_info(
        self,
        symbol: str,
    ) -> Dict:
        # 根据 symbol 生成对应的名称
        symbol_code = symbol.split(".")[0] if "." in symbol else symbol
        symbol_code = symbol_code[:6].zfill(6)

        stock_name_map = {
            "000001": "平安银行", "000002": "万科A", "000016": "深康佳A",
            "000063": "中兴通讯", "000100": "TCL科技", "000157": "中联重科",
            "000333": "美的集团", "000338": "潍柴动力", "000425": "徐工机械",
            "000538": "云南白药", "000568": "泸州老窖", "000596": "古井贡酒",
            "000625": "长安汽车", "000651": "格力电器", "000661": "长春高新",
            "000725": "京东方A", "000768": "中航西飞", "000776": "广发证券",
            "000783": "长江证券", "000792": "盐湖股份", "000799": "酒鬼酒",
            "000858": "五粮液", "000895": "双汇发展", "000938": "紫光股份",
            "000963": "华东医药", "000977": "浪潮信息", "000983": "山西焦煤",
            "000999": "华润三九", "001979": "招商蛇口", "002001": "新和成",
            "002007": "华兰生物", "002008": "大族激光", "002027": "分众传媒",
            "002028": "思源电气", "002032": "苏泊尔", "002044": "美年健康",
            "002049": "紫光国微", "002050": "三花智控", "002074": "国轩高科",
            "002078": "太阳纸业", "002129": "TCL中环", "002142": "宁波银行",
            "002156": "通富微电", "002179": "中航光电", "002185": "华天科技",
            "002230": "科大讯飞", "002236": "大华股份", "002241": "歌尔股份",
            "002252": "上海莱士", "002271": "东方雨虹", "002273": "水晶光电",
            "002304": "洋河股份", "002311": "海大集团", "002352": "顺丰控股",
            "002353": "杰瑞股份", "002371": "北方华创", "002384": "东山精密",
            "002405": "四维图新", "002407": "多氟多", "002410": "广联达",
            "002415": "海康威视", "002422": "科伦药业", "002456": "欧菲光",
            "002460": "赣锋锂业", "002463": "沪电股份", "002466": "天齐锂业",
            "002475": "立讯精密", "002493": "荣盛石化", "002507": "涪陵榨菜",
            "002508": "老板电器", "002555": "三七互娱", "002557": "洽洽食品",
            "002558": "巨人网络", "002594": "比亚迪", "002601": "龙佰集团",
            "002603": "以岭药业", "002624": "完美世界", "002648": "卫星化学",
            "002714": "牧原股份", "002709": "天赐材料", "002747": "埃斯顿",
            "002812": "恩捷股份", "002821": "凯莱英", "002841": "视源股份",
            "002847": "盐津铺子", "002916": "深南电路", "002920": "德赛西威",
            "002938": "鹏鼎控股", "002945": "华林证券", "002946": "新乳业",
            "600000": "浦发银行", "600009": "上海机场", "600010": "包钢股份",
            "600011": "华能国际", "600015": "华夏银行", "600016": "民生银行",
            "600018": "上港集团", "600019": "宝钢股份", "600025": "华能水电",
            "600027": "华电国际", "600028": "中国石化", "600029": "南方航空",
            "600030": "中信证券", "600031": "三一重工", "600036": "招商银行",
            "600038": "中直股份", "600039": "川投能源", "600048": "保利发展",
            "600050": "中国联通", "600056": "中国医药", "600061": "国投资本",
            "600066": "宇通客车", "600085": "同仁堂", "600089": "特变电工",
            "600104": "上汽集团", "600111": "北方稀土", "600115": "中国东航",
            "600150": "中国船舶", "600161": "天坛生物", "600176": "中国巨石",
            "600183": "生益科技", "600188": "兖矿能源", "600196": "复星医药",
            "600219": "南山铝业", "600233": "圆通速递", "600276": "恒瑞医药",
            "600309": "万华化学", "600332": "白云山", "600346": "恒力石化",
            "600362": "江西铜业", "600372": "中航机载", "600406": "国电南瑞",
            "600415": "小商品城", "600436": "片仔癀", "600438": "通威股份",
            "600489": "中金黄金", "600515": "海南机场", "600519": "贵州茅台",
            "600547": "山东黄金", "600570": "恒生电子", "600584": "长电科技",
            "600585": "海螺水泥", "600588": "用友网络", "600600": "青岛啤酒",
            "600660": "福耀玻璃", "600674": "川投能源", "600690": "海尔智家",
            "600741": "华域汽车", "600745": "闻泰科技", "600760": "中航沈飞",
            "600809": "山西汾酒", "600837": "海通证券", "600845": "宝信软件",
            "600887": "伊利股份", "600893": "航发动力", "600900": "长江电力",
            "600905": "三峡能源", "600918": "中泰证券", "600919": "江苏银行",
            "600958": "东方证券", "600989": "宝丰能源", "600999": "招商证券",
            "601006": "大秦铁路", "601012": "隆基绿能", "601066": "中信建投",
            "601088": "中国神华", "601100": "恒立液压", "601111": "中国国航",
            "601117": "中国化学", "601138": "工业富联", "601166": "兴业银行",
            "601186": "中国铁建", "601211": "国泰君安", "601225": "陕西煤业",
            "601229": "上海银行", "601288": "农业银行", "601318": "中国平安",
            "601319": "中国人保", "601328": "交通银行", "601336": "新华保险",
            "601360": "三六零", "601377": "兴业证券", "601390": "中国中铁",
            "601398": "工商银行", "601600": "中国铝业", "601601": "中国太保",
            "601607": "上海医药", "601618": "中国中冶", "601628": "中国人寿",
            "601633": "长城汽车", "601658": "邮储银行", "601668": "中国建筑",
            "601669": "中国电建", "601688": "华泰证券", "601689": "拓普集团",
            "601698": "中国卫通", "601699": "潞安环能", "601727": "上海电气",
            "601766": "中国中车", "601788": "光大证券", "601799": "星宇股份",
            "601800": "中国交建", "601808": "中海油服", "601816": "京沪高铁",
            "601818": "光大银行", "601838": "成都银行", "601857": "中国石油",
            "601865": "福莱特", "601872": "招商轮船", "601877": "正泰电器",
            "601878": "浙商证券", "601881": "中国银河", "601888": "中国中免",
            "601898": "中煤能源", "601899": "紫金矿业", "601901": "方正证券",
            "601916": "浙商银行", "601919": "中远海控", "601939": "建设银行",
            "601985": "中国核电", "601988": "中国银行", "601989": "中国重工",
            "601995": "中金公司", "601998": "中信银行", "603019": "中科曙光",
            "603195": "公牛集团", "603259": "药明康德", "603260": "合盛硅业",
            "603288": "海天味业", "603296": "华勤技术", "603345": "安井食品",
            "603392": "万泰生物", "603501": "韦尔股份", "603658": "安图生物",
            "603799": "华友钴业", "603806": "福斯特", "603833": "欧派家居",
            "603899": "晨光股份", "603986": "兆易创新", "603993": "洛阳钼业",
            "605117": "德业股份", "605499": "东鹏饮料",
        }

        if symbol_code in stock_name_map:
            name = stock_name_map[symbol_code]
        else:
            seed = self._hash_to_int(symbol_code + "_name")
            rng = np.random.RandomState(seed)
            name = rng.choice(self.STOCK_NAMES)

        # 行业从申万一级行业中根据 symbol 确定
        industry_seed = self._hash_to_int(symbol_code + "_industry")
        industry_rng = np.random.RandomState(industry_seed)
        industry = industry_rng.choice(SW_L1_INDUSTRIES)

        # 上市日期 2000-2023 年随机
        list_seed = self._hash_to_int(symbol_code + "_list")
        list_rng = np.random.RandomState(list_seed)
        list_year = list_rng.randint(2000, 2024)
        list_month = list_rng.randint(1, 13)
        list_day = list_rng.randint(1, 29)
        list_date = f"{list_year:04d}-{list_month:02d}-{list_day:02d}"

        # special_name 一般为 None，少数为 "ST" 或 "*ST"
        special_seed = self._hash_to_int(symbol_code + "_special")
        special_rng = np.random.RandomState(special_seed)
        special_val = special_rng.random()
        if special_val < 0.02:
            special_name = "*ST"
        elif special_val < 0.05:
            special_name = "ST"
        else:
            special_name = None

        return {
            "name": str(name),
            "industry": str(industry),
            "list_date": list_date,
            "delist_date": None,
            "special_name": special_name,
        }

    def get_ah_premium(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        a_price = self._rng.uniform(10, 100, n)
        h_price = a_price / self._rng.uniform(1.1, 1.5, n)
        exchange_rate = self._rng.uniform(0.85, 0.95, n)
        premium_rate = (a_price - h_price * exchange_rate) / (h_price * exchange_rate)

        return pd.DataFrame({
            "a_price": a_price,
            "h_price": h_price,
            "exchange_rate": exchange_rate,
            "premium_rate": premium_rate,
        }, index=pd.DatetimeIndex(dates))

    def get_margin_trading(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        seed = self._hash_to_int(symbol + "margin")
        rng = np.random.RandomState(seed)

        # 融资余额: 1亿-100亿，有连续性
        base_margin = rng.uniform(1e8, 1e10)
        margin_buy = rng.uniform(1e7, 1e9, n)
        margin_repay = rng.uniform(1e7, 1e9, n)

        # 融资余额有连续性: balance[i] = balance[i-1] + buy[i] - repay[i] + noise
        margin_balance = np.zeros(n)
        margin_balance[0] = base_margin
        for i in range(1, n):
            margin_balance[i] = margin_balance[i - 1] + margin_buy[i] - margin_repay[i] + rng.normal(0, 1e7)
            # 确保在合理范围内
            margin_balance[i] = np.clip(margin_balance[i], 1e8, 1e10)

        # 融券余量: 100万-5000万
        short_balance = rng.uniform(1e6, 5e7, n)
        # 融券卖出: 100万-5000万
        short_sell = rng.uniform(1e6, 5e7, n)

        return pd.DataFrame({
            "margin_balance": margin_balance,
            "margin_buy": margin_buy,
            "margin_repay": margin_repay,
            "short_balance": short_balance,
            "short_sell": short_sell,
        }, index=pd.DatetimeIndex(dates))

    def get_limit_list(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        dates = self._get_trading_dates(start_date, end_date)
        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        seed = self._hash_to_int(symbol + "limit")
        rng = np.random.RandomState(seed)

        # 生成模拟收盘价用于计算涨跌停价格
        base_price = rng.uniform(10, 100)
        returns = rng.normal(0.0003, 0.02, n)
        closes = base_price * np.exp(np.cumsum(returns))

        # 判断是否为创业板/科创板（300/688 开头涨跌幅 20%，其他 10%）
        symbol_code = symbol.split(".")[0] if "." in symbol else symbol
        is_20pct = symbol_code.startswith(("300", "301", "688", "689"))
        limit_pct = 0.20 if is_20pct else 0.10

        # 计算涨跌停价格
        prev_closes = np.roll(closes, 1)
        prev_closes[0] = base_price
        limit_up_price = np.round(prev_closes * (1 + limit_pct), 2)
        limit_down_price = np.round(prev_closes * (1 - limit_pct), 2)

        # is_limit_up / is_limit_down 布尔值，概率约 5%
        is_limit_up = rng.random(n) < 0.025
        is_limit_down = rng.random(n) < 0.025
        # 确保不会同时涨停和跌停
        is_limit_down = is_limit_down & ~is_limit_up

        return pd.DataFrame({
            "limit_up_price": limit_up_price,
            "limit_down_price": limit_down_price,
            "is_limit_up": is_limit_up,
            "is_limit_down": is_limit_down,
        }, index=pd.DatetimeIndex(dates))


def init_mock_data_source(seed: int = 42) -> None:
    """
    初始化 Mock 数据源

    使用示例:
        from analysis_v2.data.mock_adapter import init_mock_data_source
        init_mock_data_source()
    """
    from ..core.interface import DataSourceContext

    adapter = MockDataSource(seed=seed)
    DataSourceContext.set_data_source(adapter)
