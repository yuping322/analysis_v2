"""为评估表中未在 ``FactorRegistry`` 注册的因子补充元数据。

这些因子的**计算代码在 ``factor_batch/`` 而不是 ``factors/``**：它们是批量面板因子，
不是 ``compute(symbol) -> Series`` 形态，所以不通过 ``FactorRegistry.register`` 注册。
但评估管道（``evaluation/full_scan``）会从 Parquet 直接读取它们的列算 IC/IR，
``analysis-v2 factor list`` 里若没有它们的元信息，HTML 评估表 "Intro & Detail" 列会空缺。

本模块作为「外置元数据补丁」给这些因子附加元信息，不创建计算实现。

它涵盖三类因子：

1. **raw_\\*** — 由 ``analysis_v2.factors.batch_compute.raw_formatter.py`` 调用
   ``format_raw_data(date, symbols)`` 产生，名称由
   ``analysis_v2/schemas/*.py`` 中各 ``CacheTable`` 的 ``flatten_enabled /
   flatten_max_lag / flatten_fields`` 字段派生：
       raw_<scope>_<field>[_lag<N>]
   其中 ``scope`` 由 ``schemas._FLATTEN_NAME_MAP`` 决定（如
   ``stock_daily -> daily``），``max_lag`` 决定 lag 序列长度，``fields`` 决定字段集。

   本模块给它们加上 ``CachedPanelFactor.compute_batch``，直接委托
   ``FactorCache.get(name, start, end)`` 从已落地的 ``factors_raw.parquet`` 读取列，
   不重新计算；``compute(symbol)`` 单股形态不可用，抛 ``NotImplementedError``。

2. **talib_\\*** — 由 ``analysis_v2.factors.batch_compute.panel_compute._GROUP_SPEC`` 中
   ``"talib"`` group 的 147 个 TA-Lib 输出列名（大写）经 lowercase 后追加到
   Parquet 评估表。同 raw_*，本模块给 lower 变体挂 ``CachedPanelFactor`` 委托读缓存。

3. **prod_\\*** — 由 ``analysis_v2/factors/production.py`` 注册的 31 个生产策略
   派生因子；之前未挂载到 ``__init__._LAZY_FACTOR_MODULES``，在 ``__init__.py``
   中已经显式挂载，由 production.py 自身的 ``@FactorRegistry.register`` 装饰器
   完成注册，本模块不再重复处理。

4. **零散命名**（``gross_margin`` / ``seal_quality`` / ``test_range_amplitude``
   以及 ``boll_boll_lower`` 等历史命名变体）：早期脚本遗留命名，由各脚本就地计算
   并落到 Parquet，本模块补一份 ``CachedPanelFactor`` 元信息，让 registry 能找到
   它们、评估表能渲染介绍。
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


# ── 数据来源与构造口径说明 ────────────────────────────────────────────
#
# raw_<scope>_<field>[_lag<N>]
# - 数据来源：schemas.<scope> 表（如 stock_daily, stock_valuation, money_flow 等
#   stock_* / *_forecast / *_opinion 表）。每张表有 ``flatten_enabled / flatten_max_lag
#   / flatten_fields`` 三字段控制：max_lag=N 生成 _lag0.._lagN（多期 lag），无 max_lag
#   字段或 max_lag=0 则只产出单期（无 _lag 后缀）。
# - 生成代码：``analysis_v2.factors.batch_compute.raw_formatter.py`` 根据
#   ``schemas.build_flatten_config()`` 派生，由
#   ``factor_batch/_phase_compute.py::_phase2_raw`` 写入 ``factors_raw.parquet``。

_SCOPE_INFO: dict[str, dict[str, str]] = {
    "daily": {
        "category": "technical",
        "scope_zh": "日线 OHLCV",
        "schema_path": "schemas/daily.py (stock_daily)",
        "compute_path": "factors/batch_compute/raw_formatter.py::_extract_daily",
        "data_table": "stock_daily (qfq 复权)",
    },
    "valuation": {
        "category": "valuation",
        "scope_zh": "每日估值指标",
        "schema_path": "schemas/daily.py (stock_valuation)",
        "compute_path": "factors/batch_compute/raw_formatter.py::_extract_valuation",
        "data_table": "stock_valuation",
    },
    "money_flow": {
        "category": "volume",
        "scope_zh": "资金流向",
        "schema_path": "schemas/daily.py (money_flow)",
        "compute_path": "factors/batch_compute/raw_formatter.py::_extract_table_lagged "
        "(前缀='money_flow')",
        "data_table": "money_flow",
    },
    "industry": {
        "category": "fundamental",
        "scope_zh": "行业分类",
        "schema_path": "schemas/meta.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_extract_industry",
        "data_table": "stock_industry",
    },
    "shareholder": {
        "category": "fundamental",
        "scope_zh": "股东户数",
        "schema_path": "schemas/quarterly.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest (前缀='shareholder')",
        "data_table": "stock_shareholder",
    },
    "audit_opinion": {
        "category": "fundamental",
        "scope_zh": "审计意见",
        "schema_path": "schemas/event.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest (前缀='audit_opinion')",
        "data_table": "stock_audit_opinion",
    },
    "analyst_forecast": {
        "category": "fundamental",
        "scope_zh": "分析师一致预期",
        "schema_path": "schemas/quarterly.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest "
        "(前缀='analyst_forecast')",
        "data_table": "stock_analyst_forecast",
    },
    "performance_forecast": {
        "category": "fundamental",
        "scope_zh": "业绩预告",
        "schema_path": "schemas/event.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest "
        "(前缀='performance_forecast')",
        "data_table": "stock_performance_forecast",
    },
    "financial_income": {
        "category": "financial",
        "scope_zh": "财务利润表",
        "schema_path": "schemas/quarterly.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest (前缀='financial_income')",
        "data_table": "stock_financial_income",
    },
    "financial_balance": {
        "category": "financial",
        "scope_zh": "财务资产负债表",
        "schema_path": "schemas/quarterly.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest (前缀='financial_balance')",
        "data_table": "stock_financial_balance",
    },
    "financial_cashflow": {
        "category": "financial",
        "scope_zh": "财务现金流量表",
        "schema_path": "schemas/quarterly.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest "
        "(前缀='financial_cashflow')",
        "data_table": "stock_financial_cashflow",
    },
    "finance_indicators": {
        "category": "financial",
        "scope_zh": "财务指标",
        "schema_path": "schemas/quarterly.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest (前缀='finance_indicators')",
        "data_table": "stock_finance_indicator",
    },
    "restricted_release": {
        "category": "fundamental",
        "scope_zh": "限售解禁",
        "schema_path": "schemas/event.py",
        "compute_path": "factors/batch_compute/raw_formatter.py::_fmt_latest "
        "(前缀='restricted_release')",
        "data_table": "stock_restricted_release",
    },
}

_FIELD_INTRO: dict[str, str] = {
    # daily
    "close": "收盘价",
    "open": "开盘价",
    "high": "最高价",
    "low": "最低价",
    "volume": "成交量",
    "amount": "成交额",
    "pre_close": "前收盘价",
    "change": "涨跌额",
    "change_pct": "涨跌幅 (%)",
    # valuation
    "pe_ratio": "市盈率 PE",
    "pe_ttm": "市盈率 TTM",
    "pb_ratio": "市净率 PB",
    "ps_ratio": "市销率 PS",
    "pcf_ratio": "市现率 PCF",
    "peg_ratio": "PEG",
    "market_cap": "总市值",
    "circulating_market_cap": "流通市值",
    "total_shares": "总股本",
    "circulating_shares": "流通股本",
    "dv_ratio": "股息率",
    "dv_ttm": "股息率 TTM",
    "turnover_ratio": "换手率",
    # money_flow
    "net_inflow": "资金净流入",
    "super_large_net_inflow": "超大单净流入",
    "large_net_inflow": "大单净流入",
    # industry
    "industry": "申万行业名称",
    "industry_code": "申万行业代码",
    # shareholder
    "shareholders": "股东户数",
    "shareholders_change": "股东户数变化",
    "shareholders_change_pct": "股东户数变化率 (%)",
    # analyst
    "eps_mean": "一致预期 EPS 均值",
    "num_analysts": "覆盖分析师数量",
    # audit
    "opinion_type": "审计意见类型",
    # performance_forecast
    "net_profit_lower": "预告净利润下限",
    "net_profit_upper": "预告净利润上限",
    "change_ratio_lower": "预告变动下限 (%)",
    "change_ratio_upper": "预告变动上限 (%)",
    # restricted
    "release_shares": "解禁股数",
    "release_ratio": "解禁比例",
    "release_market_value": "解禁市值",
    # financial_income
    "operating_revenue": "营业收入",
    "total_revenue": "营业总收入",
    "operating_cost": "营业成本",
    "operating_profit": "营业利润",
    "total_profit": "利润总额",
    "net_profit": "净利润",
    "net_profit_parent": "归母净利润",
    "adjusted_net_profit": "归母净利润（调整后）",
    "eps": "基本每股收益",
    "diluted_eps": "稀释每股收益",
    "sale_expense": "销售费用",
    "admin_expense": "管理费用",
    "financial_expense": "财务费用",
    "interest_income": "利息收入",
    "interest_expense": "利息支出",
    "income_tax_expense": "所得税费用",
    "invest_income": "投资收益",
    "fair_value_change_income": "公允价值变动收益",
    "asset_impairment_loss": "资产减值损失",
    "non_operating_income": "营业外收入",
    "non_operating_expense": "营业外支出",
    # financial_balance
    "total_assets": "总资产",
    "total_liabilities": "总负债",
    "current_assets": "流动资产",
    "current_liabilities": "流动负债",
    "fixed_assets": "固定资产",
    "inventory": "存货",
    "accounts_receivable": "应收账款",
    "accounts_payable": "应付账款",
    "notes_receivable": "应收票据",
    "cash_equivalents": "货币资金",
    "goodwill": "商誉",
    "short_term_loan": "短期借款",
    "long_term_debt": "长期借款",
    "bonds_payable": "应付债券",
    "capital_reserve": "资本公积",
    "surplus_reserve": "盈余公积",
    "undistributed_profit": "未分配利润",
    "equity_parent": "归母股东权益",
    "total_shares_balance": "总股本",
    # financial_cashflow
    "operating_cf": "经营活动现金流",
    "investing_cf": "投资活动现金流",
    "financing_cf": "筹资活动现金流",
    "net_increase_cash": "现金净增加额",
    "goods_service_cash": "销售商品/提供劳务收到的现金",
    "employee_cash": "支付职工现金",
    "tax_cash": "支付各项税费现金",
}

_TALIB_FUNC: dict[str, str] = {
    "ADX": "ADX 平均定向运动指数（趋势强度）",
    "ADXR": "ADXR ADX 平均",
    "APO": "APO 价格振荡器",
    "AROON": "Aroon 阿隆指标",
    "AROONOSC": "Aroon Oscillator 阿隆振荡器",
    "ATR": "ATR 平均真实波动幅度",
    "AVGPRICE": "Average Price 平均价格",
    "BBANDS": "BOLL 布林带（上轨/中轨/下轨）",
    "CCI": "CCI 商品通道指数",
    "CMO": "CMO 钱德动量振荡器",
    "DX": "DX 定向运动指数",
    "EMA": "EMA 指数移动平均",
    "HT_DCPERIOD": "Hilbert Transform Dominant Cycle Period",
    "HT_DCPHASE": "Hilbert Transform Dominant Cycle Phase",
    "HT_PHASOR": "Hilbert Transform Phasor 相位分量",
    "HT_SINE": "Hilbert Transform Sine 正弦/引领正弦",
    "HT_TRENDMODE": "Hilbert Transform Trend Mode",
    "LINEARREG": "Linear Regression 线性回归",
    "LINEARREG_ANGLE": "Linear Regression Angle",
    "LINEARREG_INTERCEPT": "Linear Regression Intercept",
    "LINEARREG_SLOPE": "Linear Regression Slope",
    "MACD": "MACD 平滑异同移动平均（DIF/DEA/HIST）",
    "MACDEXT": "MACDExt 扩展 MACD",
    "MACDFIX": "MACDFix 固定参数 MACD",
    "MAMA": "MAMA MESA Adaptive Moving Average",
    "MEDPRICE": "Median Price",
    "MFI": "MFI 资金流量指数",
    "MIDPOINT": "Midpoint over period",
    "MIDPRICE": "Midprice over period",
    "MINUS_DI": "Minus Directional Indicator",
    "MINUS_DM": "Minus Directional Movement",
    "MOM": "MOM 动量",
    "NATR": "NATR 归一化 ATR",
    "OBV": "OBV 能量潮",
    "PLUS_DI": "Plus Directional Indicator",
    "PLUS_DM": "Plus Directional Movement",
    "PPO": "PPO 价格振荡率百分比",
    "ROCP": "ROCp 价格变化率百分比",
    "ROCR": "ROCR 价格变化率",
    "ROCR100": "ROCR100 价格变化比率×100",
    "RSI": "RSI 相对强弱指数",
    "SAR": "SAR 抛物线止损转向",
    "SAREXT": "SAR Extended",
    "SMA": "SMA 简单移动平均",
    "STDDEV": "Standard Deviation 标准差",
    "STOCH": "Stochastic 随机指标 KDJ",
    "STOCHF": "Stochastic Fast 快速随机指标",
    "STOCHRSI": "StochRSI 随机 RSI",
    "T3": "T3 Triple Exponential Moving Average",
    "TR": "True Range 真实波幅",
    "TRIMA": "Triangular Moving Average",
    "TRIX": "TRIX 三重指数平滑平均",
    "TSF": "Time Series Forecast",
    "TYPPRICE": "Typical Price 典型价格",
    "VAR": "Variance 方差",
    "WILLR": "Williams %R",
    "WMA": "Weighted Moving Average",
    "AD": "Accumulation/Distribution Line",
    "ADOSC": "AD Oscillator",
    "BOP": "Balance of Power",
    "CDLDOJI": "Candlestick Doji 十字星",
    "CDLDOJISTAR": "Doji Star 十字星",
}

_TALIB_SUBCOL: dict[str, str] = {
    "down": "下轨/下行",
    "up": "上轨/上行",
    "lower": "下轨",
    "upper": "上轨",
    "middle": "中轨",
    "mid": "中轨",
    "dif": "DIF（快线-慢线）",
    "dea": "DEA（DIF 信号线）",
    "hist": "HIST 柱状（DIF-DEA）",
    "macd": "MACD 柱",
    "signal": "信号线",
    "k": "K 值",
    "d": "D 值",
    "j": "J 值",
    "inphase": "In-phase 同相分量",
    "quadrature": "Quadrature 正交分量",
    "sine": "Sine 正弦分量",
    "leadsine": "Lead Sine 引领正弦分量",
    "slowk": "Slow K 慢 K",
    "slowd": "Slow D 慢 D",
    "fastk": "Fast K 快 K",
    "fastd": "Fast D 快 D",
}

_MISC_INFO: dict[str, tuple[str, str, str, str]] = {
    # name -> (category, intro, detail_code, detail_text)
    "gross_margin": (
        "fundamental",
        "毛利率",
        "scripts/compute_gross_margin.py + factor_batch 早期脚本 "
        "(无单点 registry 实现)",
        "毛利率 = (营业收入 - 营业成本) / 营业收入。\n"
        "数据来源：财报表 (stock_financial_income) 的 operating_revenue / operating_cost\n"
        "构造方法：批量计算后写入 Parquet 净利率列\n"
        "经济含义：企业产品定价能力与成本控制能力的核心指标\n"
        "缺失处理：当期无财报数据填充为 NaN\n"
        "使用场景：质量因子、行业横向对比",
    ),
    "seal_quality": (
        "fundamental",
        "封板质量",
        "analysis_v2/cli_commands/sentiment_debug/s2_seal_quality.py::_seal_quality "
        "+ scripts/sentiment_cycle_opportunity_check.py::test_s2_seal_quality",
        "涨停板封板质量评分（封单、市值、首封时间、开板次数综合）。\n"
        "数据来源：涨跌停事件表（limit_up_pool），通过 tushare 实时拉取\n"
        "构造方法：_seal_quality(fd_amount, float_mv, first_time, open_times) 公式评分\n"
        "经济含义：衡量涨停板价格的强度与一致性，用于短线情绪周期择时\n"
        "缺失处理：未涨停日填充为 0/中性\n"
        "使用场景：短线狙击、题材热度评估、sentiment_cycle 信号输入",
    ),
    "test_range_amplitude": (
        "technical",
        "振幅（测试因子）",
        "scripts/debug/error_factor_v*（早期占位测试因子）",
        "日内振幅 = (最高价 - 最低价) / 前收盘 * 100%。\n"
        "数据来源：日线 OHLC (stock_daily)\n"
        "构造方法：(high - low) / pre_close * 100\n"
        "经济含义：日内波动幅度，反映市场分歧程度\n"
        "缺失处理：当日无成交或 pre_close=0 填充为 NaN\n"
        "使用场景：研究脚本测试因子、波动性测试用例（不应进生产策略）",
    ),
    "boll_boll_lower": (
        "technical",
        "BOLL 布林带 - 下轨",
        "analysis_v2/indicators/boll.py 或 factor_batch 早期 boll 展开 "
        "(命名词表 `<family>_<family>_<subcol>` 重复前缀 collapse)",
        "BOLL 下轨 = MA20 - 2 * STD20。\n"
        "数据来源：TA-Lib BBANDS 函数或自实现 boll 指标\n"
        "构造方法：调用 boll 指标后展开 columns，「lower」列命名时被前缀 collapse 成 "
        "`boll_boll_lower`（评估表历史命名）\n"
        "经济含义：下轨是超卖参考线，价格触及下轨可能反弹\n"
        "缺失处理：开头 warmup 期 (20 日) 为 NaN\n"
        "使用场景：技术分析、布林带回归策略",
    ),
    "boll_boll_mid": (
        "technical",
        "BOLL 布林带 - 中轨（mid 别名）",
        "analysis_v2/indicators/boll.py 或 factor_batch 早期 boll 展开（mid 命名变体）",
        "BOLL 中轨 = MA20（与 boll_boll_middle 同义，部分早期评估表使用 mid 后缀）。\n"
        "数据来源：TA-Lib BBANDS 或自实现\n"
        "构造方法：boll 计算 MiddleBand 列，命名时被前缀 collapse 成 `boll_boll_mid`\n"
        "经济含义：MA20 移动均线，反映中期价格中枢\n"
        "缺失处理：开头 warmup 期 (20 日) 为 NaN\n"
        "使用场景：技术分析、布林带回归策略",
    ),
    "boll_boll_middle": (
        "technical",
        "BOLL 布林带 - 中轨",
        "analysis_v2/indicators/boll.py 或 factor_batch 早期 boll 展开",
        "BOLL 中轨 = MA20。\n"
        "数据来源：TA-Lib BBANDS 或自实现\n"
        "构造方法：boll 计算 MiddleBand 列，命名时被前缀 collapse 成 `boll_boll_middle`\n"
        "经济含义：MA20 移动均线，反映中期价格中枢\n"
        "缺失处理：开头 warmup 期 (20 日) 为 NaN\n"
        "使用场景：技术分析、布林带回归策略",
    ),
    "boll_boll_upper": (
        "technical",
        "BOLL 布林带 - 上轨",
        "analysis_v2/indicators/boll.py 或 factor_batch 早期 boll 展开",
        "BOLL 上轨 = MA20 + 2 * STD20。\n"
        "数据来源：TA-Lib BBANDS 或自实现\n"
        "构造方法：boll 计算 UpperBand 列，命名时被前缀 collapse 成 `boll_boll_upper`\n"
        "经济含义：上轨是超买参考线，价格触及上轨可能回调\n"
        "缺失处理：开头 warmup 期 (20 日) 为 NaN\n"
        "使用场景：技术分析、布林带回归策略",
    ),
    "kdj_kdj_k": (
        "technical",
        "KDJ 随机指标 - K 值",
        "analysis_v2/indicators/kdj.py 或 factor_batch 早期 kdj 展开",
        "KDJ K 值（RSV 的 SMA3）。\n"
        "数据来源：TA-Lib STOCH 或自实现 KDJ 计算\n"
        "构造方法：kdj 计算 K 列，命名时被前缀 collapse 成 `kdj_kdj_k`\n"
        "经济含义：K 线表示 RSV 的移动平均，反映短期超买超卖\n"
        "缺失处理：开头 warmup 期 (9 日) 为 NaN\n"
        "使用场景：技术分析、超买超卖信号",
    ),
    "kdj_kdj_d": (
        "technical",
        "KDJ 随机指标 - D 值",
        "analysis_v2/indicators/kdj.py 或 factor_batch 早期 kdj 展开",
        "KDJ D 值（K 值的 SMA3）。\n"
        "数据来源：TA-Lib STOCH 或自实现 KDJ 计算\n"
        "构造方法：kdj 计算 D 列，命名时被前缀 collapse 成 `kdj_kdj_d`\n"
        "经济含义：D 线表示 K 的移动平均，更平滑\n"
        "缺失处理：开头 warmup 期 (12 日) 为 NaN\n"
        "使用场景：技术分析、超买超卖信号",
    ),
    "kdj_kdj_j": (
        "technical",
        "KDJ 随机指标 - J 值",
        "analysis_v2/indicators/kdj.py 或 factor_batch 早期 kdj 展开",
        "KDJ J 值 = 3*K - 2*D。\n"
        "数据来源：TA-Lib STOCH 或自实现 KDJ 计算\n"
        "构造方法：kdj 计算 J 列，命名时被前缀 collapse 成 `kdj_kdj_j`\n"
        "经济含义：J 线最敏感，反映短期波动\n"
        "缺失处理：开头 warmup 期 (12 日) 为 NaN\n"
        "使用场景：技术分析、超买超卖信号",
    ),
    "macd_macd_dif": (
        "technical",
        "MACD 平滑异同移动平均 - DIF（快线-慢线）",
        "analysis_v2/indicators/macd.py 或 factor_batch 早期 macd 展开",
        "MACD DIF = EMA12 - EMA26。\n"
        "数据来源：TA-Lib MACD 或自实现 MACD 计算\n"
        "构造方法：macd 计算 DIF 列，命名时被前缀 collapse 成 `macd_macd_dif`\n"
        "经济含义：DIF 反映快慢均线差，正为多头、负为空头\n"
        "缺失处理：开头 warmup 期 (26 日) 为 NaN\n"
        "使用场景：技术分析、趋势/反转信号",
    ),
    "macd_macd_dea": (
        "technical",
        "MACD 平滑异同移动平均 - DEA（DIF 信号线）",
        "analysis_v2/indicators/macd.py 或 factor_batch 早期 macd 展开",
        "MACD DEA = EMA9(DIF)。\n"
        "数据来源：TA-Lib MACD 或自实现 MACD 计算\n"
        "构造方法：macd 计算 DEA 列，命名时被前缀 collapse 成 `macd_macd_dea`\n"
        "经济含义：DEA 是 DIF 的信号线，与 DIF 的关系判断趋势确认\n"
        "缺失处理：开头 warmup 期 (35 日) 为 NaN\n"
        "使用场景：技术分析、趋势/反转信号",
    ),
    "macd_macd_hist": (
        "technical",
        "MACD 平滑异同移动平均 - HIST 柱状（DIF-DEA）",
        "analysis_v2/indicators/macd.py 或 factor_batch 早期 macd 展开",
        "MACD HIST = (DIF - DEA) × 2。\n"
        "数据来源：TA-Lib MACD 或自实现 MACD 计算\n"
        "构造方法：macd 计算 HIST 列，命名时被前缀 collapse 成 `macd_macd_hist`\n"
        "经济含义：HIST 柱表示 DIF 与 DEA 的差距，衡量趋势强度\n"
        "缺失处理：开头 warmup 期 (35 日) 为 NaN\n"
        "使用场景：技术分析、趋势/反转信号",
    ),
}


# ── raw_* 派生 ────────────────────────────────────────────────────────


def _build_raw_meta_rows() -> list[dict[str, str]]:
    """从 schemas.build_flatten_config() 派生所有 raw_* 因子元数据。"""
    # 延迟 import：避免 factors/__init__.py 加载本模块时与 schemas 形成循环
    from analysis_v2.schemas import (
        build_flatten_config,
    )

    cfg = build_flatten_config()
    rows: list[dict[str, str]] = []

    # _FLATTEN_NAME_MAP: scope -> stock_<table>  — 已在 __init__.py 中定义
    # 这里反向由 scope 找数据表名：
    scope_to_table = {
        "daily": "stock_daily",
        "valuation": "stock_valuation",
        "money_flow": "money_flow",
        "industry": "stock_industry",
        "shareholder": "stock_shareholder",
        "audit_opinion": "stock_audit_opinion",
        "analyst_forecast": "stock_analyst_forecast",
        "performance_forecast": "stock_performance_forecast",
        "financial_income": "stock_financial_income",
        "financial_balance": "stock_financial_balance",
        "financial_cashflow": "stock_financial_cashflow",
        "finance_indicators": "stock_finance_indicator",
        "restricted_release": "stock_restricted_release",
    }

    for scope, c in cfg.items():
        info = _SCOPE_INFO.get(scope)
        if info is None:
            # 未在 _SCOPE_INFO 中已知（如 weekly / monthly / index_weekly / 等
            # 评估表不消费），跳过
            continue
        fields = c.get("fields", [])
        max_lag = c.get("max_lag", 0)
        scope_zh = info["scope_zh"]
        if max_lag > 0:
            # 多期 lag：raw_<scope>_<field>_lag<0..N>
            for field in fields:
                field_zh = _FIELD_INTRO.get(field, field.replace("_", " "))
                for lag in range(max_lag + 1):
                    name = f"raw_{scope}_{field}_lag{lag}"
                    if lag == 0:
                        intro = f"{field_zh}（当日值）"
                        lag_clause = "构造方法：取 raw_<scope>_<field> 序列在 t-0 日的值（无滞后）"
                    else:
                        intro = f"{field_zh}（滞后 {lag} 日）"
                        lag_clause = (
                            f"构造方法：将 raw_{scope}_{field} 序列按交易日向后平移 "
                            f"{lag} 个交易日（t-{lag} 日值）"
                        )
                    detail = (
                        f"数据来源：{info['data_table']} ({scope_zh})\n"
                        f"{lag_clause}\n"
                        f"生成代码：{info['compute_path']}\n"
                        f"字段定义：{info['schema_path']} 的 flatten_fields / flatten_max_lag\n"
                        f"经济含义：作为滞后字段因子，用于研究 N 日滞后的字段对当期收益的预测能力\n"
                        f"缺失处理：早于该股上市后 {lag} 个交易日为 NaN；停牌日填充为 NaN\n"
                        f"使用场景：滞后相关分析、低频信号构建、特征工程基础信号"
                    )
                    rows.append(
                        {
                            "factor": name,
                            "category": info["category"],
                            "factor_intro": intro,
                            "factor_detail": detail,
                        }
                    )
        else:
            # 单期产出：raw_<scope>_<field>（无 _lag 后缀）
            for field in fields:
                field_zh = _FIELD_INTRO.get(field, field.replace("_", " "))
                name = f"raw_{scope}_{field}"
                intro = f"{field_zh}（最新一期）"
                detail = (
                    f"数据来源：{info['data_table']} ({scope_zh})\n"
                    f"构造方法：取截至 t 日最近一期的 {scope_zh} 字段值（避免前视：按 pub_date 严格过滤）\n"
                    f"生成代码：{info['compute_path']}\n"
                    f"字段定义：{info['schema_path']} 的 flatten_fields\n"
                    f"经济含义：最新一期基本面 / 事件型字段，用于研究截面选股\n"
                    f"缺失处理：当期无新数据则填充为最近一期（avoid lookahead：以公告日为时点）\n"
                    f"使用场景：基本面/事件因子合成基础"
                )
                rows.append(
                    {
                        "factor": name,
                        "category": info["category"],
                        "factor_intro": intro,
                        "factor_detail": detail,
                    }
                )
    return rows


# ── talib_* 派生 ─────────────────────────────────────────────────────


def _parse_talib_name(name: str) -> tuple[str, str]:
    """talib_MACD_dea -> ('MACD', 'dea');  talib_BBANDS_20_lower -> ('BBANDS', '20_lower')"""
    rest = name[len("talib_") :]
    parts = rest.split("_", 1)
    func = parts[0]
    tail = parts[1] if len(parts) > 1 else ""
    return func, tail


def _describe_talib(name: str) -> tuple[str, str]:
    func, tail = _parse_talib_name(name)
    func_intro = _TALIB_FUNC.get(func, f"TA-Lib {func} 函数输出列")
    sub_intro = _TALIB_SUBCOL.get(tail.lower(), tail or "主输出")
    tail_disp = f"·{tail}" if tail else ""
    intro = f"{func_intro}{tail_disp}"
    detail = (
        f"数据来源：TA-Lib 库的 {func} 函数返回多列，每列单独作为因子\n"
        f"生成代码：analysis_v2.factors.batch_compute.panel_compute.py 中 `_GROUP_SPEC` 的 'talib' group\n"
        f"构造方法：talib.{func.lower()}(...) 计算后展开 columns，本因子为其 {tail or '主'} 列\n"
        f"经济含义：{sub_intro}；用于刻画价格动量 / 趋势强度 / 周期相位\n"
        f"缺失处理：开头 warmup 期 (取决于参数) 为 NaN\n"
        f"使用场景：技术分析信号合成、与主力指标叠加的多维动量特征"
    )
    return intro, detail


def _build_talib_meta_rows(
    talib_factors: list[str],
) -> list[dict[str, str]]:
    """为 talib_* 因子派生元数据（lowercase 变体，评估表中存在）。"""
    rows: list[dict[str, str]] = []
    for name in talib_factors:
        intro, detail = _describe_talib(name)
        rows.append(
            {
                "factor": name,
                "category": "technical",
                "factor_intro": intro,
                "factor_detail": detail,
            }
        )
    return rows


# ── 通用 ────────────────────────────────────────────────────────────


class CachedPanelFactor(FactorBase):
    """面板因子（数据已在 Parquet 落地，不需现场计算）。

    这些因子的**计算逻辑由 ``factor_batch/`` 管道在批量写入 Parquet 时执行**，
    不是 ``compute(symbol) -> Series`` 单股时序形态。本类提供：

    - ``compute(symbol)``：抛 ``NotImplementedError``——单股形态不适用
    - ``compute_batch(symbols, start_date, end_date)``：委托
      ``FactorCache.get(name, start, end)`` 直接读取已落地的 Parquet 列，返回
      ``DataFrame(index=date, columns=symbol)``。

    本类的存在承认"Parquet 列即因子"——某些因子的"实现"就是缓存数据本身，
    不需要也不应该强行要求一个 ``compute()`` 方法。
    """

    _NOT_IMPL_MSG = (
        "Factor '{}' is a CachedPanelFactor — values are produced by "
        "factor_batch pipeline and stored in Parquet. Use compute_batch() "
        "(delegates to FactorCache.get) or FactorCache.get('{}') directly."
    )

    def __init__(
        self,
        name: str,
        category: str,
        description: str,
        detail: str = "",
    ) -> None:
        super().__init__()
        self.name = name
        self.category = category
        self.description = description
        self.detail = detail

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs: Any,
    ) -> pd.Series | pd.DataFrame:
        msg = self._NOT_IMPL_MSG.format(self.name, self.name)
        raise NotImplementedError(msg)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """委托 ``FactorCache.get`` 读 Parquet 列。

        Args:
            symbols: 想取的股票池；返回的 DataFrame 列只含这些 symbols
                （FactorCache.get 已全市场返回，本方法做列筛选）
            end_date / start_date: 日期范围；start_date 必填，否则 FactorCache 无法
                定位 Parquet 分区
            serial / kwargs: 兼容 FactorBase.compute_batch 签名，本实现忽略
        """
        if not start_date or not end_date:
            msg = (
                f"CachedPanelFactor '{self.name}'.compute_batch requires both "
                f"start_date and end_date (got start={start_date!r}, end={end_date!r})"
            )
            raise ValueError(msg)
        # 延迟 import 避免循环
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        panel = cache.get(
            self.name, start=start_date, end=end_date, ohlcv_fallback=False
        )
        if (panel is None or panel.empty) and self.name.startswith("talib_"):
            panel = self._compute_talib_live(
                symbols=symbols, start_date=start_date, end_date=end_date
            )
        if panel is None or panel.empty:
            return pd.DataFrame()
        # FactorCache.get 返回 date × symbol 全市场面板，按 symbols 筛列
        # 大小写不敏感筛选（评估表里因子名大小写不一）
        lower_set = {s.lower() for s in symbols}
        keep = [c for c in panel.columns if str(c).lower() in lower_set]
        return panel[keep] if keep else panel



    def _compute_talib_live(
        self,
        symbols: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """缓存未命中时，对小写 talib_* 别名做实时 TA-Lib 面板计算。"""
        import numpy as np

        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return pd.DataFrame()

        # Direct talib.abstract evaluation (fast, zero-recursion)

        # 2) 解析 talib_<func>[_<period>][_<output>] 直接调用 talib.abstract
        try:
            import talib
            from talib import abstract as ta_abs
        except ImportError:
            return pd.DataFrame()

        parts = self.name[len("talib_"):].split("_")
        # 匹配最长有效 TA-Lib 函数名（支持 HT_PHASOR, HT_SINE 等含下划线函数）
        func_name = None
        rest: list[str] = []
        avail_funcs = {fn.lower(): fn for fn in talib.get_functions()}
        for k in range(min(3, len(parts)), 0, -1):
            cand = "_".join(parts[:k]).lower()
            if cand in avail_funcs:
                func_name = avail_funcs[cand]
                rest = parts[k:]
                break
        if func_name is None:
            return pd.DataFrame()

        # 解析周期与子输出名
        period = None
        out_key = None
        for tok in rest:
            if tok.isdigit() and period is None:
                period = int(tok)
            else:
                out_key = tok if out_key is None else f"{out_key}_{tok}"

        # 常见中文/简写输出名映射
        _OUT_ALIAS = {
            "dif": "macd",
            "dea": "macdsignal",
            "hist": "macdhist",
            "signal": "macdsignal",
            "upper": "upperband",
            "middle": "middleband",
            "lower": "lowerband",
            "up": "aroonup",
            "down": "aroondown",
            "k": "slowk",
            "d": "slowd",
            "fastk": "fastk",
            "fastd": "fastd",
        }
        mapped_out = _OUT_ALIAS.get(out_key, out_key) if out_key else None

        fn = ta_abs.Function(func_name)
        valid_params = set(fn.parameters.keys())
        call_params: dict[str, Any] = {}
        if period is not None and "timeperiod" in valid_params:
            call_params["timeperiod"] = period

        # 逐股计算（支持 get_stock_daily）
        smap: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                df = ds.get_stock_daily(sym, start_date=start_date, end_date=end_date, count=1000)
                if df is None or df.empty or len(df) < 30:
                    continue
                inputs = {
                    c: np.asarray(df[c], dtype=np.float64)
                    for c in ("open", "high", "low", "close", "volume")
                    if c in df.columns
                }
                if "close" not in inputs:
                    continue
                for c in ("open", "high", "low"):
                    inputs.setdefault(c, inputs["close"])
                inputs.setdefault("volume", np.ones_like(inputs["close"]))
                raw_out = fn(inputs, **call_params)
                if isinstance(raw_out, (list, tuple)):
                    out_names = [n.lower() for n in fn.output_names]
                    sel_idx = 0
                    if mapped_out:
                        for i, on in enumerate(out_names):
                            if on == mapped_out or on.endswith(mapped_out):
                                sel_idx = i
                                break
                    arr = np.asarray(raw_out[sel_idx], dtype=np.float64)
                else:
                    arr = np.asarray(raw_out, dtype=np.float64)
                ser = pd.Series(arr, index=df.index)
                if ser.notna().any():
                    smap[sym] = ser
            except Exception:
                continue
        if not smap:
            return pd.DataFrame()
        out_df = pd.DataFrame(smap)
        out_df.index = pd.to_datetime(out_df.index)
        return out_df.sort_index()


def _build_meta_rows() -> list[dict[str, str]]:
    """组装所有外置元数据条目。"""
    rows = list(_build_raw_meta_rows())

    # talib_* lowercase 变体——评估表中实际出现的小写命名
    # _GROUP_SPEC 中 "talib" group 的列表是大写形式（如 talib_MACD_dea）；评估表里硬撞小写
    # 迁移后与 _GROUP_SPEC 同住 factors/batch_compute/,无需延迟 import。
    from analysis_v2.factors.batch_compute.panel_compute import (
        _GROUP_SPEC,
    )

    talib_upper = dict(_GROUP_SPEC).get("talib", [])
    talib_lower = [c.lower() for c in talib_upper]
    rows.extend(_build_talib_meta_rows(talib_lower))

    # 零散因子
    for name, (cat, intro, code, detail) in _MISC_INFO.items():
        rows.append(
            {
                "factor": name,
                "category": cat,
                "factor_intro": intro,
                "factor_detail": f"生成代码：{code}\n{detail}",
            }
        )

    return rows


def register_all() -> int:
    """注册所有外置元数据因子到 registry。

    幂等语义：若 registry 已有同名因子 *且* 该因子不是 CachedPanelFactor
    （即非空壳的强实现，定义了真实的 compute/compute_batch 逻辑），则跳过
    注册保留强实现。详见 ``FactorRegistry._register_direct``。
    """
    rows = _build_meta_rows()
    n_new = 0
    n_skipped = 0
    existing = FactorRegistry.list_factors()
    for r in rows:
        name = r["factor"]
        if name in existing:
            try:
                cur = FactorRegistry.get(name)
            except ValueError:
                cur = None
            if cur is not None and not isinstance(cur, CachedPanelFactor):
                n_skipped += 1
                continue
        instance = CachedPanelFactor(
            name=name,
            category=r["category"],
            description=r["factor_intro"],
            detail=r["factor_detail"],
        )
        FactorRegistry.register(name, instance)
        n_new += 1
    logger.info(
        "external_meta: registered %d CachedPanelFactor instances "
        "(raw_* + talib_* + misc); skipped %d strong-impl",
        n_new,
        n_skipped,
    )
    return n_new


register_all()
