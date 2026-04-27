# AbstractDataSource 接口合规性检查设计文档

## 1. 概述

本文档定义 `AbstractDataSource` 抽象类中所有 21 个接口的输入参数和输出结果合规性检查规则。

### 1.1 检查框架

| 检查维度 | 输入参数检查 | 输出结果检查 |
|---------|------------|------------|
| **类型检查** | Python 类型是否符合签名声明 | DataFrame/Dict/List 类型是否正确 |
| **格式检查** | 日期格式、股票代码格式 | Index 类型、列名是否完整 |
| **范围检查** | 日期区间合理性、枚举值合法性 | 数值范围、空值检查 |
| **业务规则** | start_date <= end_date 逻辑 | 数据完整性、非空约束 |

### 1.2 类型定义参考

```python
FinancialTable = Literal["income", "balance", "cashflow"]
ReportPeriod = Literal["quarterly", "annual", "ttm"]
AdjustType = Literal["qfq", "hfq", "none"]
MinuteFreq = Literal["1min", "5min", "15min", "30min", "60min"]
IndustryLevel = Literal["sw_l1", "sw_l2", "sw_l3"]
```

---

## 2. 接口合规性检查矩阵

### 2.1 第一类：行情数据 (4个接口)

| # | 接口名称 | 输入参数检查 | 输出结果检查 |
|---|---------|------------|-------------|
| 1 | `get_stock_daily` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None; count: 正整数或None; adjust: Literal["qfq","hfq","none"]; start_date <= end_date | 返回pd.DataFrame; index为DatetimeIndex; 列: open,high,low,close,volume,amount必含; turnover_rate可选; dtype: float64 |
| 2 | `get_stock_daily_batch` | symbols: List[str]非空; 其余同get_stock_daily | 返回Dict[str, pd.DataFrame]; key为symbol; 每value结构同get_stock_daily |
| 3 | `get_stock_minute` | symbol: str非空; date: YYYY-MM-DD格式; freq: Literal["1min","5min","15min","30min","60min"] | 返回pd.DataFrame; index为DatetimeIndex; 列: open,high,low,close,volume,amount |
| 4 | `get_call_auction` | symbol: str非空; date: YYYY-MM-DD格式 | 返回pd.DataFrame; index为时间戳; 列: price,volume,amount,bid_volume,ask_volume |

### 2.2 第二类：估值数据 (3个接口)

| # | 接口名称 | 输入参数检查 | 输出结果检查 |
|---|---------|------------|-------------|
| 5 | `get_valuation` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: pe_ratio,pb_ratio,ps_ratio,pcf_ratio,market_cap,circulating_market_cap |
| 6 | `get_valuation_batch` | symbols: List[str]非空; 其余同get_valuation | 返回Dict[str, pd.DataFrame]; key为symbol; 每value结构同get_valuation |
| 7 | `get_index_valuation` | index_symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: pe,pb |

### 2.3 第三类：财务数据 (3个接口)

| # | 接口名称 | 输入参数检查 | 输出结果检查 |
|---|---------|------------|-------------|
| 8 | `get_financial` | symbol: str非空; table: Literal["income","balance","cashflow"]; period: Literal["quarterly","annual","ttm"] | 返回pd.DataFrame; index为DatetimeIndex; 列为财务报表科目 |
| 9 | `get_finance_indicators` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: roe,roa,gross_profit_margin,net_profit_margin,debt_to_asset,current_ratio,quick_ratio,asset_turnover,inventory_turnover,receivables_turnover |
| 10 | `get_dividend` | symbol: str非空 | 返回pd.DataFrame; index为DatetimeIndex; 列: cash_dividend,stock_dividend,stock_split,ex_date |

### 2.4 第四类：指数与行业 (5个接口)

| # | 接口名称 | 输入参数检查 | 输出结果检查 |
|---|---------|------------|-------------|
| 11 | `get_index_daily` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None; count: 正整数或None | 返回pd.DataFrame; index为DatetimeIndex; 列: open,high,low,close,volume,amount; change_pct可选 |
| 12 | `get_index_components` | index_symbol: str非空; date: YYYY-MM-DD格式或None | 返回List[str]; 每个元素为股票代码字符串 |
| 13 | `get_industry_daily` | industry_name: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: open,high,low,close,volume,amount,change_pct |
| 14 | `get_industry_list` | level: Literal["sw_l1","sw_l2","sw_l3"] | 返回List[str]; 每个元素为行业名称字符串 |
| 15 | `get_industry_classification` | symbols: List[str]或None; level: Literal["sw_l1","sw_l2","sw_l3"] | 返回pd.DataFrame; 列: symbol,industry,industry_code |

### 2.5 第五类：宏观与情绪 (7个接口)

| # | 接口名称 | 输入参数检查 | 输出结果检查 |
|---|---------|------------|-------------|
| 16 | `get_bond_yield` | start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: yield_1y,yield_5y,yield_10y,yield_30y |
| 17 | `get_market_spot` | date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为股票代码; 列: name,close,change_pct,volume,amount,market_cap,pe_ratio,pb_ratio,turnover_rate |
| 18 | `get_money_flow` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: net_inflow,net_inflow_small,net_inflow_medium,net_inflow_large,net_inflow_super |
| 19 | `get_north_money` | start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: net_inflow,buy_amount,sell_amount |
| 20 | `get_north_money_holdings` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: hold_shares,hold_ratio,hold_amount |
| 21 | `get_analyst_forecast` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: year,num_analysts,eps_mean,eps_min,eps_max |
| 22 | `get_shareholder_data` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: num_shareholders,num_shareholders_change,avg_hold_shares |
| 23 | `get_macro_indicator` | indicator_type: str非空(如"shibor","cpi","ppi","pmi"); start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列为对应指标值 |

### 2.6 第六类：辅助数据 (4个接口)

| # | 接口名称 | 输入参数检查 | 输出结果检查 |
|---|---------|------------|-------------|
| 24 | `get_trading_calendar` | start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DatetimeIndex; 元素为交易日期 |
| 25 | `get_stock_info` | symbol: str非空 | 返回Dict; 键: name,industry,list_date,delist_date,special_name |
| 26 | `get_margin_trading` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: margin_balance,margin_buy,margin_repay,short_balance,short_sell |
| 27 | `get_ah_premium` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: a_price,h_price,exchange_rate,premium_rate |
| 28 | `get_limit_list` | symbol: str非空; start_date/end_date: YYYY-MM-DD格式或None | 返回pd.DataFrame; index为DatetimeIndex; 列: limit_type,limit_count,open_times,limit_amount |

---

## 3. 通用检查规则

### 3.1 日期格式检查

| 规则 | 描述 |
|-----|------|
| 正则表达式 | `^\d{4}-\d{2}-\d{2}$` |
| 示例 | "2024-01-01" 合法; "2024-1-1" 非法 |

### 3.2 股票代码检查

| 规则 | 描述 |
|-----|------|
| 格式 | "XXXXXX.XSHE" 或 "XXXXXX.XSHG" 或 6位纯数字 |
| 验证 | 正则 `^\d{6}(\.XSH[EG])?$` |

### 3.3 枚举值检查

| 枚举类型 | 合法值 |
|---------|-------|
| AdjustType | "qfq", "hfq", "none" |
| MinuteFreq | "1min", "5min", "15min", "30min", "60min" |
| FinancialTable | "income", "balance", "cashflow" |
| ReportPeriod | "quarterly", "annual", "ttm" |
| IndustryLevel | "sw_l1", "sw_l2", "sw_l3" |

### 3.4 DataFrame 检查规则

| 检查项 | 规则 |
|-------|------|
| index 类型 | 必须为 pd.DatetimeIndex 或字符串类型的 symbol |
| 空值检查 | 核心列(必含列)不允许全为 NaN |
| dtype 检查 | 数值列必须为 float64/int64 |
| 行数检查 | count 指定时，行数应 <= count |

---

## 4. 异常定义

| 异常类型 | 触发条件 |
|---------|---------|
| `ParameterTypeError` | 参数类型不匹配 |
| `ParameterFormatError` | 参数格式不符合要求(如日期格式) |
| `ParameterRangeError` | 参数值超出合法范围 |
| `ReturnTypeError` | 返回类型不正确 |
| `ReturnStructureError` | 返回 DataFrame 结构不符合预期(缺少列、index类型错误等) |

---

## 5. 实现建议

### 5.1 检查器类结构

```
DataSourceValidator
├── validate_parameter(params: dict) -> ValidationResult
├── validate_return(df: pd.DataFrame, expected_schema: dict) -> ValidationResult
└── validate_date_format(date_str: str) -> bool
```

### 5.2 配置文件格式(JSON)

```json
{
  "interface_schemas": {
    "get_stock_daily": {
      "parameters": {
        "symbol": {"type": "str", "required": true},
        "start_date": {"type": "str", "format": "YYYY-MM-DD", "required": false},
        "end_date": {"type": "str", "format": "YYYY-MM-DD", "required": false},
        "count": {"type": "int", "min": 1, "required": false},
        "adjust": {"type": "Literal", "values": ["qfq", "hfq", "none"], "default": "qfq"}
      },
      "output": {
        "type": "DataFrame",
        "index": "DatetimeIndex",
        "required_columns": ["open", "high", "low", "close", "volume", "amount"],
        "optional_columns": ["turnover_rate"],
        "dtypes": {"open": "float64", "high": "float64", "low": "float64", "close": "float64", "volume": "float64", "amount": "float64"}
      }
    }
  }
}
```
