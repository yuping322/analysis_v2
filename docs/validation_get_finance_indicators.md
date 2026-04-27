# get_finance_indicators 接口验证文档

## 接口概述

`get_finance_indicators` 用于获取单只股票的财务指标数据（ROE、ROA、毛利率等）。

## 函数签名

```python
def get_finance_indicators(
    self,
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
```

## 参数验证

### symbol

| 规则 | 说明 |
|------|------|
| 类型 | `str` |
| 非空 | 是 |
| 格式 | 股票代码，如 `000001.XSHE` 或 `600000.XSHG` |
| 后缀可选 | `.XSHG` (上证) / `.XSHE` (深证) |

**验证逻辑:**
- 必须是非空字符串
- 只能包含字母、数字、`.`、`_`
- 如果包含 `.`，后缀必须是 `XSHG`、`XSHE`、`XBR`、`XBD` 之一

### start_date

| 规则 | 说明 |
|------|------|
| 类型 | `Optional[str]` |
| 格式 | `YYYY-MM-DD` |
| 默认值 | `None` |

### end_date

| 规则 | 说明 |
|------|------|
| 类型 | `Optional[str]` |
| 格式 | `YYYY-MM-DD` |
| 默认值 | `None` |

**日期范围验证:**
- 如果同时提供 `start_date` 和 `end_date`，则 `start_date <= end_date`

## 返回值

### 类型

`pd.DataFrame`

### Index

`DatetimeIndex` - 报告日期

### 必需列

| 列名 | 说明 | 典型范围 |
|------|------|----------|
| `roe` | 净资产收益率 (Return on Equity) | -50% ~ 50% |
| `roa` | 总资产收益率 (Return on Assets) | -20% ~ 20% |
| `gross_profit_margin` | 毛利率 (Gross Profit Margin) | 0% ~ 100% |
| `net_profit_margin` | 净利率 (Net Profit Margin) | -50% ~ 50% |
| `debt_to_asset` | 资产负债率 (Debt to Asset Ratio) | 0% ~ 100% |
| `current_ratio` | 流动比率 (Current Ratio) | 0 ~ 10+ |
| `quick_ratio` | 速动比率 (Quick Ratio) | 0 ~ 10+ |
| `asset_turnover` | 总资产周转率 (Asset Turnover) | 0 ~ 5+ |
| `inventory_turnover` | 存货周转率 (Inventory Turnover) | 0 ~ 50+ |
| `receivables_turnover` | 应收账款周转率 (Receivables Turnover) | 0 ~ 50+ |

**注意:** 返回的 DataFrame 可能包含额外的列，验证时应检查必需列是否存在。

## 业务规则

### 数据来源

- 使用 `stock_financial_analysis_indicator` 获取数据
- 默认起始年份为 2015 年

### 数据过滤

- 可根据 `start_date` 和 `end_date` 过滤数据
- 如果未指定 `start_date`，从 2015 年开始获取

### 数值类型

- 所有指标列应为数值类型 (`float64` 或 `int64`)
- 非数值数据应转换为 `NaN`

## 异常处理

### 返回空 DataFrame 的情况

1. 股票代码无效或已退市
2. API 返回 `None` 或空数据
3. 网络错误或数据源异常

### 错误日志

错误发生时记录到日志，包含:
- 股票代码
- 异常信息

## NaN/空值处理

### 检查方法

```python
# 检查空数据
if df.empty:
    print("No data returned")

# 检查每列的 NaN 比例
nan_info = check_nan_handling(df)
print(f"Columns with NaN: {nan_info['columns_with_nan']}")

# 检查某列是否全部为 NaN
if 'roe' in df.columns and df['roe'].isna().all():
    print("ROE data not available")
```

### 常见 NaN 原因

| 列名 | 可能的 NaN 原因 |
|------|----------------|
| `inventory_turnover` | 零售业公司可能缺少存货数据 |
| `receivables_turnover` | 某些公司可能没有应收账款 |
| `quick_ratio` | 缺少速动资产数据 |

## 使用示例

```python
# 获取财务指标数据
df_indicators = data_source.get_finance_indicators(
    "000001.XSHE",
    start_date="2020-01-01",
    end_date="2023-12-31"
)

# 检查返回数据
if df_indicators.empty:
    print("Warning: No data returned, symbol may be delisted")
else:
    print(f"Got {len(df_indicators)} records")
    print(f"Columns: {list(df_indicators.columns)}")

    # 检查必需列
    required = ['roe', 'roa', 'gross_profit_margin', 'net_profit_margin',
                'debt_to_asset', 'current_ratio', 'quick_ratio',
                'asset_turnover', 'inventory_turnover', 'receivables_turnover']
    missing = [c for c in required if c not in df_indicators.columns]
    if missing:
        print(f"Warning: missing columns: {missing}")

    # 检查 NaN 情况
    nan_info = check_nan_handling(df_indicators)
    if nan_info['columns_with_nan']:
        print(f"Warning: columns with NaN: {nan_info['columns_with_nan']}")
```

## 验证清单

- [ ] symbol 为非空字符串
- [ ] symbol 格式正确（包含有效后缀或无后缀）
- [ ] start_date 和 end_date 格式正确 (YYYY-MM-DD)
- [ ] start_date <= end_date (如果两者都提供)
- [ ] 返回值为 `pd.DataFrame`
- [ ] DataFrame.index 为 `DatetimeIndex`
- [ ] 必需列都存在: roe, roa, gross_profit_margin, net_profit_margin, debt_to_asset, current_ratio, quick_ratio, asset_turnover, inventory_turnover, receivables_turnover
- [ ] 所有指标列为数值类型
- [ ] 处理空数据和 NaN 值
- [ ] 空数据时检查是否已退市
