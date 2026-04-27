# get_dividend 接口验证文档

## 接口概述

`get_dividend` 用于获取单只股票的分红送转数据（派息、送股、转增）。

## 函数签名

```python
def get_dividend(
    self,
    symbol: str,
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

## 返回值

### 类型

`pd.DataFrame`

### Index

`DatetimeIndex` - 除权除息日 (ex_date)

### 必需列

| 列名 | 说明 | 数据类型 |
|------|------|----------|
| `cash_dividend` | 现金分红（每股派息） | float64 |
| `stock_dividend` | 股票股利（每股送股数） | float64 |
| `stock_split` | 转增股本（每股转增数） | float64 |
| `date` | 除权除息日 | DatetimeIndex |

**注意:** `date` 列作为 DataFrame 的索引，而非普通列。

## 业务规则

### 数据来源

- 使用 `stock_history_dividend_detail` 获取数据
- indicator 参数设为 `"分红"`

### 数据处理

1. **日期列标准化:** `除权除息日` -> `date`
2. **金额列标准化:** `派息` -> `cash_dividend`, `送股` -> `stock_dividend`, `转增` -> `stock_split`
3. **过滤:** 移除 `date` 为空的记录
4. **去重:** 同一日期有多条记录时，保留最后一条
5. **数值转换:** `cash_dividend`、`stock_dividend`、`stock_split` 转为数值类型

### 特殊情况

- 如果某次分红只有现金分红，没有送股或转增，则对应的 `stock_dividend` 或 `stock_split` 为 `NaN`
- 如果股票从未分红，返回空 DataFrame

## 异常处理

### 返回空 DataFrame 的情况

1. 股票代码无效
2. 股票已退市
3. API 返回 `None` 或空数据
4. 缺少日期列
5. 网络错误或数据源异常

### 错误日志

错误发生时记录到日志，包含:
- 股票代码
- 异常信息

## NaN/空值处理

### 原因

| 场景 | cash_dividend | stock_dividend | stock_split |
|------|---------------|----------------|-------------|
| 仅现金分红 | 有值 | NaN | NaN |
| 仅送股 | NaN | 有值 | NaN |
| 仅转增 | NaN | NaN | 有值 |
| 从未分红 | NaN | NaN | NaN |

### 检查方法

```python
# 检查空数据
if df.empty:
    print("No dividend data returned")

# 检查 NaN 情况
nan_info = check_dividend_nan_handling(df)
print(f"Columns with NaN: {nan_info['columns_with_nan']}")
print(f"Has any dividend: {nan_info['has_any_dividend']}")

# 检查某次分红是否只有现金分红
only_cash = df['stock_dividend'].isna() & df['stock_split'].isna()
print(f"Only cash dividend count: {only_cash.sum()}")
```

## 使用示例

```python
# 获取分红数据
df_dividend = data_source.get_dividend("000001.XSHE")

# 检查返回数据
if df_dividend.empty:
    print("Warning: No dividend data, stock may have never paid dividend or is delisted")
else:
    print(f"Got {len(df_dividend)} dividend records")
    print(df_dividend.tail())

    # 检查必需列
    required = ['cash_dividend', 'stock_dividend', 'stock_split']
    missing = [c for c in required if c not in df_dividend.columns]
    if missing:
        print(f"Error: missing columns: {missing}")

    # 分析分红历史
    cash_only = df_dividend[
        df_dividend['stock_dividend'].isna() & df_dividend['stock_split'].isna()
    ]
    print(f"Cash dividend only: {len(cash_only)} times")

    # 计算总分红
    total_cash = df_dividend['cash_dividend'].sum()
    print(f"Total cash dividend: {total_cash}")
```

## 验证清单

- [ ] symbol 为非空字符串
- [ ] symbol 格式正确（包含有效后缀或无后缀）
- [ ] 返回值为 `pd.DataFrame`
- [ ] DataFrame.index 为 `DatetimeIndex`
- [ ] 必需列都存在: cash_dividend, stock_dividend, stock_split
- [ ] date 列无 NaT 值
- [ ] 所有数值列为数值类型
- [ ] 处理空数据和 NaN 值
- [ ] 空数据时检查是否已退市或从未分红
