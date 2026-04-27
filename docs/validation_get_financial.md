# get_financial 接口验证文档

## 接口概述

`get_financial` 用于获取单只股票的财务报表数据（利润表、资产负债表、现金流量表）。

## 函数签名

```python
def get_financial(
    self,
    symbol: str,
    table: FinancialTable,
    period: ReportPeriod = "quarterly",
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

### table

| 规则 | 说明 |
|------|------|
| 类型 | `Literal["income", "balance", "cashflow"]` |
| 默认值 | 无 (必填) |

**有效值:**
- `income` - 利润表
- `balance` - 资产负债表
- `cashflow` - 现金流量表

### period

| 规则 | 说明 |
|------|------|
| 类型 | `Literal["quarterly", "annual", "ttm"]` |
| 默认值 | `"quarterly"` |

**有效值:**
- `quarterly` - 单季度数据
- `annual` - 年度数据 (仅保留12月31日的报告期)
- `ttm` - 滚动12个月 (最近4个季度)

## 返回值

### 类型

`pd.DataFrame`

### Index

`DatetimeIndex` - 报告日期

### 列名 (按 table 类型)

**income (利润表):**
| 英文别名 | 中文列名 | 说明 |
|---------|---------|------|
| `net_profit` | 净利润 | |
| `net_profit_parent` | 归母净利润 | 归属于母公司股东的净利润 |
| `total_revenue` | 营业总收入 | |
| `operating_revenue` | 营业收入 | |
| `total_profit` | 利润总额 | |
| `operating_profit` | 营业利润 | |
| `operating_cost` | 营业成本 | |
| `sale_expense` | 销售费用 | |
| `admin_expense` | 管理费用 | |
| `financial_expense` | 财务费用 | |
| `asset_impairment_loss` | 资产减值损失 | |
| `income_tax_expense` | 所得税费用 | |
| `interest_expense` | 利息支出 | |
| `eps` | 每股收益 | |
| `adjusted_net_profit` | 扣除非经常性损益后的净利润 | |

**balance (资产负债表):**
| 英文别名 | 中文列名 | 说明 |
|---------|---------|------|
| `total_assets` | 资产总计 | |
| `total_liabilities` | 负债合计 | |
| `total_equity` | 股东权益合计 | |
| `equity_parent` | 归母股东权益 | 归属于母公司股东权益合计 |
| `current_assets` | 流动资产合计 | |
| `current_liabilities` | 流动负债合计 | |
| `inventory` | 存货 | |
| `accounts_receivable` | 应收账款 | |
| `accounts_payable` | 应付账款 | |
| `notes_receivable` | 应收票据 | |
| `notes_payable` | 应付票据 | |
| `advance_receipts` | 预收账款 | |
| `contract_liability` | 合同负债 | |
| `non_current_liabilities` | 非流动负债合计 | |
| `non_current_assets` | 非流动资产合计 | |
| `prepayments` | 预付账款 | |
| `long_term_debt` | 长期借款 | |
| `bonds_payable` | 应付债券 | |
| `cash_equivalents` | 货币资金 | |
| `fixed_assets` | 固定资产 | |
| `total_shares` | 总股本 | |

**cashflow (现金流量表):**
| 英文别名 | 中文列名 | 说明 |
|---------|---------|------|
| `net_operate_cash_flow` | 经营活动产生的现金流量净额 | |
| `goods_service_cash` | 销售商品、提供劳务收到的现金 | |

## 业务规则

### period=annual 时

- 仅保留报告期为 12 月的数据
- 过滤掉其他月份的数据

### period=ttm 时

- 返回最近 4 个季度的数据
- 数据按日期降序排列

### 数值类型转换

- 排除列 `数据源`、`是否审计`、`公告日期`、`币种`、`类型`、`更新日期` 不做转换
- 其他列尝试转换为数值类型，转换失败时设为 `NaN`

## 异常处理

### 返回空 DataFrame 的情况

1. `table` 参数无效
2. API 返回 `None` 或空数据
3. 过滤后无数据
4. 网络错误或数据源异常

### 错误日志

错误发生时记录到日志，包含:
- 股票代码
- 报表类型
- 异常信息

## NaN/空值处理

- 返回的 DataFrame 可能包含 `NaN` 值
- 使用前应检查: `df.empty` 或 `df.isna().all().all()`
- 对于空数据，建议检查股票是否已退市或代码是否正确

## 使用示例

```python
# 获取利润表季度数据
df_income = data_source.get_financial("000001.XSHE", table="income", period="quarterly")

# 获取资产负债表年度数据
df_balance = data_source.get_financial("600000.XSHG", table="balance", period="annual")

# 获取现金流量表 TTM 数据
df_cashflow = data_source.get_financial("000001.XSHE", table="cashflow", period="ttm")

# 检查返回数据
if df_income.empty:
    print("Warning: No data returned, symbol may be delisted")
else:
    print(f"Got {len(df_income)} records")
    print(df_income.head())
```

## 验证清单

- [ ] symbol 为非空字符串
- [ ] symbol 格式正确（包含有效后缀或无后缀）
- [ ] table 为 `income`、`balance` 或 `cashflow` 之一
- [ ] period 为 `quarterly`、`annual` 或 `ttm` 之一
- [ ] 返回值为 `pd.DataFrame`
- [ ] DataFrame.index 为 `DatetimeIndex`
- [ ] period=annual 时，索引月份均为 12
- [ ] 空数据时检查是否已退市
