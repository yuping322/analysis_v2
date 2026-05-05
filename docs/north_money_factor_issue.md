# 北向资金因子数据问题说明

## 概述

北向资金因子（north_net_inflow, north_flow_ratio, north_momentum, north_stock_flow）依赖的外部数据源已停更，导致这些因子在2024年8月16日之后无法获取有效数据。

## 问题详情

### 受影响的因子

| 因子名称 | 类名 | 数据依赖 |
|---------|------|---------|
| north_net_inflow | NorthNetInflowFactor | get_north_money_holdings |
| north_flow_ratio | NorthFlowRatioFactor | get_north_money_holdings |
| north_momentum | NorthMomentumFactor | get_north_money_holdings |
| north_stock_flow | NorthStockFlowFactor | get_north_money_holdings |

### 根因

东方财富（East Money）的 `stock_hsgt_individual_em` API 自2024年8月16日起停止更新数据。这是外部数据源限制，非代码问题。

### 已检查的替代方案

| 数据源 | 状态 | 说明 |
|--------|------|------|
| akshare `stock_hsgt_stock_statistics_em` | 停更至2024-08-16 | 同样停更 |
| akshare `stock_hsgt_hold_stock_em` | 停更至2024-08-16 | 同样停更 |
| akshare `stock_hsgt_fund_flow_summary_em` | 仅今日数据 | 非历史序列 |
| jk2bt `get_north_money_flow/holdings` | 数据结构不完整 | 内部引用未定义变量 |

## 当前处理

已在 `factors/northbound.py` 中添加数据新鲜度检查：

1. 新增 `_check_data_freshness()` 函数
2. 当检测到数据停更时发出 `UserWarning` 警告
3. 在所有4个因子计算中加入数据新鲜度检查

## 建议的替代方案

如需最新北向资金数据，可考虑以下方案：

### 1. Tushare Pro（推荐）

Tushare Pro 提供北向资金持股和资金流向数据：
- 注册地址：https://tushare.pro
- 需要注册并获取 token
- 相关接口：`north_hold`（北向持股）、`moneyflow_hsgt`（沪深港通资金流向）

### 2. 商业数据源

- **东方财富 Choice**：机构版数据订阅
- **Wind万得**：专业金融数据终端
- **同花顺iFinD**：机构投研数据

### 3. 自建数据管道

直接从以下交易所爬取数据：
- 港交所（HKEX）
- 深交所（SZSE）
- 上交所（SSE）

## 相关文件

- 因子实现：`analysis_v2/factors/northbound.py`
- AKShare适配器：`analysis_v2/data/akshare_adapter.py`
- jk2bt适配器：`analysis_v2/data/jk2bt_data_adapter.py`
- 数据获取入口：`analysis_v2/data/fetcher.py`

## 更新记录

- 2026-04-26：添加数据新鲜度检查和警告机制
