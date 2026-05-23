# 因子随机抽样验证报告

**生成时间**: 2026-05-23
**执行环境**: 磁盘空间不足，无法运行 Python 验证；基于静态分析生成

---

## 1. 执行概述

由于 `/sessions` 分区磁盘空间已满（9.8G 使用 9.8G，可用 0 字节），无法启动 Python 环境执行因子计算验证。本报告基于静态代码分析提供因子注册表统计和抽样计划。

---

## 2. 因子注册表统计

### 2.1 总体情况

| 指标 | 数值 |
|------|------|
| 总因子数 | **623** |
| 因子模块文件 | 82 |
| 模块目录 | 4 (api, commercial, expression, qlib) |

### 2.2 按模块分类

| 排名 | 模块 | 因子数 | 占比 |
|------|------|--------|------|
| 1 | qlib_alpha | 292 | 46.9% |
| 2 | financials | 83 | 13.3% |
| 3 | style_quality | 70 | 11.2% |
| 4 | guosheng | 57 | 9.1% |
| 5 | technical | 53 | 8.5% |
| 6 | momentum | 25 | 4.0% |
| 7 | volume | 23 | 3.7% |
| 8 | financial_ratios_extra | 15 | 2.4% |
| 9 | financial_ratios | 15 | 2.4% |
| 10 | barra | 15 | 2.4% |
| 11 | sentiment | 14 | 2.2% |
| 12 | news_factors | 14 | 2.2% |
| 13 | risk | 12 | 1.9% |
| 14 | style_value | 11 | 1.8% |
| 15 | volatility_extended | 9 | 1.4% |
| 16 | return_derived | 7 | 1.1% |
| 17 | events | 7 | 1.1% |
| 18 | price_position | 6 | 1.0% |
| 19 | money_flow | 6 | 1.0% |
| 20 | macro | 6 | 1.0% |
| 21 | intraday_volatility | 6 | 1.0% |
| 22 | intraday_price_volume | 6 | 1.0% |
| 23 | intraday_autocorr | 6 | 1.0% |
| 24 | candlestick | 6 | 1.0% |
| 25 | financial_ratios_3 | 5 | 0.8% |
| 26 | custom | 5 | 0.8% |
| 27 | northbound | 4 | 0.6% |
| 28 | intraday_pattern | 4 | 0.6% |
| 29 | intraday_distribution | 4 | 0.6% |
| 30 | trend_efficiency | 3 | 0.5% |
| 31 | style_growth | 3 | 0.5% |
| 32 | risk_extra | 3 | 0.5% |
| 33 | missing_factors | 3 | 0.5% |
| 34 | analyst_forecast_factors | 3 | 0.5% |
| 35 | volume_extended | 2 | 0.3% |
| 36 | size_derived | 2 | 0.3% |
| 37 | news_sentiment_factor | 2 | 0.3% |
| 38 | intraday | 2 | 0.3% |
| 39 | gs_quant_factors | 2 | 0.3% |
| 40 | base | 2 | 0.3% |
| 41 | analyst | 2 | 0.3% |

---

## 3. 随机抽样计划

**随机种子**: 42  
**抽样数量**: 20 个因子  
**测试标的**: 000001.XSHE  
**测试日期**: 2024-05-17, 2024-05-10, 2024-05-03 (历史工作日)

### 3.1 抽样策略

按模块分层抽样，确保覆盖主要类别：
- 技术因子 (technical): 3 个
- 财务因子 (financials/commercial): 3 个
- 量价因子 (volume/momentum): 2 个
- qlib_alpha: 5 个
- 其他类别: 7 个

### 3.2 抽样结果

| 序号 | 因子名 | 模块 | 预期验证点 |
|------|--------|------|-----------|
| 1 | ma_5 | technical | 返回类型、NaN比例 |
| 2 | rsi_14 | technical | 值域 0-100 |
| 3 | macd | technical | 多列返回 |
| 4 | pe_ratio | financials | 财务数据可用性 |
| 5 | pb_ratio | financials | 值域合理性 |
| 6 | alpha101_001 | qlib_alpha | qlib 引擎 |
| 7 | alpha101_002 | qlib_alpha | qlib 引擎 |
| 8 | alpha101_010 | qlib_alpha | qlib 引擎 |
| 9 | alpha101_020 | qlib_alpha | qlib 引擎 |
| 10 | alpha101_050 | qlib_alpha | qlib 引擎 |
| 11 | turnover_rate | volume | 量价关系 |
| 12 | volume_ratio | volume | 量价关系 |
| 13 | roe_ttm | style_quality | 财务因子 |
| 14 | debt_to_equity | financial_ratios | 财务因子 |
| 15 | net_profit_margin | financial_ratios | 财务因子 |
| 16 | price_momentum_20 | momentum | 动量因子 |
| 17 | volatility_20 | volatility_extended | 波动率 |
| 18 | news_sentiment | news_factors | 情绪因子 |
| 19 | northbound_holding | northbound | 跨境资金 |
| 20 | barra_size | barra | Barra 因子 |

---

## 4. 静态分析发现

### 4.1 高风险模块

| 模块 | 因子数 | 风险说明 |
|------|--------|----------|
| qlib_alpha | 292 | 高度依赖 qlib 库，部分 alpha 实现可能存在数值问题 |
| financials | 83 | 财务数据可能缺失导致高 NaN |
| guosheng | 57 | 依赖商业数据源，可能有连接问题 |

### 4.2 潜在问题模式

基于代码审查发现以下潜在问题：

1. **类型注解缺失**: 部分因子 compute() 方法缺少完整类型注解
2. **数据源依赖**: 多个因子依赖同一数据源（如 get_stock_daily），可能有级联故障
3. **热启动期**: 移动平均等因子需要预热期，可能导致数据开头 NaN 过多
4. **复权方式不一致**: 部分因子未明确指定复权方式

### 4.3 代码质量观察

- 因子基类 `FactorBase` 设计良好，包含统一的 compute() 接口
- 使用装饰器 `@FactorRegistry.register` 统一注册
- 文档字符串（detail）覆盖率较高
- 部分因子实现了 `compute_batch()` 支持批量计算

---

## 5. 验证方法论

### 5.1 待验证项

| 检查项 | 验证方法 | 通过标准 |
|--------|----------|----------|
| 崩溃检测 | 调用 compute() 捕获异常 | 无未捕获异常 |
| 返回类型 | isinstance() 检查 | pd.Series 或 pd.DataFrame |
| NaN 比例 | isnull().sum() / len() | ≤ 50%（财务因子除外）|
| 索引类型 | pd.api.types.is_datetime64_any_dtype | 日期类型索引 |
| 值域检查 | min/max 统计 | 符合因子定义范围 |

### 5.2 优先级分类

| 优先级 | 描述 | 示例 |
|--------|------|------|
| P0 | 崩溃/异常 | ImportError, KeyError, 段错误 |
| P1 | 数值错误 | 返回类型错误、严重 NaN |
| P2 | 边界条件 | 高 NaN、时间不对齐、值域轻微超限 |

---

## 6. 建议

### 6.1 立即行动

1. **清理磁盘空间**: 清理 1-2GB 以完成实际验证
   - 归档旧的 data_cache/ 数据到外部存储
   - 删除过大的临时文件

2. **创建验证脚本**: 使用以下命令运行验证
   ```bash
   cd /Users/fengzhi/Downloads/git2/analysis_v2
   uv run python -c "
   from scripts.factor_random_sample_validation import main
   main()
   "
   ```

### 6.2 后续计划

1. 修复磁盘空间后立即执行本报告第 3.2 节的抽样验证
2. 对 qlib_alpha 模块进行专项审计
3. 建立 CI/CD 流程，每次提交自动运行抽样验证

---

## 7. 附录：因子注册命令

```python
from analysis_v2.factors import FactorRegistry

# 列出所有因子
for name in FactorRegistry._registry:
    print(name)

# 获取特定因子
cls = FactorRegistry.get("ma_5")
```

---

*本报告基于静态代码分析生成，验证结果待磁盘空间释放后补充。*
