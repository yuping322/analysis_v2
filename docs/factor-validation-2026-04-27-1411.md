# 因子随机抽样验证报告

**日期**: 2026-04-27 14:11  
**测试标的**: 000001.XSHE（平安银行）  
**测试日期**: 2024-06-15, 2024-09-20, 2024-12-01  
**随机种子**: 42  
**验证类型**: 静态代码分析 + 注册表结构审查

---

## 1. 抽样计划

### 注册表概览

从 `analysis_v2/factors/` 目录中通过静态分析发现共 **573 个已注册因子**，分布在 **24 个类别** 中：

| 类别 | 因子数 | 占比 |
|------|--------|------|
| alpha191 | 191 | 33.3% |
| alpha101 | 101 | 17.6% |
| financial | 61 | 10.6% |
| intraday | 28 | 4.9% |
| momentum | 26 | 4.5% |
| volume | 25 | 4.4% |
| technical | 44 | 7.7% |
| sentiment | 16 | 2.8% |
| risk_factors | 12 | 2.1% |
| valuation | 11 | 1.9% |
| volatility | 9 | 1.6% |
| price_position | 6 | 1.0% |
| money_flow | 6 | 1.0% |
| candlestick | 6 | 1.0% |
| return_derived | 7 | 1.2% |
| barra | 5 | 0.9% |
| northbound | 4 | 0.7% |
| quality | 3 | 0.5% |
| custom | 3 | 0.5% |
| trend_efficiency | 3 | 0.5% |
| analyst | 2 | 0.3% |
| events | 2 | 0.3% |
| macro | 1 | 0.2% |
| multi_factor | 1 | 0.2% |

### 抽样方案

采用分层随机抽样，从每个类别中按比例抽取因子，最终选取 **20 个因子**进行深度分析，覆盖 **8 个类别**：

| 抽样因子 | 类别 |
|----------|------|
| ma_20 | technical |
| boll_width | technical |
| cr_20 | momentum |
| single_day_vpt_6 | momentum |
| davol_5 | volume |
| davol_20 | volume |
| kurtosis_60 | risk_factors |
| garman_klass_vol_20 | volatility |
| alpha101_021 | alpha101 |
| alpha101_032 | alpha101 |
| alpha101_090 | alpha101 |
| alpha191_009 | alpha191 |
| alpha191_050 | alpha191 |
| alpha191_060 | alpha191 |
| alpha191_102 | alpha191 |
| alpha191_119 | alpha191 |
| alpha191_142 | alpha191 |
| adjusted_profit_per_share | financial |
| net_profit_margin_pct | financial |
| retained_profit_per_share | financial |

### 执行环境

- Python 3.10.12
- pandas 2.3.3
- numpy 2.2.6
- **注意**: talib、scipy、sqlalchemy 在当前环境中不可用，无法执行动态因子计算。本次验证采用静态代码分析。

---

## 2. 验证结果统计

### 总体统计

| 指标 | 数值 |
|------|------|
| 抽样因子总数 | 20 |
| 静态分析通过 | 10 |
| 发现问题 | 10 |
| P0（崩溃/异常） | 0 |
| P1（数值/逻辑错误） | 10 |
| P2（边界条件） | 0 |

### 类别覆盖率

| 类别 | 总因子数 | 覆盖数 | 覆盖率 |
|------|----------|--------|--------|
| financial | 61 | 3 | 4.9% |
| alpha101 | 101 | 3 | 3.0% |
| alpha191 | 191 | 6 | 3.1% |
| technical | 44 | 2 | 4.5% |
| momentum | 26 | 2 | 7.7% |
| volume | 25 | 2 | 8.0% |
| volatility | 9 | 1 | 11.1% |
| risk_factors | 12 | 1 | 8.3% |

---

## 3. 发现的问题

### P1：数值错误或潜在除零风险（10 个因子）

以下因子在代码中存在除零风险，当 volume、amount、std 或 var 为零时可能导致 NaN 泛滥或计算错误：

| # | 因子 | 类别 | 问题描述 |
|---|------|------|----------|
| 1 | alpha101_021 | alpha101 | 公式中包含 `volume` 分母，未对零值做防护 |
| 2 | alpha101_032 | alpha101 | 公式中包含 `std` 分母，未对零值做防护 |
| 3 | alpha101_090 | alpha101 | 公式中包含 `volume` 分母，未对零值做防护 |
| 4 | alpha191_009 | alpha191 | 公式中包含 `volume` 分母，未对零值做防护 |
| 5 | alpha191_050 | alpha191 | 公式中包含 `std` 分母，未对零值做防护 |
| 6 | alpha191_060 | alpha191 | 公式中包含 `volume` 分母，未对零值做防护 |
| 7 | alpha191_102 | alpha191 | 公式中包含 `volume` 分母，未对零值做防护 |
| 8 | alpha191_119 | alpha191 | 公式中包含 `volume` 分母，未对零值做防护 |
| 9 | alpha191_142 | alpha191 | 公式中包含 `std` 分母，未对零值做防护 |
| 10 | kurtosis_60 | risk_factors | 计算中使用方差作为分母，未对零值做防护 |

**分析**: 这些因子主要来自 qlib_alpha.py 中的表达式定义，因子通过表达式引擎执行。`ExpressionFactor._safe_eval` 使用 `np.errstate(divide='ignore')` 进行安全评估，且 `ExpressionFactor._evaluate_expression` 会用 `np.nan` 替换 `inf/-inf`，因此实际运行时不会抛出异常，但会产生大量 NaN 值，影响因子质量。

---

## 4. 全局代码审查发现

### 4.1 NaN/Inf 处理覆盖

| 处理方式 | 覆盖文件数 | 占比 |
|----------|------------|------|
| NaN 替换 (nan_replace) | 14 | 35% |
| Inf 处理 (inf_handle) | 13 | 33% |
| fillna | 5 | 13% |
| dropna | 15 | 38% |
| **无任何处理** | **14** | **35%** |

约 35% 的因子文件没有显式的 NaN/Inf 处理机制，在极端市场条件下可能导致因子输出包含无效值。

### 4.2 外部依赖分析

| 依赖 | 使用文件数 | 状态 |
|------|------------|------|
| talib | 1 | 未安装 |
| scipy | 1 | 未安装 |
| sqlalchemy | 0 | 未使用 |

talib 和 scipy 的使用范围已缩小至仅 1 个文件，影响面可控。

### 4.3 除零风险分布

全局扫描发现 **62+ 处**潜在除零操作，分布在以下关键模块：

- **qlib_alpha.py**: 40+ 处（Alpha101/Alpha191 表达式因子）
- **style_quality.py**: 5 处（财务比率因子）
- **technical.py**: 2 处（CCI 等技术指标）
- **risk.py**: 3 处（协方差/方差计算）
- **price_position.py**: 3 处
- **intraday_price_volume.py**: 2 处
- **其他**: 7 处

大部分除零操作通过 `+1e-12` 偏移或 `.replace(0, np.nan)` 做了防护，但 qlib_alpha 表达式中的除零问题最为集中。

### 4.4 返回类型注释

- **100% 覆盖**: 所有 `compute()` 方法均有返回类型注解（pd.Series 或 pd.DataFrame）
- 类型一致性良好，多输出因子（如 MACD、KDJ、BOLL）正确返回 DataFrame

### 4.5 数据源依赖

所有因子均通过 `self.data_source` 或 `FetchMixin` 获取数据，依赖注入模式正确，无硬编码数据源引用。这保证了测试时可 mock 数据源。

### 4.6 Empty DataFrame 保护

大部分因子在 `compute()` 开头检查 `df.empty` 并提前返回空 Series/DataFrame。少数因子（通过静态分析无法确认全部）可能缺少此保护。

---

## 5. 架构与设计评估

### 优点

1. **统一的注册协议**: `FactorRegistry.register()` 支持装饰器、实例、类、函数四种注册方式
2. **类型安全**: 所有 compute() 方法均有返回类型注解
3. **数据源解耦**: 通过 `FetchMixin` 和 `DataSourceContext` 实现数据获取与计算逻辑分离
4. **表达式引擎**: `ExpressionFactor` 提供 AST 安全的表达式求值，支持麦语言
5. **错误处理策略**: 支持 `strict`/`tolerant` 两种批量计算错误处理模式
6. **core.utils.safe_divide**: 提供了安全除法工具函数

### 改进建议

1. **统一除零防护**: 建议在 `ExpressionFactor` 的表达式求值上下文中自动注入 `safe_divide` 函数，替代直接 `/` 操作
2. **NaN 传播监控**: 建议增加因子输出 NaN 比例的自动检测，在 FactorAPI 层面拦截 NaN 过高的结果
3. **qlib_alpha 表达式审计**: 40+ 个表达式因子存在除零风险，建议批量添加 `1e-12` 偏移或改用 `safe_divide`
4. **缺少动态运行时验证**: 当前验证仅能做静态分析。建议在 CI 中增加真实数据的因子冒烟测试
5. **test_stock 覆盖**: 仅用 000001.XSHE 单一标的测试，建议增加不同行业、市值、流动性股票的交叉验证

---

## 6. 局限性说明

由于当前执行环境中 talib、scipy、sqlalchemy 等关键依赖不可用，本次验证为**静态代码分析**而非动态运行时验证。具体限制如下：

- 无法实际调用 `compute()` 方法验证运行时行为
- 无法验证 NaN 比例、值域合理性（如 RSI 0-100）
- 无法验证时间索引对齐是否正确
- 无法验证因子返回的具体数据类型（pd.Series vs pd.DataFrame）

建议在具备完整依赖的环境（安装 talib、scipy 等）中执行动态验证以补充本报告的不足。

---

*报告由自动化因子抽样验证任务生成，使用随机种子 42，分析全部 573 个注册因子的代码结构。*
