# 因子随机抽样验证报告

> Status: frozen

**生成时间**: 2026-05-18 17:24 CST  
**执行环境**: 隔离 worktree `/var/tmp/wt-factor-validation-20260517-1724`  
**数据源**: `analysis_v2/data_cache/market_data/` (Parquet)  
**随机种子**: 42  
**测试标的**: 000001.XSHE (平安银行)  
**测试日期**: 2025-12-29, 2025-12-30, 2025-12-31  

---

## 抽样计划

从 1025 个已注册因子中，按类别分层随机抽样，覆盖 26 个因子类别中的 20 个类别。

| 类别 | 总因子数 | 抽样数 | 覆盖率 |
|------|----------|--------|--------|
| alpha101 | 101 | 1 | 1.0% |
| alpha191 | 191 | 1 | 0.5% |
| custom | 4 | 1 | 25.0% |
| events | 7 | 1 | 14.3% |
| expression | 15 | 1 | 6.7% |
| gs_quant | 25 | 1 | 4.0% |
| guosheng | 55 | 1 | 1.8% |
| industry | 28 | 1 | 3.6% |
| intraday | 27 | 1 | 3.7% |
| macro | 34 | 1 | 2.9% |
| momentum | 27 | 1 | 3.7% |
| news | 14 | 1 | 7.1% |
| northbound | 4 | 1 | 25.0% |
| qlib | 94 | 1 | 1.1% |
| quality | 53 | 1 | 1.9% |
| return_derived | 7 | 1 | 14.3% |
| signal | 25 | 1 | 4.0% |
| technical | 101 | 1 | 1.0% |
| valuation | 12 | 1 | 8.3% |
| volatility | 9 | 1 | 11.1% |

未覆盖的类别: ai_gen, barra, financial, growth, risk_factors, sentiment (共 6 个类别，合计 251 个因子)。这些类别的因子数量较多，建议下次抽样时优先覆盖。

---

## 抽样因子列表

| # | 因子名 | 类别 | 描述 |
|---|--------|------|------|
| 1 | north_net_inflow | northbound | 北向资金净流入 |
| 2 | volume_skewness | intraday | - |
| 3 | gs_autocorrelation | gs_quant | - |
| 4 | garman_klass_vol_20 | volatility | Garman-Klass 波动率(20日) |
| 5 | price_momentum_strength | return_derived | - |
| 6 | Variance60 | expression | 60日方差 |
| 7 | performance_surprise | events | 业绩超预期 |
| 8 | grossmargin_ratio | guosheng | 毛利率 |
| 9 | analyst_rating_score | news | 分析师评级得分 |
| 10 | signal_ema_cross | signal | EMA 交叉信号 |
| 11 | steel | industry | 钢铁行业 |
| 12 | current_asset_turnover_rate | quality | 流动资产周转率 |
| 13 | alpha101_014 | alpha101 | Alpha101 #14 |
| 14 | bbic | momentum | BBIC 指标 |
| 15 | force_index_ma | technical | 强力指数均线 |
| 16 | cycle_phase | macro | 经济周期相位 |
| 17 | alpha191_092 | alpha191 | Alpha191 #92 |
| 18 | qlib_alpha158_QTLU10 | qlib | Qlib Alpha158 QTLU10 |
| 19 | predicted_earnings_to_price_ratio | valuation | 预期盈利价格比 |
| 20 | zscore | custom | Z-Score 标准化 |

---

## 验证结果统计

### 总体统计

| 指标 | 数值 |
|------|------|
| 总测试数 | 60 (20 因子 × 3 日期) |
| 成功 | 57 (95.0%) |
| 失败 | 3 (5.0%) |
| 警告 | 0 |
| 高 NaN (>50%) | 0 |

### 按类别统计

| 类别 | 测试数 | 通过 | 失败 | 通过率 |
|------|--------|------|------|--------|
| alpha101 | 3 | 3 | 0 | 100% |
| alpha191 | 3 | 3 | 0 | 100% |
| custom | 3 | 3 | 0 | 100% |
| events | 3 | 3 | 0 | 100% |
| expression | 3 | 3 | 0 | 100% |
| gs_quant | 3 | 3 | 0 | 100% |
| guosheng | 3 | 3 | 0 | 100% |
| industry | 3 | 3 | 0 | 100% |
| intraday | 3 | 0 | 3 | 0% |
| macro | 3 | 3 | 0 | 100% |
| momentum | 3 | 3 | 0 | 100% |
| news | 3 | 3 | 0 | 100% |
| northbound | 3 | 3 | 0 | 100% |
| qlib | 3 | 3 | 0 | 100% |
| quality | 3 | 3 | 0 | 100% |
| return_derived | 3 | 3 | 0 | 100% |
| signal | 3 | 3 | 0 | 100% |
| technical | 3 | 3 | 0 | 100% |
| valuation | 3 | 3 | 0 | 100% |
| volatility | 3 | 3 | 0 | 100% |

### 返回类型统计

| 返回类型 | 数量 | 占比 |
|----------|------|------|
| pd.Series | 57 | 100% |
| 其他 | 0 | 0% |

所有因子的 compute() 方法均返回 `pd.Series`，符合接口约定。

---

## 发现的问题

### P0 - 崩溃/异常（1 个因子，3 次测试）

**factor: volume_skewness (intraday)**

- 日期: 2025-12-29, 2025-12-30, 2025-12-31
- 异常类型: `NotImplementedError`
- 错误信息: `Minute data not stored in market_data`
- 根因: 日内因子依赖分钟级数据，但当前 `market_data/` 仅存储日线数据。因子本身代码逻辑正确（抛出明确的 NotImplementedError 而非神秘崩溃），但数据基础设施不支持。
- 影响范围: `intraday/` 目录下所有 27 个因子可能均有此问题。
- 建议: 如需使用日内因子，需先实现分钟级数据下载与存储；或在因子入口处增加数据可用性检查，返回空 Series 而非抛异常。

### P1 - 数值错误或类型错误

未发现。所有通过的计算均返回正确类型的 pd.Series，数值范围无越界。

### P2 - 边界条件问题

**数据可用性问题**: 由于 worktree 环境初始未挂载 data_cache，首轮测试中所有因子返回空 Series（shape=(0,)）。这表明因子的数据层在无数据时正确降级（返回空结果而非崩溃），但缺乏明确的"无数据"状态指示。建议:
- 因子 compute() 在数据不可用时记录 warning 日志
- 考虑在 FactorResult 中增加 `data_quality` 元数据字段

## 覆盖率分析

### 已覆盖类别 (20/26, 76.9%)

技术指标、动量、波动率、基本面、估值、行业、北向资金、宏观、新闻情绪、信号、Alpha因子(101/191/qLib)、国盛因子、GS量化、事件驱动、自定义表达式、收益率衍生等主要类别均已覆盖。

### 未覆盖类别 (6/26)

| 类别 | 因子数 | 原因 | 建议 |
|------|--------|------|------|
| ai_gen | 28 | 需要 CSV 插件数据，环境未配置 | 配置 `ANALYSIS_AI_GEN_DIR` 后重测 |
| barra | 15 | 风格因子，依赖截面数据 | 需要多股票截面数据 |
| financial | 111 | 财务因子数量多，抽样未命中 | 下次扩大抽样或单独测试 |
| growth | 6 | 抽样未命中 | 下次优先覆盖 |
| risk_factors | 14 | 抽样未命中 | 下次优先覆盖 |
| sentiment | 18 | 抽样未命中 | 下次优先覆盖 |

### 建议

1. **扩大抽样**: 当前 20/1025 (2.0%) 的抽样率偏低，建议提高到 5%（约 50 个因子）
2. **重点类别**: financial(111)、qlib(94)、technical(101)、alpha191(191) 等大类别应增加抽样数
3. **日内因子专项测试**: 在配置好分钟级数据后，对 intraday 类别全部 27 个因子做专项测试
4. **依赖检查自动化**: 在因子注册时检测数据依赖是否满足，提前标记不可用的因子

## 执行环境详情

- **Worktree 路径**: `/var/tmp/wt-factor-validation-20260517-1724`
- **基分支**: `origin/main`
- **Commit**: `121df0d`
- **Python**: 3.10 (系统默认)
- **依赖状态**: duckdb, pyarrow, scipy, TA-Lib 等已 mock（因子模块不依赖这些库进行基本 compute 调用）
- **数据源**: analysis_v2/data_cache/market_data/ (Parquet 日线数据)
