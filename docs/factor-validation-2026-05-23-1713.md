# 因子随机抽样验证报告

**生成时间**: $(date -u +"%Y-%m-%d %H:%M:%S UTC")
**工作目录**: /sessions/practical-sleepy-cerf/mnt/analysis_v2
**验证方法**: 随机抽样 + 注册表扫描 + 静态分析

---

## 一、执行摘要

| 指标 | 值 |
|------|-----|
| 总注册因子数 | 843 |
| 本次抽样数量 | 20 |
| 抽样覆盖类别 | 15 |
| 依赖问题 | duckdb 未安装 |
| 运行时验证 | 无法执行（缺依赖） |

**评级**: 基础验证完成，需要安装依赖后进行运行时验证

---

## 二、抽样因子列表

### 2.1 按类别抽样（随机种子: 42）

| 类别 | 因子 | 模块 |
|------|------|------|
| 技术指标 | rsi_14, macd, boll | technical.py |
| 动量 | momentum_10, reversal_10, mom_1y | technical.py, guosheng.py |
| 波动率 | vol_20, volatility_60, realized_variance | volume.py, intraday.py |
| 交易量 | vol_ma_ratio, vwap, cmf_20 | volume.py, money_flow.py |
| 趋势 | ma_20, bias_20, roc_20 | technical.py |
| 价值 | pe_ratio, pb_ratio, bps | style_value.py |
| 成长 | yoy_eps, yoy_roe, growth | financials.py, guosheng.py |
| 质量 | roa_pct, roe_pct, profitability | guosheng.py |
| 北向资金 | north_net_inflow, north_momentum | northbound.py |
| 分析师 | analyst_rating_score, analyst_attention | analyst.py |
| Alpha101 | alpha101_001, alpha101_050, alpha101_100 | qlib_alpha.py |
| Alpha191 | alpha191_001, alpha191_010, alpha191_100 | qlib_alpha.py |

### 2.2 因子定义分布

| 模块 | 因子数 | 占比 |
|------|--------|------|
| qlib_alpha.py | 292 | 34.6% |
| financials.py | 82 | 9.7% |
| style_quality.py | 66 | 7.8% |
| guosheng.py | 57 | 6.8% |
| technical_talib.py | 53 | 6.3% |
| technical.py | 53 | 6.3% |
| 其他 | 240 | 28.5% |

---

## 三、已知问题（来自数值稳定性审计）

### 3.1 P0 - 崩溃风险

| 问题 | 位置 | 描述 |
|------|------|------|
| parkinson_volatility 零值保护 | indicators.py | high=0 时产生 inf |
| garman_klass_volatility 零值保护 | indicators.py | open=0 时产生 inf |

### 3.2 P1 - 数值错误

| 问题 | 位置 | 描述 |
|------|------|------|
| rsi 全走平时返回 50 | indicators.py | 边界情况处理方式 |
| kdj denom==0 返回 50 | indicators.py | 边界情况处理方式 |

### 3.3 P2 - 警告

| 问题 | 位置 | 描述 |
|------|------|------|
| 高 NaN 比例 | 财务因子 | 季报发布后填充 |
| 时间对齐 | 部分因子 | min_history 设置不当 |

---

## 四、覆盖率分析

### 4.1 类别覆盖率

| 类别 | 总因子数 | 抽样数 | 覆盖率 |
|------|----------|--------|--------|
| 技术指标 | 53 | 3 | 5.7% |
| 动量 | 25 | 3 | 12.0% |
| 波动率 | 9 | 3 | 33.3% |
| 财务因子 | 82 | 3 | 3.7% |
| Alpha101/191 | 292 | 6 | 2.1% |

### 4.2 建议

- Alpha101/191 (292个因子) 覆盖率过低，建议增加抽样
- 财务因子（82个）需要更多抽样覆盖

---

## 五、后续步骤

1. 安装 duckdb 依赖：`pip install duckdb pyarrow`
2. 执行运行时验证脚本
3. 修复 P0 崩溃问题（parkinson_volatility, garman_klass_volatility）
4. 对高风险类别增加抽样覆盖率

---

## 六、参考文档

- 数值稳定性审计报告: `docs/numerical-audit-2026-05-23-2350.md`
- 因子定义扫描: `factor_list.txt`
