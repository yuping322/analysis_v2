# 数据质量验证提示词

## 目标
系统化验证各数据源的数据一致性和可靠性，确保计算因子时使用的数据可信。

## 验证方法

### 1. 多源交叉比对（核心）
对同一份数据从多个数据源并行拉取，逐字段比对差异。

```
# 日线行情比对
python scripts/compare_data_sources.py --method stock_daily --symbol 000001.SZ --sources eastmoney,baostock,akshare --end-date 2026-04-30 --count 5

# 估值数据比对
python scripts/compare_data_sources.py --method valuation --symbol 600519.SH --sources eastmoney,akshare,lixinger --start-date 2026-04-01 --end-date 2026-04-30

# 财务指标比对
python scripts/compare_data_sources.py --method finance_indicators --symbol 000002.SZ --sources eastmoney,akshare,baostock

# 指数日线比对
python scripts/compare_data_sources.py --method index_daily --symbol 000300.SH --sources eastmoney,akshare,baostock
```

### 2. 随机抽测
自动采样多只股票、多个日期，对多项数据做快速健康检查。

```
# 快速抽测（行情 + 估值 + 成分股覆盖 + 时序完整性）
python scripts/spot_check.py --mode quick --samples 10

# 全面抽测（含财务、极端标的）
python scripts/spot_check.py --mode comprehensive --samples 20
```

### 3. 数据质量评分
从5个维度给数据打分，识别薄弱环节。

```
python scripts/data_quality_score.py --samples 20
```

## 执行策略

### 第1轮：快速筛查（5分钟）
- 选3只代表性股票（大盘/中盘/小盘各1）
- 对 stock_daily / valuation / finance_indicators 做比对
- 观察各源是否能返回数据，差异是否在容差内

### 第2轮：扩大采样（15分钟）
- 随机抽测 20 只股票 × 5 天
- 覆盖全部5种比对类型
- 检查成分股覆盖 + 时间序列完整性

### 第3轮：异常追踪（视情况）
- 对第2轮发现的差异做深入分析
- 检查是数据源问题还是容差设置不当
- 记录结论

## 判定标准

| 维度 | 通过 | 警告 | 失败 |
|------|------|------|------|
| 行情(OHLCV) | 差异 < 0.5% | 0.5-2% | > 2% |
| 估值(PE/PB) | 差异 < 3% | 3-10% | > 10% |
| 财务指标 | 差异 < 5% | 5-15% | > 15% |
| 数据源可用性 | 80%+ 返回 | 50-80% | < 50% |
| 时间序列连续 | 95%+ | 80-95% | < 80% |
