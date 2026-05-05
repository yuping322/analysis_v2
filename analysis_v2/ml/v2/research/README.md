# Research 研究模块

用于对比ML模型和Rule Library策略的表现，以及进行策略稳定性分析。

## 目录结构

```
v2/research/
├── __init__.py
├── README.md                      # 本文件
├── compare_ml_vs_rule.py          # ML vs Rule对比
├── compare_by_year.py             # 按年份对比
├── compare_live_strategies.py     # 线上策略历史回测（⭐推荐）
├── backtest_historical.py         # 历史回测
├── analyze_stability_band.py      # 稳定带分析
└── run_all_research.sh            # 一键运行所有研究
```

## 研究脚本

### ⭐ 1. 线上策略历史回测（最新）

对比线上实际使用的策略：
1. **ML+10%市值过滤+50**: Top10%预测值 → EPS>0.5 → 按预测值Top50
2. **ML+10%市值过滤+小市值前5**: Top10%预测值 → EPS>0.5 → 最小市值前5（⭐推荐）
3. 基准（小票池平均）
4. ML+Rule交集

**使用方法**:
```bash
python3 v2/research/compare_live_strategies.py \
    --data data_cache/ml_data/factors_weekly \
    --out output/research/live_strategies_15years.csv
```

**输出文件**:
- `output/research/live_strategies_15years.csv` - 详细数据
- `output/research/live_strategies_15years_report.txt` - 文本报告
- `output/research/LIVE_STRATEGIES_SUMMARY.md` - 总结报告（⭐推荐阅读）

**核心结论**:
- ✅ **ML+10%市值过滤+小市值前5** 全期表现最优（年化16.24%，优于基准26.48%）
- ✅ 在熊市中表现优异（2024年+13%，2025年+27%）
- ✅ 最大回撤可控（-26.35%）
- ❌ ML+Rule交集极不稳定，不推荐单独使用

---

### 2. 按年份对比

分别测试2024、2025、2026年，以及全部时期（2024-2026）

**使用方法**:
```bash
python3 v2/research/compare_by_year.py \
    --data data_cache/ml_data/factors_weekly \
    --out output/research/compare_by_year.csv
```

**输出文件**:
- `output/research/compare_by_year.csv` - 详细数据
- `output/research/compare_by_year_report.txt` - 文本报告
- `output/research/YEAR_BY_YEAR_SUMMARY.md` - 总结报告

---

### 3. ML模型 vs Rule Library对比

对比四种策略的表现：
1. ML模型简单Top-50
2. ML模型 + 市值EPS过滤
3. Rule Library最优策略 (S0259)
4. ML + Rule交集

**使用方法**:
```bash
python3 v2/research/compare_ml_vs_rule.py \
    --data data_cache/ml_data/factors_weekly \
    --date-start 2024-01-01 \
    --date-end 2024-12-31 \
    --out output/research/ml_vs_rule_2024.csv
```

**输出文件**:
- `output/research/ml_vs_rule_2024.csv` - 详细数据
- `output/research/ml_vs_rule_2024_report.txt` - 文本报告

---

### 4. 历史回测

在多个历史时期回测策略表现

**使用方法**:
```bash
python3 v2/research/backtest_historical.py \
    --data data_cache/ml_data/factors_weekly \
    --out output/research/historical_backtest.csv
```

---

### 5. 稳定带分析

分析策略参数的稳定性（如毛利率阈值20% vs 30%）

**使用方法**:
```bash
python3 v2/research/analyze_stability_band.py \
    --data data_cache/ml_data/factors_weekly \
    --out output/research/stability_analysis.csv
```

---

## 一键运行所有研究

```bash
bash v2/research/run_all_research.sh
```

---

## 核心发现总结

### 🏆 最优策略：ML+10%市值过滤+小市值前5

**全期表现（2024-2026）**:
- 年化收益：16.24%
- Sortino比率：0.75
- 最大回撤：-26.35%
- 超额收益：+26.48%

**策略逻辑**:
1. Top10%预测值（ML模型选出基本面优秀的股票）
2. EPS > 0.5（过滤盈利公司）
3. 最小市值前5（集中持仓小市值成长股）

**核心优势**:
- ✅ 在熊市中表现优异（2024年+13%，2025年+27%）
- ✅ 最大回撤可控（-26%）
- ✅ 风险调整收益优秀（Sortino 0.75）
- ✅ 稳定性好（年化收益标准差21.3%）

---

## 策略对比表

| 策略 | 年化收益 | Sortino | 最大回撤 | 适用市场 | 推荐度 |
|------|---------|---------|---------|---------|--------|
| **ML+10%市值过滤+小市值前5** | **16.24%** | **0.75** | -26.35% | 全市场 | ⭐⭐⭐⭐⭐ |
| ML+10%市值过滤+50 | -8.06% | 0.02 | -46.00% | 反弹市 | ⭐⭐⭐ |
| ML+市值EPS过滤 | -4.02% | 0.09 | -40.10% | 全市场 | ⭐⭐ |
| ML+Rule交集 | -17.19% | 0.09 | -69.32% | 牛市 | ⭐ |
| Rule_S0259 | -16.34% | 0.10 | -68.97% | 牛市 | ⭐ |

---

## 实战建议

### 推荐方案

**主力策略**: ML+10%市值过滤+小市值前5
- 每周调仓
- 等权配置5只股票
- 预期年化收益：10-20%
- 预期最大回撤：20-30%

**备选策略**: ML+10%市值过滤+50
- 适用于反弹市、震荡市
- 分散持仓50只股票
- 风险更低，但收益也更低

### 风险提示

1. ⚠️ 样本期较短（仅3年数据）
2. ⚠️ 小市值前5策略集中持仓风险高
3. ⚠️ 流动性风险
4. ⚠️ 市场环境依赖

---

## 参考文档

- [线上策略总结报告](../../output/research/LIVE_STRATEGIES_SUMMARY.md) - ⭐推荐阅读
- [按年份对比总结](../../output/research/YEAR_BY_YEAR_SUMMARY.md)
- [Rule Library分析](../../output/rule_search/RULE_LIBRARY_ANALYSIS.md)
- [FAQ问答](../../output/rule_search/FAQ_ANSWERS.md)

---

**更新时间**: 2026-04-22  
**数据来源**: data_cache/ml_data/factors_weekly/ (2024-2026)
