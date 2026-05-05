# Live Predictor - 使用指南

## 概述

Live Predictor 是每周运行的选股工具，基于ML模型预测和市值过滤，输出三个策略的选股结果。

## 三个策略

### 策略A: ML+10%市值过滤+小市值前5
```
流程: Top10%预测值 → EPS>0.5 → 最小市值前5只
输出: strategy_A_smallcap5_{date}.csv
特点: 最集中，5只持仓
历史: 15年年化19.90%，熊市8.81%
```

### 策略B: ML+10%市值过滤+50
```
流程: EPS>0.5 → 按预测值Top50
输出: strategy_B_pred50_{date}.csv
特点: 最分散，50只持仓
历史: 15年年化10.10%，熊市-6.78% ❌
```

### 策略C: ML+10%市值过滤+小市值前10 🏆
```
流程: Top10%预测值 → 最小市值前10只（无EPS过滤）
输出: strategy_C_smallcap10_{date}.csv
特点: 最稳定，10只持仓，无EPS过滤
历史: 15年年化22.68%，熊市7.88%，最大回撤-32.93%
推荐: ⭐⭐⭐⭐⭐ 最优策略
```

## 快速开始

### 方式1: 一键运行（推荐）✨

**自动更新数据并预测**：
```bash
# Python 版本（推荐）
python3 v2/live/update_and_predict.py

# 或 Shell 版本
./v2/live/run_live_prediction.sh
```

这个脚本会自动：
1. 检查依赖（DuckDB、Python包、配置文件）
2. 检测最新数据日期，自动计算需要下载的日期范围
3. 从 OSS 下载新的周因子数据（需要 DuckDB 和 OSS 配置）
4. 运行 predictor 生成三个策略的选股结果

**高级用法**：
```bash
# 指定开始日期
python3 v2/live/update_and_predict.py --start 2026-04-21

# 跳过下载，直接用现有数据预测
python3 v2/live/update_and_predict.py --skip-download
```

### 方式2: 分步运行

**步骤1: 下载最新的周因子数据**
```bash
# 下载指定日期范围的周数据
python3 -m v2.data_download.download_factors_with_price weekly 2026-04-21 2026-04-27
```

**步骤2: 运行预测**
```bash
# 使用最新数据
python3 -m v2.live.predictor

# 指定日期
python3 -m v2.live.predictor --date 20260420

# 指定文件
python3 -m v2.live.predictor --file data_cache/ml_data/factors_weekly/factors_20260420_all.csv
```

## 输出文件

### 位置
```
output/live/
├── strategy_A_smallcap5_{date}.csv    # 策略A: 5只股票
├── strategy_B_pred50_{date}.csv       # 策略B: 50只股票
└── strategy_C_smallcap10_{date}.csv   # 策略C: 10只股票 🏆
```

### 字段说明

#### 基础信息
- `rank`: 排名
- `stock_id`: 股票代码
- `date`: 日期
- `strategy`: 策略名称
- `selection_reason`: 选股理由

#### 预测与排名
- `prediction`: ML模型预测值
- `prediction_pct_rank`: 在全市场的百分位排名（0-1）

#### 价格与市值
- `price_no_fq`: 当前价格（不复权）
- `circulating_market_cap_亿`: 流通市值（亿元）
- `market_cap_亿`: 总市值（亿元）

#### 盈利质量
- `eps_ttm`: 每股收益（TTM）
- `roe_ttm`: 净资产收益率（TTM）
- `roa_ttm`: 总资产收益率（TTM）
- `roic_ttm`: 投入资本回报率
- `profit_margin_ttm`: 净利润率
- `gross_income_ratio`: 毛利率

#### 成长性
- `net_profit_growth_rate`: 净利润增速
- `operating_revenue_growth_rate`: 营收增速
- `eps_ttm_growth`: EPS增速
- `earnings_growth`: 盈利增长

#### 估值
- `earnings_yield`: 盈利收益率（E/P）
- `book_to_price_ratio`: 账面市值比（B/P）
- `sales_to_price_ratio`: 销售市值比（S/P）
- `cash_flow_to_price_ratio`: 现金流市值比
- `PEG`: PEG比率

#### 动量与技术
- `momentum`: 动量因子
- `relative_strength`: 相对强度
- `Price1M`: 近1月涨跌幅
- `Price3M`: 近3月涨跌幅
- `Price1Y`: 近1年涨跌幅
- `Rank1M`: 近1月排名

#### 风险
- `beta`: Beta系数
- `historical_sigma`: 历史波动率
- `residual_volatility`: 残差波动率
- `daily_standard_deviation`: 日收益标准差
- `sharpe_ratio_60`: 60日夏普比率
- `sharpe_ratio_120`: 120日夏普比率

#### 流动性
- `share_turnover_monthly`: 月换手率
- `average_share_turnover_quarterly`: 季度平均换手率
- `Volume1M`: 近1月成交量

#### 财务健康
- `current_ratio`: 流动比率
- `quick_ratio`: 速动比率
- `debt_to_asset_ratio`: 资产负债率
- `net_operate_cash_flow_ttm`: 经营现金流（TTM）
- `cfo_to_ev`: 现金流/企业价值

#### 上下文信息
- `pool_size_after_top10pct`: Top10%后股票池大小
- `pool_size_after_eps`: EPS过滤后股票池大小
- `total_universe_size`: 当日全市场股票数

## 策略对比

### 历史表现（2010-2026，15年）

| 策略 | 年化收益 | Sortino | 最大回撤 | 熊市表现 | 推荐度 |
|------|----------|---------|----------|----------|--------|
| **策略C** | **22.68%** | **1.99** | **-32.93%** | **7.88%** | ⭐⭐⭐⭐⭐ |
| 策略A | 19.90% | 1.27 | -41.87% | 8.81% | ⭐⭐⭐⭐ |
| 策略B | 10.10% | 0.85 | -55.77% | -6.78% | ⭐⭐ |

### 各阶段表现

#### 2010-2014（5年）
| 策略 | 年化收益 | Sortino | 最大回撤 |
|------|----------|---------|----------|
| 策略C | 21.17% | 1.48 | -28.17% |
| 策略A | 13.35% | 0.96 | -32.61% |
| 策略B | 14.47% | 1.20 | -20.65% |

#### 2015-2019（5年）
| 策略 | 年化收益 | Sortino | 最大回撤 |
|------|----------|---------|----------|
| **策略C** | **39.01%** | **1.85** | **-23.53%** |
| 策略A | 38.61% | 1.80 | -26.90% |
| 策略B | 21.56% | 1.26 | -34.64% |

#### 2020-2024（5年，熊市）
| 策略 | 年化收益 | Sortino | 最大回撤 |
|------|----------|---------|----------|
| 策略A | 8.81% | 0.80 | -41.87% |
| **策略C** | **7.88%** | **0.72** | **-32.93%** |
| 策略B | -6.78% ❌ | -0.35 | -55.77% |

#### 2025-2026（2年）
| 策略 | 年化收益 | Sortino | 最大回撤 |
|------|----------|---------|----------|
| **策略C** | **39.51%** | **3.93** | **-7.80%** |
| 策略B | 37.96% | 3.63 | -5.46% |
| 策略A | 28.37% | 1.60 | -13.24% |

## 使用建议

### 推荐配置

#### 方案1: 单一策略（最推荐）✅
```
使用: 策略C（小市值前10只）
理由:
- 收益最高 (22.68%年化)
- 稳定性最好 (评分4.0510)
- 回撤最小 (-32.93%)
- 熊市表现优秀 (7.88%)
- 最简单，不过拟合
```

#### 方案2: 双策略组合
```
主策略 (70%): 策略C（小市值前10只）
辅助策略 (30%): 策略A（小市值前5只）

理由:
- 策略C提供高收益和稳定性
- 策略A在熊市中提供额外防御 (8.81%)
- 组合后预期年化: ~22%
```

#### 方案3: 三策略组合
```
核心 (60%): 策略C（小市值前10只）
卫星 (30%): 策略A（小市值前5只）
对冲 (10%): 策略B（预测Top50）

理由:
- 策略C作为核心提供高收益
- 策略A提供熊市防御
- 策略B提供分散化
```

### 不推荐

❌ **单独使用策略B** - 熊市严重亏损，15年年化仅10.10%

## 可交易过滤

Predictor会自动应用以下过滤规则（与训练时保持一致）：

1. **ST股过滤**: 过滤ST/*ST股票
2. **停牌股过滤**: 过滤停牌股票
3. **涨跌停过滤**: 过滤一字板和接近涨跌停的股票
4. **退市整理过滤**: 过滤退市整理期股票
5. **亏损股过滤**: 过滤EPS≤0的股票
6. **小市值过滤**: 过滤流通市值<10亿的股票

## 策略参数

### 全局参数
```python
TOP_PCT = 0.10          # 第一阶段：预测值前10%
EPS_MIN = 0.5           # EPS过滤阈值
MIN_POOL_SIZE = 50      # 第一阶段最少保留支数
```

### 策略A参数
```python
SMALLCAP_N = 5          # 最小市值取5支
```

### 策略B参数
```python
PRED_N = 50             # 按预测值取50支
```

### 策略C参数
```python
SMALLCAP_10 = 10        # 最小市值取10支
```

## 依赖文件

### 必需文件
1. **因子数据**: `data_cache/ml_data/factors_weekly/factors_{date}_all.csv`
2. **模型配置**: `output/phase2/run_snapshot_phase2.json`
   - 包含family_map（因子家族映射）
   - 包含family_beta（因子家族权重）

### 输出目录
- `output/live/`: 选股结果CSV文件

## 常见问题

### Q1: 如何选择策略？
**A**: 推荐使用策略C（小市值前10只），它是经过15年验证的最稳定策略。

### Q2: 策略C为什么不过滤EPS？
**A**: 
- 历史回测显示无EPS过滤反而表现更好
- 更简单的策略更稳定，不容易过拟合
- 小市值效应本身已经是强因子

### Q3: 为什么策略C持仓是10只？
**A**:
- 5只持仓: 收益高但波动大，回撤-41.87%
- 10只持仓: 收益和稳定性最优平衡，回撤-32.93%
- 20只持仓: 过于分散，收益降低

### Q4: 策略B为什么表现差？
**A**:
- 50只持仓过于分散，稀释了小市值效应
- 熊市中表现很差（-6.78%年化）
- 不推荐单独使用

### Q5: 如何处理选股数量不足？
**A**: Predictor会自动处理：
- 策略A: 如果EPS>0.5后不足5只，降低到EPS>0.1
- 策略B: 如果EPS>0.5后不足50只，降低到EPS>0.1
- 策略C: 无EPS过滤，不会出现数量不足

### Q6: 多久运行一次？
**A**: 建议每周运行一次，与weekly_factors数据更新频率一致。

### Q7: 如何验证结果？
**A**: 
1. 检查输出CSV文件是否生成
2. 查看终端打印的选股摘要
3. 验证股票数量是否正确（A:5只, B:50只, C:10只）
4. 检查预测百分位是否在Top10%内

## 技术细节

### 打分逻辑
```python
def score_dataframe(df, family_map, family_beta):
    """
    对截面数据打分：
      score = Σ family_beta[f] × mean_rank_of_factors_in_family(f)
    """
    prediction = np.zeros(len(df))
    for family_name, factors in family_map.items():
        beta = family_beta.get(family_name, 0.0)
        if beta == 0.0:
            continue
        available = [c for c in factors if c in df.columns]
        if not available:
            continue
        family_score = np.zeros(len(df))
        for factor in available:
            col = df[factor].fillna(df[factor].median())
            family_score += col.rank(pct=True).values
        family_score /= len(available)
        prediction += beta * family_score
    return pd.Series(prediction, index=df.index, name="prediction")
```

### 策略C选股逻辑
```python
def select_strategy_c(df):
    """策略C: Top10% → 最小市值前10只（无EPS过滤）"""
    # 1. Top10%预测值
    n_stage1 = max(int(len(df) * 0.10), 50)
    stage1 = df.nlargest(n_stage1, "prediction")
    
    # 2. 最小市值前10（无EPS过滤）
    selected = stage1.nsmallest(10, "circulating_market_cap")
    
    return selected
```

## 相关文档

- **实施总结**: `output/live/STRATEGY_C_IMPLEMENTATION_SUMMARY.md`
- **历史对比**: `output/research/LIVE_STRATEGIES_WITH_TOP10_SUMMARY.md`
- **稳定性报告**: `output/research/STABLE_STRATEGY_REPORT.md`
- **稳定性总结**: `output/research/STABLE_SEARCH_SUMMARY.md`

## 更新日志

### 2026-04-22
- ✅ 添加策略C（ML Top10% + 小市值前10只）
- ✅ 更新predictor.py支持三策略输出
- ✅ 完成15年历史回测验证
- ✅ 创建完整文档

### 历史版本
- 2026-04-20: 支持策略A和策略B
- 2026-04-15: 初始版本

---

**推荐使用策略C作为主策略！** 🏆
