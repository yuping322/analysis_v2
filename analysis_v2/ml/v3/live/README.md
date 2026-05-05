# v3 Live Predictor

天级 ML 模型实盘预测模块，用于生成每日选股结果。

## 功能概述

`v3/live/predictor.py` 实现了完整的实盘预测流程：

1. **加载最新模型**：从 `output/v3/models/` 加载 `train_end` 最新的模型
2. **加载因子数据**：从 `data/factors/{year}/factors_{YYYYMMDD}.csv` 加载当日因子
3. **硬规则过滤**：过滤 ST、停牌、涨跌停股票
4. **ML 打分**：使用训练好的模型对股票打分
5. **选股 Top K**：选择打分最高的 K 支股票
6. **输出结果**：保存到 CSV 并打印摘要

## 使用方法

### 基本用法

```bash
# 自动找最新因子文件
python -m v3.live.predictor

# 指定日期（YYYYMMDD）
python -m v3.live.predictor --date 20240102

# 指定因子文件路径
python -m v3.live.predictor --file data/factors/2024/factors_20240102.csv

# 自定义选股数量（默认 50）
python -m v3.live.predictor --top_k 30

# 自定义输出目录
python -m v3.live.predictor --output output/custom_dir
```

### 参数说明

- `--date YYYYMMDD`: 指定因子文件日期
- `--file PATH`: 指定因子文件完整路径
- `--top_k N`: 选股数量（默认 50）
- `--output DIR`: 输出目录（默认 `output/v3/live`）

## 输出文件

输出文件命名格式：`ml_top{K}_{YYYYMMDD}.csv`

例如：
- `ml_top50_20240102.csv`
- `ml_top30_20260421.csv`

输出文件包含以下关键字段：
- `rank`: 排名（1-K）
- `instrument`: 股票代码
- `ml_score`: ML 模型打分
- `score_pct`: 打分百分位（0-1）
- `circulating_market_cap_亿`: 流通市值（亿元）
- `price_no_fq`: 当前价格（不复权）
- `eps_ttm`: 每股收益（TTM）
- `roe_ttm`: 净资产收益率（TTM）
- 以及所有原始因子列

## 实现细节

### 模型加载（load_latest_model）

- 扫描 `output/v3/models/` 目录下的所有 `.pkl` 文件
- 读取对应的 `.json` 元数据文件获取 `train_end`
- 选择 `train_end` 最新的模型（实盘不需要 OOS 约束）
- 返回模型对象和元数据（含 `factor_cols`, `neg_factors` 等）

### 因子数据加载（load_today_factors）

- 若未指定日期，自动扫描 `data/factors/` 下所有年份目录
- 找到最新的 `factors_*.csv` 文件
- 标准化列名（`stock_id` → `instrument`, `date` → `trade_date`）
- 返回数据框和日期字符串

### ML 打分（score_today）

- 提取模型所需的因子列
- 对负向因子取反（`neg_factors`）
- 对所有因子做截面 rank 标准化（0-1）
- 填充 NaN 为 0.5（中位数）
- 使用模型预测得到 `ml_score`
- 计算 `score_rank` 和 `score_pct`

### 硬规则过滤（apply_hard_rules）

过滤以下不可交易股票：
- `is_st=1`: ST/*ST 股票
- `is_suspended=1`: 停牌股票
- `is_limit=1`: 涨跌停一字板

### 选股（select_top_k）

- 合并打分结果和原始数据
- 按 `ml_score` 降序排序
- 取前 K 支股票
- 添加市值换算列（`circulating_market_cap_亿`）

## 与 v2 predictor 的区别

| 特性 | v2 predictor | v3 predictor |
|------|-------------|-------------|
| 打分方式 | family_beta 加权 | ML 模型预测 |
| 数据频率 | 周级 | 天级 |
| 模型来源 | `output/phase2/run_snapshot_phase2.json` | `output/v3/models/model_*.pkl` |
| 因子数据 | `data_cache/ml_data/factors_weekly/` | `data/factors/{year}/` |
| 输出策略 | 3 个策略（A/B/C） | 单一 ML 策略 |
| 选股逻辑 | 多阶段过滤（Top10% → EPS → 市值） | ML 打分 → 硬规则 → Top K |

## 测试示例

```bash
# 测试 2024-01-02 的选股
python -m v3.live.predictor --date 20240102 --top_k 10

# 输出示例：
# ======================================================================
#   v3 天级 ML 模型选股结果  20240102
# ======================================================================
# 
# 模型信息:
#   类型: ridge
#   训练截止: 2025-12-31
#   平均 IC: 0.0716
#   因子数: 190
# 
# 选股结果: Top 10 支
# 
#  rank  instrument  ml_score  score_pct  circulating_market_cap_亿  ...
#     1 002461.XSHE     0.210      1.000                   174.632  ...
#     2 003037.XSHE     0.203      0.999                    10.258  ...
#     ...
```

## 依赖

- pandas
- numpy
- scikit-learn（模型推理）
- pickle（模型加载）

## 注意事项

1. **实盘 vs 回测**：实盘预测器直接使用最新模型，不需要 OOS 约束（与回测不同）
2. **数据完整性**：确保因子文件包含所有模型所需的因子列
3. **硬规则字段**：若因子文件缺少 `is_st`/`is_suspended`/`is_limit` 字段，对应过滤将被跳过
4. **模型兼容性**：支持 sklearn 兼容的模型（含 `predict` 方法）

## 未来扩展

可能的扩展方向：
- 支持多模型集成（ensemble）
- 添加信号平滑（EMA）
- 添加持仓衰减逻辑
- 支持最小持有期约束
- 支持换手率上限约束
