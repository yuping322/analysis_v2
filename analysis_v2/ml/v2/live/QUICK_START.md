# Live Predictor 快速开始指南

## 🚀 一键运行（最简单）

```bash
# 进入项目目录
cd autoresearch_ml_joinquant_factor_v2

# 运行完整流程（更新DuckDB + 下载因子 + 预测）
python3 v2/live/update_and_predict.py
```

这个命令会：
1. ✅ 检查依赖（DuckDB、Python包、配置文件）
2. 📊 **更新 DuckDB 行情数据**（从 AKShare，新增！）
3. 🔍 自动检测最新数据日期
4. ⬇️ 下载新的周因子数据（从 OSS + DuckDB）
5. 🎯 运行预测，生成三个策略的选股结果

## 📋 前置条件

### 1. DuckDB 数据库
- 路径: `/Users/yuping/Downloads/git/timesfm-cn-forecast-clean/data/market.duckdb`
- 用途: 提供股票价格和行情数据
- 状态: ✅ 已存在 (419 MB)
- 最新数据: 2026-04-21

### 2. DuckDB 更新脚本
- 路径: `/Users/yuping/Downloads/git/timesfm-cn-forecast-clean/code/duckdb_update.py`
- 用途: 从 AKShare 更新 DuckDB 行情数据
- 状态: ✅ 已集成到自动化流程

### 3. Python 依赖
```bash
pip install pandas numpy duckdb oss2 akshare
```

### 4. OSS 配置（用于下载因子数据）
在项目根目录的 `.env` 文件中配置：
```bash
OSS_ACCESS_KEY_ID=your_access_key
OSS_ACCESS_KEY_SECRET=your_secret_key
OSS_ENDPOINT=oss-cn-hangzhou.aliyuncs.com
OSS_BUCKET_NAME=your_bucket_name
```

## 📊 当前数据状态

- **最新周因子数据**: 2026-04-20（周一）
- **今天日期**: 2026-04-27（周一）
- **需要更新**: 是（需要下载 2026-04-21 到 2026-04-27 的数据）

## 🎯 使用场景

### 场景1: 每周例行运行（推荐）⭐

每周一运行一次，自动更新所有数据并生成选股：

```bash
python3 v2/live/update_and_predict.py
```

这会完整执行：
1. 更新 DuckDB 行情数据（从 AKShare）
2. 下载最新周因子数据（从 OSS）
3. 运行预测生成选股结果

### 场景2: 跳过 DuckDB 更新

如果 DuckDB 已经是最新的，只需要下载因子和预测：

```bash
python3 v2/live/update_and_predict.py --skip-duckdb
```

### 场景3: 只运行预测

如果所有数据都已是最新，只想重新运行预测：

```bash
python3 v2/live/update_and_predict.py --skip-all
```

### 场景4: 指定日期范围更新

手动指定要下载的起始日期：

```bash
python3 v2/live/update_and_predict.py --start 2026-04-21
```

### 场景4: 指定日期范围更新

手动指定要下载的起始日期：

```bash
python3 v2/live/update_and_predict.py --start 2026-04-21
```

### 场景5: 分步运行（高级用户）

**步骤1: 更新 DuckDB**
```bash
cd /Users/yuping/Downloads/git/timesfm-cn-forecast-clean/code
python duckdb_update.py
```

**步骤2: 下载因子数据**
```bash
cd /Users/yuping/Downloads/git/jqfactor_v2/autoresearch_ml_joinquant_factor_v2
python3 -m v2.data_download.download_factors_with_price weekly 2026-04-21 2026-04-27
```

**步骤3: 运行预测**
```bash
python3 -m v2.live.predictor
```

## 📁 输出文件

运行成功后，会在 `output/live/` 目录生成三个 CSV 文件：

```
output/live/
├── strategy_A_smallcap5_20260420.csv    # 策略A: 5只股票
├── strategy_B_pred50_20260420.csv       # 策略B: 50只股票
└── strategy_C_smallcap10_20260420.csv   # 策略C: 10只股票 🏆（推荐）
```

### 查看结果
```bash
ls -lh output/live/*.csv
```

## 🏆 推荐策略

**策略C（小市值前10只）** 是经过15年历史验证的最稳定策略：

- ✅ 15年年化收益: **22.68%**（最高）
- ✅ Sortino比率: **1.99**（最高）
- ✅ 最大回撤: **-32.93%**（最小）
- ✅ 熊市表现: **7.88%** 年化（2020-2024）
- ✅ 100%一致性（4/4期正收益）

## ❓ 常见问题

### Q1: 运行时提示 "DuckDB 文件不存在"
**A**: 检查 DuckDB 路径是否正确：
```bash
ls -lh /Users/yuping/Downloads/git/timesfm-cn-forecast-clean/data/market.duckdb
```

### Q2: DuckDB 更新失败
**A**: 可能的原因：
1. AKShare 连接失败 → 检查网络
2. DuckDB 被锁定 → 关闭其他使用 DuckDB 的程序
3. 缺少 akshare 包 → `pip install akshare`

### Q3: 因子数据下载失败
**A**: 可能的原因：
1. OSS 配置错误 → 检查 `.env` 文件
2. 网络连接问题 → 检查网络
3. DuckDB 被锁定 → 关闭其他使用 DuckDB 的程序

### Q4: 如何只运行预测，不更新任何数据？
**A**: 使用 `--skip-all` 参数：
```bash
python3 v2/live/update_and_predict.py --skip-all
```

### Q5: 如何跳过 DuckDB 更新？
**A**: 使用 `--skip-duckdb` 参数：
```bash
python3 v2/live/update_and_predict.py --skip-duckdb
```

### Q6: 如何查看详细的运行日志？
**A**: 脚本会自动显示所有日志，包括：
- 依赖检查结果
- DuckDB 更新进度
- 数据下载进度
- 选股过滤统计
- 最终选股结果摘要

### Q7: 多久运行一次？
**A**: 建议每周一运行一次，与周因子数据更新频率一致。

## 🔧 故障排查

### 问题1: Python 依赖缺失
```bash
# 安装所有依赖
pip install -r requirements.txt

# 或单独安装
pip install pandas numpy duckdb oss2 akshare
```

### 问题2: 配置文件不存在
检查 `output/phase2/run_snapshot_phase2.json` 是否存在：
```bash
ls -lh output/phase2/run_snapshot_phase2.json
```

### 问题3: 数据目录不存在
创建必要的目录：
```bash
mkdir -p data_cache/ml_data/factors_weekly
mkdir -p output/live
```

## 📚 相关文档

- **完整文档**: `v2/live/README.md`
- **实施总结**: `output/live/STRATEGY_C_IMPLEMENTATION_SUMMARY.md`
- **历史回测**: `output/research/LIVE_STRATEGIES_HISTORICAL_SUMMARY.md`

## 🎉 成功运行示例

```bash
$ python3 v2/live/update_and_predict.py

============================================================
  Live Prediction 完整流程
============================================================

[步骤1] 检查依赖
------------------------------------------------------------
2026-04-27 09:30:00 [INFO] ✓ DuckDB 文件存在: 419.0 MB
2026-04-27 09:30:00 [INFO] ✓ DuckDB 更新脚本存在
2026-04-27 09:30:00 [INFO] ✓ Python 依赖完整 (pandas, numpy, duckdb)
2026-04-27 09:30:00 [INFO] ✓ 配置文件存在

[步骤2] 更新 DuckDB 行情数据
------------------------------------------------------------
2026-04-27 09:30:00 [INFO] 开始更新 DuckDB（这可能需要几分钟...）
... DuckDB 更新进度 ...
2026-04-27 09:35:00 [INFO] ✓ DuckDB 更新完成
2026-04-27 09:35:00 [INFO]   最新数据日期: 2026-04-24

[步骤3] 确定需要下载的日期范围
------------------------------------------------------------
2026-04-27 09:35:00 [INFO] ✓ 最新数据日期: 20260420 (2026-04-20)
2026-04-27 09:35:00 [INFO]   自动计算的开始日期: 2026-04-27
2026-04-27 09:35:00 [INFO]   结束日期: 2026-04-27
2026-04-27 09:35:00 [INFO]   需要下载: 2026-04-27 到 2026-04-27

[步骤4] 下载新的周因子数据
------------------------------------------------------------
... 下载进度 ...

[步骤5] 运行 predictor 生成选股结果
------------------------------------------------------------
... 选股结果 ...

============================================================
  ✓ 全部完成！
============================================================

输出文件位置: output/live/
查看结果: ls -lh output/live/*.csv
```

---

**开始使用吧！** 🚀
