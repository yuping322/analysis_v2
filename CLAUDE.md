# Analysis V2

量化研究框架：因子计算、信号检测、回测、组合优化。

## 技术栈

- Python 3.10+, uv
- 核心: pandas, numpy, scipy, TA-Lib, pyarrow
- 可选: `uv sync --all-extras` 安装全部依赖

## 架构

```
Layer 3  应用层    cli_commands, ml, mining, visualization
Layer 2  执行层    backtesting, timing_engine, signals, factor_compute
Layer 1  计算层    factors, evaluation, indicators
Layer 0  基础层    core, data, data_fetch
```

单向依赖：Layer N → Layer N-1

## 目录

```
analysis_v2/
├── core/          # 配置、类型定义、存储（Parquet/DuckDB）
├── data/          # 数据源适配器（akshare, tushare, baostock 等）
├── data_fetch/    # 离线数据下载
├── indicators/    # 技术指标（MA, MACD, RSI 等，纯函数）
├── factors/       # 因子 + 表达式引擎（factors/expression/）
├── signals/       # 信号检测（金叉死叉、背离、RSRS 等）
├── timing_engine/ # 择时引擎
├── backtesting/   # 回测、组合优化、风控
├── evaluation/    # 因子评估（IC、FDR、Tear Sheet）
├── factor_compute/# 批量因子计算
├── mining/        # 遗传算法因子挖掘
├── ml/            # 机器学习（LightGBM、XGBoost）
├── cli_commands/  # CLI 子命令
└── docs/          # 设计文档

根目录
├── data_cache/    # Parquet 数据缓存
├── tests/         # 测试（pytest）
└── output/        # 分析报告输出
```

## 常用命令

```bash
uv sync                      # 安装依赖
pytest -v                    # 运行测试
pytest -v -m "not slow"      # 跳过慢速测试
ruff check . && ruff format . # lint + 格式化
mypy analysis_v2/            # 类型检查

analysis-v2 --help           # CLI
```

## 开发规范

- ruff（line-length: 88）
- mypy strict mode
- pre-commit: `ruff format . && ruff check . --fix && mypy analysis_v2/`

## 环境变量

```bash
cp .env.example .env
# 变量前缀 ANALYSIS_（在 config.py 中定义）
# 例如: ANALYSIS_LOG_LEVEL=DEBUG
```