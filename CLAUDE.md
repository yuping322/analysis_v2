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
Layer 0  基础层    core, data, data_download
```

单向依赖：Layer N → Layer N-1

## 目录

```
analysis_v2/
├── core/          # 配置、类型定义、存储（Parquet/DuckDB）
├── data/          # 数据源路由、适配器、缓存（akshare, tushare, baostock 等）
├── data_download/ # 离线数据下载与存储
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

## 数据输出规范

所有分析输出（回测、评估、报告等）统一放在：
```
data_cache/temp/    # 临时/一次性输出
data_cache/temp/evaluation_results/  # 因子评估
data_cache/temp/backtest/            # 回测结果
data_cache/temp/reports/             # 报告
```
不要直接写到项目根目录或 evaluation_results/。

## 脚本开发规范

1. **优先使用 CLI 命令**：任何新功能先检查 `analysis_v2/cli_commands/` 是否有现成命令可用，有就直接用
2. **没有再写脚本**：CLI 命令不能满足时再开发独立脚本
3. **区分脚本类型**：
   - **一次性脚本**：用完即删，不要提交到仓库
   - **长期脚本**：评估是否应合入 `analysis_v2/cli_commands/` 作为正式子命令
4. **日志写入 logs/**：不要把日志文件放到项目根目录下
5. **根目录写入需确认**：任何在项目根目录创建/修改文件的操作都需要先征求用户同意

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