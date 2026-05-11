# CLI 命令重构规划方案

## 一、问题本质

当前项目存在**三类不同性质的任务**，但全部混在 CLI 里：

| 类型 | 特征 | 示例 | 当前问题 |
|-----|------|------|---------|
| **A. 交互式命令** | 实时查看/执行 | `factor list`, `data fetch`, `backtest run` | 正常，可以保留 CLI |
| **B. 批量脚本** | 长时间运行、定期调度 | `data phase1/phase2`, `factor backfill` | 不应放 CLI，应该独立入口 |
| **C. 研究流程** | 一键端到端 | `research full-run`, `research weekly` | 可以保留但需整理 |

---

## 二、重构后的目录结构

```
analysis_v2/
├── cli_commands/                    # A类：交互式命令 (保持CLI)
│   ├── __init__.py
│   ├── _utils.py                    # 通用工具
│   ├── _base.py                     # 共享参数解析器
│   ├── data/                        # 数据域 (拆分)
│   │   ├── __init__.py
│   │   ├── discovery.py              # meta list-sources, list-providers
│   │   ├── fetch.py                 # fetch (数据拉取)
│   │   └── quality.py               # qa (质量检查)
│   ├── factor/                      # 因子域 (拆分)
│   │   ├── __init__.py
│   │   ├── registry.py              # list
│   │   ├── compute.py               # compute api/series/expr
│   │   └── eval.py                  # eval ic/validate/diff/full/stability
│   ├── backtest/                    # 回测域 (拆分)
│   │   ├── __init__.py
│   │   ├── single.py                # run
│   │   ├── batch.py                 # batch/compare
│   │   ├── portfolio.py             # optimize/analyze
│   │   └── risk.py                  # risk
│   ├── signal/                      # 信号域 (保持单文件)
│   ├── timing/                      # 择时域 (保持单文件)
│   ├── research/                    # 研究域 (拆分)
│   │   ├── __init__.py
│   │   ├── pipeline.py              # weekly
│   │   ├── mining.py                # mine, champion-mine
│   │   ├── champions.py             # champions, champions-sync
│   │   ├── dedup.py                 # dedup
│   │   ├── report.py                # tear-sheet, report
│   │   ├── explore.py               # explore, validate, ensemble
│   │   └── ml.py                    # ml, full-run
│   ├── viz/                         # 可视化域 (保持单文件)
│   └── audit/                       # 审计域 (保持单文件)
│
├── scripts/                         # B类：批量脚本 (独立管理)
│   ├── data_download/               # 数据下载脚本
│   │   ├── __init__.py
│   │   ├── tushare_batch.py         # 原 phase1 → tushare 分批下载
│   │   ├── lixinger_batch.py        # 原 phase2 → lixinger 分批下载
│   │   ├── incremental.py           # 增量更新脚本
│   │   ├── verify.py                # 完整性校验
│   │   ├── clean.py                 # 清理垃圾数据
│   │   └── migrate.py               # 格式迁移
│   │
│   ├── factor_backfill/             # 因子回填脚本
│   │   ├── __init__.py
│   │   ├── full_backfill.py         # 全量回填
│   │   ├── recompute.py             # 重算脚本
│   │   └── pool_run.py              # 因子池运行
│   │
│   └── pipelines/                   # C类：研究流程 (一键端到端)
│       ├── __init__.py
│       ├── weekly_research.py       # 周度研究流程
│       ├── full_research.py         # 完整研究管道
│       └── champion_mine.py         # Champion挖掘闭环
│
└── pyproject.toml                   # 项目配置 (scripts 添加为 entry points)
```

---

## 三、命令分类与归属

### 3.1 保留在 CLI（交互式命令）

```
data meta list-sources                    # 发现数据源
data meta list-providers                  # 列出数据方法
data fetch --type daily --symbols          # 拉取数据
data qa quality                            # 质量评分
data qa validate                           # 定时校验
data qa compare                            # 多源对比
data qa scan                               # null率扫描

factor list                                # 列出因子
factor compute api --symbols --factors     # API计算
factor compute expr functions              # 表达式函数
factor compute expr compile <expr>         # 编译表达式
factor compute series                      # 单股票计算

factor eval ic                             # IC评估
factor eval validate                       # 映射验证
factor eval diff                           # 全量对比
factor eval stability                      # 稳定性评估

backtest run --factor --symbols            # 单因子回测
backtest batch --factors --symbols         # 批量回测
backtest compare --factor1 --factor2       # 因子对比
backtest walk-forward                      # 步进优化
backtest optimize                          # 组合优化
backtest analyze                           # 组合分析
backtest risk                              # 风控分析

signal list                                # 列出信号
signal detect                              # 检测信号
signal scan                                # 扫描信号

timing scan                                # 扫描
timing calibrate                           # 校准
timing golden                              # 生成配置
timing replay                              # 回放验证

research champions                         # 列出冠军
research dedup                             # 去重
research tear-sheet                        # 生成报告
research report                            # 生成报告
research explore                           # GA搜索
research ml                                # ML训练

viz chart                                  # 生成图表

audit run                                  # 审计
```

### 3.2 移至 scripts/（批量脚本）

```
scripts/data_download/tushare_batch.py     # 原 data phase1
scripts/data_download/lixinger_batch.py    # 原 data phase2

scripts/factor_backfill/full_backfill.py   # 原 data fetch --backfill 风格
scripts/factor_backfill/pool_run.py        # 原 factor compute pool
scripts/factor_backfill/recompute.py       # 原 factor compute recompute
```

### 3.3 端到端流程（scripts/pipelines/）

```
scripts/pipelines/weekly_research.py       # 原 research weekly
scripts/pipelines/full_research.py         # 原 research full-run
scripts/pipelines/champion_mine.py          # 原 research champion-mine
```

---

## 四、CLI 命令行设计

### 4.1 统一参数规范

| 参数 | 含义 | 示例 |
|-----|------|------|
| `--symbols` | 股票列表（复数） | `--symbols 600000.SH,000001.SZ` |
| `--symbol` | 单个股票 | `--symbol 600000.SH` |
| `--start` | 起始日期 | `--start 2025-01-01` |
| `--end` | 结束日期 | `--end 2025-12-31` |
| `--date` | 单个日期 | `--date 2025-05-01` |
| `--count` | 数量 | `--count 100` |
| `--output` | 输出路径 | `--output result.json` |
| `--json` | JSON输出 | `--json` |

### 4.2 命令层级规范

**规则**：
- 交互式命令：2层 (`domain subcommand`)
- 需要子操作：3层 (`domain subcommand subaction`)
- 禁止4层

**示例**：
```
data fetch          # OK - 2层
data qa quality     # OK - 3层（有子分类）
factor eval ic      # OK - 3层
backtest risk       # OK - 2层
backtest risk drawdown  # 需改为 backtest drawdown (2层)
```

---

## 五、Scripts 设计

### 5.1 scripts/data_download/

```python
# tushare_batch.py
"""Tushare 分批下载脚本

用法:
    python -m scripts.data_download.tushare_batch --batch all --start 2020-01-01
    python -m scripts.data_download.tushare_batch --batch 0  # 仅索引
    python -m scripts.data_download.tushare_batch --batch 1  # 仅月线
"""

# lixinger_batch.py
"""Lixinger 分批下载脚本

用法:
    python -m scripts.data_download.lixinger_batch --batch all
    python -m scripts.data_download.lixinger_batch --batch 1  # 仅宏观
"""
```

### 5.2 scripts/factor_backfill/

```python
# full_backfill.py
"""因子全量回填脚本

用法:
    python -m scripts.factor_backfill.full_backfill --start 2020-01-01 --end 2025-12-31
    python -m scripts.factor_backfill.full_backfill --date 2025-05-01
"""

# pool_run.py
"""因子池计算脚本

用法:
    python -m scripts.factor_backfill.pool_run --start 2025-01-01 --end 2025-05-01
"""
```

### 5.3 scripts/pipelines/

```python
# weekly_research.py
"""周度研究流程

用法:
    python -m scripts.pipelines.weekly_research --start 2025-01-01 --end 2025-05-01
"""

# champion_mine.py
"""Champion 挖掘闭环

用法:
    python -m scripts.pipelines.champion_mine --symbols 300 --population 30
"""
```

---

## 六、pyproject.toml 配置

```toml
[project.scripts]
# CLI 入口（保持不变）
analysis-v2 = "analysis_v2.cli:main"

# Scripts 入口（新增）
av2-data-tushare = "scripts.data_download.tushare_batch:main"
av2-data-lixinger = "scripts.data_download.lixinger_batch:main"
av2-factor-backfill = "scripts.factor_backfill.full_backfill:main"
av2-factor-pool = "scripts.factor_backfill.pool_run:main"
av2-weekly = "scripts.pipelines.weekly_research:main"
av2-champion = "scripts.pipelines.champion_mine:main"
```

**使用方式**：
```bash
# CLI 交互
analysis-v2 factor list
analysis-v2 data fetch --type daily --symbols 600000.SH

# Scripts 批量（独立运行，不走CLI）
av2-data-tushare --batch all --start 2020-01-01
av2-factor-backfill --start 2020-01-01 --end 2025-12-31
```

---

## 七、实施步骤

### 阶段一：创建目录结构（不改变任何功能）

1. 创建 `scripts/` 目录结构
2. 创建 `cli_commands/data/`, `cli_commands/factor/`, `cli_commands/research/` 子目录
3. 移动 `__init__.py` 和 `_utils.py`
4. **不改变任何命令逻辑**

### 阶段二：将 B 类脚本移出 CLI

1. 将 `data.py` 中的 `phase1`/`phase2` 移至 `scripts/data_download/`
2. 将 `factor.py` 中的 `pool`, `composite` 等批量任务移至 `scripts/factor_backfill/`
3. 更新 `cli_commands/data.py` 移除这些命令
4. 在 `pyproject.toml` 添加 entry points

### 阶段三：拆分 CLI 文件

1. 将 `data.py` 拆分为 `discovery.py`, `fetch.py`, `quality.py`
2. 将 `factor.py` 拆分为 `registry.py`, `compute.py`, `eval.py`
3. 将 `research.py` 拆分为多个模块
4. 更新 `__init__.py` 的动态导入

### 阶段四：统一参数命名

1. 统一 `--symbols` / `--symbol`
2. 统一 `--start` / `--end` / `--date`
3. 统一 `--output`

---

## 八、最终效果

### CLI 命令（交互式）
```bash
# 数据
analysis-v2 data meta list-sources
analysis-v2 data fetch --type daily --symbols 600000.SH --start 2025-01-01
analysis-v2 data qa quality --samples 10

# 因子
analysis-v2 factor list
analysis-v2 factor compute api --symbols 600000.SH --factors rsi_14 --start 2025-01-01
analysis-v2 factor eval ic --factors rsi_14 --start 2025-01-01 --end 2025-05-01

# 回测
analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH
analysis-v2 backtest batch --factors rsi_14,ma_5 --symbols 600000.SH

# 信号/择时
analysis-v2 signal list
analysis-v2 timing scan --symbol 600000.SH --scan-type pre_market

# 研究
analysis-v2 research champions --top 10
analysis-v2 research dedup --threshold 0.7
```

### Scripts（批量/定时）
```bash
# 数据下载
av2-data-tushare --batch all --start 2020-01-01
av2-data-lixinger --batch 1

# 因子回填
av2-factor-backfill --start 2020-01-01 --end 2025-12-31
av2-factor-pool --start 2025-01-01 --end 2025-05-01

# 研究流程
av2-weekly --start 2025-01-01 --end 2025-05-01
av2-champion --symbols 300 --population 30
```

---

## 九、关键决策点

| 问题 | 方案 | 理由 |
|-----|------|------|
| phase1/phase2 放哪？ | `scripts/data_download/` | 批量脚本，不是交互命令 |
| data staged 放哪？ | 保留在 CLI | 用户需要按需分阶段下载 |
| factor compute pool 放哪？ | `scripts/factor_backfill/` | 长时间运行 |
| research full-run 放哪？ | `scripts/pipelines/` | 端到端流程 |
| timing live 放哪？ | 保留在 CLI | 需要实时交互 |

---

## 十、总结

| 分类 | 数量 | 位置 |
|-----|------|------|
| 交互式 CLI 命令 | ~40个 | `cli_commands/` |
| 批量脚本 | ~8个 | `scripts/` |
| 端到端流程 | ~3个 | `scripts/pipelines/` |

核心原则：**CLI 只保留用户需要实时交互的命令，批量/定时任务统一放 scripts/ 管理**。