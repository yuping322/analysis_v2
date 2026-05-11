# CLI 命令重构分析报告

## 一、当前架构概览

### 1.1 文件结构
```
cli_commands/
├── __init__.py     # 动态导入7个域模块 (data, factor, signal, backtest, timing, research, viz, audit)
├── _utils.py       # 通用工具函数 (表格打印、缓存读取、API调用等)
├── audit.py        # CLI审计自检工具 (~500行)
├── backtest.py     # 回测/组合/风控/策略 (~500行)
├── data.py         # 数据管理/下载 (~700行)
├── factor.py       # 因子计算/评估 (~1700行，文件最大)
├── research.py     # 研究挖掘/报告 (~700行)
├── signal.py       # 信号检测 (~200行)
├── timing.py       # 择时引擎 (~300行)
└── viz.py          # 可视化图表 (~100行，最小)
```

### 1.2 命令层次统计

| 域 | 主要命令 | 子命令数 | 代码行数 |
|---|---------|---------|---------|
| **data** | meta, fetch, staged, phase1, phase2, qa | 11 | ~700 |
| **factor** | list, compute, eval, backfill | 20+ | ~1700 |
| **backtest** | run, batch, compare, walk-forward, optimize, analyze, risk, strategy | 8 | ~500 |
| **signal** | list, detect, scan | 3 | ~200 |
| **timing** | scan, live, calibrate, golden, replay | 5 | ~300 |
| **research** | weekly, mine, champions, dedup, report, explore, validate, ensemble, ml, full-run | 10+ | ~700 |
| **viz** | chart | 1 (7种类型) | ~100 |
| **audit** | run | 1 | ~500 |

---

## 二、问题分析

### 2.1 结构性混乱问题

#### 问题 A: data.py 过于臃肿 (700行)
- `phase1` 和 `phase2` 是**批处理脚本**，不应该在 CLI 命令里硬编码业务逻辑
- 应该提取为独立脚本或专用模块

#### 问题 B: factor.py 职责过重 (1700行)
- 混合了因子计算、评估、表达式、验证、回填、重算、池化、合成等多种功能
- 应该按功能拆分为多个子模块

#### 问题 C: research.py 功能膨胀 (700行)
- 混合了: 周度管道、GA挖掘、champion管理、去重、报告生成、ML训练、完整流水线
- 新旧命令并存 (`mine` vs `champion-mine`, `champions` vs `champions-sync`)

### 2.2 命令命名不一致

| 问题 | 示例 |
|-----|------|
| 同一概念用多个命令 | `research mine` vs `research champion-mine` |
| 命名风格不统一 | `factor list --categories` vs `factor list --status` |
| 动词/名词混用 | `data fetch`, `backtest run`, `factor eval ic` |
| 同类命令参数不一致 | `data fetch --type` vs `backtest run --factor` |

### 2.3 参数设计问题

```python
# 问题: 有些用 --symbols，有些用 --symbol，混乱
backtest run --symbols 600000.SH
signal detect --symbol 600000.SH

# 问题: 日期参数有的用 --start/--end，有的用 --date/count
factor compute series --end --count
data qa validate --mode daily

# 问题: 输出参数不一致
research tear-sheet --output
viz chart --output
backtest run --output-dir
```

### 2.4 层级设计混乱

```
data meta list-sources     # 3层
data qa scan               # 3层
data fetch                 # 2层
data phase1                # 2层
backtest run               # 2层
backtest risk drawdown     # 3层
factor eval ic             # 3层
factor eval full           # 3层
```

**问题**：
- 层级深度不一致
- `data meta` 和 `data qa` 是**装饰性子解析器**，没有实际命令处理器
- `backtest risk drawdown` 是3层，实际应该是 `backtest drawdown` 或统一为2层

---

## 三、重构方案

### 3.1 建议的新目录结构

```
cli_commands/
├── __init__.py          # 保持现有动态导入
├── _utils.py            # 保持现有工具函数
├── base.py              # 通用参数解析器、默认选项
│
├── data/                # 数据域 (新目录)
│   ├── __init__.py
│   ├── discovery.py     # meta list-sources, list-providers
│   ├── fetch.py         # data fetch (数据拉取)
│   ├── staged.py        # data staged (分阶段下载)
│   ├── quality.py       # qa quality/validate/compare/spot-check/scan
│   └── download.py      # phase1/phase2 (从 data.py 剥离)
│
├── factor/              # 因子域 (新目录)
│   ├── __init__.py
│   ├── registry.py      # list categories/status
│   ├── compute.py       # compute api/series/expr/backfill
│   ├── pool.py          # compute pool
│   ├── eval.py          # eval ic/validate/diff/full/stability
│   └── backfill.py      # compute run/recompute/backfill
│
├── backtest/            # 回测域 (新目录)
│   ├── __init__.py
│   ├── single.py        # backtest run
│   ├── batch.py         # backtest batch/compare
│   ├── walk_forward.py  # backtest walk-forward
│   ├── portfolio.py     # optimize
│   ├── analysis.py      # analyze
│   ├── risk.py          # risk
│   └── strategy.py      # strategy
│
├── signal/              # 信号域 (保持单文件)
├── timing/              # 择时域 (保持单文件)
├── research/            # 研究域 (新目录)
│   ├── __init__.py
│   ├── pipeline.py      # weekly
│   ├── mining.py        # mine, champion-mine
│   ├── champions.py     # champions, champions-sync
│   ├── dedup.py         # dedup
│   ├── report.py        # tear-sheet, report
│   ├── explore.py       # explore, validate, ensemble
│   ├── ml.py            # ml
│   └── full_run.py      # full-run
│
├── viz/                 # 可视化域 (保持单文件)
└── audit/               # 审计域 (保持单文件)
```

### 3.2 命令命名规范

```
[域] [操作] [对象] [子操作]

data fetch daily --symbols
data fetch index --symbols
data quality scan
factor list
factor compute api --symbols --factors
factor eval ic --factors
backtest run --factor --symbols
backtest batch --factors --symbols
signal list
signal detect --name --symbol
timing scan --symbols
research weekly
research mine
research report --input
```

### 3.3 统一参数规范

| 参数类型 | 命名规范 | 示例 |
|---------|---------|------|
| 股票代码 | `--symbols` (复数) | `--symbols 600000.SH,000001.SZ` |
| 日期范围 | `--start`, `--end` | `--start 2025-01-01 --end 2025-12-31` |
| 单日查询 | `--date` 或 `--end` | `--date 2025-01-15` 或 `--end 2025-01-15` |
| 数量限制 | `--count` | `--count 100` |
| 输出路径 | `--output` | `--output path/to/file` |
| JSON输出 | `--json` (全局标志) | `--json` |
| 数据类型 | `--type` | `--type daily` |

### 3.4 合并建议

| 原命令 | 建议操作 | 理由 |
|-------|---------|------|
| `research mine` | 保留标记为 legacy | 新命令 `champion-mine` 已覆盖 |
| `research champions` | 合并到 `research champion-list` | 与 `champion-mine` 系列命名统一 |
| `data phase1/phase2` | 移至独立脚本 | 业务逻辑不应在 CLI 命令里 |
| `backtest risk drawdown` | 简化为 `backtest drawdown` | 减少层级深度 |

---

## 四、现有命令完整清单 (供参考)

### data 域
- `data meta` → 列出所有数据适配器 (空命令，需修复)
- `data meta list-sources` → 列出数据源
- `data meta list-providers` → 列出各数据源提供的方法
- `data fetch --type daily --symbols` → 拉取日线数据
- `data fetch --type valuation --symbols` → 拉取估值数据
- `data fetch --type financial --symbols` → 拉取财务数据
- `data fetch --type index --symbols` → 拉取指数数据
- `data fetch --type moneyflow --symbols` → 拉取资金流数据
- `data fetch --test` → 测试所有适配器连通性
- `data staged --dry-run` → 分阶段下载预览
- `data phase1 --batch` → Tushare 分批下载 (脚本性质)
- `data phase2 --batch` → Lixinger 分批下载 (脚本性质)
- `data qa quality` → 五维质量评分卡
- `data qa validate` → 数据质量定时校验
- `data qa compare` → 多源交叉对比
- `data qa spot-check` → 随机数据抽查
- `data qa scan` → 扫描表 null 率

### factor 域
- `factor list --categories` → 列出因子类别
- `factor list --status` → 列出因子状态
- `factor compute expr functions` → 列出表达式函数
- `factor compute expr compile <expr>` → 编译表达式
- `factor compute api --symbols --factors` → API计算因子
- `factor compute series --name --symbol` → 计算单只股票因子
- `factor compute backfill --mode --dry-run` → 回填预览
- `factor compute run --date` → 批量回填
- `factor compute pool --start --end` → 因子池计算
- `factor compute recompute --start-date --end-date` → 重算
- `factor compute composite --start --end` → 复合因子
- `factor eval ic --factors` → IC评估
- `factor eval validate --check-type` → 验证因子映射
- `factor eval diff --all` → 全量因子对比
- `factor eval full --date` → 完整因子评估
- `factor eval stability` → 因子稳定性评估

### backtest 域
- `backtest run --factor --symbols` → 单因子回测
- `backtest batch --factors --symbols` → 批量因子回测
- `backtest compare --factor1 --factor2 --symbols` → 因子对比
- `backtest walk-forward --factor --train --test` → 步进优化
- `backtest optimize --method --returns` → 组合优化
- `backtest analyze --holdings` → 组合分析
- `backtest risk drawdown --returns` → 回撤分析
- `backtest risk volatility --returns` → 波动率分析
- `backtest risk size --win-rate --avg-win` → 头寸计算
- `backtest risk benchmark --returns` → 基准对比
- `backtest strategy --list` → 列出策略
- `backtest strategy --run --name` → 运行策略

### signal 域
- `signal list --category` → 列出信号
- `signal detect --name --symbol` → 检测单个信号
- `signal scan --symbol --category` → 批量扫描信号

### timing 域
- `timing scan --symbol --scan-type` → 扫描 (pre_market/minute/daily/cross)
- `timing live --symbols --trigger` → 实盘运行
- `timing calibrate --symbol --days` → 信号校准
- `timing golden --input` → 生成黄金配置
- `timing replay --symbol --date` → 回放验证

### research 域
- `research weekly --cache-dir` → 周度管道
- `research champion-mine --symbols --population` → GA挖掘闭环
- `research champions-sync --file` → 同步冠军因子
- `research mine --population --generations` → 旧版挖掘
- `research champions --top` → 列出冠军因子
- `research dedup --threshold --full` → 因子去重
- `research tear-sheet --factor` → 生成因子报告
- `research report --input` → 生成回测报告
- `research explore --dry-run` → GA网格搜索
- `research validate` → Walk-forward验证
- `research ensemble` → 组合回测
- `research ml --train-end --test-end` → ML训练
- `research full-run` → 完整研究管道

### viz 域
- `viz chart equity-curve --input` → 权益曲线图
- `viz chart ic --input` → IC时序图
- `viz chart ic-distribution --input` → IC分布图
- `viz chart radar --input` → 因子雷达图
- `viz chart correlation --input` → 相关性热力图
- `viz chart group-returns --input` → 分组收益图
- `viz chart rolling --input` → 滚动指标图

### audit 域
- `audit run --workers --timeout --include-heavy` → CLI审计

---

## 五、实施建议

### 阶段一：文件重组（不改变命令）
1. 创建 `cli_commands/data/`、`cli_commands/factor/`、`cli_commands/research/` 目录
2. 将 `data.py` 拆分为 `discovery.py`、`fetch.py`、`quality.py`、`download.py`
3. 将 `factor.py` 拆分为 `registry.py`、`compute.py`、`eval.py`、`pool.py`
4. 将 `research.py` 拆分为 `pipeline.py`、`mining.py`、`report.py`
5. 保持 `__init__.py` 动态导入兼容

### 阶段二：命令规范化
1. 统一参数命名（`--symbols` vs `--symbol`）
2. 统一日期参数（`--start/--end` vs `--date/count`）
3. 统一输出参数（`--output` 替代 `--output-dir`）
4. 减少层级深度（3层 → 2层）

### 阶段三：合并/清理
1. 移除 `data phase1/phase2`（转为独立脚本）
2. 标记 `research mine` 为 legacy
3. 合并 `research champions` 到新命令
4. 清理空装饰命令（如 `data meta`、`data qa`）

---

## 六、核心建议

1. **最大问题**：`factor.py` (1700行) 和 `data.py` (700行) 需要立即拆分
2. **命名问题**：统一 `--symbols`/`--start`/`--end`/`--output` 参数风格
3. **层级问题**：减少3层命令，统一为2层
4. **业务脚本**：`phase1`/`phase2` 不应该放在 CLI 命令里
5. **新旧并存**：`research` 域有大量新旧命令共存，需要清理