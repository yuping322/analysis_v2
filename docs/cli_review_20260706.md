# CLI 命令全景梳理与重构建议

> 生成日期: 2026-07-06
> 基于实际 CLI 实现 + 架构文档

---

## 一、总览

### 13 个域 × 61+ 个子命令

```
analysis-v2
├── 数据层       data          10 子命令
├── 因子层       factor        13 子命令
│               eval          7 子命令
│               mine          12 子命令
├── 策略层       backtest      6 子命令
│               timing        6 子命令
│               beta          2 子命令
├── 市场层       market        15 子命令  ← 最臃肿
│               theme         5 子命令
│               assess-run    1 子命令（独立域）
├── 分析层       viz           1 子命令
│               research      3 子命令（与 eval 重复）
│               attribution   3 子命令
└── 快捷入口     cheatsheet    1 子命令
```

---

## 二、按业务流水线分类

### 流水线 1：数据 → 因子 → 评估 → 回测（标准量化流程）

| 阶段 | CLI 入口 | 子命令 | 说明 |
|:----:|----------|:------:|------|
| **数据同步** | `data sync` `data fetch` `data auto-update` | 3 | daily/bulk/all + 智能增量 |
| **数据运维** | `data meta` `data qa` `data fix` `data freshness` `data refresh-symbols` `data backfill` `data pool` | 7 | 发现/质量/修复/新鲜度/回填/股票池 |
| **因子计算** | `factor factor-batch` `factor pool` `factor expr` | 3 | 离线批量 / 向量化 / 表达式 |
| **因子管理** | `factor list` `factor info` `factor audit` `factor api` `factor series` `factor external` | 6 | 列表/详情/审计/API/外部导入 |
| **因子组合** | `factor composite` `factor cluster` | 2 | 聚类去重+枚举寻优 / 股票聚类选股 |
| **因子评估** | `eval run` `eval tear-sheet` `eval dedup` `eval html-report` `eval full-report` `eval eval-by-index` `eval evaluation` | 7 | IC/IR/去重/Tear Sheet/分组 |
| **回测** | `backtest run` `backtest optimize` `backtest analyze` `backtest risk` `backtest report` `backtest strategy-a` | 6 | 单因子/批量/对比/策略/组合优化 |
| **报告** | `research html-report` `research tear-sheet` `research dedup` | 3 | 与 eval 域重复 |

### 流水线 2：因子挖掘（GA + ML + Alpha Lab）

| 命令 | 说明 | 复杂度 |
|------|------|:------:|
| `mine run` | GA 挖掘→去重→注册全自动闭环 | 高 |
| `mine explore` | GA 网格搜索 × 多期 OOS 验证 | 高 |
| `mine validate` | Walk-forward 训练→OOS 验证 | 高 |
| `mine eval` | 评估表达式文件 | 中 |
| `mine champions` | 冠军因子管理/回测 | 低 |
| `mine ensemble` | 低相关因子组合回测 | 中 |
| `mine ml` | ML 因子组合训练 (LightGBM) | 高 |
| `mine full` | 完整管道（weekly→explore→validate→ensemble→ml→report） | 极高 |
| `mine lab` | 非 ML A+ 因子挖掘与评估 | 中 |
| `mine weekly` | 周度因子研究管道 | 中 |

### 流水线 3：市场分析

| 命令 | 子命令 | 说明 |
|:----:|:------:|------|
| `market state` | 1 | 市场状态报告（平静/轮动/抱团/避险） |
| `market assess` / `market dims` | 2 | 维度显著性 / 标准化多预设评估 |
| `market score` | 1 | ETF/主动基金/组合/拥挤度评分 |
| `market news` | 1 | 新闻分析、概念发现、板块排名 |
| `market sentiment*` | 7 | 情绪周期系列（见下方碎片化分析） |
| `theme *` | 5 | 主题验证管线（verify/list/info/cache/backtest） |
| `assess-run` | 1 | 4d/8d/15d 快捷预设评估 |

### 流水线 4：择时 & 归因 & Beta

| 命令 | 子命令数 | 说明 |
|:----:|:--------:|------|
| `timing scan/live/calibrate/golden/replay/signal` | 6 | 择时信号扫描→实盘→校准→配置→回放 |
| `attribution record/verify/report` | 3 | 成败归因、事后验证 |
| `beta run/list` | 2 | ETF Beta 轮动策略 |

---

## 三、发现的业务/架构问题

### 问题 1：子命令碎片化严重

| 症状 | 举例 | 严重度 |
|:----|------|:------:|
| **重复入口** | `eval run` ≈ `factor eval`（相同功能两套入口） | 🔴 |
| **域重复** | `research.html-report` ≡ `eval.html-report` | 🔴 |
|  | `research.tear-sheet` ≡ `eval.tear-sheet` | 🔴 |
|  | `research.dedup` ≡ `eval.dedup` | 🔴 |
| **独立域不该独立** | `assess-run` 是 `market` 子集，不应是顶级域 | 🟡 |
| **冗余命令** | `assess-run --mode avail` 可由 `market assess --mode avail` 替代 | 🟡 |

### 问题 2：sentiment 子命令平铺灾难

`market` 下 7 个平铺的 sentiment 子命令：

```
market sentiment          # 截面验证实验
market sentiment-real     # 真实数据验证
market sentiment-s1       # S1 溢价率动量传导
market sentiment-tushare  # Tushare 真实数据验证
market sentiment-s2       # S2 封板质量因子验证
market sentiment-verify   # 核心结论验证
market sentiment-collect  # 采集涨停池数据
```

这 7 个命令是研究迭代遗留产物——每个对应一次独立实验。用户无法从命名区分该用哪个。

**建议**：归组为 `market sentiment {run,real,s1,tushare,s2,verify,collect}`

### 问题 3：命令层级不一致

| 模式 | 域 | 子命令数 | 问题 |
|:----:|:--:|:--------:|:----:|
| 全部平铺 | `factor` | 13 | 用户难以定位 |
| 全部平铺 | `mine` | 12 | 用户难以定位 |
| 全部平铺 | `market` | 15 | 最严重 |
| 部分分组 | `backtest` | 6 | 可接受 |
| 部分分组 | `data` | 10 | 可接受 |

建议统一为两层结构：

```
analysis-v2 <domain> <group> <action>
例：analysis-v2 factor compute batch --start ...
    analysis-v2 market sentiment run --date ...
```

### 问题 4：重复功能

| 保留入口 | 废弃入口 | 原因 |
|:--------:|:--------:|:----|
| `eval run` | `factor eval` | eval 域语义更清晰 |
| `eval html-report` | `research html-report` | 功能完全重复 |
| `eval tear-sheet` | `research tear-sheet` | 功能完全重复 |
| `eval dedup` | `research dedup` | 功能完全重复 |
| `market assess-run` | `assess-run` 独立域 | 合入 market |

### 问题 5：缺失的关键功能

| 优先级 | 缺失功能 | 建议入口 | 说明 |
|:------:|----------|:--------:|------|
| P1 | **因子排行榜** | `factor rank` | 按历史 IC/IR 排序输出，帮助选择因子 |
| P1 | **定时运行调度** | `schedule run` / `cron` | 每日/每周自动运行管线 |
| P1 | **一键流水线** | `pipeline run --steps data,factor,eval,backtest` | pipeline 基础设施已有但未暴露为 CLI |
| P2 | **策略持久化管理** | `backtest strategy {list,create,remove}` | 当前只有 `--strategy-name` 临时参数 |
| P2 | **因子+主题交叉分析** | `theme scan --factor <name>` | 主题系统独立运行 |
| P2 | **因子缺失监控** | `factor monitor` | 每日检查因子 parquet 是否为空 |
| P3 | **指数背离分析** | `market divergence` | 各指数间趋势背离检测 |

### 问题 6：命令命名不一致

| 当前 | 问题 | 建议 |
|:----|:----|:----|
| `factor factor-batch` | 域+子命令同名 | `factor compute batch` |
| `factor eval-by-index` | 下划线命名 | `eval by-index`（或 `eval --by-index` 参数） |
| `market sentiment-collect` | 动词在最后 | `market sentiment collect` |
| `assess-run` 独立域 | 不应是顶级 | → `market run` 或 `market assess-run` |
| `beta run/list` | 缺少市场相关性 | 保持但应加 help 描述 |

---

## 四、开发流程建议

### 4.1 标准 4 步流水线

```
data sync → factor factor-batch → eval run → backtest run
```

建议增加一键执行：

```bash
analysis-v2 pipeline run --steps data,factor,eval,backtest \
    --start 2025-01-01 --end 2025-12-31 \
    --pool HS300
```

### 4.2 每日/每周推荐流程

**每日**：
```bash
analysis-v2 data auto-update          # 增量数据
analysis-v2 market state report       # 市场状态
```

**每周**：
```bash
analysis-v2 assess-run --preset 8d    # 维度评估
analysis-v2 eval run --all            # 评分排名
```

**每月**：
```bash
analysis-v2 mine weekly               # 因子研究管道
analysis-v2 mine validate             # walkforward 验证
```

### 4.3 因子研究最佳路径

```
1. data sync daily           → 确保数据最新
2. factor factor-batch --all → 批量计算因子
3. eval run --factors <list> → IC/IR 评估
4. eval dedup                → 去重
5. factor composite          → 聚类寻优
6. backtest run --mode strategy --factors <组合> → 回测验证
```

### 4.4 GA 挖掘最佳路径

```
1. data sync daily
2. mine explore --population 50 --generations 10  → 搜索
3. mine validate --walkforward                    → 验证
4. mine champions --backtest                       → 冠军回测
5. mine sync                                       → 同步到注册表
6. eval run --factors <champion>*                  → 最终评估
```

---

## 五、建议的短期重构方案

### 5.1 去重（立即可行）

```python
# cli_commands/__init__.py 中
# 将 research 标记为 eval 的别名
# 将 assess-run 合入 market
```

| 保留 | 废弃/别名 |
|:----|:---------|
| `eval html-report` | `research html-report` → 别名 |
| `eval tear-sheet` | `research tear-sheet` → 别名 |
| `eval dedup` | `research dedup` → 别名 |
| `market assess-run` | `assess-run` 独立域 → 移除 |
| `eval run` | `factor eval` → 别名（或移除） |

### 5.2 sentiment 归组

```python
# market 下增加子组
market_sentiment = market.add_parser("sentiment")
market_sentiment.add_parser("run")          # 原 sentiment
market_sentiment.add_parser("real")         # 原 sentiment-real
market_sentiment.add_parser("s1")           # 原 sentiment-s1
market_sentiment.add_parser("tushare")      # 原 sentiment-tushare
market_sentiment.add_parser("s2")           # 原 sentiment-s2
market_sentiment.add_parser("verify")       # 原 sentiment-verify
market_sentiment.add_parser("collect")      # 原 sentiment-collect
```

对旧命令保留向后兼容（软别名）：
```python
# 当用户输入 market sentiment-real 时，匹配后提示
# "此命令已移至 market sentiment real"
```

### 5.3 命名统一

| 当前 | 改为 |
|:----|:----|
| `factor factor-batch` | `factor compute batch` |
| `factor eval-by-index` | `eval by-index` |
| `factor full-report` | `eval full-report`（去重） |
| `market sentiment-collect` | `market sentiment collect` |

### 5.4 新增入口（P1）

```python
pipeline = subparsers.add_parser("pipeline", help="流水线编排")
pipeline.add_parser("run", help="一键运行多阶段流水线")
pipeline.add_parser("status", help="查看运行状态")

rank = subparsers.add_parser("rank", help="因子排行榜")
rank.add_parser("factor", help="因子 IC/IR 排行")
```

---

## 六、CLI 实现级观察

### 6.1 代码组织

```
analysis_v2/cli_commands/
├── __init__.py           # _LazyDomain 延迟加载框架
├── _shared.py            # 共享辅助（表渲染、因子加载）
├── data.py               # 数据域（650+ 行）
├── factor/               # 因子域拆分较好
│   ├── __init__.py       # 注册 13 个子命令
│   ├── _compute_cmds.py
│   ├── _eval_cmds.py
│   ├── _meta_cmds.py
│   ├── _report_cmds.py
│   ├── api_audit.py
│   ├── eval_by_index.py
│   └── stock_cluster.py
├── market.py              # 15 个子命令（过胖）
├── mine.py                # 12 个子命令（过胖）
├── pipeline/              # 编排基础设施（但未暴露为 CLI 入口）
│   ├── _background.py
│   ├── _workflow.py
│   └── ...
├── sentiment_*.py         # 7 个独立文件（碎片化）
└── ...
```

### 6.2 pipeline 基础设施未充分利用

已有 `WorkflowPlan / Stage / Step / submit_callable` 等编排基础设施，
且在 `factor pool`、`backtest` 等处使用了 `--background`（后台提交）
但没有暴露为一个完整的 CLI 域 `pipeline run`。

### 6.3 冷启动 5-8s 问题

每个子命令都要 `import analysis_v2` 全部模块（pandas/numpy/scipy 等），
导致首次响应 5-8s。建议考虑：
- lazy import 深层模块
- pyproject.toml 中 `[project.scripts]` 改为 `console_scripts` 精入口

---

## 七、总结

### 应该保留的核心域（13 → 12）

```
data          # 数据层
factor        # 因子管理（计算+管理）
eval          # 因子评估（统一入口）
mine          # 因子挖掘
backtest      # 回测
timing        # 择时
market        # 市场分析（含 assess-run + sentiment 子组）
theme         # 主题验证
attribution   # 归因
viz           # 可视化
beta          # ETF 轮动
cheatsheet    # 参考速查

# 废弃：
research      # 合入 eval
assess-run    # 合入 market
```

### 重构优先级

| 优先级 | 改动 | 预估工作量 |
|:------:|:----|:----------:|
| P0 | sentiment 归组 + 旧命令软别名 | 1天 |
| P1 | research 去重 + assess-run 合入 market | 半天 |
| P1 | factor eval 别名→eval run | 半天 |
| P2 | 新增 `pipeline run` | 1天 |
| P2 | 新增 `factor rank` | 半天 |
| P3 | 命名统一（factor-batch→compute batch） | 1天 |
| P3 | 策略持久化管理 | 1天 |

### 当前直接建议

1. **给用户**：标准流程用 `data sync → factor factor-batch → eval run → backtest run`
2. **给开发者**：新增子命令参考 `factor/` 的分文件模式，不要往 `market.py` 追加
3. **给 Agent**：`cheatsheet` 命令可快速查现成设施
