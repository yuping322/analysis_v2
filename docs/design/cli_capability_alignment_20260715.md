# CLI 与下层能力对齐设计 — 全包接口梳理与理想接口定义

> 日期: 2026-07-15 | 状态: 设计 v1
> 前置文档: `docs/design/interface_standardization_design.md`（CommandResult 方案，本文沿用）、
> `docs/design/cli_gap_analysis_and_design.md`（scripts 缺口分析，部分已落地）、
> `docs/adr/0003/0004/0005`（分层与执行核心决策）

---

## 0. 结论摘要（TL;DR）

对 CLI（23 个域、185 个命令节点、29,278 行）与 17 个下层包做了全量交叉分析，结论：

1. **能力总体是够的，接口是乱的**。下层几乎每个 CLI 能力都有对应实现，真正的
   问题不是"缺能力"，而是 **CLI 绕过包的公开接口、通过 ~200 处深路径 import
   直接够内部模块**，导致"包的接口"名存实亡。
2. **最严重的三个失配**：
   - `evaluation`：`__init__` 宣称"对外只有一个统一入口 UnifiedEvaluator"，
     实际 CLI **0 次根导入、85 次深导入、覆盖 46 条不同内部路径**；
   - `cli_commands/research.py`：4,213 行、127 处 pandas/numpy 调用的业务逻辑
     住在 CLI 层，同时被 `mine`/`eval`/`research` 三个域以
     `from .research import _cmd_xxx` 私有符号方式共享；
   - `backtesting`：ADR-0005 钦定的唯一执行核心 `run_strategy_backtest` 在
     `cli_commands/` 中**零直接调用**，`backtest run` 主路径走的是被 ADR 标为
     "唯一例外"的 `single_factor_backtest`（vectorbt 引擎）。
3. **域层面重复注册严重**：`signal`≡`timing signal`、`score`≡`market score`、
   `assess-run`≡`market assess-run`、`eval run/eval-by-index/full-report`≡
   `factor` 同名命令、`research html-report/tear-sheet/dedup`≡`eval` 同名命令。
   23 个域中约 1/3 是别名或重叠。
4. **平行 CLI 入口未收编**：`attribution/cli.py`、`data_download/cli.py`、
   `factor_batch/cli.py+__main__.py`、`timing_engine/cli.py+__main__.py`、
   `evaluation/cli/` 与 `cli_commands/` 并存。
5. **文档漂移**：`cli.py` docstring 说 7 个域、`cli_commands/__init__.py` 说
   9 个域，实际 23 个；CLAUDE.md 说文档在 `analysis_v2/docs/`，实际在根 `docs/`；
   `cli_commands/theme.py.bak2` 备份文件被提交入库。

本文给出：每个包的**现状接口 → CLI 消费方式 → 差距 → 理想接口**（第 3 节），
CLI 自身的理想结构（第 4 节），分四阶段的迁移计划与守护测试（第 6、7 节）；
以及两个深化视角：**包接口之下的六项横向能力规范化**（面板契约、加载器、
注册表、结果信封、日历——第 8 节）与**业务视角的"九个动词 + 五个契约"收敛
方案**（第 9 节）。

---

## 1. 分析方法与数据

- 用脚本遍历 argparse 树，导出全部 185 个命令节点（附录 A）。
- 对 `cli_commands/**/*.py` 做 AST/正则扫描，统计对每个包的
  **根导入**（`from analysis_v2.<pkg> import X`，走公开接口）与
  **深导入**（`from analysis_v2.<pkg>.<sub>... import X`，绕过公开接口）。
- 对每个包解析 `__init__.py` 的 `__all__`，与 CLI 实际消费对照。
- 交叉核对 ADR-0003/0004/0005 与 `tests/test_architecture.py` 的既有约束。

### CLI → 包导入统计（核心数据表）

| 包 | `__all__` 规模 | CLI 根导入 | CLI 深导入 | 深路径数 | 失配诊断 |
|----|---------------|-----------|-----------|---------|---------|
| core | 49 | 27 | **149** | 25 | 大杂烩；`core.config` 单独被引 50 次 |
| data | 动态 | 16 | 20 | 10 | 根接口可用但不全；import 有副作用 |
| data_download | 2 | 0 | 10 | 3 | 导出远小于实际消费面 |
| indicators | 27 | 0 | 0 | 0 | ✅ 纯库，经 factors 消费，无失配 |
| factors | 15 | 16 | 24 | 11 | 表达式引擎/外部因子未入根接口 |
| signals | **210** | 0 | 5 | 3 | 反向失配：过度导出，实际只用 Registry |
| timing_engine | 51 | 0 | 14 | 10 | 根接口齐全但 CLI 全走深路径 |
| backtesting | 148 | 11 | 19 | 13 | 执行核心无 CLI 直达；风控库暴露不全 |
| strategies | 34 | 1 | 14 | 7 | 根已导出 registry，CLI 仍走深路径 |
| evaluation | 13 | **0** | **85** | **46** | 最严重：公开接口被完全绕过 |
| factor_batch | 8 | 1 | 2 | 2 | ✅ 基本对齐；剩自带 cli.py 问题 |
| mining | 28 | 5 | 27 | 12 | `explore` 子系统未入根接口 |
| ml | 7 | 0 | 12 | 11 | 包自标 DEPRECATED，platform 无正式门面 |
| scoring | **0（无导出）** | 0 | 4 | 4 | `__init__` 只有 docstring |
| attribution | 6 | 0 | 10 | 7 | 根导出与消费面基本重合但 CLI 不用根 |
| visualization | 97 | 2 | 2 | 2 | 主题常量混入根导出；viz 域仅 1 命令 |
| api | 9 | 7 | 0 | 0 | ✅ 导入姿势对，但 facade 自带实现（见 3.17） |

另有 CLI 内部互相深导入（`cli_commands.pipeline` 7 次、跨模块 `_cmd_*` 私有
符号共享十余处），见第 4 节。

---

## 2. 系统性问题（五类）

### P-1 公开接口被绕过（evaluation 为最）

包写了 `__all__`、写了"统一入口"文档，但 CLI 不走。原因不是 CLI 作者偷懒，
而是**根接口没有覆盖 CLI 真实需要的能力**：例如 `evaluation.__all__` 只有
证书/门禁一条链的 13 个符号，而 CLI 需要的是 `pipeline.loader`（10 次）、
`statistics`（8 次）、`reporting.market_assessment` 全家桶。接口定义与真实
消费面脱节，深导入就成了唯一可行路径。

### P-2 业务逻辑住在 CLI 层

| 文件 | 行数 | 内容 | 应属层 |
|------|------|------|--------|
| `cli_commands/research.py` | 4,213 | GA 挖掘编排、IC 评估、回测循环 | mining / evaluation |
| `cli_commands/data.py` | 2,533 | 同步编排、schema 修复、审计 | data_download / core.store |
| `cli_commands/backtest.py` | 1,968 | 数据准备、图表拼装、优化编排 | backtesting |
| `cli_commands/theme.py` | 1,561 | 主题验证五阶段管线 | evaluation 或独立包 |
| `cli_commands/_discover_groups.py` | 848 | 因子组发现六阶段管线 | mining |
| `cli_commands/factor/stock_cluster.py` | 814 | 聚类选股 | factors / ml |
| `cli_commands/pipeline/` | 子包 | 后台 workflow 引擎（store/worker/serialize） | core 或独立编排包 |
| `cli_commands/market/sentiment.py` + `sentiment_debug/` | 860+ | 情绪周期验证实验 | evaluation/statistics |

CLI 层一共 29,278 行，估计 **>60% 是业务逻辑而非参数解析与呈现**。
后果：这些能力无法被 api facade、测试、其他包复用（于是 `api/__init__.py`
自己又长出了 1,064 行实现，见 3.17——同一病灶的两个症状）。

### P-3 域重复与别名靠私有符号缝合

`eval`/`mine`/`research` 三个域的 register 都从 `cli_commands/research.py`、
`factor/_eval_cmds.py` 等模块 import 下划线私有的 `_cmd_*` handler 再注册一遍。
重复注册本身可以是合理的产品决策（渐进迁移），但实现方式（跨模块引私有符号、
无弃用提示、help 文本各自维护）使得：同一命令两处帮助文本可漂移、删一处会
悄悄断另一处、用户无法知道哪个是正名哪个是别名。

### P-4 平行 CLI 入口

`pyproject.toml` 只注册了一个入口 `analysis-v2 = analysis_v2.cli:main`，但
五个包自带 `cli.py`/`__main__.py`（attribution、data_download、factor_batch、
timing_engine、evaluation/cli/）。其中 `data_download/__init__.py` 的 docstring
教用户 `python -m analysis_v2.data_download.cli` ——与 `analysis-v2 data sync`
形成两套并存的官方姿势。

### P-5 文档与命名漂移

- `cli.py` docstring："7 domains"；`cli_commands/__init__.py`："9 domains"；实际 23。
- CLAUDE.md 目录树写 `analysis_v2/docs/`，实际文档在仓库根 `docs/`。
- `theme.py.bak2` 提交入库。
- 命名冗余：`factor factor-batch`（域名+子命令重复）、`eval evaluation evaluate-batch`
  （三层同义词嵌套）、`data qa spot` 与 `data qa spot-check` 并存。

---

## 3. 逐包接口梳理：现状 → 差距 → 理想接口

以下"理想接口"指该包 `__init__.py`（或声明为公开的子包 `__init__.py`）应当
稳定导出、且 **CLI 只允许从这些位置 import** 的符号清单。原则：

- **接口 = CLI 真实消费面 ∪ 跨包消费面**，而不是实现者想导出什么；
- 一个包允许声明 ≤3 个"公开子 API"（如 `evaluation.statistics`），其余路径
  一律视为私有；
- 与既有 ADR 冲突处以 ADR 为准（执行核心唯一、strategies 不 import ml 等）。

### 3.1 core（Layer 0 · 基础）

**现状**：`__all__`=49，混合了配置、类型、缓存、IC 计算、CLI 呈现工具
（`cli_utils`、`cli_output`、`console` 都在 core 里）。CLI 深导入 149 次/25 条
路径，其中 `core.config` 50 次、`run_context` 19、`field_mapping` 15、
`symbols` 9。

**差距**：
- core 是事实上的"公共走廊"，但没有声明哪些子模块是稳定接口；
- CLI 呈现工具（表格打印、header）放在 Layer 0，等于计算层反向携带了展示层。

**理想接口**：
- 声明四个公开子 API，根 `__init__` 只保留跨层高频类型：
  - `core.config` — 全部路径常量与设置（现状即接口，予以正名）；
  - `core.schemas` — 数据 schema 与字段映射（吸收 `field_mapping`）;
  - `core.run_context` — `init_run_context / get_run_context / has_run_context`;
  - `core.panel` + 根导出 `FactorCache`、`ic_core` 门面。
- **迁出**：`cli_utils`、`cli_output`、`console` → `cli_commands/_console.py`
  （该文件已存在），core 不再包含任何终端呈现代码。
- `symbols`（股票池）保留为 `core.symbols` 公开子 API 或上移至 `data`。

### 3.2 data（Layer 0 · 数据适配）

**现状**：动态 `__all__`；根接口（`get_stock_daily` 等便捷函数）可用，CLI 根
导入 16 次，但另有 10 条深路径（`router`、`event_live`、`news.*`、
`provider_registry`、`theme_provider`）。`__init__` 在 import 时执行
py_mini_racer monkeypatch 与数据源自动初始化（副作用）。

**理想接口**：
- 根导出：`get_stock_daily / get_index_daily / get_valuation / get_index_components`
  等便捷函数 + `DataRouter` + `fetch_event / supported_event_tables`
  （吸收 `event_live`）+ `AbstractDataSource / DataSourceContext`；
- `data.news` 声明为公开子 API（concept_extractor、sector_aggregator、scorers、
  raw_collector 的门面函数）；
- import 副作用改为惰性：monkeypatch 移入首次创建数据源时执行；
- `provider_registry`、`theme_provider` 要么进根导出、要么由消费方
  （theme 管线）下沉后不再需要。

### 3.3 data_download（Layer 0 · 离线下载）

**现状**：`__all__`=2（DataFetcher、DataNormalizer），CLI 实际消费
`fetcher`(7)、`downloader`(2)、`plans`(1)；自带 `cli.py`。

**理想接口**：
- 根导出补齐为消费面：`DataFetcher`、`DataNormalizer`、`build_sync_plan(scope)`、
  `run_sync(plan, *, dry_run)`、`backfill(columns, years)`（plans/downloader 的门面）；
- 删除 `data_download/cli.py`，能力全部经 `analysis-v2 data sync|backfill|auto-update`
  暴露；docstring 中 `python -m ...` 用法同步删除。

### 3.4 indicators（Layer 1 · 技术指标）

**现状**：`__all__`=27，纯函数库，CLI 零直接消费（经 factors/signals 间接）。

**结论**：✅ 无失配。理想接口即现状；文档标注"仅供 factors/signals/timing_engine
消费的内部库，不设 CLI 域"。

### 3.5 factors（Layer 1 · 因子）

**现状**：`__all__`=15，`FactorAPI/FactorResult` 是文档钦定的统一 API，CLI 根
导入 16 次——这是**根接口设计得好、CLI 也真在用**的正面样本。但仍有 24 次
深导入/11 条路径：`expression.safe_eval`(2)、`expression.evaluator`(3)、
`external.*`(4)、`base`(7)、`champion_factors`(2)。

**差距**：`factor expr`（表达式引擎）与 `factor external`（外部因子导入）是
正式 CLI 能力，但其下层符号不在根接口里。

**理想接口**：
- 根导出追加：`compile_expression / eval_on_panel / list_functions`
  （expression 门面）、`import_external_factor / list_external_factors /
  unregister_external_factor`（external 门面）、`FactorRegistry`（自 base 提升）；
- `factors.expression` 声明为公开子 API（mining/evaluation 也消费它）；
- `champion_factors` 归还 mining（它是挖掘产物的消费视图）或进根导出，二选一。

### 3.6 signals（Layer 2 · 信号）

**现状**：`__all__`=210——把 100+ 个信号类全部平铺导出；而 CLI 只用
`signals.base` 的 `SignalRegistry/SignalDetector`（5 次深导入）。**反向失配**：
接口面过大，注册表模式已经使平铺导出没有必要。

**理想接口**：
- 根 `__all__` 收敛为 ~10 个：`SignalBase / SignalDetector / SignalRegistry` +
  服务函数 `list_signals() / detect(name, symbol, **kw) / scan(symbol, **kw)`
  （CLI `signal list|detect|scan` 的直接对应物，把现在散在
  `cli_commands/signal.py` 的取数+循环逻辑下沉进来）；
- 信号类经 `SignalRegistry` 发现，不再作为 import 契约；需要具体类的调用方
  （timing_engine 配置）走 registry by-name。

### 3.7 timing_engine（Layer 2 · 择时）

**现状**：`__all__`=51 且相当完整，但 CLI 根导入为 0，14 次深导入分散在
`runner/engine/output/config/calibrate_pipeline/golden_config` 等 10 条路径；
自带 `cli.py` + `__main__.py`。

**差距**：接口有、没人走——因为 calibrate/golden/replay 的管线函数不在根导出。

**理想接口**：
- 根导出追加管线门面：`scan_once(...)`、`run_live(config)`、
  `run_calibration_pipeline(...)`、`build_golden_config(pipeline_result)`、
  `replay_verify(...)`；
- CLI `timing scan|live|calibrate|golden|replay` 全部改为根导入；
- 删除包内 `cli.py/__main__.py`（能力并入 `cli_commands/timing.py`）。

### 3.8 backtesting（Layer 2 · 回测执行）

**现状**：`__all__`=148；`__init__` docstring 明确"从 `run_strategy_backtest`
开始"。但 CLI：
- `backtest run` 单因子路径调 `single_factor_backtest`（ADR-0005 认定的唯一
  例外引擎）——例外成了 CLI 主路径；
- `run_strategy_backtest / execute_weights` 在 `cli_commands/` **零直接调用**，
  仅经 `strategies.comparison` 间接到达；
- 风控能力（`risk_drawdown/risk_volatility/risk_benchmark/stop_loss`）在包内
  是成套库，CLI `backtest risk` 却只剩凯利公式（其余"整合进 run 输出"后失去
  独立入口）；
- 组合优化/分析走 13 条深路径。

**理想接口**：
- 执行核心三符号作为第一梯队根接口：`run_strategy_backtest`、`execute_weights`、
  `DEFAULT_COSTS`（已导出，需要的是 **CLI 直达命令**，见 4.2 的
  `backtest run --weights`）；
- 分析库分组为三个公开子 API，根 `__all__` 从 148 收敛到 ~30：
  - `backtesting.risk` — drawdown/volatility/benchmark/kelly/stop_loss 门面；
  - `backtesting.optimization` — mean_variance / risk_parity / black_litterman；
  - `backtesting.reporting` — metrics、chart_utils、markdown 报告拼装
    （把 `cli_commands/backtest.py` 里 400+ 行报告拼装逻辑下沉至此）；
- `single_factor_backtest` 保留但在 help 与文档中标注为"事件驱动分位引擎
  （例外路径）"，避免新用户把它当默认。

### 3.9 strategies（Layer 2.5 · 策略）

**现状**：`__all__`=34，registry 符号已在根导出；CLI 仍从
`strategies.registry`（6 次）、`strategies.comparison`（3 次）、
`strategies.legacy.loader`（1 次）深导入。

**理想接口**：现状根接口已够，属于**纯 CLI 侧改造**：
- `cli_commands/strategy_commands.py` 全部改根导入；
- `legacy.loader.load_all_factors` 不是策略接口，CLI 不应触碰——该需求改由
  `factors.FactorAPI` 满足；
- `compare_all` 已在根（惰性 `__getattr__`），维持。

### 3.10 evaluation（Layer 1 · 评估）★ 最高优先级

**现状**：`__all__`=13，文档宣称 UnifiedEvaluator 是唯一入口；实际 CLI
0 根导入、85 次深导入、46 条路径，横跨 `statistics`（含 fast_batch_evaluator、
regime、data_quality、eval_directory…）、`pipeline`（loader、discovery、
market_assessment、cmd_evaluate…）、`reporting`（unified、market_assessment
八件套、factor_report、oos_certificate…）。包内另有 `cli/` 子包。

**差距本质**：`__init__` 导出的是"证书流水线"这一条链，而 CLI 需要的是
statistics/pipeline/reporting 三层的全部编排能力。四层设计（量/判/报/串）
本身是清晰的，缺的是把"串"层正名为接口。

**理想接口**：
- 根 `__init__`：维持证书链 13 符号不变；
- 声明三个公开子 API，各自补齐门面：
  - `evaluation.statistics`：`FactorEval`、`QualityGate`、`batch_evaluate(panels, returns)`
    （fast_batch_evaluator 门面）、`detect_market_state`、数据质量五维评分入口；
  - `evaluation.pipeline`：`load_eval_panel(...)`（loader 门面，CLI 引用 10 次的
    最大热点）、`discover_candidates(...)`、`run_market_assessment(preset, ...)`、
    `evaluate_batch(specs) -> list[FactorCertificate]`；
  - `evaluation.reporting`：`UnifiedEvaluator`（与根共享）、`render_tear_sheet`、
    `render_html_report`、`render_market_assessment(preset_result)`；
- `evaluation/cli/` 整体迁入 `cli_commands/`（或确认为空壳后删除）；
- CLI 涉及 evaluation 的 46 条路径全部收敛到上述 3+1 个入口。**此项完成后，
  架构测试将 evaluation 深导入白名单清零**（见第 6 节）。

### 3.11 factor_batch（Layer 2 · 批量计算）

**现状**：`__all__`=8（run/BatchConfig/BatchResult/store/data 门面），CLI 仅
1 根 + 2 深，基本对齐。遗留：包内 `cli.py + __main__.py`、`backfill.py` 深路径。

**理想接口**：根导出追加 `backfill`（`data backfill` 命令的下层）；删除包内
`cli.py/__main__.py`。其余维持。

### 3.12 mining（Layer 3 · 挖掘）

**现状**：`__all__`=28，但 GA 探索子系统（`explore.config` 7 次、
`explore.batch` 5 次、`explore.seeds` 2 次）与 `factor_panel`、`discovery`
不在根导出——恰好是 CLI `mine ga *`、`mine explore` 的全部下层。

**理想接口**：
- 声明 `mining.explore` 为公开子 API：`ExploreConfig`、`run_explore(cfg)`、
  `run_batch(preset)`、`run_seed_exploration(...)`、`list_results() / clear_results()`；
- 根导出追加：`build_factor_panel`、`discover_recent_factors`（已有）、
  `compute_rank_ic`（研究热点，CLI/脚本高频）；
- **接收迁入逻辑**：`cli_commands/_discover_groups.py`（848 行六阶段管线）→
  `mining/group_discovery.py`；`cli_commands/research.py` 中 GA 编排循环 →
  `mining.explore`（详见 4.3）。

### 3.13 ml（Layer 3 · 机器学习）

**现状**：包 docstring 自标 DEPRECATED，实际主干在 `ml.platform`；根 `__all__`=7
（platform 转发 + MLDataLoader/ModelRegistry）；CLI 12 次深导入/11 条路径
（platform.pipeline.alpha_lab 等）。

**理想接口**：
- 去掉"整包 DEPRECATED"的自我否定（保留 platform 之外旧模块的弃用标注），
  根 `__init__` 正名为 platform 门面；
- 根导出追加：`run_alpha_lab(...)`（alpha_lab 管线门面）、
  `train_and_score(config) -> ml_score_panel`——后者同时是 ADR 规则 3
  （策略经 `ml_score_panel` 依赖倒置消费 ML）的**正式契约命名**；
- 建仓类组件继续遵守 ADR-0005：执行委托 `execute_weights`（已有测试守护）。

### 3.14 scoring（Layer 3 · 资产评分）

**现状**：`__init__` 只有 docstring，**零导出**；CLI 直接 import
`scoring.etf.ETFEvaluator`、`scoring.fund.FundScorer`、
`scoring.portfolio.evaluate_all/render_report`、`scoring.crowding.*`。

**理想接口**（一次补齐即可，改动最小的包）：

```python
# scoring/__init__.py
from .etf import ETFEvaluator
from .fund import FundScorer
from .portfolio import evaluate_all as evaluate_portfolio, render_report
from .crowding import CrowdingAnalyzer  # 以 crowding 实际门面为准

__all__ = ["ETFEvaluator", "FundScorer", "evaluate_portfolio",
           "render_report", "CrowdingAnalyzer"]
```

### 3.15 attribution（Layer 3 · 归因）

**现状**：`__all__`=6 与消费面基本重合，但 CLI 仍深导入 7 条路径，且存在
`attribution/cli.py`（`cli_commands/attribution.py` 只是它的转发壳）。

**理想接口**：
- 根导出追加 `SignalLedger`（signal_ledger 门面，`attribution ledger-*` 两个
  命令的下层）与 `verify_outcomes(...)`（backtest.py 中的事后验证入口）；
- `attribution/cli.py` 的 handler 逻辑上移合并进 `cli_commands/attribution.py`，
  包内不留 CLI。

### 3.16 visualization（Layer 3 · 可视化）

**现状**：`__all__`=97，其中 20+ 是主题常量（颜色、字号）；CLI `viz chart`
仅一条命令、深导入 `visualization.charts` 的 7 个 plot 函数；报告类能力
（TearSheet/HTMLReporter/Markdown）实际经 `research`/`eval` 域消费。

**理想接口**：
- 根 `__all__` 收敛为 ~15：7 个 `plot_*` 函数 + `FactorTearSheet` +
  `HTMLReporter` + `ExcelReporter` + `MarkdownReportGenerator` + `FactorVisualizer`；
- 主题常量退回 `visualization.theme`（内部子模块，不再根导出）；
- viz 域只有 1 条命令不是问题——visualization 本质是被 eval/research/backtest
  报告消费的库，CLI 覆盖率不适用于它。

### 3.17 api（Agent 门面）

**现状**：1,064 行、21 个函数、`do()` 分发 13 个 task；CLI `api` 域用于浏览。
问题：**facade 自带实现**——`_load_specific_factors` 等 ~400 行 parquet 扫描/
列投影/大小写兼容逻辑写在 facade 里，与 `core.FactorCache` 职责重叠。这正是
P-2 的镜像：下层没有好接口，facade 只好自己长出实现。

**理想接口**：
- `api` 收敛为**纯转发 + 文档**（目标 ≤300 行）：每个 task 一行调用下层公开
  接口；
- `_load_specific_factors`（按名列投影加载）下沉为
  `core.FactorCache.load_columns(names, start, end)` —— 这是个通用能力，
  脚本缺口分析（cli_gap 文档）里 281 个直读 parquet 的脚本都需要它；
- `do()` 的 task 注册表与 `cheatsheet`/`api` 域共享同一份元数据，避免三处
  各自维护清单。

---

## 4. CLI 层理想结构

### 4.1 域整合：23 → 12 + 显式别名机制

**目标域集**（正名）：

| 域 | 吸收/裁撤 | 说明 |
|----|----------|------|
| `data` | 吸收 `dim`（维度缓存本质是数据构建） | Layer 0 |
| `factor` | 裁撤其下评估类命令（`eval/eval-by-index/full-report` 让位给 eval 域）；`factor factor-batch` 更名 `factor batch` | Layer 1 |
| `eval` | 吸收 `research`（html-report/tear-sheet/dedup/pipeline 本就是同一批 handler）；`eval evaluation *` 扁平化为 `eval certify/ledger/submit/...` | Layer 1/3 |
| `signal` | 正名；`timing signal` 降级为别名 | Layer 2 |
| `timing` | 去掉内嵌 signal 子树（走别名） | Layer 2 |
| `backtest` | 新增 `run --weights`（直达执行核心）；`risk` 恢复 drawdown/vol/benchmark 子命令 | Layer 2 |
| `strategy` | 吸收 `beta`、`etf`、`fusion`（三者都是"策略构建与对比"）；`etf run/score` 保留为 `strategy etf *` | Layer 2.5 |
| `mine` | 维持（weekly/ga/lab/ml/discover-groups） | Layer 3 |
| `market` | 吸收 `assess-run`（=`market assess --preset`）、`theme`、`attribution`（三者都是市场研究/验证域）；`market score` 降级为 `score` 的别名 | Layer 3 |
| `score` | 正名（独立域，市场评分是高频入口） | Layer 3 |
| `viz` | 维持 | Layer 3 |
| `dev` | 归拢元命令：`doctor`、`task`、`cheatsheet`、`api`（浏览） | 工具 |

**别名机制**：新建 `cli_commands/_aliases.py`，声明式注册
`ALIASES = {("timing","signal"): ("signal",), ("market","score"): ("score",), ...}`，
由框架统一挂载并在触发时打印一行
`hint: 'analysis-v2 timing signal' 已更名为 'analysis-v2 signal'`。
**禁止**再以 `from .research import _cmd_xxx` 的私有符号方式复用 handler。

### 4.2 命令三层规范

```
register(subparsers)        # 只做 argparse 声明，≤1 屏
    └─ _cmd_xxx(args) -> int|CommandResult   # 薄 handler：参数归一 → 调下层 → 呈现
           └─ analysis_v2.<pkg> 公开接口      # 全部业务逻辑
```

硬性约束（进架构测试）：
1. handler 内**禁止** `import pandas/numpy` 做计算（读文件转格式给下层除外，
   白名单方式递减存量）；
2. `cli_commands` 对每个包的 import 必须命中该包声明的公开入口
   （根 `__init__` 或 ≤3 个公开子 API）；
3. 返回值统一 `CommandResult`（沿用 interface_standardization_design.md，
   该方案至今未落地，并入本计划 P3）。

### 4.3 research.py 拆迁清单（4,213 行 → 预计 <400 行）

| 现驻留 | 迁往 | 对应 CLI 命令 |
|--------|------|--------------|
| GA 探索编排（`_cmd_ga_explore_*` 的循环体） | `mining.explore` | `mine ga *` |
| 冠军管理/同步逻辑 | `mining.champion_registry` 门面 | `mine champions/sync` |
| 表达式文件评估（IC 循环 + Evaluator 调用） | `evaluation.pipeline.evaluate_batch` | `mine eval` |
| walk-forward 验证循环 | `mining.walk_forward_eval`（已有，补门面） | `mine validate` |
| ensemble 回测 | `mining.composite_optimizer` + `backtesting` | `mine ensemble` |
| ML 训练编排 | `ml.train_and_score` | `mine ml` |
| html-report/tear-sheet/dedup 拼装 | `evaluation.reporting` | `eval/research *` |
| weekly 管道 | `mining.orchestrator` | `mine weekly/full` |

同规格处理：`_discover_groups.py` → `mining/group_discovery.py`；
`theme.py` 五阶段管线 → `evaluation/market_assessment`（或独立 `theme` 包，
与 `core.theme_config/theme_cache`、`data.theme_provider` 一并归户）；
`data.py` 的 schema 修复/审计 → `core.store`；`pipeline/` 后台 workflow 引擎 →
`core.workflow`（或评估后删除——若只有 cli_test 在用）。

---

## 5. 横向修复项（小而明确）

| # | 项 | 动作 |
|---|----|------|
| H-1 | `cli_commands/theme.py.bak2` | 删除 |
| H-2 | `cli.py`/`cli_commands/__init__.py` docstring 域数量 | 与 `_DOMAIN_SPECS` 同源生成或改为不写死数字 |
| H-3 | CLAUDE.md 目录树 `analysis_v2/docs/` | 更正为根 `docs/` |
| H-4 | `data qa spot` vs `spot-check` | 后者转别名机制 |
| H-5 | 包内 5 个平行 CLI 入口 | 按 3.3/3.7/3.10/3.11/3.15 收编后删除 |
| H-6 | `data/__init__` import 副作用 | 惰性化 |
| H-7 | family_map.json 缺失时启动即打 WARNING | 降为 DEBUG 或首次使用时提示 |

---

## 6. 守护措施（新增架构测试）

在 `tests/test_architecture.py` 追加（均采用"存量白名单 + 只减不增"模式，
与现有 `test_no_new_spearmanr_ic` 同风格）：

```python
def test_cli_imports_only_public_api():
    """cli_commands 对每个包的 import 必须命中公开入口白名单。

    公开入口 = 包根 + 各包声明的公开子 API（evaluation.statistics/
    pipeline/reporting、mining.explore、data.news、core.config/schemas/
    run_context/symbols、backtesting.risk/optimization/reporting）。
    存量违例记录在 _CLI_DEEP_IMPORT_BASELINE，新增即红。
    """

def test_no_parallel_cli_entrypoints():
    """analysis_v2 包内不得存在 cli.py/__main__.py（cli_commands 除外）。"""

def test_no_private_handler_sharing():
    """cli_commands 模块间不得 import 其他模块的下划线符号（_cmd_*）。
    别名一律走 _aliases.ALIASES。"""

def test_cli_handler_no_heavy_logic():
    """handler 模块 pandas/numpy 调用点数不得超过 baseline（只减不增）。"""

def test_domain_count_matches_docstring():
    """cli_commands/__init__ 文档中的域清单与 _DOMAIN_SPECS 一致。"""
```

---

## 7. 分阶段迁移计划

**P0 — 止血与正名（~1 周，无行为变化）**
1. 落地 6 条守护测试的 baseline 版（冻结现状，新增违例即红）；
2. H-1~H-4、H-7 小修；
3. 补 `scoring/__init__` 导出（3.14，五行改动）；CLI score 改根导入。

**P1 — 包根接口补齐（~2 周，逐包 PR）**
按失配严重度排序：evaluation（3.10）→ mining（3.12）→ timing_engine（3.7）→
data_download（3.3）→ ml（3.13）→ factors（3.5）→ attribution（3.15）→
signals 收敛（3.6）→ visualization 收敛（3.16）。
每包一个 PR：补门面 → CLI 改公开入口 → 从 baseline 划掉对应白名单条目。

**P2 — 域整合与业务逻辑下沉（~4 周）**
1. `_aliases.py` 机制 + 23→12 域整合（用户可见变化，别名期 ≥2 个版本）；
2. research.py / _discover_groups.py / theme.py / data.py 按 4.3 拆迁；
3. `backtest run --weights` 直达 `run_strategy_backtest`；`backtest risk`
   恢复 drawdown/volatility/benchmark 子命令。

**P3 — facade 与呈现统一（~2 周）**
1. `api` 收敛为纯转发；`FactorCache.load_columns` 下沉（3.17）；
2. `CommandResult` 全量铺开（interface_standardization_design.md）；
3. 平行 CLI 入口删除（H-5）；`core` 的 cli_utils/cli_output/console 迁出（3.1）。

**完成判据**：
- `test_cli_imports_only_public_api` 白名单清零；
- `cli_commands` 总行数 <12,000（现 29,278）；
- 每个包 `__init__` 的 `__all__` 与"CLI+跨包消费面"一致（脚本可验证）；
- `analysis-v2 <域> --help` 的域数量 = 12 + 别名提示。

---

## 8. 底层视角：包接口之下，还有六项横向能力需要规范化

第 3 节解决的是"每个包导出什么"；但扫描中发现的更深一层问题是：**一批横向
能力（面板、注册表、结果对象、日历等）没有单一权威实现，各包各自长了一份**。
包接口对齐后，如果这些横向能力仍然多源，深导入还会以新的形式长回来。

### 8.1 数据契约（最高杠杆）：把"约定俗成的 DataFrame"升格为显式契约

全系统的数据流实际上只在 5 种面板形态之间流转，但它们目前都是裸
`pd.DataFrame`，约定只活在 docstring 里：

| 契约 | 形态 | 现状约定藏在哪 |
|------|------|---------------|
| `MarketPanel` | date × symbol 的 OHLCV（或单字段宽表） | `evaluation.pipeline.loader.load_close_panel` 等各 loader 的实现里 |
| `FactorPanel` | date × symbol 因子值 | `core.panel.build_factor_panel` docstring（支持 3 种输入格式的兼容逻辑本身就是无契约的代价） |
| `ScorePanel` | date × symbol 模型分（`ml_score_panel`，ADR 规则 3 的载体） | 只有 ADR 文字，无代码级校验 |
| `Weights` | date × symbol 目标权重 | `execute_weights` 签名 |
| `ReturnsPanel` | date × symbol **当日**简单收益 | `execute_weights` docstring 的一句 "not forward returns" —— 用错（传成前向收益）不会报错，只会静默产生错误回测结果 |

**规范化方案**：不引入新类型系统（保持 DataFrame 直传），在 `core/contracts.py`
定义 5 个契约的**规格常量 + 校验器**：

```python
# core/contracts.py
def validate_weights(df: pd.DataFrame) -> pd.DataFrame: ...
def validate_returns_panel(df: pd.DataFrame, *, forward: bool = False) -> ...
def validate_factor_panel(df: pd.DataFrame) -> pd.DataFrame: ...
# 校验 index 为 DatetimeIndex、columns 为规范化 symbol、dtype、NaN 策略；
# 各执行入口（execute_weights、UnifiedEvaluator、fusion.combine）在入口处调用。
```

这是全文杠杆最高的一项：**第 9 节的业务收敛之所以可行，前提就是这 5 个契约
成为标准**——所有包的接口届时自动变成"契约之间的函数"。

### 8.2 面板加载：≥5 套独立实现收敛为 2 个原语

现存至少五处互不知晓的面板加载实现：

1. `evaluation/pipeline/loader.py` — `load_close_panel / load_factor_panels`
   （+ chunked 变体共 6 个方法，CLI 引用 10 次的最大热点）；
2. `ml/data_loader.py::MLDataLoader` — `load_factor_panel / load_returns /
   load_ml_dataset`（自述"替代 47+ 手动 parquet 遍历"——它自己是第 48 份）；
3. `mining/factor_panel.py` — `build_factor_panel / list_available_factors_in_range`；
4. `api/__init__.py::_load_specific_factors` — 含独立的列投影与大小写兼容逻辑（3.17）；
5. `factor_batch/data.py` — 批量引擎自带数据初始化。

**规范化方案**：收敛为两个原语，其余全部改为薄壳并逐步删除：

- `core.FactorCache.load_columns(names, start, end) -> FactorPanel`
  （吸收 api 的列投影实现——它是五份里最完善的）；
- `data.load_market_panel(fields, universe, start, end) -> MarketPanel`。

守护：`test_single_panel_loader` —— 除上述两处外，`analysis_v2` 内不得出现
新的 `pq.read_table/read_parquet` 因子/行情读取（存量白名单只减不增）。

### 8.3 注册表：10+ 个 Registry、两处同名冲突、一处 vendor 复制

扫描到的注册表：`factors.base.FactorRegistry`、
`evaluation.statistics.registry.FactorRegistry`（**同名不同物**——后者实为
"带版本管理的因子存储"）、`SignalRegistry`、`StrategyRegistry`、`GateRegistry`、
`SourceRegistry`、`mining.ChampionRegistry`、
`ml.platform.registry.ChampionRegistry`（**注释自认 vendored copy**，复制目的
是打破 platform→mining 依赖）、`ModelRegistry`、`ComponentRegistry`、
`data.provider_registry`。

**规范化方案**：
1. `SignalRegistry`、`GateRegistry` 已继承 `core` 的通用 `Registry` 基类——
   将该基类正名为 `core.component.Registry` 公开接口，其余注册表逐个迁移到
   统一协议（`register / get / names / by_group`）；
2. 同名冲突消歧：`evaluation.statistics.registry.FactorRegistry` 更名
   `VersionedFactorStore`（它是存储不是注册表）；
3. vendor 复制归源：`ChampionRegistry` 下沉到无依赖的中立层（其存储路径已
   用 `core.config`，下沉 `core` 或独立 `registry_store` 皆可），mining 与
   ml/platform 都从单源 import——vendor 的动机（斩断 platform→mining）通过
   下沉解决而不是复制解决。

### 8.4 结果对象：20+ 个 `*Result` dataclass 无统一信封

`ScanResult`、`ExecutionResult`、`BacktestResult`、`FactorResult`、
`WalkForwardEvalResult`、`ComparisonReport`… 散布在 20+ 文件，序列化方式
（`to_dict`/`asdict`/手写 json）与落盘路径各不相同，导致每条 CLI 命令的
"呈现层"都要手写一遍（这正是 cli_commands 膨胀到 2.9 万行的微观机制）。

**规范化方案**：`core/result.py` 定义最小协议（不强制继承，鸭子类型 + 协议校验）：

```python
class ResultEnvelope(Protocol):
    def to_dict(self) -> dict: ...          # 结构化输出（--json 直接用）
    def summary(self) -> str: ...           # 单行结论
    def save(self, dir: Path) -> list[Path]: ...  # 落盘（用 run_context 路径）
```

CLI 的 `--json` / 表格呈现 / `CommandResult.output_paths` 都从这一协议派生，
每个 handler 的呈现代码从"手写"变成"一次实现的通用渲染器"。

### 8.5 交易日历：无权威实现

没有独立的 calendar 模块；交易日处理散落在 `core/utils.py` 与四个数据
adapter（akshare/tushare/baostock/eastmoney）各自的实现里。回测的
`execution_lag`、评估的前向收益对齐、同步计划的"缺失日期"计算都隐式依赖
"什么是交易日"，目前各处答案可能不一致。

**规范化方案**：`core/calendar.py` — `trading_days(start, end)`、
`next_trading_day / prev_trading_day`、`is_trading_day`，数据源仅作为日历的
后端；adapter 内的日历逻辑改为调用它。

### 8.6 已经做对、只差"正名"的横向能力

这三项已有单一权威实现，只需在文档与守护测试中确认地位，防止回潮：

- **IC 计算** `core.ic_core`（12 个函数覆盖 IC/IR/显著性/衰减/半衰期），
  已有 `test_no_new_spearmanr_ic` 守护 ✅；
- **成本模型** `backtesting.cost_model.DEFAULT_COSTS`，已有一致性测试 ✅；
- **表达式引擎** `factors/expression/`（factor_batch 的私有求值器已摘除导出），
  差一条守护测试：包外不得出现新的表达式求值实现。

---

## 9. 业务视角：把下层能力收敛到"九个动词 + 五个契约"

### 9.1 业务旅程与动词映射

上层业务（研究员/Agent）的真实工作流是两条链：

**研究闭环**（日频/离线）：
取数 → 算因子 → 评估 → 挖掘 → 融合 → 建仓 → 回测 → 报告

**盯盘闭环**（实时/半实时）：
扫信号 → 择时决策 → 市场评估/评分 → 归因

185 个 CLI 命令、api.do() 的 13 个 task、569 个历史脚本，本质上都是这两条链
的参数变体。收敛目标：**每个环节一个动词、一个下层公开入口、输入输出全部
落在 8.1 的五个契约上**：

| # | 动词 | 签名（契约层面） | 唯一下层入口 | 现状对应 CLI |
|---|------|-----------------|-------------|-------------|
| 1 | `load` | `(universe, fields, start, end) -> MarketPanel` | `data.load_market_panel` | `data fetch/sync` |
| 2 | `compute` | `(factors\|expr, MarketPanel) -> FactorPanel` | `factors.FactorAPI` | `factor pool/series/expr` |
| 3 | `evaluate` | `(FactorPanel[], ReturnsPanel) -> EvalReport/Certificate` | `evaluation.pipeline.evaluate_batch` | `eval *` |
| 4 | `mine` | `(ExploreConfig) -> FactorPanel 候选 + 报告` | `mining.explore.run_explore` | `mine *` |
| 5 | `combine` | `(FactorPanel[], method) -> FactorPanel` | fusion 门面（现 `cli_commands/fusion.py` 下沉） | `fusion combine` |
| 6 | `build_weights` | `(strategy\|ScorePanel, FactorPanel[]) -> Weights` | `strategies`（含 ml_score_panel 依赖倒置） | `strategy run` 的前半段 |
| 7 | `backtest` | `(Weights, ReturnsPanel) -> BacktestResult` | `backtesting.execute_weights / run_strategy_backtest` | `backtest run` |
| 8 | `scan` | `(symbols, signals) -> ScanResult` | `signals` 服务函数 + `timing_engine.scan_once` | `signal/timing *` |
| 9 | `report` | `(ResultEnvelope) -> artifacts` | `visualization` + `evaluation.reporting` | `viz/research *` |

市场评估与评分（`market/score` 域）是 3+9 的组合应用（评估市场维度 → 报告），
归因（`attribution`）是 7+9 的组合，不单设动词。

### 9.2 收敛的抓手是契约，不是门面

关键判断：**收敛失败的原因从来不是"缺一个统一函数"，而是"缺统一的数据形态"**。
`api.do()` 已经尝试过动词化（13 个 task 名与上表高度重合），但因为没有契约，
它只好自带 400 行加载实现（3.17），退化为第 18 个包而不是门面。反面教材即
最好的论证。

因此实施顺序必须是：

1. **契约先行**（8.1 落地，P1 前置）——五个 validate 函数 + 各执行入口接入；
2. **动词绑定唯一入口**（第 3 节各包门面就位后，上表第 4 列全部可用）；
3. **api.do() 重写为纯分发**：`do(verb, **kw)` 一行转发到上表入口，任务注册
   表与 `cheatsheet`、`dev api` 域共享同一份元数据；
4. **CLI 变成动词的参数化壳**：12 个域中，`data/factor/eval/mine/fusion/
   strategy/backtest/signal/viz` 九个域的主命令与九个动词一一对应；域内其余
   子命令是动词的预设参数组合（preset），不再是独立代码路径。

### 9.3 收敛后的分层图景

```
业务面   api.do(verb)  /  analysis-v2 <domain> <cmd>     ← 只做分发与呈现
动词层   load compute evaluate mine combine build_weights backtest scan report
契约层   MarketPanel · FactorPanel · ScorePanel · Weights · ReturnsPanel
                （+ ResultEnvelope 输出信封）
包层     data factors evaluation mining strategies backtesting signals viz …
                （每包 1 个根接口 + ≤3 个公开子 API，第 3 节）
横向层   FactorCache/load_columns · Registry 协议 · ic_core · cost_model ·
         calendar · contracts（第 8 节）
```

对第 7 节迁移计划的补充：
- **P1 前置**新增 8.1（契约与校验器）与 8.2（面板加载收敛）——它们是
  evaluation/mining 门面工作的地基；
- **P2** 追加 8.3（注册表归一）与 8.5（日历）；
- **P3** 的 api 收敛按 9.2 步骤 3 执行；8.4（ResultEnvelope）与
  CommandResult 铺开合并为同一批改动。
- 新增守护测试：`test_single_panel_loader`、`test_no_duplicate_registry_names`、
  `test_execution_entry_validates_contracts`。

---

## 附录 A：现状完整命令树（185 节点，2026-07-15 采集）

<details><summary>展开</summary>

```
data                meta(list-sources|list-providers) fetch event sync qa(quality|validate|compare|spot|scan|spot-check|inventory|availability) backfill auto-update pool fix freshness refresh-symbols audit
factor              pool composite api series expr eval eval-by-index list audit info full-report diagnose cluster factor-batch external(import|list|unregister)
eval                run eval-by-index full-report html-report tear-sheet dedup comprehensive evaluation(evaluate-batch|list|submit|ledger|baseline|scan|comprehensive)
mine                weekly run eval champions sync explore validate ensemble ml full ga(run|batch|seeds|list|clear|backtest|vectorbt) discover-groups lab(run|eval|list|promote|backtest|report)
backtest            run optimize analyze risk report strategy-a
timing              scan live calibrate golden replay signal(list|detect|scan|entry-overlay)
signal              list detect scan entry-overlay          # ≡ timing signal
market              state(report|run) assess dims news(discover-concepts|sector-rank|collect-raw|afterhours-scan|concept-heat) score(etf|fund|portfolio|crowding) sentiment(collect|verify|s1|s2|cross-section|real-data|tushare) assess-run
viz                 chart
theme               verify list info cache backtest
attribution         record verify report ledger-backfill ledger-report
research            html-report tear-sheet dedup pipeline    # ⊂ eval
assess-run                                                  # ≡ market assess-run
beta                run list etf-alpha
cheatsheet          —
api                 —
doctor              —
task                create list
dim                 list build scores
etf                 run score backtest
strategy            list run compare add
fusion              combine compare
score               etf fund portfolio crowding             # ≡ market score
```

</details>

## 附录 B：CLI 深导入热点 TOP15（路径 / 次数）

```
core.config 50 · core(根) 27 · core.run_context 19 · factors(根) 16 · data(根) 16
core.field_mapping 15 · backtesting(根) 11 · evaluation.pipeline.loader 10
core.symbols 9 · evaluation.statistics 8 · mining.explore.config 7 · factors.base 7
data_download.fetcher 7 · data.router 7 · api(根) 7
```

（全量明细可用第 1 节的扫描脚本随时重采，建议做成 `dev` 域下的
`analysis-v2 dev import-audit` 供守护测试复用。）
