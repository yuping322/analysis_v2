# analysis_v2/factors 非因子代码全量清单

> **范围**：`analysis_v2/factors/`（~160 文件 / ~80k 行）中所有**非 `FactorBase` 因子类定义**的类、函数、常量与注册副作用。
> **排除**：继承 `FactorBase / VectorizedFactorBase / ExpressionFactor / CrossSectionalFactor /
> MacroFactorBase / PanelFactorBase / DefenseBatchFactor / IndicatorFactor /
> CompoundExpressionFactor`（含各文件私有基类如 `PCAFactorBase`、`_ChipFactorBase`、
> `SalienceSTRFactorBase`、`NetworkCentralityBase`、`_NewsFactorBase`）的因子类。
> 同时排除 **FactorBase 实现依赖**：`base.py` 内的 `FactorRegistry`/`AliasConflictError`/`FactorComputeError`、
> `factory.py` 的 `IndicatorFactor` 及其注册机制。
> **方法**：10 个子代理按文件分组逐文件 `rg -n "^class |^def "` 枚举 + 跨包消费者 grep，分 10 组并行产出。
> **判定码**：`(1)` 合法放在 factors/（因子基建）；`(2)` 独立子系统（可抽为独立包/目录）；
> `(3)` 放错位置（应属 data/core/evaluation/backtesting/timing_engine/strategies/indicators/…）；`(4)` 其他（死代码/重复/待清理）。

## 0. 结论速览

| 类别 | 规模 | 判定 |
|---|---|---|
| B. `expression/` 表达式引擎 | ~12 文件，独立 DSL | `(1)+(2)` 合法但可抽为 `analysis_v2/expression/` |
| C. 批量计算/管道/预处理 | batch_compute, pipeline, preprocess, transforms | `(1)` 为主，混入 2 个数据层文件 |
| D. API/冠军/外部导入/工具 | api/, champions/, external/ + 4 工具文件 | 混合：3 个明显放错 |
| E. `etf_timing/` | ~30 文件 | `(4)` 半完成迁移：数据层倒置 + 7 个重复 |
| F. `defense_*`/`strategy_*` | 18 文件 | `(1)` 为主；`strategy_b.py` 双份拷贝 |
| G. 量价/QLIB/风险 | 23 文件 | `factor_momentum`/`risk.py`/`industry.py` 放错 |
| H. 新闻/情绪/分析师/宏观 | 22 文件 | `(1)` 为主；3 文件绕过 data 层裸读 |
| I. 日内/行为/另类资产 | 22 文件 | `(1)` 为主；`cb_factors`/`cta_factors` 资产类边界 |
| J. 组合/生产/AI/冠军 | 26 文件 | 混合；多处 import 副作用与漂移 |

**最高优先级问题**（详见 §12）：
1. 分层倒置：`orthogonalize.py` 被 `core/factor_correlation.py`（Layer 0）反依赖；
   `etf_timing/_data_loader.py` 被 `strategies/` 反消费。
2. 双份拷贝：`strategy_b.py`、`quant_lab/` 与 `ml/platform/` 完全重复。
3. 纯数据层混入：`_data_loaders.py`、`batch_compute/raw_formatter.py`、`dragon_tiger.py`、
   `consensus_revision.py`、`sector_news_factors.py`。
4. 纯工具/死代码：`factor_doc_tool.py`、`run_validation.py`、`task_plan.py`、`aliases_v2.py`、`processors.py`。
5. 功能错位：`factor_momentum.py`（→evaluation）、`risk.py`（→backtesting）、`exclusion/st_filter.py`（→screening）。

---

## 1. 因子基类谱系（排除项，仅存档）

| 文件 | 基类 | 说明 |
|---|---|---|
| `base.py` | `FactorBase(ABC)` | 全部因子的根 |
| `base.py` | `VectorizedFactorBase(FactorBase)` | 面板向量化基类 |
| `base.py` | `ExpressionFactor(FactorBase)` | 表达式因子 |
| `base.py` | `CrossSectionalFactor(FactorBase)` | 截面变换因子（cs_transform） |
| `base.py` | `FactorRegistry` / `AliasConflictError` / `FactorComputeError` | **实现依赖，跳过** |
| `factory.py` | `IndicatorFactor(FactorBase)` | 任意 callable → 因子适配器 |
| `macro_base.py` | `MacroFactorBase` / `MacroSensitivityBase` | 宏观广播因子 |
| `panel_base.py` | `PanelFactorBase` | 面板因子 |
| `defense_panel_base.py` | `DefenseBatchFactor` | defense 主题面板批量基类 |
| `compound.py` | `CompoundExpressionFactor` | 复合表达式因子（含 `GPERFactor`/`PBRoeFactor`） |

---

## 2. Group A — expression/ 表达式引擎 + custom/compound/factory

`expression/` 是完整自包含 DSL：lexer（`lexer.py`）→ 递归下降 parser（`parser.py`）→ AST/compiler（`compiler.py` +
`FormulaNode.to_python`）→ 双前端 evaluator（`evaluator.py`：Python 表达式 + 麦语言 + 面板三入口）+
~170 函数注册表（`EXPRESSION_FUNCS`）+ 单票 Phase-2 算子（`phase2_ops.py`）+ 面板包装（`panel_phase2.py`）+
安全沙箱（`_SafeNumpyNamespace`/AST 黑白名单）+ 可选 numba kernel（`_numba_kernels.py`）。

### A. 非因子类

| file:line | name | purpose | 判定 |
|---|---|---|---|
| expression/parser.py:8 | `FormulaNode` | 麦语言 AST 节点（`to_python()` 翻译、`_OP_MAP`/`_COLUMN_MAP`） | `(1)` 引擎内部类型 |
| expression/evaluator.py:93 | `_SafeNumpyNamespace` | 白名单 numpy shim，注入 eval 沙箱 | `(1)` |
| expression/_numba_kernels.py:18 | `decay_linear_roll` | numba 滚动线性衰减核 | `(1)` |

### B. 模块级函数

- **lexer**：`tokenize`(:128)、`TOKEN_RE`、`TOKEN_SPEC`、`FUNCTIONS`(~75 函数名)
- **parser**：`parse`(:85)、`_COMPARE_OPS/_ARITH_OPS/_TERM_OPS`
- **compiler**：`compile_formula`(:21)、`validate_formula`(:34)、`get_available_functions`(:85)、`_KNOWN_COLUMNS`
- **compute**：`compute_formula`(:18) —— 分解 (date,symbol) 面板逐票求值再合并
- **evaluator**：`build_context`(:118)、`_validate_ast`(:267)、`evaluate_expression`(:282)、`evaluate_formula`(:339)、
  `is_safe`(:408)、`evaluate_panel_expression`(:431，~60 内联 panel 算子)、`safe_dict`、`_RESERVED/_UNSAFE_FUNC_NAMES/_AST_FORBIDDEN`
- **functions.py**：`EXPRESSION_FUNCS`(:673) —— 引擎**唯一真源**（SMA/EMA/MACD/RSI/ATR/BBANDS/CCI/ADX/KDJ +
  ts_* 时序 + rank/zscore 截面降级 + trade_when/boll/adv 特殊 + 全部合并 `PHASE2_FUNCS`）
- **phase2_ops.py**：`PHASE2_FUNCS`(:261)（ts_skewness/kurtosis/ir/backfill/regression、normalize/quantile/pasteurize/bucket、
  vector_neut/group_neutralize/indneutralize、vec_avg/sum/min/max 等 ~45）
- **panel_phase2.py**：`panel_*` 系列面板算子
- **cross_sectional_ops.py**：`cs_rank/zscore/sum/mean/std/quantile`（**孤儿**：未进注册表，仅测试引用）
- **safe_eval.py**：废弃兼容 shim（re-export 旧 `formula/safe_eval` API）

### C. 关键判定

- **`expression/` 整体** `(2)`：不依赖 base.py，依赖方向是 base→引擎；被 `analysis_v2/__init__.py:181`、
  `evaluation`、`api.py` custom_factor、qsearch 直接消费 → 抽为顶层 `analysis_v2/expression/` 零风险。
- **`_expression_suite.py`** `(3)`：199 条 QuantGPT 语料 + mock + pytest 参数化，**测试代码混进生产包** → 应移 tests/。
- **`cross_sectional_ops.py`** `(4)`：与 evaluator/panel_phase2 内截面数学重复，孤儿 → 合并或删除。
- **`custom.py:431 get_single_factor_list`** `(4)`：JQ 风格按注册表算面板的胶水，与 `FactorCache`/`compute_batch` 重复。
- **`compound.py`** `(1)`：`resolve_dependencies`/`_check_dependency_cycles`/`register_missing_dependency`/模式解析器全是
  CompoundExpressionFactor 的必要基建，`resolve_dependencies` 升为包级公共 API —— 模型样例。
- **`factory.py`** `(1)`：`create_factor`/`register_all_talib`/`_infer_talib_inputs`/talib 元数表 = 注册/构造管线。
  `register_factor`(:307) 已废弃 → 可删。

---

## 3. Group B — batch_compute/ + pipeline + preprocess + transforms（纯基建，零因子类）

### A. 非因子类

| file:line | name | purpose | 消费者 | 判定 |
|---|---|---|---|---|
| _panel_ctx.py:87 | `PanelContext` | 向量化批量引擎缓存脊柱：OHLCV 数组 + ~40 派生指标 memoize + 6 类非行情缓存；线程安全 lazy | ~60 因子模块 | `(1)` 合法 |
| _panel_ctx.py:924 | `LazyPanelCtx` | 惰性单例 + 全局 batch ctx 注册表 | factor_batch 管线 | `(1)` |
| pipeline.py:46/54 | `PostProcessStep` / `FactorPipeline` | **legacy** 批量编排（category→registry→winsorize/neutralize/standardize/ffill） | `factors/api/query.py`、ml platform | `(2)` 与 `factor_batch/` 历史双入口 |
| preprocess.py:369 | `Preprocessor` | 统一预处理门面（series/截面/panel 变体） | 包级导出 | `(1)` |
| processors.py:23 | `CrossSectionalProcessor` | 静态方法门面 | **零消费者** | `(4)` 孤儿，删除候选 |
| context.py:18 | `DataContext` | 列向量容器 + group_labels | factor_batch 兜底 | `(1)` 低价值 |

### B. 模块级函数

- **transforms.py**：`rank`/`zscore`/`winsorize`/`neutralize`/`rank_pct`/`rank_standardize_with_fill`/`zscore_cross_section`（包级惰性导出）
- **preprocess.py**：`winsorize_series/standardize_series/neutralize_series/cross_sectional_rank/…`；
  `postprocess_factor_df`(:484) **零消费者死代码**；panel 函数已规范委托 `core.preprocess`（re-export=兼容 shim）
- **cross_section_ops.py**：`cross_rank/cross_zscore/negate/safe_rank/build_composite/ind_neutralize/rolling_*`
  —— 被 **strategies 层**（`strategies/production/c7.py`、`regime/*`、`composite/combined.py`）广泛消费 `(2)`
- **orthogonalize.py**：`orthogonalize`(PCA/Gram-Schmidt/Cholesky) —— **`core/factor_correlation.py` 反依赖 → `(3)` 违反分层**
- **cross_sectional_transforms.py**：`CROSS_SECTIONAL_REGISTRY` + 纯变换 + `transform_value_residual`/`transform_ff3`
  （内嵌**逐 symbol 逐 date** `get_financial`/`get_valuation` + statsmodels OLS → `(3)` 数据访问泄漏）
- **_vectorize.py**：`get_or_create_ctx`（内嵌 `data_source.get_stock_daily` 抓取 → `(3)` 子集）、`vec_to_wide`、`panel_to_row_array`
- **_data_loaders.py**：`load_financial/valuation/broadcast/events/industry/analyst_columns` + 对齐 helper
  —— **纯数据获取/对齐 → `(3)` 应属 data/**
- **batch_compute/panel_compute.py**（2328 行，无因子类）：`_GROUP_SPEC`(18 组)→`_COLUMN_REGISTRY`，18 个 `compute_*_factors`
  向量化因子列定义 —— **因子定义的向量化形态** `(1)`；迁移自 factor_batch 以打破 `factor_batch→external_meta` 反向依赖
- **batch_compute/raw_formatter.py**：`batch_format_raw_data`/`format_raw_data` + 直捅 **`SessionDataSource` 私有缓存**
  （`ds._daily/_valuation/_raw_cache/_industry`）→ `(3)` 最强烈的放错候选

### C. 判定汇总

| 项目 | 判定 |
|---|---|
| `_panel_ctx.py`/`_vectorize.py`/`panel_compute.py` | `(1)` 因子引擎核心 |
| `pipeline.py`（FactorPipeline） | `(2)` legacy，与 `factor_batch/` 重叠 |
| `transforms.py`/`cross_section_ops.py`/`preprocess.py` | `(2)` 与 core/preprocess 三者重复同一截面数学，合并候选 |
| `_data_loaders.py`/`raw_formatter.py` | `(3)` → data/（需参数化 `factors.financials` 规范化器依赖） |
| `processors.py` | `(4)` 零消费者孤儿 |
| `orthogonalize.py` | `(3)` core 反依赖，需修复方向 |

---

## 4. Group C — api/ + champions/ + external/ + 工具文件

### A. 非因子类

| file:line | name | purpose | 判定 |
|---|---|---|---|
| api/core.py:22 | `FactorAPI` | 因子统一读 API（get_factors/query/kanban） | `(1)` 合法；kanban/stats 内嵌 dashboard 逻辑偏 visualization |
| api/cached.py:106/327 | `CachedFactorAPI`/`CachedQueryBuilder` | 磁盘缓存版读 API（走 core.cache.FactorStore） | `(1)`；与 `core.FactorCache` 读路径重复 |
| api/query.py:16 | `QueryBuilder` | 链式构建器，委托 FactorPipeline | `(1)` |
| api/result.py:16 | `FactorResult` | DTO：to_wide/to_long/to_panel/summary | `(1)` |
| champions/champion_registry.py:24/65 | `ChampionFactor`/`ChampionRegistry` | 冠军因子持久化注册表 + 晋升生命周期 | `(2)` 独立子系统 |
| champions/champion_certificate.py:32 | `ChampionCertificate` | 证据包（OOS/DSR/PBO/中性 IC 门） | `(2)` |
| champions/ingest.py:37 | `IngestResult` | 回灌结果 DTO | `(2)` |
| external/importer.py:16 | `ImportReport` | 外部因子导入统计 | `(1)` |
| external/schema.py:16/12 | `ExternalFactorSpec`/`FactorSchemaError` | 外部因子文档校验 | `(1)` |

### B. 模块级函数 / 常量

- `api/cached.py`：`MULTI_OUTPUT_MAP`（macd/kdj/boll/adx 子列映射）、`_get_default_cache_dir`（绕环引用）
- `champions/ingest.py`：`enrich_champion_certificate`(:159) + 4 个 gate 包装；`_gather_regime_cross` 是 stub（旧 `conditional_ic.regime_bucket_ic` 已删）
- `champions/champion_registry.py:18`：`DEFAULT_CHAMPIONS_DIR = data_cache/champions` —— **硬编码路径，违反 core.config 规范**
- `external/importer.py`：`register_external_factors`(:134) + AST 安全门；`external/__init__.py:_auto_import` **import 时副作用**读外部文件
- `external_meta.py`：`_SCOPE_INFO/_FIELD_INTRO/_TALIB_FUNC/_TALIB_SUBCOL/_MISC_INFO` 元数据表 + `register_all()`(import 时执行)，
  为 `factor_batch/` 产出的 raw_*/talib_* 列挂 `CachedPanelFactor` 元数据 —— `(1)` 桥接，但读了 `panel_compute._GROUP_SPEC` 私有成员
- `_stubs_pending_data.py`：`_PendingDataFactor` + 7 个 stub（专利/ESG 等未接数据源的占位因子，不自动注册）—— `(4)` "roadmap-as-code"

### C. 明显放错的工具文件

| 文件 | 内容 | 判定 |
|---|---|---|
| `aliases_v2.py` | `ALIASES` 表，**无人 import**；真身在 `core/factor_cache.py:_FACTOR_ALIASES`（且比它全） | `(4)` 过期文档 → 删或并入 |
| `factor_doc_tool.py` | AST 文档生成器 + `main()` CLI；无任何 analysis_v2 代码 import | `(3)` → scripts/ 或注册为 `analysis-v2 factor doc-tool` |
| `run_validation.py` | 963 行独立校验脚本（heavy/scheduled/lightweight）+ `sys.modules` mock + `__main__` | `(3)` → scripts/ 或 `analysis-v2 factor validate`；mock 入 tests/ |
| `task_plan.py` | 一次性文档排期 + 模板字符串；无人 import | `(3)` → docs/plans/ 或删 |

---

## 5. Group D — commercial/ + financials/ + valuation/ + composite/ + quant_lab/ + exclusion/

### A. 非因子类

| file:line | name | purpose | 判定 |
|---|---|---|---|
| commercial/factor_mapping.py:10 | `FactorMapping`(dataclass) | 商业源↔我方因子对齐记录 | `(1)` 元数据 |
| financials/_utils.py:79 | `_SerialComputeBatchMixin` | 串行 compute_batch mixin（120s 超时/error_policy） | `(1)` |
| composite/gated_builder.py:29/63/85/220 | `GateCondition`/`GatedConfig`/`GatedCompositeBuilder`/`CompositeSearchConfig` | 门控复合因子构建/搜索引擎 | `(2)` 独立子系统 |
| exclusion/st_filter.py:32 | `STFilter` | **PIT 感知 ST/退市筛选器**（读 st_history 快照） | `(3)` 非因子，→ screening/数据层 |

### B. 模块级函数 / 元数据表

- **commercial**：`register_all()`(import 时经 `factors/__init__` 调用)、`_commercial_utils`(_col/_ttm/_apply_filter 薄包装)、
  `compute_mac_ratio`/`compute_atr_raw`（**纯指标函数 → `(3)` 应属 indicators/**）、`batch_extension`（compute_mac_ratios/apply_alias_mapping）、
  `COMMERCIAL_ALIASES`(~140 条)、`factor_mapping.py` 8 张目录表（TECHNICAL/VOLUME/VALUATION/FINANCIAL/GROWTH/RISK/BENEISH，共 ~1300 行）
  —— 注册元数据，`(1)` 可辩护
- **financials/_utils.py**：`_ttm/_get_col/_get_revenue/_get_total_shares/_calc_yoy_growth`（走 `core.fin_cache`）—— `(1)`
- **commercial_bridge.py**：`_register_all()` 在 **import 时注册 ~200 个表达式桥**（talib/均线/技术/统计/数据）—— `(1)` 桥接
- **valuation/__init__.py**：`compute_valuation_panels`/`_panel_loader` —— 纯面板生产器（注册为因子家在 style_value/defense_dividend）；
  `_VALUATION_COLUMNS` 列映射；**注册表中刻意零因子**，`(4)` "面板生产器伪装成因子包"，需显式标注
- **composite**：`search_composite_factors`/`_cross_sectional_ic`（**重复 `core.ic_core.cross_sectional_ic`**）、
  `dedup_research.py` 权重清单（**被 ml/platform dedup_strategies 消费 → `(3)` 应属 strategies**）
- **quant_lab/**：25 个面板级指标函数（flow/momentum/technical/transform/trend/volatility）—— **与
  `ml/platform/primitives/quant_lab_factors.py` 完全重复，且无人 import → `(4)` 死重复，删或统一**
- **exclusion/st_filter.py**：`is_st`/`st_set_for_date`；硬编码 `data_cache/market_data/meta/st_history`（违反路径规范）

### C. 分层违规

- `composite/regime_alpha.py` **静态 import `evaluation.statistics.regime.classifier`**（Layer 1→Layer 2 上行依赖），
  与 `factors/__init__` 为 champions 精心保留的惰性导入模式相悖 → 应改惰性 import。

---

## 6. Group E — etf_timing/ + etf_alpha_layer + etf_beta_score + vpt_windowed

### A/B. 非因子内容

- **无非因子类**（`_base.py:15/22` `ETFTimingSymbolFactor`/`ETFTimingMarketFactor` 是因子基类）。
  非因子代码全在模块级函数 + 数据加载 + 注册垫片。

| file:line | 内容 | 判定 |
|---|---|---|
| etf_timing/_registers.py:45 | `PROXY = "510300.SH"` —— 全部市场级因子用**单只 ETF 代理**"整个市场" | `(4)` 语义捷径；`cross_sectional=True` 名不副实 |
| etf_timing/_registers.py:48 | `_today_minus` | `(4)` 死代码，无人调用 |
| etf_timing/_registers.py:71-691 | 23 个 `@FactorRegistry.register` 委托类，**复制粘贴 ~46 行 × 5**，只做 `_ensure_start→get_etf_hist→compute_*→_series_tail` | `(4)` 垫片式注册 |
| etf_timing/_data_loader.py | 绕过 `AutoDataSource` 直连 `StoreManager`；复刻 `FactorCache.load_market_panel`；`_read_full_market` 每调用全表扫描；`load_bond_yield` 标注 `→Series` 却返回 DataFrame；**3 个 EventLive 逐日网络循环** | `(3)` **最放错文件**，且被 `strategies/etf_timing_gated.py`、`scripts/data/backfill_index_valuation_dividend_yield.py` 反消费 |
| 31 个裸 `compute_*` | 计算引擎仍在各 domain 文件；注册类只做委托 —— `TestNoBareComputeFunctions` 门从未实现 | `(4)` 双引擎 |
| breadth/money_flow/macro 等 7 个文件 | 与 `market_breadth`/`northbound`/`cross_asset_momentum`/`defense_macro`/`signals/rsrs` **计算重复**（B11 spec §2.1 标"删除"却未删） | `(4)` |
| event/ | 空目录占位 | `(4)` 应删 |
| etf_beta_score.py / vpt_windowed.py | `_load_close_wide`/`_load_wide_panels` 手工 pivot 复刻 FactorCache | `(3)` 子集 |
| etf_beta_score.py 文档字符串 | 引用不存在的 `compute_etf_scores` | `(4)` 过期文档 |

### C. 判定

**`(4)` 半完成迁移**：因子类与基类符合 ADR-0004 留 factors/；但 `_data_loader.py` 应下沉 `data/`（或并入 `FactorCache`），
删 7 个 A 类重复 + 空 `event/`，并按 B11 §6-8 把 `strategies/etf_timing_gated.py` 改走 `FactorRegistry.get()`。

---

## 7. Group F — defense_* + strategy_*

### A. 非因子类（中间基类）

| file:line | name | purpose | 判定 |
|---|---|---|---|
| defense_quality.py:83 / defense_vpin.py:62 / defense_liquidity_ext.py:496 / defense_sentiment.py:465 | `QualityBatch`/`VpinBatch`/`LiquidityBatch`/`SentimentBatch` | 面板组中间基类（承载 `_compute_panels`） | `(1)` 冗余：FactorBase 版与普通类版两种约定并存 |
| defense_dividend.py:126 / defense_value.py:368 | `DividendBatch`/`ValueBatch`（**普通类**） | `_compute_panels` staticmethod 包装 | `(4)` 仅测试引用 |
| defense_value.py:30 | `_ValuePanelFactor` | 5 值因子的抽象批处理基类 | `(1)` |
| defense_fund_flow.py:105 | `_BaseFundFlowFactor` | 5 资金流因子模板 compute | `(1)` |
| defense_macro.py:149/219/244 | `_BaseMacroBetaFactor`/`_BaseSpreadBetaFactor`/`_BaseShiborBetaFactor` | 滚动 β 基类族 | `(1)` |
| defense_sentiment.py:186-244 | `_DefenseStreak*` + 动态 `type()` 铸造 6 个连板类 | 动态注册胶水 | `(4)` 脆弱，建议 6 个显式类 |

### B. 模块级函数

- **defense_panel_base.py 数据胶水**：`safe_div`、`load_ohlcv_panels`(v1 **已废弃**)、`load_ohlcv_panels_v2`、
  `_fetch_event_rows`、`load_event_panel`、`load_money_flow_panel`、`load_industry_close_panel`、`load_macro_ts`、`load_cached_factor_panel`
  —— 面板构建属 theme 因子基建 `(1)`，但多个 `_load_*` 复刻 FactorCache 能力
- 各 domain 纯面板函数：`compute_composite/growth/macro_composite/dividend/event/quality/liquidity/macro/sentiment/value_panels`
- **strategy_a.py**：`_robust_zscore`/`_rank_and_weight`/`_load_financial_factor` 等 —— 因子算法规格，`(1)`
  （真策略 `StrategyA_Base`/`STRATEGY_A_CONFIGS` 已正确位于 `strategies/strategy_a.py`）
- **strategy_a_novel.py**：`_cross_zscore`/`_ind_neutralize` + **权重硬编码进 compute_batch**（0.40/0.30/0.30 等）—— `(4)` 边界案例，
  策略配方烘焙进因子定义
- **strategy_b.py**：**零类、零注册、未挂载**，纯 wide 面板函数库 + `STRATEGY_B_FACTORS` 注册表字典；
  与 `ml/platform/components/factors/strategy_b_factors.py` **1:1 重复**，且 `ml/platform/components/__init__.py` import
  这边、`data_adapter.py` import 另一边 → **split-brain `(3)`**

### C. 判定

- `defense_*` 面板函数 + 加载器：`(1)` 合适；`load_ohlcv_panels` v1 与 `*Batch` 普通类可清。
- `defense_rfscore7.py` import `factors.financials._*` 私有成员：`(4)` 跨模块私有耦合，应公开化。
- `strategy_b.py`：`(3)` 双份拷贝，选定唯一权威（建议 ml/ platform 侧），删除 factors/ 侧。

---

## 8. Group G — technical/momentum/volume/style/qlib/risk/market_breadth/industry

### A. 非因子类

| file:line | name | purpose | 判定 |
|---|---|---|---|
| factor_momentum.py:40 | `FactorMomentumMonitor` | 因子滚动 IC 监控（20/60d）+ 权重调节（pause/×0.5/×0.75）+ HTML 面板 + JSON 状态 + `__main__`；**import 时 `mkdir data_cache/factor_momentum/`** | `(3)` **最强错位**：不产出因子、无人以因子消费 → evaluation/ 或组合权重层 |

### B. 模块级函数

- **同文件私有 helper**（合法，`(1)`）：`technical._plrc_slope`、`momentum._safe_ema`、`volume._get_money_series`、
  `style_growth._find_column/_calc_ttm_growth`、`style_quality._calc_ttm` + 财务列归一化族、`style_value._valuation_fast_path`、
  `size_derived._ols_residual`、`momentum_extended` 基准/形成期/跳过窗常量
- **qlib_alpha.py:24-190 向量化 DSL 算子**：`ts_rank/ts_sum/corr/delta/rank/signed_power/decay_linear/…`（~25 个）+ `ALPHA101_EXPR` 字典 —— `(1)` 可辩护（因子公式注册面），或 `(2)` 可落 indicators/
- **qlib_factors.py**：`create_qlib_factor`/`register_qlib_factors("Alpha158")`（**import 时自注册**）+ `_QLIB_FACTOR_CACHE`
- **technical_talib.py**：~100+ 条 `FactorRegistry.register("talib_XXX", …, inputs=[…], params={…})` **纯注册表**，TA-Lib 可用性门控 —— `(1)`
- **risk.py:34-860 完整 Barra 风格风险模型工具包**：`get_factor_cov`/`_ledoit_wolf_shrinkage`/`_ewma_cov`/`get_factor_variance`/
  `factor_risk_analysis`/`compute_style_factor_returns_real`/`_calculate_factor_exposures`/`portfolio_factor_risk`/`rolling_factor_cov`/
  `eigenvalue_decomposition` + `CNE6_STYLE_FACTORS`/`INDEX_MAP` 常量 —— `(3)` 应属 backtesting/ 或 evaluation/（风险模型），
  与同文件 ~18 个 sharpe/var/skew 因子类混居
- **industry.py**：`SHENWAN_L1_INDUSTRIES`/`CSRC_TO_SHENWAN` 分类表 + `normalize_industry_name`/`is_industry_factor`/
  `detect_unknown_industries` + `INDUSTRY_FACTORS`/`NEUTRALIZE_*` 导出给 preprocess/pipeline —— 分类表 `(3)` 重复数据层
  （`get_industry_classification`/industry meta 已提供）；行业哑变量因子工厂 `_make_industry_class` `(1)` 合法
  ⚠️ 契约漂移：`industry_reversal.py:32` 调 `normalize_industry_name(c, level=…)`，而 `industry.py:158` 签名只有 1 参
- **market_breadth.py**：6 个市场级因子（`zt_count_full_a/adv_decl_ratio/adv_decl_line/trin/mcclellan_*`），
  `compute_batch` 全市场循环产出**单序列**而非逐票 —— `(3)` 更贴 timing_engine/；`_load_breadth_base` 硬编码 `"2018-01-01"→"2025-12-31"` 非 PIT 魔数日期

### C. 判定

| 项目 | 判定 |
|---|---|
| `factor_momentum.py` | `(3)` → evaluation/ |
| `risk.py` 工具包 | `(3)` → backtesting/evaluation 风险模型 |
| `industry.py` 分类表 | `(3)` → data/ 或 core/field_mapping |
| `market_breadth.py` | `(3)` 边界，→ timing_engine/signals |
| qlib 算子 / TA-Lib / qlib 注册表 | `(1)` 因子注册面 |
| `style_quality` 私有 helper 被 `style_value` 复 import | `(4)` 跨文件私有耦合 |

---

## 9. Group H — news/sentiment/analyst/macro/ESG/northbound/money_flow

### A. 非因子类

| file:line | name | purpose | 判定 |
|---|---|---|---|
| shareholder_structure.py:23 | `_SingleSymbolBatchMixin` | 单票批量 mixin | `(1)` |
| news_v2_factors.py:15 | `_NewsFactorBase` | 新闻因子私有基类 | `(1)` |
| investor_attention.py:47 | `_StockCommentSnapshotFactor` | 千股千评快照广播（非历史序列，roadmap 标记） | `(1)` 但数据非历史 |

### B. 绕过数据层裸读的文件（`(3)`）

| 文件 | 问题 |
|---|---|
| `dragon_tiger.py` | **硬编码** `data_cache/market_data/daily/dragon_tiger{,_detail}` 路径读席位数据 |
| `consensus_revision.py` | 裸 `pd.read_parquet` 读 `analyst_forecast` 快照 |
| `sector_news_factors.py` | 目录扫描兜底读 `news_sentiment_daily` |

→ 均应按 AGENTS.md 事件驱动准则改走 `EventLive.fetch()` / `AutoDataSource`。

### C. 其余

- 约 11 个文件（news_*/sentiment/macro*/analyst*/esg*/northbound/money_flow）经 `data_source` 或 ctx 广播取数 —— `(1)` 干净。
- `esg.py`/`investor_attention.py` 用"快照广播"占位（非历史数据）—— 数据缺口标记，非放置问题。
- 消费者：除测试外仅 `etf_timing/_base.py:12`（MacroFactorBase）；其余为注册表叶子。

---

## 10. Group I — intraday + 行为/另类 + vendor

### A/B. 非因子内容

| file:line | 内容 | 判定 |
|---|---|---|
| intraday_utils.py:11 | `ensure_numeric`（14 行，透传 `core.utils`） | `(4)` 冗余胶水，可并入 core |
| capital_gain_overhang.py:23/53 | `_calc_reference_price`/`_cgo_core` | `(1)` 同文件唯一消费者 |
| smart_money_20.py:26 | `_smart_money_q` | `(1)` |
| chip_distribution.py:54 | `_triang_pdf`（numba 三角核） | `(1)` |
| salience_str.py:31/48 | `calc_sigma`/`calc_weight` | `(1)` |
| stock_network_centrality.py:24/37 | `_calc_scc`/`_calc_tcc` | `(1)` |
| buy_sell_pressure.py | `_rolling_vwap`/`_apb_series`/`_buy_pressure` | `(1)` |
| jk2bt.py:20 | `_rank_series`（修复原 lookahead `s.rank` bug） | `(1)`；同类 bug 建议加回归测试 |
| jq.py:21-63 | `cross_rank/cross_zscore/…` re-export + ATR helper + `_register_jq_factors`(86 因子) | `(1)` vendor 移植注册壳 |
| gs_quant_factors.py:21-54 | `gs_sharpe/sortino/omega/var_wrapper` | `(1)` 底层数学在 indicators/，壳在此注册 |
| **cb_factors.py:30-36** | `_CB_DATA_PATH = Path.cwd()/data/cb/cb_daily.parquet`（**cwd 依赖，脆弱**）+ `_load_cb_raw` | `(3)` 不同资产类（可转债）+ 自建 parquet 加载器 |
| **cta_factors.py:27-38** | `_discover_commodities`（15 个期货品种）+ `_load_futures_panels` | `(3)` 不同资产类（期货） |
| guosheng.py:61 | `_col`（列名跨源回退）+ `_apply_filter`（ff3 残差路径 sklearn OLS） | `(1)` |
| cross_section_ops.py:17-40 | `cross_rank/cross_zscore/negate/ind_neutralize` | `(2)` 已被提取；**10+ 外部消费者**（ml/strategies），框架事实中性化入口 |
| cross_sectional_transforms.py | `_cs_rank/_cs_zscore/_cs_regress_residual` | `(1)` |

### C. 判定

- 单家族公式 helper 与因子同文件：`(1)` 正确，避免过早抽取。
- `cb_factors`/`cta_factors`：`(3)` 不同资产类别，因子入注册表合理，但数据加载应下沉 `data/`；`Path.cwd()` 应改 `Path(__file__)`。
- `jq`/`gs_quant`：vendor 前端壳，`(1)` 合理（数学在 indicators/）。

---

## 11. Group J — portfolio/production/AI/champion/composite/misc

（该组原始报告见本文件早期版本 / `data_cache/temp/research/…` 会话输出，要点如下）

### A/B. 关键项

| file:line | 内容 | 消费者 | 判定 |
|---|---|---|---|
| portfolio_composite.py:24-86 | `_robust_zscore/_normalize_and_composite/_composite_batch/_make_compute` | 5 个 CompositeScore 因子 | `(1)` 整文件偏"组合合成" |
| portfolio_dividend.py:423 | `build_dividend_ttm_panel`（**导出**） | `evaluation/reporting/evaluate_defense_alpha_theme.py`、`cli_commands/research.py`、`scripts/run_four_cat_eval.py` | `(1)` 已是事实公共面板 API，建议单独提升 |
| portfolio_theme.py:65 / portfolio_industry_momentum.py:44 | 两份行业分类映射（`_industry_classification_map` 重复） | 同文件因子 | `(4)` 重复 |
| smallcap_value.py:85-154 | `small_cap_value_universe`/`build_smallcap_value_universe`/`compute_value_score`/`select_top_n` | **`strategies/legacy/strat_15/17/19` 直接 import** | `(3)` 最该迁往 strategies/ |
| production.py:736 | `compute_production_factors`（28 个 Prod 因子权威入口） | 4 个 scripts | `(1)`；⚠️ `scripts/research/r4_production_proper_scan.py:34` **重列** PROD_FACTOR_NAMES → 漂移风险 |
| champion_factors.py:45/143 | `sync_champions_to_factors` + **import 副作用自动同步** | cli_commands/research.py | `(4)` import 触盘，架构脆点 → 改显式调用 |
| ai_gen_factors.py:42/355 | `_resolve_output_dir`（env→CSV 目录解析）+ `register_ai_gen_factors` | 模块侧 | `(2)` 生成机制，以注册表为集成面 |
| llm_factors.py:41-64 | `_live_llm_enabled`（env 门控，默认关）+ prompt 版本化缓存 | 5 个 LLM 因子 | `(2)` 同上 |
| independent_alpha_eval.py:22 | `IndependentAlphaCorr/ScoreFactor`（评估标准广播成因子） | **仅 `factors/__init__`** | `(4)` 保留（广播是参与统一回测的唯一手段）或迁 evaluation |
| barra.py:30/42 | `_get_col`/`_calc_yoy_growth_quarter_aware` | 同文件 | `(1)` |
| candlestick_shadow.py / trend_efficiency.py | `_shadow_components`/`_shadow_imbalance`/`_kama*`(numba+Python 双实现) | 同文件 | `(1)` |
| statistical_arbitrage.py:21 | `_read_series` | AH 溢价/跨资产反转因子 | `(4)` 与 independent_alpha_eval 重复 |

### C. 判定

| 项目 | 判定 |
|---|---|
| 共享批处理基类（`_DistressBatchFactor` 等） | `(1)` 移除需重构 15 因子，收益低 |
| `smallcap_value.py` universe 函数 | `(3)` → strategies/（需同步改 3 处 import） |
| `build_dividend_ttm_panel` | 提升为公共 API |
| `champion_factors` import 副作用 | 消除，改显式调用 |
| `r4_production_proper_scan.py` 重列名单 | 改为 import |

---

## 12. 跨组汇总

### 判定为 `(3)` 放错位置的清单（最值得动手）

| 项目 | 当前 | 应属 |
|---|---|---|
| `_data_loaders.py`、`batch_compute/raw_formatter.py` | factors/ | `data/`（需参数化 factors.financials 依赖） |
| `etf_timing/_data_loader.py` | factors/（被 strategies/ 反消费） | `data/` 或并入 `FactorCache` |
| `orthogonalize.py` | factors/（被 core/ 反依赖） | core/，或改 factor_correlation 方向 |
| `dragon_tiger.py`/`consensus_revision.py`/`sector_news_factors.py` | factors/（裸读 parquet） | `EventLive`/`AutoDataSource` |
| `factor_momentum.py:FactorMomentumMonitor` | factors/ | `evaluation/` 或权重层 |
| `risk.py` Barra 工具包 | factors/ | `backtesting/`/`evaluation/` |
| `industry.py` 分类表 + `normalize_industry_name` | factors/ | `data/`/`core.field_mapping` |
| `market_breadth.py` | factors/ | `timing_engine/`/`signals/` |
| `exclusion/st_filter.py:STFilter` | factors/ | screening/数据层 |
| `strategy_b.py` | factors/（与 ml/platform 双份） | 删除，保留 ml/ 侧唯一权威 |
| `quant_lab/` | factors/（与 ml/platform 完全重复、无人 import） | 删或统一 |
| `smallcap_value.py` universe | factors/（strategies 直接 import） | `strategies/` |
| `cb_factors.py`/`cta_factors.py` 数据加载 | factors/ 内 | `data/`（资产类差异） |
| `factor_doc_tool.py`/`run_validation.py`/`task_plan.py` | factors/ | `scripts/` 或 CLI 子命令 |
| `aliases_v2.py` | factors/ | 删（真身在 core） |

### 独立子系统 `(2)`

- `expression/`（→ 顶层 `analysis_v2/expression/`）
- `champions/`（→ 顶层 `factor_lifecycle/` 或 qsearch_boundary；方向需归一：`graduation.py` 反向 import 了它）
- `composite/gated_builder.py`（复合因子搜索引擎）
- `cross_section_ops.py` / `transforms.py` / `preprocess.py` 三者合并候选（同一截面数学三份实现）

### 死代码 / 重复 `(4)`

- `processors.py:CrossSectionalProcessor`（零消费者）
- `preprocess.postprocess_factor_df`（零消费者）
- `_expression_suite.py`（测试代码）
- `expression/cross_sectional_ops.py`（孤儿重复）
- `etf_timing/event/`（空目录）、`_today_minus`（死函数）、7 个计算重复文件、`_series_tail`（重复框架 trim）
- `etf_beta_score` 过期 docstring、`portfolio_theme`/`portfolio_industry_momentum` 重复行业映射、
  `statistical_arbitrage._read_series`、`jq.py` 纯 re-export 壳
- `load_ohlcv_panels` v1（废弃 shim）、`*Batch` 普通类（仅测试引用）

---

## 13. 优先清理路线（建议）

**P0 — 分层倒置 / 双份拷贝（先修，风险最高）**
1. `orthogonalize` 被 core 反依赖 → 移入 core 或改依赖方向
2. `etf_timing/_data_loader.py` 下沉 data/，`strategies/etf_timing_gated.py` 改走 `FactorRegistry.get()`
3. `strategy_b.py` 删 factors/ 侧（保留 ml/ 唯一权威）；`quant_lab/` 删或统一到 ml/platform
4. `champion_factors.py` import 副作用 → 显式调用

**P1 — 数据层混入（改走统一数据入口）**
5. `_data_loaders.py`/`raw_formatter.py` → data/
6. `dragon_tiger.py`/`consensus_revision.py`/`sector_news_factors.py` → `EventLive`/`AutoDataSource`
7. `cb_factors` `Path.cwd()` → `Path(__file__)`；数据加载下沉 data/
8. `industry.py` 分类表 → data/；修复 `normalize_industry_name` 契约漂移

**P2 — 功能错位 / 死代码（低风险，可批量）**
9. `factor_momentum.py` → evaluation/；`risk.py` 工具包 → backtesting/；`market_breadth.py` → timing_engine/；`st_filter` → screening
10. `factor_doc_tool`/`run_validation`/`task_plan`/`aliases_v2`/`processors`/`_expression_suite` → scripts/tests 或删除
11. `composite/gated_builder._cross_sectional_ic` → 复用 `core.ic_core.cross_sectional_ic`
12. 统一 `*Batch` 中间基类两套约定；删除 `load_ohlcv_panels` v1

> 迁移每项都需同步改消费者 import 并过 `ruff`/`mypy`（AGENTS.md 守门）；本清单只做定位，不含迁移执行计划。

---

## 14. 三分类汇总（按因子计算可直接调用 / 辅助跳过 / 不属于因子计算）

### 14.1 因子计算可直接调用（保留在 factors/）

| 模块 | 关键内容 | 说明 |
|---|---|---|
| `expression/` | `parser.py`、`compiler.py`、`evaluator.py`、`functions.py`、`phase2_ops.py`、`panel_phase2.py`、`lexer.py`、`compute.py`、`safe_eval.py`、`_numba_kernels.py` | 完整 DSL 引擎，因子公式解析/求值核心 |
| `batch_compute/` | `_panel_ctx.py`（`PanelContext`、`LazyPanelCtx`）、`panel_compute.py`（18 个 `compute_*_factors`） | 向量化批量引擎 |
| `pipeline.py` | `FactorPipeline` | legacy 批量编排 |
| `preprocess.py` | `Preprocessor`、`winsorize_series`、`standardize_series` 等 | 统一预处理门面 |
| `transforms.py` | `rank`、`zscore`、`winsorize`、`neutralize` 等 | 截面变换 |
| `cross_section_ops.py` | `cross_rank`、`cross_zscore`、`ind_neutralize` 等 | 截面算子（10+ 消费者） |
| `cross_sectional_transforms.py` | `CROSS_SECTIONAL_REGISTRY`、`transform_value_residual` 等 | 截面变换注册 |
| `api/` | `FactorAPI`、`CachedFactorAPI`、`QueryBuilder`、`FactorResult` | 因子统一读 API |
| `factory.py` | `create_factor`、`register_all_talib` | 因子构造/注册管线 |
| `compound.py` | `resolve_dependencies`、`_check_dependency_cycles` | 复合因子依赖解析 |
| `commercial/` | `factor_mapping.py`、`commercial_bridge.py`、`_ttm`/`_col`/`_apply_filter` | 商业源对齐与桥接 |
| `financials/_utils.py` | `_SerialComputeBatchMixin`、`_ttm`/`_get_col`/`_calc_yoy_growth` | 财务数据计算 |
| `valuation/__init__.py` | `compute_valuation_panels`、`_panel_loader` | 估值面板生产 |
| `defense_panel_base.py` | `load_ohlcv_panels_v2`、`load_event_panel`、`load_money_flow_panel` 等 | 面板构建 helper |
| `defense_*` 系列 | 各 domain 面板函数（`compute_composite`、`compute_quality` 等） | defense 因子计算 |
| `strategy_a.py` | `_robust_zscore`、`_rank_and_weight`、`_load_financial_factor` | 因子算法规格 |
| 各因子同文件私有 helper | `technical._plrc_slope`、`momentum._safe_ema`、`chip_distribution._triang_pdf` 等 | 单家族公式 helper |
| `champions/` | `ChampionFactor`、`ChampionRegistry`、`ChampionCertificate` | 冠军因子生命周期 |
| `external/` | `ImportReport`、`ExternalFactorSpec`、`register_external_factors` | 外部因子导入 |
| `external_meta.py` | 元数据表 + `register_all()` | 因子元数据桥接 |
| `portfolio_composite.py` | `_robust_zscore`、`_normalize_and_composite` | 组合合成（5 个 CompositeScore 因子） |
| `portfolio_dividend.py` | `build_dividend_ttm_panel`（导出） | 公共面板 API |
| `production.py` | `compute_production_factors`（28 个 Prod 因子权威入口） | 生产因子计算 |
| `ai_gen_factors.py` | `register_ai_gen_factors` | AI 生成因子注册 |
| `llm_factors.py` | LLM 因子注册 | LLM 因子注册 |
| `barra.py` | `_get_col`、`_calc_yoy_growth_quarter_aware` | Barra 风险模型 helper |
| `candlestick_shadow.py`、`trend_efficiency.py` | `_shadow_components`、`_kama*` 等 | 蜡烛图/趋势效率计算 |
| `gs_quant_factors.py` | `gs_sharpe`/`sortino`/`omega`/`var_wrapper` | GS 量化因子壳 |
| `jq.py` | `_register_jq_factors`（86 因子）、ATR helper | JQ 因子注册壳 |
| `independent_alpha_eval.py` | `IndependentAlphaCorr`/`ScoreFactor` | 评估标准广播成因子 |
| `guosheng.py` | `_col`、`_apply_filter` | 国盛因子 helper |
| `buy_sell_pressure.py` | `_rolling_vwap`、`_apb_series`、`_buy_pressure` | 买卖压力计算 |
| `salience_str.py` | `calc_sigma`、`calc_weight` | 显著性计算 |
| `stock_network_centrality.py` | `_calc_scc`、`_calc_tcc` | 网络中心性计算 |
| `smart_money_20.py` | `_smart_money_q` | 聪明钱计算 |
| `capital_gain_overhang.py` | `_calc_reference_price`、`_cgo_core` | 资本利得悬垂计算 |
| `intraday_utils.py` | `ensure_numeric` | 日内工具（可并入 core） |
| `shareholder_structure.py` | `_SingleSymbolBatchMixin` | 单票批量 mixin |
| `news_v2_factors.py` | `_NewsFactorBase` | 新闻因子私有基类 |
| `investor_attention.py` | `_StockCommentSnapshotFactor` | 千股千评快照广播 |

### 14.2 辅助类（先跳过）

| 文件 | 内容 | 说明 |
|---|---|---|
| `defense_quality.py` | `QualityBatch` | 面板组中间基类 |
| `defense_vpin.py` | `VpinBatch` | 面板组中间基类 |
| `defense_liquidity_ext.py` | `LiquidityBatch` | 面板组中间基类 |
| `defense_sentiment.py` | `SentimentBatch` | 面板组中间基类 |
| `defense_value.py` | `DividendBatch`、`ValueBatch`、`_ValuePanelFactor` | 面板组中间基类（仅测试引用） |
| `defense_fund_flow.py` | `_BaseFundFlowFactor` | 资金流因子模板 |
| `defense_macro.py` | `_BaseMacroBetaFactor`、`_BaseSpreadBetaFactor`、`_BaseShiborBetaFactor` | 滚动 β 基类族 |
| `defense_dividend.py` | `DividendBatch`、`ValueBatch` | 普通类（仅测试引用） |
| `defense_sentiment.py` | `_DefenseStreak*` + 动态 `type()` 铸造 | 动态注册胶水 |
| `champions/champion_registry.py` | `ChampionFactor`、`ChampionRegistry` | 冠军因子持久化注册表 |
| `champions/champion_certificate.py` | `ChampionCertificate` | 证据包 DTO |
| `champions/ingest.py` | `IngestResult`、`enrich_champion_certificate` | 回灌结果 DTO |
| `commercial/` | `_col`/`_ttm`/`_apply_filter` 薄包装 | 商业源包装器 |
| `portfolio_composite.py` | `_robust_zscore`、`_normalize_and_composite`、`_composite_batch` | 组合合成 helper |
| `barra.py` | `_get_col`、`_calc_yoy_growth_quarter_aware` | Barra helper |
| `guosheng.py` | `_col`、`_apply_filter` | 国盛 helper |
| `candlestick_shadow.py`、`trend_efficiency.py` | `_shadow_components`、`_kama*` | 蜡烛图/趋势 helper |
| `buy_sell_pressure.py` | `_rolling_vwap`、`_apb_series` | 买卖压力 helper |
| `capital_gain_overhang.py` | `_calc_reference_price`、`_cgo_core` | 资本利得 helper |
| `smart_money_20.py` | `_smart_money_q` | 聪明钱 helper |
| `salience_str.py` | `calc_sigma`、`calc_weight` | 显著性 helper |
| `stock_network_centrality.py` | `_calc_scc`、`_calc_tcc` | 网络中心性 helper |
| `intraday_utils.py` | `ensure_numeric` | 日内工具 |
| `shareholder_structure.py` | `_SingleSymbolBatchMixin` | 单票批量 mixin |
| `news_v2_factors.py` | `_NewsFactorBase` | 新闻因子基类 |
| `investor_attention.py` | `_StockCommentSnapshotFactor` | 千股千评快照 |
| `gs_quant_factors.py` | `gs_sharpe`/`sortino`/`omega`/`var_wrapper` | GS 量化因子壳 |
| `jq.py` | ATR helper、`_register_jq_factors` | JQ 因子注册壳 |
| `independent_alpha_eval.py` | `IndependentAlphaCorr`/`ScoreFactor` | 评估广播因子 |
| `llm_factors.py` | `_live_llm_enabled`、prompt 版本化缓存 | LLM 因子注册 |
| `ai_gen_factors.py` | `_resolve_output_dir`、`register_ai_gen_factors` | AI 生成因子注册 |
| `external/importer.py` | `ImportReport` | 外部导入统计 |
| `external/schema.py` | `ExternalFactorSpec`、`FactorSchemaError` | 外部因子文档校验 |
| `external/__init__.py` | `_auto_import` | 外部因子自动导入 |
| `commercial/factor_mapping.py` | `FactorMapping` dataclass | 商业源对齐记录 |
| `financials/_utils.py` | `_SerialComputeBatchMixin` | 串行 compute_batch mixin |
| `composite/gated_builder.py` | `GateCondition`、`GatedConfig`、`GatedCompositeBuilder` | 门控复合构建 |
| `portfolio_dividend.py` | `build_dividend_ttm_panel`（导出） | 公共面板 API |
| `production.py` | `compute_production_factors` | 28 个 Prod 因子入口 |
| `champion_factors.py` | `sync_champions_to_factors` | 冠军同步 |
| `context.py` | `DataContext` | 列向量容器 |

### 14.3 不属于因子计算的（应移走或删除）

#### (3) 放错位置

| 文件 | 当前 | 应属 |
|---|---|---|
| `_data_loaders.py` | factors/ | `data/` |
| `batch_compute/raw_formatter.py` | factors/ | `data/` |
| `etf_timing/_data_loader.py` | factors/ | `data/` 或 `FactorCache` |
| `orthogonalize.py` | factors/ | `core/` |
| `dragon_tiger.py` | factors/ | 改走 `EventLive.fetch()` |
| `consensus_revision.py` | factors/ | 改走 `EventLive.fetch()` |
| `sector_news_factors.py` | factors/ | 改走 `EventLive.fetch()` |
| `factor_momentum.py` | factors/ | `evaluation/` |
| `risk.py`（Barra 工具包） | factors/ | `backtesting/` 或 `evaluation/` |
| `industry.py`（分类表） | factors/ | `data/` 或 `core.field_mapping` |
| `market_breadth.py` | factors/ | `timing_engine/` 或 `signals/` |
| `exclusion/st_filter.py` | factors/ | `screening/` |
| `smallcap_value.py` universe | factors/ | `strategies/` |
| `cb_factors.py` 数据加载 | factors/ | `data/` |
| `cta_factors.py` 数据加载 | factors/ | `data/` |
| `factor_doc_tool.py` | factors/ | `scripts/` |
| `run_validation.py` | factors/ | `scripts/` |
| `task_plan.py` | factors/ | `docs/plans/` |
| `etf_beta_score.py` | factors/ | `data/` 或 `FactorCache` |
| `vpt_windowed.py` | factors/ | `data/` 或 `FactorCache` |
| `etf_alpha_layer.py` | factors/ | `data/` 或 `FactorCache` |
| `etf_timing/_registers.py` | factors/ | `strategies/`（或删除 7 个重复 + `_today_minus` 死函数） |
| `etf_timing/breadth/` 等 7 个文件 | factors/ | `signals/` 或 `evaluation/`（与现有模块重复） |
| `composite/regime_alpha.py` | factors/ | 改惰性 import（`evaluation.statistics.regime.classifier`） |
| `composite/gated_builder.py` `_cross_sectional_ic` | factors/ | 复用 `core.ic_core.cross_sectional_ic` |
| `composite/dedup_research.py` | factors/ | `strategies/`（被 `ml/platform/dedup_strategies` 消费） |
| `portfolio_theme.py`/`portfolio_industry_momentum.py` | factors/ | 去重（重复行业映射） |
| `statistical_arbitrage.py` `_read_series` | factors/ | 与 `independent_alpha_eval` 重复 |

#### (4) 死代码 / 重复 / 应删除

| 文件 | 内容 |
|---|---|
| `processors.py` | `CrossSectionalProcessor`（零消费者） |
| `preprocess.py` `postprocess_factor_df` | 零消费者死代码 |
| `_expression_suite.py` | 测试代码混进生产包 → 移 `tests/` |
| `expression/cross_sectional_ops.py` | 孤儿重复（与 evaluator/panel_phase2 截面数学重复） |
| `etf_timing/event/` | 空目录占位 → 删除 |
| `etf_timing/_registers.py` `_today_minus` | 死函数 |
| `etf_timing/_registers.py` 23 个委托类 | 复制粘贴 ~46 行 × 5，垫片式注册 |
| `strategy_b.py` | 与 `ml/platform/components/factors/strategy_b_factors.py` 1:1 重复 → 删除 factors/ 侧 |
| `quant_lab/` | 与 `ml/platform/primitives/quant_lab_factors.py` 完全重复 → 删除 |
| `aliases_v2.py` | 无人 import，真身在 `core/factor_cache.py:_FACTOR_ALIASES` → 删除 |
| `load_ohlcv_panels` v1（`defense_panel_base.py`） | 废弃 shim → 删除 |
| `*Batch` 普通类（`defense_value.py` 的 `DividendBatch`、`ValueBatch`） | 仅测试引用 → 删除 |
| `etf_beta_score.py` 过期 docstring（引用不存在的 `compute_etf_scores`） | 修复或删除 |
| `jq.py` 纯 re-export 壳 | 合并或删除 |
| `gs_quant_factors.py` 底层数学在 `indicators/` | 壳可保留或删除 |
| `statistical_arbitrage.py` `_read_series` | 与 `independent_alpha_eval` 重复 |
| `portfolio_theme.py`/`portfolio_industry_momentum.py` 重复行业映射 | 去重 |

> 迁移每项都需同步改消费者 import 并过 `ruff`/`mypy`（AGENTS.md 守门）；本清单只做定位，不含迁移执行计划。
