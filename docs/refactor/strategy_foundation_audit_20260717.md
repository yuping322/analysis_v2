# 策略基础层封板审计（2026-07-17）

> 目的：封板前对冻结面上**每个**技术组件做代码级核查，一次改到位，
> 之后不再"隔段时间填一坨"。结论分四类：
> **[修]** 本轮修复的缺陷 / **[语义]** 既定设计、文档固化 /
> **[惰性]** 冻结面中不生效的部分、显式声明 / **[OK]** 核查通过。
>
> 配套：`strategy_reuse_execution_plan.md`（P1-P3 实施记录）、
> `tests/strategies/test_foundation_contract.py`（机械看守）、
> `docs/tasks/add_strategy.md`（使用入口）。

## A. 本轮修复 [修]

### A1. compare_all 改变了 12 个 algo+weights 策略的比较口径（P1 回归）

`S8_GrowthDefense` 等 9 个 baseline + 3 个 legacy 条目同时带
`strategy_class` 和 `weights`。历史比较口径：用 `weights` 做 rank 组合
**代理**。P1 改造后 `build_strategy` 看到 `strategy_class` 会实例化算法类
（`BaseStrategyAdapter` 逐日循环），比较结果口径悄然改变，且 kwargs 契约
不匹配时产生异常掉洞。

**修复**：`_meta_for_run` 剥离 `strategy_class` —— `compare_all` 的定义
就是"声明式权重面的横向比较"（代理口径，与历史一致）；算法类的真实执行
属于 `run_registered_strategy`。契约测试钉死。

### A2. `compare_all(strategies={})` 误触发全量默认

`strategies or _get_ALL_STRATEGIES()` 把空 dict 当 None。老代码空 dict =
不跑任何策略。**修复**：`is None` 判断 + 回归测试。

## B. 既定语义，文档固化 [语义]

| # | 组件 | 结论 |
|---|------|------|
| B1 | `ic_weighted` / `ir_weighted` | **全期 IC/IR 加权 = 研究口径（in-sample，权重含未来信息）**，与 ml fusion 对照实现一致（tech spec I2 明文）。实盘口径必须用 `rolling_ic`。已写入 add_strategy.md 算子表 |
| B2 | `rolling_ic` | `ic.shift(1)` 防同日泄漏 ✓；t 日权重只用 [t-N, t-1] 的 IC；min_periods 不足回退 equal ✓ |
| B3 | `risk_parity` / `inverse_vol` | 均为**因子分数级逆波动代理**（非资产协方差意义的风险平价）；risk_parity 的 vol 为全样本（`spec.window` 读了未用，见 C4）。文档已改口径 |
| B4 | `execute_weights` 双重 shift | 决策 t → 持仓 t+1 → 计收益 t+2，ADR-0004 既定语义，封板不动 |
| B5 | 成本模型 | 印花税 `turnover/2` 近似卖侧 ✓；audit 案例 6 的 0.001/0.0005 不一致在遗留引擎（unified_bt 之外），不在本链路，不扩scope |
| B6 | equal 算子 `dropna_threshold` | 因子不等权时按 |w| 折算的"因子数"是近似值；仅显式传 kwarg 时生效，默认 0 不受影响 |
| B7 | overlay `universe` / `industry_cap` | M5 PIT 数据未落地前是显式告警的 no-op stub（防幸存者偏差，tech spec §2.4），不是缺陷 |

## C. 冻结面中的惰性部分，显式声明 [惰性]

| # | 项 | 结论 |
|---|----|------|
| C1 | `cross_section_weighting` 字段 | **无任何消费者**（仅 fields.py 注册元数据）。且数学上：top-K 选择对 composite 的单调变换不变，post-blend 标准化本就不改变持仓。保留字段（back-compat）、config.py 文档标注 reserved/inert，**不接线、不删除** |
| C2 | `stop_loss_config` 字段 | shell 执行链不消费（`unified_bt` 等引擎消费）。元数据直通，文档标注 |
| C3 | `conditional_factor_sets` | 非冻结字段——I3 扩展属性（ad-hoc meta 上挂），protocol 支持 + `test_conditional_dispatch` 覆盖 ✓。使用者自担字段稳定性 |
| C4 | 小尺度死代码 | `compose._close_panel_vol`（无调用方）、risk_parity 内 `window` 变量（读取未使用）。按"不删存量死代码"原则保留，此处登记 |

## D. 核查通过 [OK]

- **equal 算子**：NaN-aware 加权均值（分子 fillna(0) / 分母按贡献 |w| 计），
  `negate_factors`、`standardize` 均实际消费 ✓；全 NaN 单元格→NaN→top-K 剔除 ✓
- **standardize**：zscore 行级 skipna + 1e-10 护栏；rank_pct `na_option="keep"` ✓
- **selection**：`topk_equal_weights` 平局字典序确定 ✓；`apply_rebalance_mask`
  NaN 占位 ffill（非 0 占位）✓，anchor 语义 ✓
- **overlays（6）**：配置统一 `meta.config`；regime 索引求交已修；breadth 四算子 +
  reindex 对齐 ✓；calendar 幂等 ✓；limit_up reindex+fillna(False) ✓
- **注册表**：线程锁 + 查询时自注册（P1 修）✓
- **compiler 路由**：四模式 + fail-fast 校验 ✓；overlay 单点 post-mask（P3 修）✓
- **执行核心**：单一原语 execute_weights，架构测试强制 ML 委托 ✓
- **comparison**：seam 守门 + 无配置零扰动 + 门按日生效，三层测试 ✓

## E. 第二轮：入口层核查（CLI / 适配器 / 条件分派）

| # | 项 | 分类 | 结论 |
|---|----|------|------|
| E1 | CLI `strategy run` / `compare` 把 meta 打平成 `.weights` dict | **[修]** | directional 策略打平后为空 → coverage 0 被 skip：**CLI 一直跑不了声明式新策略**。修复：`_collect_strategies` / `_cmd_run` 直传 `StrategyMeta`（compare_all 经 seam 解释）；LEGACY_WEIGHTS / PRODUCTION_WEIGHT_OVERRIDES 代理 dict 保留原样。回归测试 `tests/test_cli_strategy_meta_passthrough.py` |
| E2 | CLI screener 路径 `_bt` 用 `run_factor_strategy_backtest` | [OK] | 单因子建仓便捷层是 ADR-0004 认可的合法薄壳（内部委托 `run_strategy_backtest`），screener 恰是单因子场景，非第二执行路径 |
| E3 | `BaseStrategyAdapter` 对需要 `close/high/low` kwargs 的算法策略（ETF 族） | [语义] | 逐日单因子截面循环无法供给面板 kwargs → `run_registered_strategy` 对这类策略产出**静默全零权重**。封板立场：原型 C 策略自带执行入口（自身 `run()` / 专用引擎），不为此造通用 kwargs 桥（那正是"再填功能"）。已写入 add_strategy.md |
| E4 | `CombinedStrategyAdapter` / `C7Adapter` | [OK] | 长表→权重矩阵转换，行和≈1；由 `test_strategy_registry_integrity` / e2e 覆盖 |
| E5 | 条件分派 `conditional/dispatch.py`（I3） | [OK] | 按 label 分支批量调 op（4 分支=4 次而非逐日）；`test_conditional_dispatch` 覆盖 |

## 封板边界（防"不停填功能"的判断标准）

以下诉求**不属于**基础层，出现时走原型 C（自写算法类）或独立模块，
不改冻结面：

1. 新组合算法（如真协方差风险平价、Black-Litterman）→ 算法类内实现
2. 新门控类型（如个股止损、波动率目标）→ 算法类 / `unified_bt` 引擎参数
3. 新调仓语义（月末/财报日历）→ 算法类内自建权重矩阵
4. PIT universe/industry → 等 M5 数据契约落地后**启用现有 stub**（不加新面）
5. ML 分数 → 已有 `ml_score_panel` 注入口（ADR-0005），不开新口

唯一允许的基础变更：修 bug（行为对照测试证明是错的）。流程：改契约测试 +
本文档 + commit message 说明，同一提交。
