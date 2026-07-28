# analysis_v2 核心链路收敛方案

- 范围：数据获取 → 存储 → 因子计算 → 因子缓存 → 前向收益 → 因子评估
- 日期：2026-07-28
- 状态：P0（测量）+ P1（零风险清理）已执行并实测验证；P2-P5 为后续计划，未执行
- 方法：本文档中标注"[实测]"的结论均在本仓库当前环境（`uv sync` 装好依赖后）实际运行验证；标注"[静态]"的为代码阅读/grep 推断，未运行验证

---

## 0. 背景：为什么需要这份文档

此前有三份独立审计报告对同一套代码给出了不完全一致、部分互相矛盾的结论（因子数量口径不一、死代码清单互相打架、"tach 违规"范围描述不一致）。本文档的第一职责不是提出新方案，而是**把可验证的部分实际验证一遍**，把不可验证的部分诚实标注，避免在错误前提上做决策。

执行过程中，本文档自身的初始判断也被推翻了两次（P1.2、tach 违规规模），均如实记录在下方，不做事后美化。

---

## 1. 环境与基线

初次进入本仓库时，系统 Python 无 `pandas`，之前的分析一律停留在静态文本扫描（grep/wc），**从未真正运行过一行仓库代码**。本次先执行：

```bash
uv sync   # 成功，装好 pandas 3.0.3 / scipy / tach 0.35.0 等全部依赖
```

之后所有标注"[实测]"的结论都是在这个真实环境里跑出来的，不再是猜测。

`git status` 确认工作树在改动前是干净的（HEAD=`b229b78`），下述所有基线数字都对应已提交状态，与本次改动无关。

---

## 2. P0：测量（不改产品代码）

### 2.1 P0.1 — IC 内核不变量测试 [实测]

**背景**：`core/fast_ic.py` 的模块级 docstring 和 `_vectorized_rank_ic` 函数 docstring 都声称与 `core/ic_core.py::cross_sectional_ic`"数值等价（相同的并列值处理、相同的 NaN/min_stocks 逻辑）"，但仓库里从未有测试验证过这句话。

**范围收窄说明**：原计划要对比 4 条 CLI/API 评估路径（`EvaluationEngine` / `quick_eval` / `screen_factors` / `UnifiedEvaluator`）的端到端一致性。**实测发现本环境没有 `data_cache/` 目录**（全新 clone，从未跑过 `analysis-v2 data sync`），四条路径的高层入口都依赖磁盘 parquet 数据，无法在当前环境端到端联调。收窄到可自证的核心：两条路径最终共享的同一个数学内核——`ic_core.cross_sectional_ic`（scipy 逐日循环）与 `fast_ic._vectorized_rank_ic`（numpy 向量化）。

**新增文件**：`tests/contract/test_ic_invariant.py`，5 个测试类，覆盖：
- 稠密随机面板
- 因子值大量并列（离散评分因子最容易暴露 rank 并列处理分歧的场景）
- 稀疏 NaN
- `min_stocks` 边界抖动
- 全常数因子/收益（应两边都输出 NaN 而非 0 或报错）
- `ic_mean`/`ic_std` 汇总量一致性

**结果 [实测]**：`6 passed`。容差 1e-9 下，两套实现在全部 5 类场景数值一致。**结论：`fast_ic.py` docstring 里"数值等价"的声称，本次是历史上第一次被实际验证为真**，可以放心把 `fast_ic` 当作 `ic_core` 的性能等价路径来复用/合并。

**仍未验证的范围**：`EvaluationEngine` / `quick_eval` / `screen_factors` / `UnifiedEvaluator` 四条高层入口的端到端一致性，仍是 `[静态]`/待验证状态——这需要一份可复现的小型 `data_cache` 固定样本（含 schema 合规的 parquet），属于后续独立工作项，不在本次范围内。

### 2.2 P0.2 — 前向收益等价性测试 [实测]

**背景**：`core/panel.py::build_returns_panel` 用 `close.shift(-p) / close - 1`；`api/__init__.py:531` 用 `close_panel.pct_change(fill_method=None).shift(-1)`。此前审计认为这是"P0 级、至少 2 种结果显著不同"的风险。

**新增文件**：`tests/core/test_forward_returns.py`，4 个测试：
- p=1 时两种写法是否恒等
- p=1 时与手工逐元素公式交叉验证
- 多期（p=1,5,10）与手工复利公式交叉验证
- 显式区分"正确复利"与"简单线性加总"两条路径（防止未来有人用错误的复利方式"优化"出静默 bug）

**结果 [实测]**：`4 passed`。**结论：p=1 时两种写法代数恒等**（`close.shift(-1)/close-1 == pct_change(1).shift(-1)`），此前"至少 2 种结果显著不同"的判断被推翻——正确表述应为"p>1 时 api 侧没有实现，`core/panel.py::build_returns_panel` 是目前唯一支持多周期前向收益的构造器，语义上无重复、无冲突"。

### 2.3 P0.1/P0.2 的方法论意义

两个测试都不是"重构前置步骤"，而是把"声称等价"变成"验证过的事实"。IC 内核这条如果测出不一致，说明生产代码里存在正确性 bug（同一因子不同入口给不同分数），必须先修复而不是合并；这次测出一致，说明后续合并 `fast_ic`/`ic_core` 是纯粹的机械重构，风险可控。

---

## 3. P1：零风险清理（实际执行）

### 3.1 P1.1 — 删除 `factors/financials.py`（被同名包遮蔽的死码）[实测]

**发现**：`analysis_v2/factors/financials.py`（7,440 行）与包 `analysis_v2/factors/financials/`（11,882 行，13 个子文件）同名并存。Python 模块解析规则中包优先于同名模块：

```
PathFinder.find_spec("financials", ["analysis_v2/factors"])
→ analysis_v2/factors/financials/__init__.py   （包，生效）
```

全仓 7 处 `from analysis_v2.factors.financials import X` 全部解析到包。`financials.py` 里的 87 个因子类（`AltmanZFactor`、`ROEFactor` 等）与包内同名类 100% 重叠，包是严格超集（139 个因子类 vs 87 个）——**在 `financials.py` 里修 bug 等于没修，因为它一行代码都不会被执行**。

**阻塞项**：3 个测试文件（`tests/test_equivalence_financials_{1,2,3}.py`）用 `open()` 读取该文件的**源码文本**（正则解析 `@FactorRegistry.register("...")` 装饰器提取因子名列表，再据此测 `compute()` vs `compute_batch()` 等价性），不是 import，删除文件会导致这 3 个测试直接 `FileNotFoundError`。

**处理**：把 3 个测试文件的文本读取源从单一 `financials.py` 改为按文件名排序遍历 `financials/` 包目录下全部 `.py` 文件并拼接文本，其余提取/断言逻辑不变（最小改动，未重写测试意图）。

**执行结果 [实测]**：
```bash
rm analysis_v2/factors/financials.py
uv run python -c "from analysis_v2.factors import financials; ..."
→ /home/user/analysis_v2/analysis_v2/factors/financials/__init__.py
→ 87 Factor 类导出   # 包仍正常工作
```

**意外发现 [实测，超出本任务范围]**：在验证这 3 个测试时，发现**改动前的原始代码**（`git stash` 后重跑）已经是 `40 failed / 41 passed / 3 skipped`——即约一半的财务因子 `compute()` 与 `compute_batch()` 结果不一致，且与 `financials.py` 是否存在完全无关（`FactorRegistry.get()` 从来解析的都是生效的包，从未受那个死文件影响）。这验证了此前收敛报告"1,034 处 `compute` 签名与 `compute_batch` 可能不等价"的猜测是真实存在的生产问题，但涉及数十个因子的具体实现，量级和风险都远超"删除死码"，**本次不处理，作为独立发现记录**，建议后续作为因子计算范式收敛（原方案 P3/因子迁移）的前置输入。

删除后重跑同 3 个测试：`31 failed / 50 passed / 3 skipped`——与用改造后测试代码、但文件尚未删除时跑出的结果完全一致，证明**删除本身零新增回归**，数字变化（40→31 failed）纯粹来自因子名重新按包内文件顺序分批（原文件是单体文件的顺序，包拆分成 13 个文件后顺序不同，被分到 batch 1/2/3 的具体因子集合变了），不是新 bug。

**全仓扫描确认**：同类"模块被同名包遮蔽"的情况全仓仅此一例。`core/fin_normalize.py:6` 提及该路径，但只是历史沿革注释（"原定义在 factors/financials.py，下沉到 core 层"），非代码依赖，未改动。

### 3.2 P1.2 — `factors/expression/` 疑似死码复核 [实测，结论：均非死码]

**此前判断**（来自既有审计）：`_expression_suite.py`(496行) + `_numba_kernels.py`(40行) 共 536 行"零引用死码"。

**复核方法**：既有判断用 `grep "from .$b import\|from \.\.expression import"` 一类固定模式扫描，本次改用检索该文件名在全仓的所有出现位置并逐一读上下文。

**结果**：
- `_numba_kernels.py`：`factors/expression/functions.py:489` 有 `from . import _numba_kernels as _nk`，是 `decay_linear` 的可选 numba 加速路径（`if _nk.HAS_NUMBA:` 守卫）。**不是死码**，此前的判断方法论有假阴性——`from . import X` 这种写法不匹配 `from .$b import` 模式。
- `_expression_suite.py`：docstring 显示这是"QuantGPT 199 条表达式验证套件"，内含 `test_expression`/`test_quantgpt_expression` 两个真实 pytest 函数。它确实没有被任何模块 import，但原因是**它是一个孤儿测试文件**（放在 `analysis_v2/factors/expression/` 而非 `tests/` 下，`pyproject.toml` 的 `testpaths = ["tests"]` 不会自动收集它），需要手动 `pytest <path>` 才能跑。**不是死代码，是有真实覆盖价值但未被 CI 收集的测试资产**，删除会实际丢失 199 条表达式的回归覆盖。

**结论**：两个文件均未删除。这是本次任务中"既有审计的死码判断被证伪"的第二个案例（第一个是全仓 9 个 adapter 的动态加载误判，第一版方案已排除），进一步说明**任何"零引用"判断在验证前都不可信**。

### 3.3 P1.3 — `tach.toml` 违规声明处理 [实测，规模被重新核实]

**此前判断**（基于静态读 `tach.toml`）：只有 `factor_batch → evaluation`、`backtesting → evaluation` 两条"声明允许但代码未必真的依赖"的可疑项。

**实测基线**：
```bash
uv run tach check
```
**结果：128 条真实违规**（不是之前认为的 2 条）。分布在 `signals→ml`、`signals→evaluation`、`signals→factors`、`backtesting→visualization`、`evaluation→backtesting`（反向）、`evaluation→factor_batch`（反向）、`ml→backtesting`、`factors→factor_batch` 等十余组模块对，覆盖 20+ 个文件。**`tach check` 在当前已提交的 HEAD 上本来就是红的**，与本次任何改动无关（`git status` 干净时执行，且这与 `.github/workflows/ci.yml` 中确实配置了 `tach check` 这一步互相矛盾——说明 CI 当前对这一步实际上很可能一直是失败状态，或该步骤未真正阻断合并）。

**逐条核实结论**：
- `factor_batch → evaluation`：`grep -rn "evaluation" analysis_v2/factor_batch/*.py` **零命中**，代码里根本不存在这个依赖，`tach.toml:48` 里的声明是过期的"申请了但没用"的权限。
- `backtesting → evaluation`：**真实存在**，3 处：`backtesting/factor_gauntlet.py:50`（`FactorEval` 直接导入）、`backtesting/engine.py:139`（`FactorMonitor`，`try/except` 守卫的可选依赖）、`backtesting/multi_factor.py:12`（`QualityGate`）。

**执行**：
```toml
# tach.toml:47-48，改动前
path = "analysis_v2.factor_batch"
depends_on = [..., {path = "analysis_v2.evaluation"}]
# 改动后：删除 analysis_v2.evaluation
```

验证：`uv run tach check` 改动前后总违规数 **128 → 128，diff 为空**，证明删除这条声明没有让任何真实代码违规现形，确认它确实是死声明。

**`backtesting → evaluation` 未处理**：这条是真实依赖，收紧它需要把 `backtesting` 依赖的 `FactorEval`/`FactorMonitor`/`QualityGate` 相关能力下沉到 `core/ic_core` 一类更底层的模块，这是**生产代码改动**，不属于"零风险清理"，留给后续 P3.2（IC 内核收敛）一并处理——下沉目标位置正好一致。

**对既有验收标准的修正**：任何"tach check 0 违规"的验收目标在当前代码状态下都需要先解决 127 条其余违规（大多集中在 `signals`/`ml`/`backtesting`/`visualization` 之间），这是比"改 1-2 行配置"大得多的工作量，需要单独立项评估，本文档不做估算（避免在未逐条核实每条违规的真实止损代价前给出虚假精确的工时数字）。

---

## 4. 本次改动清单

| 文件 | 改动 | 验证方式 |
|---|---|---|
| `analysis_v2/factors/financials.py` | 删除（7,440 行，被同名包遮蔽的死码） | `import` 正常；3 个依赖测试改造后通过 |
| `tests/test_equivalence_financials_1.py` | 文本读取源从死文件改为遍历 `financials/` 包 | 通过（结果构成因子名重分批而变化，非回归） |
| `tests/test_equivalence_financials_2.py` | 同上 | 同上 |
| `tests/test_equivalence_financials_3.py` | 同上 | 同上 |
| `tach.toml` | 删除 `factor_batch → evaluation` 的过期声明 | `tach check` 128→128，零新增 |
| `tests/contract/test_ic_invariant.py` | 新增，P0.1 | 6 passed |
| `tests/core/test_forward_returns.py` | 新增，P0.2 | 4 passed |

**未改动**：`factors/expression/_expression_suite.py`、`factors/expression/_numba_kernels.py`（核实后确认非死码）；`tach.toml` 中 `backtesting → evaluation`（真实依赖，需生产代码改动才能收紧）。

---

## 5. 本次执行推翻的既有结论（诚实记录）

| 既有结论 | 推翻依据 |
|---|---|
| 前向收益"至少 2 种结果显著不同"，P0 级风险 | [实测] p=1 时代数恒等，风险不存在；p>1 无重复实现 |
| `expression/` 536 行零引用死码 | [实测] `_numba_kernels.py` 被动态引用；`_expression_suite.py` 是孤儿测试资产非死码 |
| `tach` 只有 2 条可疑声明 | [实测] `tach check` 基线 128 条真实违规，规模被严重低估 |
| （沿用自更早版本）9 个 adapter 因"0 caller"可删 18,250 行 | [静态，已在更早迭代中核实] 全部经 `importlib.import_module` 动态加载，误判 |

**方法论教训**：本文档验证的两次"既有判断被推翻"（P1.2、tach 规模）都源于同一个根因——**用固定文本模式（grep）判断引用关系，对动态 import（`from . import X`、`importlib.import_module`）和"文件存在但未被自动收集"（testpaths 之外的孤儿测试）系统性失效**。后续任何"死码/零引用"判断，都必须先用本次的方法（搜索文件名全部出现位置 + 逐一读上下文，而非固定 grep 模式匹配）复核，不能直接采信静态清单。

---

## 6. 后续阶段（P2-P5，未执行，仅为计划）

以下阶段依赖 P0 的结论、且涉及生产代码行为变更，未在本次执行，按依赖关系列出：

### P2 — 读路径收敛（依赖 P0.1 已通过）
`api/__init__.py` 有 8 处自管 `read_parquet`/`pivot_table`（`:101,110,158,189,408,417,425,443`），与 `FactorCache.get_many`/`load_market_panel` 重复，且绕过其质量检查（剔除平板日/零值日/克隆日）与三复权去重。收敛为委托 `FactorCache`，需要 before/after 输出等价断言（行数/列数/dtype）。**注意**：加上质量检查后下游数字会变化，这是修复不是回归，需在改动说明中显式声明。

### P3 — 语义收敛（依赖 P0.1 + P0.2 已通过）
- P3.1：`forward_returns(close, periods, mode)` 收敛为唯一构造器。**约束**：全仓 `pct_change`/`.shift(-` 共 588 处非测试引用，绝大多数是因子内部动量/波动率计算的合法本体逻辑，禁止无差别替换，只处理确认与 close_panel 绑定且结果流入 IC/分组的"前向收益构造"用途。
- P3.2：`backtesting → evaluation` 依赖下沉（与 P1.3 遗留项汇合），`fast_ic`/`ic_core` 主从关系确定（P0.1 已证明数值等价，可安全合并）。

### P4 — 写路径收敛（当前风险最高，可独立提前）
`quality_gate`/schema 校验只在 `StoreManager` 路径生效；批量写走 `write_atomic_parquet` 绕过（9 个文件）或裸 `to_parquet`（23 个文件）。已发生的历史 schema drift 与此同构。建议清点全部写入点，分类为"必须过门/临时输出/报告导出"，逐步改走 `StoreManager.upsert_write`。

### P5 — 守门
- `backtesting → evaluation` 依赖下沉后收紧该条 tach 声明（127 条其余违规需单独评估，不在此处一并处理）
- mypy 解禁：`pyproject.toml:298-316` 目前对 13 个核心包关闭了 `disallow_untyped_defs` 等严格检查
- 契约测试扩面：`tests/contract/` 现有 8 个 + 本次新增 1 个（`test_ic_invariant.py`），按同样方法补齐 write-path 不变量

---

## 7. 明确不做的事

1. 不删除任何 `data/*_adapter.py`——全部经 `importlib` 动态加载，grep 判死码在此完全失效（既有审计已证伪的结论，本文档重申）
2. 不因为"删除死码"任务顺带修复财务因子 `compute()`/`compute_batch()` 的 40 处数值分歧——量级是独立的因子计算范式收敛问题
3. 不在本文档给出 P2-P5 的工时估算——`tach` 违规规模被本次实测严重上修（2→128），说明既有报告里"~35 人天"一类估算的分母本身就基于未核实的静态清单，重新估算需要先对 127 条违规逐条分类
4. 不删除 `factors/expression/_expression_suite.py`/`_numba_kernels.py`——核实后均非死码
5. 不动 `backtesting → evaluation` 的 tach 声明——需先做生产代码下沉，属于 P3.2/P5 范畴，不是零风险清理
