# I5：FScoreQuality 算法等价审计作为 P0 模板

> 改进对象：v1 主方案 §「P0 → 可壳化策略清单 → FScoreQuality」。
> 状态：草案，2026-07-14 基线。
> 影响阶段：P0 第一个 commit 之前必须先做完。

## 问题陈述

v1 在 P0 策略清单把 FScoreQuality 列为首位：

```
| FScoreQuality | fscore_quality.py | directional_weights={f_score:1, accrual:-1,
                | grossprofit:1, debt_to_equity_ratio:-1, current_ratio:1}
                | + weighting="zscore" + top_k=30 | 71 |
```

但实测 `fscore_quality.py` 原算法有 1 处隐式约束（`if len(available) < 2: return`）和 1 处隐式行为（`factor_names` 在数据缺失时静默跳过），壳化声明**没有**对应字段表达。

而 `tests/strategies/test_composite_factor.py` 已经**锁定** `composite_fscore_quality` 的 OOS Sharpe=1.060 / AnnRet=30.05% / MaxDD=-30.10%：
- 这个 contract test 锁的是 **`composite_fscore_quality`**（即 `factors/composite/` 下的 composite 因子），不是 `strategies/fscore_quality.py:FScoreQualityStrategy` 这个策略类。
- 两者**可能不是同源**——composite_factor 在 factor 层算，FScoreQualityStrategy 在 strategy 层算，分别从不同位置被注册到 `StrategyMeta`。

P0 第一个壳化的 PR 必须先**做这次审计验证假设**，避免：
- 壳化声明产出和原类不一致 → contract test 不通过；
- 误把 composite 因子当成策略类 → 等价性对照对象错误。

## 设计目标

- **P0 模板化**：第一个壳化 PR 提供完整"算法等价审计"工作流，后续 5 个壳化 PR 复用。
- **审计结果可追溯**：审计报告作为 PR 描述模板的一部分，CI 能解析。
- **baseline 锁定**：审计完成时锁 baseline.parquet，后续 PR 对照 base。
- **失败时早期发现**：审计阶段就发现不一致 → 修正壳化声明或决定不壳化（保留 strategy_class），**而不是**等 contract test 通过后再排查。

## 审计工作流（P0 commit 1 之前）

### 步骤 1：算法图提取（手工）

从原 `fscore_quality.py:18-71` 提取计算图：

```
原始：
on_data(data, date):
  1. self._date_count += 1
  2. if self._date_count % self.rebalance_days != 0: return       # 每 5d 调仓
  3. for fname in factor_names:
       if fname not in data.columns: continue
       fv = data[fname].copy()
       if fname in self.reversed: fv = -fv                          # 反向因子取负
       fv = (fv - fv.mean()) / (fv.std() + 1e-10)                   # 横截面 z-score
       available.append(fv)
  4. if len(available) < 2: return                                 # 数据缺失保护
  5. composite = pd.concat(available, axis=1).mean(axis=1)         # 等权合成
  6. top = composite.dropna().sort_values().head(top_n)            # top-30 选股
  7. self._portfolio = list(top.index)                             # 持仓更新
```

### 步骤 2：壳化声明对照

```
壳化:
StrategyMeta(
    name="fscore_quality",
    directional_weights={
        "f_score": +1.0, "accrual": -1.0, "grossprofit": +1.0,
        "debt_to_equity_ratio": -1.0, "current_ratio": +1.0,
    },
    weighting="zscore",       # 步骤 3
    rebalance_days=5,         # 步骤 2
    top_k=30,                 # 步骤 6
    min_factors_required=2,  # 步骤 4 的对应字段（v1 缺！需补）
)
```

> **声明缺字段发现 1**：`rebalance_days` 没在 v1 P0 字段集中（v1 P0 列了 negate_factors / weighting / weight_compose / directional_weights / standardize 共 5 个，但没 `rebalance_days` / `min_factors_required`）。

### 步骤 3：等效性数学验证

```
[原算法]                                    [壳化]                                  [等价]
1. rebalance_days=5                         rebalance_days=5                        完全等价
2. -fv for reversed                         negate_factors 隐式                     完全等价
3. cross-section z-score                     weighting="zscore" → standardize="zscore"  完全等价
4. min 2 factors                            ??? — P0 新增 `min_factors_required: int = 2`
5. concat(axis=1).mean(axis=1)              directional_weights 等权                 完全等价
   = Σ w_f · zscore(f) where w_f = 1/N
6. top-30                                   top_k=30 → _row_topk_equal_weights      完全等价
7. 数据缺失跳过该因子                        directional_weights 中只取 panel available 的因子
```

> **simplicity check**：是否需要新增 `min_factors_required: int`？
> - 原算法 `if len(available) < 2: return` 强制至少 2 个因子有数据。
> - 壳化若不强制，单因子有数据时仍会算合成 → 与原算法不一致。
> - 在 `WeightedCompositeStrategy._generate_via_compose` 末尾加一行 `if active_factors < meta.min_factors_required: return DataFrame()`。
> **决定**：在 P0 新增该字段，进 I7 字段治理 PRD。

### 步骤 4：与 `composite_fscore_quality` 因子源核对

```
$ grep -rn "composite_fscore_quality" analysis_v2/ tests/
```

预期：
- composite factor 在 `analysis_v2/factors/composite/` 下定义；
- contract test 在 `tests/strategies/test_composite_factor.py`；
- 两者 OOS 数据匹配（Sharpe=1.060）。

**如果 contract test 锁的是 factor，不是 strategy**：
- FScoreQualityStrategy 这个壳化 PR 不影响 contract test，contract test 不需要改。
- 但壳化 PR 需要在测试矩阵里加一条：`tests/strategies/test_fscore_quality_shell.py`，跑回测比对 baseline，与 contract test **共用同一组 baseline.parquet**（前提是两个算法产出 weights 等价；若不等价，则两个 baseline 各存一份，PR 注释说明差异源）。
**如果两者算法在日常运行下完全同源**（高概率）：
- 那么 contract test 的 OOS Sharpe=1.060 直接就是壳化后的 baseline 阈值，CI 检查壳化 OOS 阈值与 contract test 阈值一致即可。

> **v2 修订（baseline 不共享）**：
> 实测 `composite_fscore_quality` factor（`factors/composite/fscore_quality.py:54-133`）
> 与 `FScoreQualityStrategy` strategy（`strategies/fscore_quality.py:18-71`）是
> **两套独立实现**：
> - 5 个源因子相同（`f_score` / `accrual` / `grossprofit` / `debt_to_equity_ratio` / `current_ratio`）
> - 2 个反向因子相同（`accrual` / `debt_to_equity_ratio`）
> - 都做横截面 z-score + 等权 mean
> - 都不是引用对方，**没有同源依赖**
> - OOS 数字恰好一致（Sharpe=1.060 / AnnRet=30.05% / MaxDD=-30.10%）是因为构造方式相同
>
> 因此 `lock_strategy_baseline.py` 锁的 baseline 应该是**壳化 PR 自己的 baseline**，
> 不与 `test_composite_factor.py` 共享。`test_composite_factor.py` 锁的是 factor 路径 OOS，
> 壳化 PR 锁的是 strategy 路径 OOS；两个独立 audit 报告：
> - `data_cache/temp/audit/factor_composite_fscore_quality/` （contract test 已有）
> - `data_cache/temp/audit/strategy_shell/audit/fscore_quality.md` （壳化 PR 新建）
>
> **顺带 cleanup 提示**（不属本 PR）：`tests/strategies/test_composite_factor.py` 文件名误导
> （测的是 factor 不是 strategy），建议改名 `tests/factors/test_composite_fscore_quality.py`，
> 但属无关 PR，本任务不动。

### 步骤 5：跑等价回测

```bash
# 1. 锁 baseline（原算法）
python scripts/lock_strategy_baseline.py \
    --strategy fscore_quality \
    --via class \
    --start 2018-01-01 --end 2025-12-31 \
    --universe a_share_full \
    --out data_cache/temp/audit/strategy_shell/baselines/fscore_quality.class.parquet

# 2. 跑壳化
python scripts/lock_strategy_baseline.py \
    --strategy fscore_quality \
    --via shell \
    --start 2018-01-01 --end 2025-12-31 \
    --universe a_share_full \
    --out data_cache/temp/audit/strategy_shell/runs/fscore_quality.shell.parquet

# 3. 等价性审计
python scripts/audit_strategy_equivalence.py \
    --baseline data_cache/temp/audit/strategy_shell/baselines/fscore_quality.class.parquet \
    --candidate data_cache/temp/audit/strategy_shell/runs/fscore_quality.shell.parquet \
    --tolerance structural_iso \
    --out data_cache/temp/audit/strategy_shell/audit/fscore_quality.json
```

> **v2 修订（脚本位置）**：`scripts/debug/` 按 AGENTS.md 规则是"用完即删，不提交"目录。
> 但 `lock_strategy_baseline.py` / `audit_strategy_equivalence.py` 是**长期维护**的
> （P0-c1 之后每阶段都用），所以放 **`scripts/`** 不是 `scripts/debug/`。
> 长期脚本需要 docstring + 类型注解 + 通过 ruff + mypy 守门。

### 步骤 6：写审计报告

`data_cache/temp/audit/strategy_shell/audit/fscore_quality.md`：

```markdown
# FScoreQuality 壳化等价性审计

## 算法图
[步骤 1 + 步骤 3 表]

## 审计结论
- 容差矩阵 key: `structural_iso`
- IC diff: __ (期望 < 1e-10)
- Sharpe diff: __ (期望 < 1e-10)
- 持仓 Jaccard: __ (期望 = 1.000)
- 换手率 diff: __ (期望 < 1e-6)

## 新增字段提议
- `min_factors_required: int = 2` — 见 I7 PRD §3.4
- `rebalance_days: int = 5` — 见 I7 PRD §3.5

## baseline 锁定
- SHA: <git-sha>
- Path: data_cache/temp/audit/strategy_shell/baselines/fscore_quality.class.parquet

## 下游测试联动
- 不影响 tests/strategies/test_composite_factor.py（contract test 锁的是 factor 不是 strategy）
- 新增 tests/strategies/test_fscore_quality_shell_equivalence.py
```

### 步骤 7：P0 commit 1 PR 包含内容

```
P0 commit 1: FScoreQuality 壳化（首例模板）
├── analysis_v2/strategies/_runtime/__init__.py
├── analysis_v2/strategies/_runtime/fields.py             # 字段注册表骨架
├── analysis_v2/strategies/_runtime/registry.py            # 算子注册表骨架
├── analysis_v2/strategies/_runtime/weight/compose.py      # equal 算子（其它 5 算子后续 commit）
├── analysis_v2/strategies/_runtime/weight/standardize.py  # zscore / rank_pct / raw
├── analysis_v2/strategies/registry.py                     # FScoreQuality 注册改成壳化
├── analysis_v2/strategies/fscore_quality.py              # 加 [SHIM] 标注 + 转发
├── tests/strategies/test_strategy_shell_rules.py
├── tests/strategies/test_compose_op_contract.py
├── tests/strategies/test_fscore_quality_shell_equivalence.py
├── scripts/lock_strategy_baseline.py          # 长期维护，放 scripts/ 不放 scripts/debug/          # 长期维护，放 scripts/ 不放 scripts/debug/
├── scripts/audit_strategy_equivalence.py     # 同上
├── scripts/migrate/upgrade_strategy_meta_v1_to_v2.py  # v1→v2 字段格式升级（I7 一并落地）
├── docs/refactor/strategy_shell_shim_register.md          # 登记 FScoreQuality [DONE v0.x]
├── docs/refactor/improvements_05_fscore_audit_template.md
└── data_cache/temp/audit/strategy_shell/audit/fscore_quality.md
```

后续 5 个壳化策略（CuratedCombo / F1-F4 / regime S3 / production P1-P6/P10/P11-P13）按本模板执行：
1. 算法图提取
2. 壳化声明对照
3. 等效性数学验证
4. 与已有 contract test 核对（若有）
5. 跑等价回测
6. 写审计报告
7. 全套契约 → 一个 commit

## 模板复用清单

后续策略对照模板"步骤 1 - 步骤 7"逐项执行：

| 策略 | 步骤 4 contract test 联动 | 步骤 6 baseline 名 | 备注 |
|---|---|---|---|
| CuratedCombo | 无现成 contract test | `curated_combo.class.parquet` | 注意 `_standardize` 是 rank+clip+zscore 不是纯 zscore |
| F1-F4 (registry.py:124-148) | 无现成 contract test | `f1.class.parquet` 等 | 壳化前 fusion 路径等价审计 |
| regime S3 | 无现成 contract test | `regime_s3.class.parquet` | 注意 _REGIME_CASH cash_pct 处理 |
| regime S2 | 无现成 contract test | `regime_s2.class.parquet` | rolling_ir 算子实现一致性 |
| regime S4 | 无现成 contract test | `regime_s4.class.parquet` | universe_filter 删除费用 |
| production 各条 | production_eval_v1-v7 / `docs/refactor/production_eval_report.md` 已有结论 | 复用现有 baseline | **首次有现成 baseline** |

> `production_eval_report.md` 列了 26 个 prod_* 因子 IC 与 6 个策略回测对比的 Sharpe —— 部分壳化策略可以**直接复用**这些 baseline，不需重跑。

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| 算法图提取出错（漏步骤） | PR 描述强制附审计报告，CI 解析等价测试不通过的 PR fail |
| baseline 与 contract test 锁的 OOS 不一致 | 步骤 4 显式核对；不一致时 PR 备注差异源 |
| `min_factors_required` 字段被 P0 其他策略 enforced 不一致 | I7 字段 PRD 统一规定 default = 2，不强制修改现有策略 |
| 新 field 需要修 107 个 `StrategyMeta(...)` 调用？ | 不需要：default 值 + `__post_init__` 兼容 107 个旧实例化 |
| contract test 锁的因子 OOS 偏离 | 与 contract test 锁定值偏差 > 0.05 时 PR 描述里说明是 strategy 改造还是 factor 改造 |

## 取舍记录

- **不批量壳化 5 个策略在 P0 commit 1**：先做 1 个，证明模板有效，再放 4 个。
- **不引入额外字段集 P0.5**：`min_factors_required` + `rebalance_days` 这 2 字段加进 P0 原有 5 字段集（合 7 字段，I7 字段上限 35 仍够）。

## 阶段验收

- P0 commit 1 落地后，整套等价性审计流水线在 CI 跑绿；
- P0 commit 2-6 按「模板步骤 1-7」复用，每个 commit 内含审计报告；
- M1 完成时 `data_cache/temp/audit/strategy_shell/audit/` 至少 5 份 markdown 报告。
