# I1：数值等价性验收方案细化

> 改进对象：v1 主方案 §「验证策略 → 数值等价性」。
> 状态：草案，2026-07-14 基线。
> 影响阶段：P0 – P4 每次壳化提交。

## 问题陈述

v1 单一容差 `IC < 1e-6`、`Sharpe < 0.005` 太粗，掩盖三类性质根本不同的差异：

1. **单调变换的尾部选股差异** — `zscore` 与 `rank_pct` 在 top-10% 选股边界处不一致，Sharpe 相同可能伴随 30% 持仓股票不同。
2. **动态权重算法的子集相关性** — `rolling_ic:60d` 与原 `S2_DynamicWeights` 的实现可能不一致，但不一致来源不在数值精度，而在 IR 算子的具体定义（窗口、min_periods、shift）。
3. **单调变换的非等价性** — `composite_fscore_quality` 的 NB: 任何 rank/zscore/abs(rank) 单调变换在 long-short 策略上产生相同回测指标（AGENTS.md Bug 27）—— v1 容差对所有变换都判等价，缺**正向证据**说明"等价是真的等价，不是因为变换天然具有差异性"。

## 设计目标

- **审计可追溯到策略层算法图**：每个壳化的策略给出一张「计算图 diff 表」，列出原算法每一步在壳化后的对应字段。
- **容差从单值改为矩阵**：按"变换类型 × 指标维度"区分容差。
- **持仓集合相似度作为前置门**：Sharpe 等价 ≠ 持仓等价；Jaccard ≥ 0.95 是 Sharpe 比较前的硬条件。
- **CI 自动化**：每 commit 存差量报告到 `data_cache/temp/audit/strategy_shell/<run_id>/`。

## 容差矩阵

> **容差定档修订（v2 草稿）**：
> 1. **结构同构**档 IC diff < 1e-10 / Sharpe diff < 1e-10 **过严**。跨 250 个 rebalance 日 × 5500 股的 float64 求和，
>    sum 顺序差异通常累积到 1e-8，1e-10 会让每个壳化都人工 debug。**改为 IC < 1e-6 / Sharpe < 0.005 / Jaccard ≥ 0.95**
>    （unit test 仍可用 1e-10 锁单独算子；integration test 放宽到 1e-6 容忍 fp noise）。
> 2. **单调变换替换**（zscore → rank_pct）行是**调参变更**（不要求"等价"），不是 bug。
>    容差矩阵接受它 = 鼓励"调试变换时不被报警"。**风险**：可能掩盖真实回归。
>    **缓解**：当 `weighting` 字段从 "zscore" 变到 "rank_pct" 时，**强制 PR 描述里说明**，并跑 `_row_topk_equal_weights` 的
>    invariant test（top-k 集合大小 = K，权重和 = 1）作为另一道守门。

| 变换类型 | IC diff | Sharpe diff | 持仓 Jaccard | 换手率 diff | 备注 |
|---|---:|---:|---:|---:|---|
| **结构同构** — 同一算法字段化（int/float 不动，sum 顺序不变） | < 1e-6 | < 0.005 | ≥ 0.95 | < 0.01 | 数值上"fp 噪声内"等价；1e-10 留给单算子 unit test |
| **单调变换替换** — zscore → rank_pct / abs(rank) 在 long-short 策略上（AGENTS.md Bug 27） | < 1e-6 | < 1e-6 | 1.000 | < 1e-3 | 单调变换数学等价（调参变更，不算回归） |
| **单调变换替换** — zscore → rank_pct 在 top-k long-only 策略上 | < 1e-6 | < 0.01 | ≥ 0.85 | < 0.05 | top-k 边界处选股差异；PR 必说明 |
| **weight_compose 算子替换** — `equal` → `ic_weighted` | n/a | n/a | n/a | n/a | 不要求等价，要求**优化**：新版 Sharpe ≥ 旧版 |
| **dynamic_weight_fn 实现替换** — `rolling_ir` 不同窗口/min_periods | < 0.005 | < 0.05 | ≥ 0.80 | < 0.10 | 算法本身容差放松 |

> **fail-fast 规则**（v2 增）：
> - Jaccard < 0.95 + Sharpe diff < 0.005 → 必然人工 audit（"看着等但其实不是"）
> - Jaccard > 0.95 + Sharpe diff > 0.005 → 也要人工 audit（"不同持仓但 risk profile 同" 隐藏 alpha 退化）
> - 两种情况都**不准走容差通道放行**

## 持仓集合 Jaccard 计算

- 对每期换仓日 t，`holdings_t = set(top_k weights > 0)`。
- 等价性用**每个换仓日 Jaccard 的日均**（不是全期并集 Jaccard）：

```python
def daily_holdings_jaccard(weights_old: pd.DataFrame, weights_new: pd.DataFrame) -> float:
    common = weights_old.index.intersection(weights_new.index)
    if len(common) == 0:
        return 0.0
    jaccards = []
    for d in common:
        old_pos = weights_old.loc[d][weights_old.loc[d] > 0].index
        new_pos = weights_new.loc[d][weights_new.loc[d] > 0].index
        if len(old_pos) == 0 and len(new_pos) == 0:
            continue
        j = len(old_pos & new_pos) / max(1, len(old_pos | new_pos))
        jaccards.append(j)
    return float(np.mean(jaccards)) if jaccards else 0.0
```

> **v2 修订（NaN + long/short 鲁棒性）**：

```python
def daily_holdings_jaccard(
    weights_old: pd.DataFrame,
    weights_new: pd.DataFrame,
    include_short: bool = False,  # long/short 策略需 True
) -> float:
    """日均 Jaccard；返回 0.0 if 无可比期。"""
    common = weights_old.index.intersection(weights_new.index)
    if len(common) == 0:
        return 0.0
    jaccards: list[float] = []
    for d in common:
        old_w = weights_old.loc[d].dropna()
        new_w = weights_new.loc[d].dropna()
        # 默认 long-only：只看多头持仓集合
        old_pos = old_w[old_w > 0].index
        new_pos = new_w[new_w > 0].index
        if include_short:
            # long/short: 多空并集考虑
            old_pos = old_w[old_w != 0].index
            new_pos = new_w[new_w != 0].index
        if len(old_pos) == 0 and len(new_pos) == 0:
            continue
        union = old_pos.union(new_pos)
        # 避免 union 为空时 division by zero
        if len(union) == 0:
            continue
        inter = old_pos.intersection(new_pos)
        jaccards.append(len(inter) / len(union))
    # 关键：jaccards 为空时显式返回 0.0（不是 np.mean([]) -> NaN + warning）
    if not jaccards:
        return 0.0
    return float(np.mean(jaccards))
```

- 阈值：≥ 0.95（top-k long-only 策略 v1 的 0.85 容易概率误判，0.95 等价于「平均每期 <=1 只股票不同」）。
- **CI 失败信号**（v2 双路）：
  - Jaccard < 0.95 但 Sharpe < 0.005 → "看着等但其实不是"，人工 audit
  - Jaccard > 0.95 但 Sharpe > 0.005 → "不同持仓但 risk profile 同"，可能 alpha 退化，人工 audit
  - 两种都不准走容差通道

## 计算图 diff 表（每个壳化策略必填）

模板：

```
策略: FScoreQuality
原文件: analysis_v2/strategies/fscore_quality.py:18-71
壳化声明: StrategyMeta("fscore_quality",
    directional_weights={f_score:+1, accrual:-1, grossprofit:+1, debt_to_equity_ratio:-1, current_ratio:+1},
    weighting="zscore",
    ...)

[原算法步骤]                      [壳化对应]                         [等价性]
1. for f in factors:               directional_weights 自动展开 + negate_factors
   if f in reversed: fv = -fv      negate_factors 隐式取负              结构同构
2. zscore: (fv - mean) / std       weighting="zscore" → standardize="zscore"  结构同构
3. concat(axis=1).mean(axis=1)     directional_weights 等权 = mean       结构同构
4. dropna().sort_values().head(k)  WeightedCompositeStrategy._row_topk_equal_weights  结构同构

NOTE: 原算法无行业中性化 / 无极值缩尾 / 无截面 rank → 壳化声明应保持 weighting="zscore"，不要升级到 "rank_pct"，否则落入容差矩阵的「单调变换在 top-k 上」一行（Jaccard ≥ 0.85 才通过，不允许）。

结论: 完全结构同构，按 v2 修订后的 `structural_iso` 档要求 IC diff < 1e-6 / Sharpe diff < 0.005 / Jaccard ≥ 0.95。
```

每个壳化 PR 必须附这张表，写入 `data_cache/temp/audit/strategy_shell/<strategy_name>/equivalence_audit.md`。

## CI 集成

### 新增测试文件

`tests/strategies/test_strategy_shell_equivalence.py`

```python
@pytest.mark.parametrize("strategy_name,old_class_path,tolerance_matrix_key", [
    ("fscore_quality", "analysis_v2.strategies.fscore_quality.FScoreQualityStrategy", "structural_iso"),
    ("curated_combo", "analysis_v2.strategies.curated_combo.CuratedComboStrategy", "structural_iso"),
    ...
])
def test_shell_equivalence(strategy_name, old_class_path, tolerance_matrix_key, tmp_path):
    # 1. 加载原策略 + 壳化策略各跑一次回测
    # 2. 计算 IC diff / Sharpe diff / Jaccard
    # 3. 按容差矩阵断言
    ...
```

### 测试数据缓存

- 每个壳化策略的"原算法回测结果"在 P0 阶段一次性产生，缓存到 `data_cache/temp/audit/strategy_shell/baselines/<strategy_name>.parquet`。
- 后续 commit 跑壳化回测直接对 baseline，**不需要每次重跑原算法**（baseline 由 P0 第一个 commit 锁定）。
- baseline 失效条件：原策略文件被修改、回测日期范围修改、因子定义修改 → 守门测试自动检测，要求重新生成 baseline。

> **v2 修订（baseline size + git LFS）**：
> - 5 strategy × 8y × ~250 trading days × ~5500 stocks × 8 B ≈ **55 MB** 一次性 baseline
> - P0-c1 锁 1 个 strategy = ~11 MB；P0-c6 锁 5 个 = ~55 MB
> - **不**走 `git lfs track`（AGENTS.md 禁 LFS）；改用 `data_cache/temp/audit/strategy_shell/baselines/` 
>   在 `.gitignore` 已生效（temp/ 整体忽略），但 baseline 需要**在 PR 描述里附 SHA-256 + file size 字段**作为
>   "PR-time 不可变指纹"——CI 校验：baselines/ 下的文件 SHA-256 必须等于 PR 描述里写的值。
> - 失效条件：原策略文件 / 回测日期范围 / 因子定义 改动 → CI fail + 报告"baseline stale, run scripts/lock_strategy_baseline.py 重生"
> - **不**写 "mtime 检查"（容易被 git checkout 改 mtime）；用 SHA-256 + git SHA 双指纹。

### CI 失败时的差量报告

写到 `data_cache/temp/audit/strategy_shell/<run_id>/`:

- `equivalence_summary.json` — 策略、容差矩阵 key、实测值、通过/失败。
- `weight_diff.parquet` — 每期权重 diff（便于排查边界选股差异）。
- `report.md` — 人类可读差量报告。

## 阶段无关的强制条款

> 任何壳化 commit 的 PR 描述必须包含以下三段（CI 自动检查）：

1. **构建对照**: 原算法版本 commit SHA + 壳化版本 commit SHA。
2. **等价性验证**: 容差矩阵 key + Jaccard + IC diff + Sharpe diff。
3. **基线 SHA**: `data_cache/temp/audit/strategy_shell/baselines/<name>.parquet` 锁定的 baseline SHA。

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| baseline 陈旧 | 守门测试对比 SHA + 文件 mtime；过期失败 |
| 新增因子定义改变 f_score 行为 | 在 `tests/strategies/test_strategy_shell_equivalence.py` 用 `@pytest.mark.slow` 一次回退，本地手工触发 baseline 重建 |
| Jaccard ≥ 0.95 在 small-cap 上太严 | 放宽矩阵：`small-cap` 类策略 Jaccard ≥ 0.90，但要求 IC diff < 1e-6 弥补 |
| 动态权重 algorithmic drift（rolling_ic 算子实现演化） | I2 章节里把 fusion 算子接口固化，算子内部修改触发新一轮等价审计 |

## 取舍记录

- **不引入 PB diff / Greeks diff**：策略层不需要，Port 层另案。
- **不强制全程容量回测**：等价性测试用一个固定时段（2018-01-01 ~ 2025-12-31 全市场）即可，跨域差异在回测层覆盖。
- **不强求 price-impact simulation**：等价性只看 weights 可能集，不看成交价滑点。
结论: 完全结构同构，按 v2 修订后的 `structural_iso` 档要求 IC diff < 1e-6 / Sharpe diff < 0.005 / Jaccard ≥ 0.95。
