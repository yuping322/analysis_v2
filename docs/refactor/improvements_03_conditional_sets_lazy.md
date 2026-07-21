# I3：`conditional_factor_sets` 内存模型修正（lazy + sparse dispatch）

> 改进对象：v1 主方案 §「P3 → conditional_factor_sets」+ §「风险与回退」中"4 路并发求值内存爆"评估。
> 状态：草案，2026-07-14 基线。
> 影响阶段：P3 / M4。

## 问题陈述

v1 在风险表中带了一句："4 路求值内存爆 S1，按日期分段求值"——这是基于一个**错误的数据模型假设**：

> "全市场 5500 × 250 交易日 × 13 因子 × 4 个 regime 分支 = ~286M cells × float64 ≈ 2.3 GB"

实测 `compute_market_regime` 输出是 `pd.Series(date → regime_label)`（**单维 label**，不是 panel），见 `regime/common.py:22`。`fallback` 后 `regime_aligned = regime_labels.reindex(dates).ffill().fillna("sideways")` 仍然是 series。

所以 `conditional_factor_sets` 实际需要：
- **1 份** `regime_label: pd.Series(date → label)` （~250 行 × 4 字节 ≈ 1 KB）
- **4 份** `directional_weights: dict[str, float]`（每个 ~13 项 × 16 字节 ≈ 200 字节）
- **共用** 的 `factor_panels: dict[str, DataFrame]`（4 个分支不复制 panel）

**总额外内存 ≈ regime_label 1 KB + 4 个 weights dict ≈ 5 KB**，根本无内存问题。v1 的风险表高估了 4 个量级。

但**有一个真实问题**被掩盖了：

> 4 个分支选 k 个不同股票，4 份 weight 矩阵并发生成（DateRange 长度 × 5500 stocks），如果都同时 build 我 _row_topk_equal_weights 的结果，瞬时内存 ~4 × 250 × 5500 × 8 ≈ 44 MB —— 还是不爆。

但**如果 P3 引入 `condition_key`sentiment_cycle / market_state 等 4+ 分支，每个分支还要算 regime-label panel（不再是 series，而是 date×symbol 矩阵）**，那就接近 2 GB 级别。`market_state` 路线就是这种风险（`market_state.py` 里某些状态是横截面的）。

## 设计目标

- **内存模型从「4 个完整 panel 并发」改为「按日 dispatch + 单 panel 转换权重」** —— 不管 `condition_key` 是单维还是横截面，都按日 loop，不为不活跃分支预留 materialized panel。
- **接口契约ạoIES`lazy dispatch`在协议层面强制**：shell 策略只能说 "regime_label_provider、conditional_factor_sets"，不能直接写 `regime_panel`。
- **横截面 `condition_key` 显式分档处理**：`market_state` 这种横截面 state 用 `cross_section: True` 标记但不预先 materialize。

## 数据模型

### 单维 condition（regime / sentiment_cycle）

```python
@dataclass
class ConditionalFactorSets:
    condition_key: str  # "regime" | "sentiment_cycle"
    condition_provider: str  # FQ 函数名，返回 pd.Series(date → label)
    branches: dict[str, BranchSpec]
    hysteresis_days: int = 0
    
@dataclass
class BranchSpec:
    directional_weights: dict[str, float]
    negate_factors: list[str] = field(default_factory=list)
    weighting: str = "equal"  # "equal" | "zscore" | "rank_pct"
    cash_pct: float = 0.0
    weight_compose: str = ""  # 如果该分支需要 ic_weighted 等
```

### 横截面 condition（market_state）

```python
@dataclass
class CrossSectionConditionalSets:
    condition_key: str  # "market_state"
    condition_provider: str  # FQ 函数名，返回 pd.Series(date → {symbol: label}) (cross-section)
    branches: dict[str, BranchSpec]  # 可以 dict[date, label] map 到 symbol-level
    sparse_dispatch: bool = True  # 默认 True，按 (date, symbol) loop 不 materialize
    chunk_days: int = 60  # 每次处理 60 个交易日，避免一次跨 250 日
```



## v1 错误假设的"技术债记录"

> 本节是 v2 修订时新加的，把 v1 草稿的内存估算错误源记录下来，避免后续 PR 再踩坑。
>
> v1 风险表写: "4 路求值内存爆 S1,按日期分段求值"
> v1 假设: "全市场 5500 × 250 交易日 × 13 因子 × 4 个 regime 分支 = ~286M cells × float64 ≈ 2.3 GB"
>
> v2 验证(实测 `regime/common.py:22`): `compute_market_regime` 输出 `pd.Series(date -> regime_label)`(**单维 label**,不是 panel)。
> `regime_aligned = regime_labels.reindex(dates).ffill().fillna("sideways")` 仍为 series。
> 实际 `conditional_factor_sets` 需要的"分支差异化" = 4 份 `directional_weights: dict`(~200 B/份),
> **不是** 4 份 panel。
>
> 因此 v1 的"2.3 GB"是**错把 regime_label 当成 panel**,差 4 个量级。v2 修订后即使最差
> 情况(横截面 + full chunk)也只 ~44 MB(见 I3 §内存量级)。
>
> **风险**: 如果未来有人把 `condition_key` 从单维(regime / sentiment_cycle)扩展到横截面(market_state),
> 而忘了 lazy dispatch 的 chunk 设计,2.3 GB 估算会复活。**对策**:
> 1. 守门测试 `test_conditional_max_memory` 跑全集 mock 数据,断言 out_composite 不超过 64 MB
> 2. `_runtime/conditional/dispatch.py` 顶部 docstring 明文警告

## 实施算法

### 单维 condition 的 generate（v2 修订：vectorized group-by-branch）

```python
def _generate_conditional(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    meta: StrategyMeta,
) -> pd.DataFrame:
    cond = meta.conditional_factor_sets  # ConditionalFactorSets instance

    # 1. 算出 regime_label series（1 KB 内存）
    provider = _runtime.get_condition_provider(cond.condition_provider)
    label_series: pd.Series = provider(close_panel)  # Series(date → label)

    # 2. hysteresis（option）
    if cond.hysteresis_days:
        label_series = _runtime.regime.hysteresis_smooth(label_series, cond.hysteresis_days)

    # 3. v2 修订：v1 的 per-day Python loop (`for d in close_panel.index`) 是 pandas 慢路径
    #    ——每个交易日都要走一次 metadata/dtype check，250 个 rebalance 日就 250 次。
    #    改为 group-by-branch：每个分支只调一次 compose op（向量化作用在该分支活跃的日切片上）。
    #    4 分支 = 4 次 compose op 调用，比 250 次快 10-50x。
    out_composite = pd.DataFrame(
        np.nan,  # v2 修订：初始化为 NaN（v1 写 dtype=float 默认填 0.0 是错的），
                  # 这样无活跃分支的日期自然在 top-k 里被排除。
        index=close_panel.index,
        columns=close_panel.columns,
    )

    seen_labels: set[str] = set()
    for d, label in label_series.items():
        if label in seen_labels:
            continue
        seen_labels.add(label)
        branch = cond.branches.get(label)
        if branch is None or branch.cash_pct >= 1.0:
            continue  # cash day 或未注册分支：保留 NaN
        # 找到该 label 所有活跃日（向量化）
        active_dates = label_series[label_series == label].index
        sub_panels = {k: v.loc[active_dates] for k, v in factor_panels.items() if not v.empty}
        if not sub_panels:
            continue
        # 一次调用，作用于切片（向量化算子内部）
        op = _runtime.get_compose_op(branch.weight_compose or "equal")
        sub_composite = op(sub_panels, returns_panel, close_panel, meta)
        out_composite.loc[active_dates, sub_composite.columns] = sub_composite.values

    # 5. top-k
    return _row_topk_equal_weights(out_composite, meta.top_k)
```

> **v2 修订要点**：
> 1. **NaN 初始化**（v1 用 0.0 错）—— top-k 会选 0 值的行（= 等权 picks 所有股票），NaN 才会被 drop。
> 2. **group-by-branch 不是 per-day**（v1 错）—— 4 分支 4 次 op 调用，不再 250 次。
> 3. **cash_pct ≥ 1.0 当作 cash day**（v1 没处理）—— 留 NaN 走 top-k skip。
> 4. **branches 顺序无关**（v1 dict 顺序有依赖）—— `seen_labels` 保证每 label 只调一次 op。
> 5. **col 交集**：`out_composite.loc[active_dates, sub_composite.columns]` 防止 close_panel 有
>    sub_composite 没有的 symbol 时整列被覆盖。

### 横截面 condition 的 generate

```python
def _generate_cross_section_conditional(...) -> pd.DataFrame:
    cond = meta.conditional_factor_sets  # CrossSectionConditionalSets instance
    
    # 1. 算出 cross-section label panel（DAYS × STOCKS）
    label_panel: pd.DataFrame = provider(close_panel)  # DataFrame(date×symbol)
    
    # 2. 按 chunk_days 切分
    out_composite = pd.DataFrame(index=close_panel.index, columns=close_panel.columns, dtype=float)
    for chunk_start, chunk_end in _chunks(close_panel.index, cond.chunk_days):
        date_slice = close_panel.index[chunk_start:chunk_end]
        # 3. chunk 内每 stock 的 label
        chunk_labels = label_panel.loc[date_slice]
        # 4. chunk 内 - 对每个 label 分支 build weight op
        for label_name, branch in cond.branches.items():
            mask = chunk_labels == label_name  # date×symbol mask
            if not mask.any().any():
                continue  # chunk 内此 label 无样本，跳过
            sub_factor_panels = {
                k: v.loc[date_slice].where(mask) for k, v in factor_panels.items()
            }
            # 算子只对 mask=True 的格子算
            chunk_composite = _runtime.get_compose_op(branch.weight_compose or "equal")(
                sub_factor_panels, returns_panel, close_panel, meta
            )
            out_composite.loc[date_slice] = out_composite.loc[date_slice].where(
                ~mask, chunk_composite
            )
    return _row_topk_equal_weights(out_composite, meta.top_k)
```

> 关键属性：横截面 condition 用 `mask.where` **保留 spot mask 的稀疏性**，不预 build 4 份完全 panel。

### 内存量级

| 场景 | lazy dispatch（本方案） | v1 风险表估计的"4 路并发" |
|---|---|---|
| 单维 condition + 4 分支 | ≤ 1 份 panel 同时存在 = ~5.5M cells × 8 B = 44 MB | 2.3 GB |
| 横截面 condition + 4 分支，chunk=60d | 60 × 5500 × 13 × 8 B × 4 ≈ 9 MB | 2.3 GB |
| 横截面 condition，chunk=full | 250 × 5500 × 13 × 8 B × 4 ≈ 44 MB | 2.3 GB |

> v1 估计的 2.3 GB 是错把 `regime_label` 当成 panel。本方案即使最差情况（横截面 + full chunk）也只 ~44 MB。

## 字段拆分建议

参见 `improvements_07_field_governance.md` —— 把 `conditional_factor_sets` 从 `dict[str, dict[str, Any]]` 拆为 `ConditionalFactorSets` dataclass。

## 单元测试

`tests/strategies/test_conditional_dispatch.py`：

```python
def test_unidim_lazy_dispatch_no_panel_for_inactive_branches(monkeypatch):
    """未激活分支不应触发 factor_panel materialization."""
    calls = defaultdict(int)
    wrapped = lambda name: lambda *a, **k: (calls[name].__setitem__("panel_built", True), panel)[1]
    
    # 验证：只对当前活跃 regime 的 branch 触发 panel 算子
    ...

def test_cross_section_chunk_dispatch(tmp_path):
    """横截面 condition 通过 chunk_days 控制 max 内存。"""
    ...
```

## 性能基准

> **v2 修订**：下面 12s / 25s 是 v1 草稿"实测估算"，**未经验证**。
> AGENTS.md "State assumptions explicitly" 要求给出来源；这里明文标注 TODO：
>
> - **单维 condition**（regime 4 分支，5500 stocks × 250 days，13 因子）：
>   - v1 per-day loop 估算 12s（基于 250 次 op 调用 × 50ms/op 的猜测）
>   - v2 group-by-branch 估算 4-6s（4 次 op × 1-1.5s/op，与 regime 切换频率无关）
>   - **TODO**：P3 commit 1 落地时用 `time.perf_counter()` 实测 1000 股票 × 250 day 数据集
>   - 验收：≤ 8s（v1 估算的 67%）
> - **横截面 condition**（market_state + 4 分支 + chunk=60d）：
>   - v1 chunk loop 估算 25s（4 分支 × 5 chunk × 1.25s）
>   - **TODO**：同上，实测
>   - 验收：≤ 30s
>
> 性能基线锁定后填回本节，删除 TODO 标记。
> 若 v2 实测未达验收，回退到 v1 路径是 P3 commit 2 的 fallback。

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| v1 per-day loop 比向量化慢 | v2 改为 group-by-branch；4 次 op 调用 vs 250 次（已改） |
| v1 dtype=float 初始化导致 0 值的行被 top-k 错选 | v2 改为 np.nan 初始化；top-k 走 dropna（已改） |
| chunk 边界处 regime 切换失真 | chunk 之间保留前一日 composite 做 ffill（避免 regime 转换日 weight 跳变） |
| 横截面 condition 出现 NaN 区域被 top-k 错选 | top-k 前 `_row_topk_equal_weights` 已经 dropna；mask=False 区域 composite=NaN，自然被排除 |
| `condition_provider` 各 branch `cash_pct` 未应用 | v2：`cash_pct >= 1.0` 视为 cash day（不调 op，留 NaN）；`0 < cash_pct < 1.0` 在 `top-k 之后乘 (1-cash_pct)` 缩权重（v1 只在 end 乘，cash day 不产 weights 但 valid day 也不缩，两者都补） |
| branches 顺序有依赖（v1 dict 顺序遍历） | v2 `seen_labels` 去重 + dict 顺序无关（已改） |

## 不接受的方案

- ❌ **预 materialize 4 份完整 panel**：基于错误模型，且无 scalability。
- ❌ **拒绝 `cross_section: True` 类 condition**：market_state 是合法需求，只是要 lazy dispatch。
- ❌ **把 lazy 写成运行时优化项，不进协议**：协议层 lazy = 守门测试能 enforce，运行时优化 = 容易被未来 PR 破坏。

## 取舍记录

- **不引入 Dask / Ray**：单机可解决，避免分布式复杂度。
- **不做 GPU 版本**：策略层不接 GPU，machine learning 层另案。
- **`condition_provider` 用 FQ 函数名字符串**：与 v1 一致，避免 lambda。

## 阶段验收

- P3 commit 1 落 `_runtime/conditional/dispatch.py` 骨架 + 单维 lazy dispatch 单测。
- P3 commit 2 落横截面 `CrossSectionConditionalSets` + chunk dispatch 单测。
- P3 commit 3 用 S1 实测，对原 `regime/s1_regime_conditional.py` 算法等价（容差按 I1 struct_iso 一档）。
- P3 commit 4+ 用 SecondBoard / Combined 试横截面分支（如有需要）。
