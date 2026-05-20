# Phase C 收尾方案：6→4 阶段合并 + 硬编码清理

## 现状

| 指标 | 值 |
|------|-----|
| FactorRegistry 总量 | 1234 |
| 已实现 evaluate 因子 | 467（OHLCV 338, financial 46, macro 28, industry 28, gs_quant 17, valuation 10） |
| pipeline.py | 2238 行 |
| Phase 数量 | 7 阶段（0/0a/0b + 1/2/3/3b/4/5/6） |
| 分组系统 | 3 套并行：`classify_factors` + `build_batch_groups` + `build_unified_groups`（后者死代码） |

## 目标架构（4 阶段）

```
Phase A (原 Phase 0): 初始化 + DataCube + 因子分类
Phase B (原 Phase 1+2+3): 统一因子计算
Phase C (原 Phase 4+6): 后处理 + 归一化写入
Phase D (原 Phase 5): 慢因子回填
```

---

## Step 1: 清理 group_builder.py → 替换 build_batch_groups（~2h）

### 1.1 改造 `build_unified_groups()` 增加引擎组支持

当前 `build_unified_groups()` 不支持 ENGINE_GROUP_SPECS 里的向量化引擎组。需新增 `engine_*` 组分类。

**改动文件**: `group_builder.py`

```python
def build_unified_groups(
    factor_names: list[str],
) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)

    for name in factor_names:
        fac = FactorRegistry.get(name)

        # 引擎组（原 ENGINE_GROUP_SPECS 自动匹配）
        engine_gid = _match_engine_group(name)
        if engine_gid:
            groups[f"engine_{engine_gid}"].append(fac)
            continue

        # 表达式因子
        if isinstance(fac, ExpressionFactor):
            groups["expressions"].append(fac)
            continue

        # Lazy 因子（直接映射）
        if getattr(fac, "is_lazy", lambda: False)():
            groups["lazy"].append(fac)
            continue

        # 有 batch_input_map 的统一因子 → 按 source 自动分组
        if isinstance(fac, Factor):
            input_map = fac.batch_input_map()
            if input_map:
                key = make_group_key(input_map)
                groups[key].append(fac)
                continue

        # fallback: 个体计算
        groups["individual"].append(fac)

    return dict(groups)


def _match_engine_group(factor_name: str) -> str | None:
    """因子名是否匹配某个引擎组，返回组 id 或 None"""
    from .engine_group_specs import ENGINE_GROUP_SPECS
    for gid, _fn, names in ENGINE_GROUP_SPECS:
        if factor_name in names:
            return gid
    return None
```

### 1.2 `engine_group_specs.py` 新增 `_gid_to_fn` 映射

方便运行时根据组 id 找到 compute 函数。

**改动文件**: `engine_group_specs.py`

```python
ENGINE_FN_MAP: dict[str, str] = {gid: fn for gid, fn, _ in ENGINE_GROUP_SPECS}
```

---

## Step 2: 改造 pipeline._run_impl → 4 阶段（~3h）

### 2.1 新流水线结构

```python
def _run_impl(config, result, start_time):
    # ── Phase A: 初始化 ──
    # 原 Phase 0 + Phase 0a + Phase 0b，不变

    # ── Phase B: 统一因子计算 ──
    # 替代原 Phase 1 + Phase 2 + Phase 3 + Phase 3b
    _phase_b_unified_compute(config, dates, result, ...)

    # ── Phase C: 后处理 & 归一化写入 ──
    # 原 Phase 4 (postprocess) + 原 Phase 6 (normalize)
    _phase_c_postprocess_and_write(config, dates, result, ...)

    # ── Phase D: 慢因子回填 ──
    # 原 Phase 5 (backfill)
    _phase_d_backfill(dates, output_dir)
```

### 2.2 `_phase_b_unified_compute()` 实现

合并原 Phase 1（向量化）+ Phase 2（Path B）+ Phase 3（raw_+表达式）+ Phase 3b（size衍生）。

```python
def _phase_b_unified_compute(
    config, dates, result, data_dir, output_dir, processed_dates
):
    from .group_builder import build_unified_groups

    all_factors = _resolve_factors(config)
    groups = build_unified_groups(all_factors)

    # 按组类型顺序处理
    # 1. lazy 组：直接从 DataCube 映射
    # 2. engine_* 组：向量化引擎
    # 3. eval_* 组：Factor.evaluate 批量
    # 4. expressions 组：拓扑排序 + 表达式引擎
    # 5. individual 组：fallback compute 路径
    # 6. raw 展开：直接从数据源拉取
    # 7. size 衍生因子

    for group_key, factors in groups.items():
        if group_key == "lazy":
            _compute_lazy_group(factors, dates, output_dir, result)
        elif group_key.startswith("engine_"):
            _compute_engine_group(group_key, factors, config, dates, data_dir, output_dir, result, processed_dates)
        elif group_key.startswith("group_"):
            _compute_eval_group(factors, config, dates, data_dir, output_dir, result, processed_dates)
        elif group_key == "expressions":
            _compute_expr_group(factors, config, dates, output_dir, result)
        elif group_key == "individual":
            _compute_individual_group(factors, config, dates, output_dir, result, processed_dates)
```

### 2.3 各子函数职责

- `_compute_lazy_group`: 从 DataCubeRegistry 直接映射因子列（如 close/open 等面板列），写入 parquet
- `_compute_engine_group`: 调用 `get_engine_batch_groups()`，逻辑等同于原 Phase 1
- `_compute_eval_group`: 用 DataContext 调用 Factor.evaluate，逻辑等同于原 build_batch_groups 的 eval_* 组
- `_compute_expr_group`: 拓扑排序 + 求值表达式因子，逻辑等同于原 Phase 3 的表达式部分
- `_compute_individual_group`: 对每个日期循环调用 compute_batch，逻辑等同于原 Phase 2

### 2.4 删除原 Phase 函数

删除以下函数：
- `_phase1_batch()` → 替换为 `_compute_engine_group` + `_compute_eval_group`
- `_phase2_individual()` → 替换为 `_compute_individual_group`
- `_phase2B_by_stock()` → 保留但改为按需调用（仅在 individual 组有因子时）
- `_phase3_raw_and_expr()` → raw 部分合并到 lazy 组或独立，expr 部分合并到 `_compute_expr_group`
- `_compute_size_derived_factors()` → 保持独立但纳入 Phase B
- `_phase4_normalize_write()` → 移到 Phase C

---

## Step 3: 清理硬编码分类（~1.5h）

### 3.1 删除已废弃常量

| 常量 | 替换方案 | 清理策略 |
|------|----------|----------|
| `BATCH_CATEGORIES` | `is_vectorizable_factor()` | 删除，迁移引用到新函数 |
| `CATEGORY_TO_FILE_GROUP` | `get_file_group_for_category()` | 删除，迁移引用到新函数 |
| `BACKFILL_CATEGORIES` | `needs_backfill()` | 删除，迁移引用到新函数 |

### 3.2 迁移引用点

| 文件 | 引用 | 替换 |
|------|------|------|
| `config.py:classify_factors()` | 使用 BATCH_CATEGORIES | 仅用 `is_vectorizable_factor()` |
| `config.py:classify_factors()` | 使用 CATEGORY_TO_FILE_GROUP | 仅用 `get_file_group_for_category()` |
| `backfill.py` `_ffill_bfill_file_group` 调用者 | 使用 BACKFILL_CATEGORIES | 改为 `needs_backfill()` 运行时检测 |
| `legacy_factor_delegate.py:14` | 使用 BACKFILL_CATEGORIES | 改为 `needs_backfill()` |
| `tests/test_factor_batch.py` | 测试 classify_factors | 改为测试 `build_unified_groups()` |

### 3.3 `_LEGACY_MAP` 处理

`_LEGACY_MAP` 暂时保留，因为外部 adapter 和脚本可能仍用旧 category 字符串。
标记 `DEPRECATED` 并在下次大版本移除。

---

## Step 4: 删除冗余代码（~1h）

| 文件 | 删除内容 | 理由 |
|------|----------|------|
| `batch_engine.py` | `build_batch_groups()` | 被 `build_unified_groups()` 替代 |
| `batch_engine.py` | `_factor_batch_input_spec()` | 逻辑移入 `build_unified_groups` |
| `batch_engine.py` | `_auto_groups_cache` 相关 | 统一分组缓存由 pipeline 管理 |
| `batch_engine.py` | `build_batch_groups` 相关 import | 不再需要 |
| `batch_engine.py` | `_ALIAS_MAP` 的 subset | 别名逻辑应在写入层统一处理 |
| `config.py` | `classify_factors()` | 不再需要，由 `build_unified_groups()` 替代 |
| `pipeline.py` | 原 Phase 1/2/3 的旧函数 | 被新 Phase B 替代 |

---

## Step 5: 验证方案（~1h）

### 5.1 等价性测试

```bash
# L1: 冒烟测试 — 每个 InputTier 至少一个代表因子
pytest tests/test_migration_equivalence.py -x -v

# L2: 全量 evaluate vs compute_batch_factors 等价性
pytest tests/test_compute_batch_eval_equivalence.py -x -v

# L3: pipeline 旧 7 阶段 vs 新 4 阶段输出一致
# 需新写测试
```

### 5.2 验收标准

| 标准 | 指标 |
|------|------|
| 所有 L2 eligible 因子 evaluate == compute_batch_factors | diff < threshold |
| 新 pipeline 对同一日期+因子组合的输出 | 列值完全一致 |
| 性能不退化 | Phase B 总耗时 <= 原 Phase 1+2+3 总和 |

---

## 执行顺序与依赖

```
Step 1 (group_builder.py)       ← 无依赖
    │
    ▼
Step 2 (pipeline.py)            ← 依赖 Step 1
    │
    ├── 2.1 新 _phase_b_unified_compute 框架
    ├── 2.2 各子函数逐步替换 (engine→eval→expr→individual)
    └── 2.3 原 Phase 函数标记 deprecated
    │
    ▼
Step 3 (config.py + 调用方)    ← 依赖 Step 2（新 pipeline 已不再使用旧常量）
    │
    ├── 3.1 删除 BATCH_CATEGORIES / CATEGORY_TO_FILE_GROUP / BACKFILL_CATEGORIES
    ├── 3.2 迁移 backfill.py / legacy_factor_delegate.py / tests
    └── 3.3 标记 _LEGACY_MAP deprecated
    │
    ▼
Step 4 (删除冗余)              ← 依赖 Step 1-3
    │
    ├── 4.1 delete build_batch_groups() from batch_engine.py
    ├── 4.2 delete classify_factors() from config.py
    └── 4.3 delete old Phase 1/2/3 functions from pipeline.py
    │
    ▼
Step 5 (验证)                  ← 依赖 Step 1-4
    │
    ├── 5.1 冒烟测试
    ├── 5.2 等价性测试
    └── 5.3 性能对比
```

---

## 分级风险

| 风险 | 级别 | 缓解 |
|------|------|------|
| `build_unified_groups` 未覆盖 ENGINE_GROUP_SPECS 所有因子 | H | Step 1.1 新增 `_match_engine_group` |
| Phase B 同时处理 engine/eval/expr/individual 的顺序依赖 | M | expressions 需要拓扑排序；其他组无交叉依赖 |
| raw_ 展开的数据源与 DataCube 冲突 | M | raw_ 保持独立子阶段（原逻辑不变） |
| 旧常量仍有外部引用 | L | 先迁移后删除，留有 `_LEGACY_MAP` 兜底 |

---

## 预期产出

| 交付物 | 说明 |
|--------|------|
| 新 `pipeline.py` | 4 阶段，~1500 行（减 ~700 行） |
| 新 `group_builder.py` | 功能完整，含引擎组匹配 |
| 新 `config.py` | 无废弃常量 |
| 迁移后测试 | L1/L2/L3 全部通过 |
| `batch_engine.py` | 精简 ~200 行 |
