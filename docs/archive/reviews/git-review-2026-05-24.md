# Git 提交分析报告 (2026-05-24)

**分析时间段**: 2026-05-22 22:05 ~ 2026-05-23 22:37
**提交数量**: 10 个
**分析方法**: 代码审查 + diff 分析

---

## 汇总统计

| 指标 | 数值 |
|------|------|
| 总变更行数 | +10,012 / -9,650 |
| 涉及核心模块 | factors/, factor_batch/, data/ |
| P0 问题 | 2 个 |
| P1 问题 | 4 个 |
| P2 问题 | 3 个 |
| P3 问题 | 2 个 |

### 变更模块分布

| 模块 | 提交数 | 主要变更 |
|------|--------|----------|
| factor_batch/pipeline.py | 7 | 重构、内存优化、增量计算 |
| factors/barra.py | 4 | 向量化重写、因子改名 |
| data/session_cache.py | 3 | 会话缓存重构 |
| factors/financials.py | 3 | 财务因子重写 |

---

## 详细分析

### P0 - 阻断性问题 (Critical)

#### 1. 697845f4999c6 — `_get_write_lock` 无限递归 Bug

**文件**: `analysis_v2/factor_batch/pipeline.py`
**严重程度**: 🔴 阻断级

**问题描述**:
```python
from ._pipeline_helpers import filter_valid_symbols, get_write_lock

def _get_write_lock(file_path: str) -> threading.Lock:
    return get_write_lock(file_path)  # ← 调用自己！
```

**影响**:
- 第 36 行从 `_pipeline_helpers` 导入 `get_write_lock`
- 第 132-133 行定义 `_get_write_lock` 函数调用 `get_write_lock`
- 但函数名叫 `_get_write_lock`，Python 解析时会先找本地定义 → 调用自己 → 无限递归

**验证**:
```bash
# grep 结果显示:
36:from ._pipeline_helpers import filter_valid_symbols, get_write_lock
132:def _get_write_lock(file_path: str) -> threading.Lock:
133:    return get_write_lock(file_path)
1723:    lock = _get_write_lock(file_path)
```

**建议修复**:
```python
# 方案 A: 直接调用，避免本地同名函数
lock = get_write_lock(file_path)  # 在 _write_factors 中

# 方案 B: 重命名本地函数
def _acquire_file_lock(file_path: str) -> threading.Lock:
    return get_write_lock(file_path)
```

---

#### 2. cb26323115588 — `data_cube.py` 删除 (1235 行)

**文件**: `analysis_v2/factor_batch/data_cube.py` (已删除)
**严重程度**: 🔴 阻断级

**问题描述**:
提交删除了 1235 行的 `data_cube.py`，但没有检查是否有其他文件引用该模块。

**验证**:
```bash
grep -r "data_cube" analysis_v2/ --include="*.py"
# 返回空 — 说明当前代码无引用（但 git history 中可能有）
```

**影响**:
- 如果有其他脚本或测试依赖 `data_cube.py`，运行时会 `ImportError`
- 历史代码（不在当前分支）可能仍引用该模块

**建议**:
- 搜索所有分支和 tag：`git log --all --full-history -- data_cube.py`
- 检查 `tests/` 目录是否有废弃测试文件

---

### P1 - 高优先级问题 (High Priority)

#### 3. 697845f4999c6 — `_filter_existing_factors` 未被调用

**文件**: `analysis_v2/factor_batch/pipeline.py`
**严重程度**: 🟠 高优先

**问题描述**:
`_filter_existing_factors` 函数仍存在于第 1667 行，但在 `_slice_one_date` 中被移除：

```python
# 旧代码 (cb263231 之前):
def _slice_one_date(date: str):
    factors_to_compute = _filter_existing_factors(...)  # ← 被移除了
    if not factors_to_compute:
        return date, "ok", None
    filtered_res = {
        n: p for n, p in all_res.items()
        if n in factors_to_compute and p is not None and not p.empty
    }

# 新代码 (_slice_one_date):
def _slice_one_date(date: str):
    filtered_res = {
        n: p for n, p in all_res.items()
        if p is not None and not p.empty  # ← 不再检查已有列
    }
```

**影响**:
- 增量计算逻辑失效，每次都会重新计算全量因子
- 违背了批量计算"跳过已有数据"的设计意图

---

#### 4. 116e87c9fd05 — Barra 因子 API 破坏性变更

**文件**: `analysis_v2/factors/barra.py`
**严重程度**: 🟠 高优先

**问题描述**:
```python
# 之前:
@FactorRegistry.register("raw_beta", aliases=["RAW_BETA", "raw_beta"])
class RawBetaFactor(FactorBase):
    name = "raw_beta"

# 之后:
@FactorRegistry.register("beta_raw", aliases=["BETA_RAW", "beta_raw"])
class RawBetaFactor(FactorBase):
    name = "beta_raw"
```

**影响**:
- 所有调用 `FactorRegistry.compute_factors_batch(["raw_beta"])` 的代码会失败
- 需要全量重新计算历史数据，因为因子名变更
- 外部依赖（如评估、ML 训练）可能仍用旧名

---

#### 5. 116e87c9fd05 — `future_stack` 兼容性

**文件**: `analysis_v2/factor_batch/pipeline.py`
**严重程度**: 🟠 高优先

**问题描述**:
```python
long_df = panel.stack(future_stack=True).reset_index()
```

**验证**:
```bash
grep "pandas" pyproject.toml
# "pandas>=1.5.0"
```

**影响**:
- `future_stack` 是 pandas 2.0+ 参数
- `pandas>=1.5.0` 意味着 1.5.x 用户会遇到 `TypeError`
- 需要更新 `pyproject.toml` 为 `pandas>=2.0.0`

---

#### 6. 697845f4999c6 — 写入逻辑变更

**文件**: `analysis_v2/factor_batch/pipeline.py`
**严重程度**: 🟠 高优先

**问题描述**:
```python
def _write_factor_result(df, file_path):
    # 移除了旧逻辑:
    # if os.path.exists(file_path):
    #     existing = pd.read_parquet(file_path)
    #     # 合并逻辑...
    
    normalized = normalize_output(df)
    tmp_path = file_path + ".tmp"
    normalized.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, file_path)
```

**影响**:
- 旧逻辑会合并已有 parquet 文件中的其他列
- 新逻辑直接覆盖，可能丢失已有数据列
- 如果同一文件被多个因子共享写入，会丢失非当前因子数据

---

### P2 - 中优先级问题 (Medium Priority)

#### 7. cb26323115588 — `config.force` 逻辑移除

**文件**: `analysis_v2/factor_batch/pipeline.py`
**严重程度**: 🟡 中等

**问题描述**:
多处移除 `force` 参数检查：
```python
# 旧代码:
if not config.force:
    # 检测损坏 parquet
    ...

# 新代码:
# 直接执行检测逻辑，无条件
```

**影响**:
- `force=True` 语义发生变化：不再跳过损坏检测
- 如果用户依赖 `force=True` 跳过验证，会行为异常

---

#### 8. 697845f4999c6 — `skip_panel_ctx` 参数泄漏

**文件**: `analysis_v2/factor_batch/pipeline.py`, `analysis_v2/factors/base.py`
**严重程度**: 🟡 中等

**问题描述**:
```python
FactorRegistry.compute_factors_batch(
    sub_factors,
    config.symbols,
    start_date=chunk_start,
    end_date=chunk_end,
    factor_workers=config.factor_workers,
    skip_panel_ctx=config.skip_batch,  # ← 新参数泄漏到外部
)
```

**影响**:
- `skip_panel_ctx` 是内部优化参数，不应在 CLI 层面暴露
- 用户可能误用导致性能问题

---

#### 9. 2d9de81ba86d — session_cache 并发安全

**文件**: `analysis_v2/data/session_cache.py`
**严重程度**: 🟡 中等

**问题描述**:
147 行变更涉及会话缓存重构，需确认线程安全：
- `_load_ohlcv` 等方法是否线程安全
- 缓存失效策略是否与其他并发任务冲突

**建议**: 检查是否有 `concurrent.futures` 并发调用 session_cache

---

### P3 - 低优先级问题 (Low Priority)

#### 10. 5cf129c834b0 — 大量测试/文档文件

**严重程度**: 🔵 低

**问题描述**:
提交 5cf129c 增加了大量测试和文档文件（64 个新文件），包括：
- `docs/factor-validation-*.md`
- `docs/edge-case-tests-*.md`
- `docs/numerical-audit-*.md`
- `scripts/factor_validation.py`

**影响**:
- 仓库体积快速增长
- 文档碎片化，难以维护
- 建议：定期合并或清理过期文档

---

#### 11. 116e87c9fd05 — BarraFactor 命名不一致

**文件**: `analysis_v2/factors/barra.py`
**严重程度**: 🔵 低

**问题描述**:
`RawBetaFactor` 类名与新名称 `beta_raw` 不一致：
```python
class RawBetaFactor(FactorBase):
    name = "beta_raw"  # ← 类名仍保留旧名
```

**建议**: 重命名为 `BetaRawFactor` 保持一致性

---

## 高风险提交优先级排序

| 优先级 | Commit | 问题 | 建议 |
|--------|--------|------|------|
| P0-1 | 697845f4999c6 | `_get_write_lock` 递归 | **立即修复** |
| P0-2 | cb26323115588 | `data_cube.py` 删除 | 搜索所有引用 |
| P1-1 | 697845f4999c6 | 增量计算失效 | 恢复 `_filter_existing_factors` 调用 |
| P1-2 | 116e87c9fd05 | 因子名破坏性变更 | 添加别名兼容旧名 |
| P1-3 | 116e87c9fd05 | `future_stack` 兼容性 | 更新 pandas 版本要求 |
| P1-4 | 697845f4999c6 | 写入覆盖问题 | 恢复合并逻辑 |

---

## 建议

1. **优先修复 P0-1** (`_get_write_lock` 递归) — 阻止任何运行
2. **检查 data_cube.py 引用** — 在 CI 中添加导入检查
3. **恢复增量计算逻辑** — 确保 `_filter_existing_factors` 在 `_slice_one_date` 中被调用
4. **添加因子名别名** — `beta_raw` 添加 `raw_beta` 别名保持兼容
5. **更新 pandas 版本** — `pyproject.toml` 改为 `pandas>=2.0.0`
6. **恢复写入合并逻辑** — 或在文档中明确说明新行为

---

*报告生成时间: 2026-05-24 02:00*