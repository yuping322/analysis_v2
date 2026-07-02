# API 契约与类型安全审计报告

**日期**: 2026-05-28  
**审计员**: 自动任务 (api-contract-audit-20260528-1808)  
**范围**: data/ 层接口、因子注册契约、类型注解一致性、近期 API 变更  

---

## 审计方向

1. **数据源契约** — AbstractDataSource 的所有 Mixin 和实现类的方法签名一致性
2. **因子注册契约** — FactorRegistry 的线程安全性和接口一致性
3. **返回类型一致性** — 关键方法的类型注解是否准确
4. **兼容性检查** — 最近 10 次 git commit 中的 API 变更

---

## 发现摘要

| 等级 | 数量 | 说明 |
|------|------|------|
| P0 | 1 | 线程安全问题 / 潜在数据竞争 |
| P1 | 2 | 类型注解缺失 / 接口一致性 |
| P2 | 2 | 近期破坏性变更 / 设计建议 |

---

## P0 — 线程安全问题

### 1. FactorRegistry 缺少线程锁机制

**文件**: `analysis_v2/ml/v3/factors/factor_registry.py`  
**类**: `FactorRegistry`

**问题**: FactorRegistry 的 `register()` 和 `get()` 方法直接操作内部 `_registry` 字典，没有任何线程同步机制。

```python
# 当前实现 (无锁)
def register(self, meta: FactorMeta) -> None:
    self._registry[meta.name] = meta  # 无锁保护

def get(self, name: str) -> FactorMeta | None:
    return self._registry.get(name)  # 无锁保护
```

**影响**: 在多线程环境下同时调用 `register()` 可能导致：
- 数据竞争 (data race)
- 字典迭代时修改 (RuntimeError: dictionary changed size during iteration)
- 因子注册丢失

**使用场景**: 已在 `price_volume_factors.py` 和 `fundamental_factors.py` 中使用全局单例 `FACTOR_REGISTRY.register()`，在高并发场景下有风险。

**建议**: 
```python
def __init__(self) -> None:
    self._registry: dict[str, FactorMeta] = {}
    self._lock = threading.RLock()  # 添加锁

def register(self, meta: FactorMeta) -> None:
    with self._lock:
        self._registry[meta.name] = meta
```

---

## P1 — 接口不一致 / 类型注解缺失

### 2. joinquant_adapter.get_stock_daily 缺少返回类型注解

**文件**: `analysis_v2/data/joinquant_adapter.py` (line 232)  
**方法**: `JoinquantAdapter.get_stock_daily`

```python
# 当前实现 (无返回类型)
def get_stock_daily(
    self,
    symbol: str | list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    count: int | None = None,
    adjust: AdjustType = "qfq",
):
    # ...
```

**对比其他适配器**:
- tushare_adapter.py: 有 `-> pd.DataFrame | dict[str, pd.DataFrame]` ✅
- akshare_adapter.py: 有 `-> pd.DataFrame | dict[str, pd.DataFrame]` ✅
- baostock_adapter.py: 有 `-> pd.DataFrame | dict[str, pd.DataFrame]` ✅

**影响**: 
- 类型检查器无法验证返回类型
- IDE 自动补全不准确
- 与其他适配器行为不一致

**建议**: 添加返回类型注解 `-> pd.DataFrame | dict[str, pd.DataFrame]`

### 3. joinquant_adapter 其他方法缺少返回类型

**文件**: `analysis_v2/data/joinquant_adapter.py`  
**方法**: `get_financial`, `get_market_spot`, `get_index_daily`

检查发现以下方法同样缺少返回类型注解：
- `get_financial` (line 412)
- `get_market_spot` (line 631)
- `get_index_daily`
- `get_industry_daily`
- `get_industry_classification`
- `get_industry_list`
- `get_money_flow`
- `get_stock_suspend`

**建议**: 统一为所有公开方法添加返回类型注解

---

## P2 — 近期 API 变更

### 4. qlib_alpha 模块重大重构

**文件**: `analysis_v2/factors/qlib_alpha.py` → `analysis_v2/factors/qlib/_alpha158.py`, `_alpha191.py`

**变更**: 单一 `qlib_alpha.py` 文件 (12424 行) 被拆分为：
- `_alpha158.py` (3995 行)
- `_alpha191.py` (8237 行)
- `_alpha_utils.py` (210 行)

**影响**: 任何直接引用 `analysis_v2.factors.qlib_alpha` 的代码需要更新 import 路径

**建议**: 保持 `analysis_v2/factors/qlib/__init__.py` 的兼容层，或更新 README 说明新的导入方式

### 5. data_cube 模块新增

**文件**: `analysis_v2/factor_batch/data_cube.py` (508 行)

**内容**: 新增 DataCube 相关类，用于行业数据立方体管理

**建议**: 验证是否需要添加到 `factor_batch/__init__.py` 导出

---

## 契约测试

已创建契约测试文件：`tests/contract/test_api_contract_audit_20260529.py`

测试覆盖：
1. MarketDataMixin 必需方法存在性验证
2. 各适配器 get_stock_daily 签名一致性验证
3. FactorRegistry 线程安全检查
4. AdjustType 有效值验证
5. 可选方法 NotImplementedError 行为验证

---

## 修复优先级

| 优先级 | 问题 | 预计工作量 | 建议时间 |
|--------|------|-----------|---------|
| P0 | FactorRegistry 添加线程锁 | 10分钟 | 立即 |
| P1 | joinquant_adapter 返回类型注解 | 15分钟 | 本周 |
| P1 | joinquant_adapter 其他方法注解 | 30分钟 | 本周 |
| P2 | qlib_alpha 兼容层 | 20分钟 | 下个迭代 |
| P2 | data_cube 导出验证 | 10分钟 | 下个迭代 |

---

## 附录: 审查的适配器

| 适配器 | get_stock_daily | 返回类型 | 状态 |
|--------|----------------|---------|------|
| AKShareAdapter | ✅ | ✅ 有注解 | 正常 |
| BaostockAdapter | ✅ | ✅ 有注解 | 正常 |
| TushareAdapter | ✅ | ✅ 有注解 | 正常 |
| JoinquantAdapter | ✅ | ❌ 缺少注解 | 需修复 |
| StorageDataSource | ✅ | ⚠️ 部分覆盖 | 正常 |

---

## 附录: 因子注册表检查

| 模块 | 线程安全 | 状态 |
|------|---------|------|
| FactorRegistry (ml/v3) | ❌ 无锁 | 需修复 |
| ExpressionFactor._expression_funcs | ✅ 有锁 | 正常 |
| DataSourceContext | ✅ 有锁 | 正常 |

---

## 清理步骤

Worktree 已创建在 `/tmp/wt-api-contract-audit-20260528-180837`，由调度器负责清理。
