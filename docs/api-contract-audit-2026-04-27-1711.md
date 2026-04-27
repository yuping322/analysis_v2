# API 契约与类型安全审计报告

**日期**: 2026-04-27 17:11
**分支**: edge-case-tests-2026-04-26-1507（注：因 git 沙箱锁文件限制，未能创建新分支）
**审计人**: Claude Scheduled Task

---

## 审计方向

本次审计选择以下三个方向：

1. **数据源契约**：AbstractDataSource 的实现类是否完全遵循接口
2. **返回类型一致性**：因子返回类型是否符合文档声明
3. **参数校验**：公开 API 是否对无效参数进行校验

---

## 1. 数据源契约审计

### 1.1 Jk2btDataAdapter 方法签名不一致 [P1]

**文件**: `analysis_v2/data/jk2bt_data_adapter.py`

| 方法 | 抽象接口签名 | 实现类签名 | 差异 |
|------|-------------|-----------|------|
| `get_index_components` | `date: str`（必填） | `date: Optional[str] = None` | 实现允许 None |
| `get_market_spot` | `date: str`（必填） | `date: Optional[str] = None` | 实现允许 None |

**影响**: 调用方按抽象接口签名传入必填参数，但 Jk2btDataAdapter 的实际签名允许省略。这种签名放宽（Liskov 替换原则的逆变违反）虽然不会导致运行时错误，但会导致 IDE 类型提示和静态检查无法发现问题。

### 1.2 Jk2btDataAdapter 存在接口外方法 [P2]

**文件**: `analysis_v2/data/jk2bt_data_adapter.py:434-450`

`Jk2btDataAdapter` 实现了 `get_ah_premium()` 和 `get_limit_list()` 方法，但这两个方法不在 `AbstractDataSource` 抽象接口中。

**历史问题**: 此问题在 `docs/api_contract_consistency_audit.md` 问题 #1 中已有记录，至今未修复。

**建议**: 在 `AbstractDataSource` 中补全这两个方法的抽象声明，或在 `Jk2btDataAdapter` 中将其标记为扩展方法（非接口方法）。

### 1.3 MockDataSource 与 AKShareDataSource 的 `get_stock_daily` 中 `adjust` 参数行为差异 [P2]

**文件**:
- `analysis_v2/data/mock_adapter.py:339-419`
- `analysis_v2/data/akshare_adapter.py:394-435`

`AbstractDataSource.get_stock_daily` 声明了 `adjust: AdjustType = "qfq"` 参数。

- **AKShareDataSource**: 在实现中使用了 `adjust` 参数，传递给新浪/腾讯 API
- **MockDataSource**: 接收了 `adjust` 参数但**完全未使用**，生成的数据不区分复权类型

**影响**: 在 Mock 环境下使用后复权或不复权的因子计算结果与前复权无差异，可能导致测试覆盖不到复权相关的路径。

### 1.4 Jk2btDataAdapter 的 `get_stock_daily` 参数类型不一致 [P1]

**文件**: `analysis_v2/data/jk2bt_data_adapter.py:50-64`

```python
# AbstractDataSource 声明:
def get_stock_daily(self, symbol: str, start_date: Optional[str] = None, ...)

# Jk2btDataAdapter 实现:
def get_stock_daily(self, symbol: str, start_date: Optional[datetime] = None, ...)
```

`start_date` 和 `end_date` 的类型在抽象接口中是 `Optional[str]`，但在 `Jk2btDataAdapter` 中是 `Optional[datetime]`。这是一个**类型契约违反**。

**影响**: 调用方按 `str` 类型传入日期，`Jk2btDataAdapter` 内部传递给 `jk2bt.data` 的函数，但下游是否接受 `str` 取决于具体实现。

---

## 2. 返回类型一致性审计

### 2.1 FactorBase.compute() 返回类型注解与实际不符 [P1]

**文件**: `analysis_v2/factors/base.py:93-117`

```python
@abstractmethod
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    """Returns: 因子值序列，索引为日期"""
```

但实际上大量技术因子返回 `pd.DataFrame`（多列）：
- MACD 因子返回 3 列 (dif, dea, macd)
- KDJ 因子返回 3 列 (k, d, j)
- Boll 因子返回 3 列 (upper, mid, lower)
- ADX 因子返回多列

`compute_batch` 方法（base.py:141-215）虽然处理了多列情况，但 `compute` 的类型注解与行为不匹配。

**历史问题**: 此问题在 `docs/api_contract_consistency_audit.md` 问题 #5 中已有记录，至今未修复。

**建议**: 修改返回类型注解为 `Union[pd.Series, pd.DataFrame]`，或在因子类上添加 `multi_column: bool` 标记。

### 2.2 compute_factors() 多列展开规则不一致 [P2]

**文件**:
- `analysis_v2/factors/base.py:1014-1031` (compute_factors 函数)
- `analysis_v2/factors/base.py:190-197` (compute_batch 方法)

两处对多列因子的列名展开规则不同：

```python
# compute_factors (line 1024-1025):
result[f"{name}_{col}"] = computed[col]
# 格式: {factor_name}_{column_name}

# compute_batch (line 195):
df.columns = [f"{col_name}_{c}" for c in df.columns]
# 格式: {column_name}_{symbol}  -- 注意顺序和含义完全不同
```

**影响**: 两处展开规则的格式和语义不同，下游解析多列因子结果时可能产生混淆。

---

## 3. 参数校验审计

### 3.1 AbstractDataSource 实现类缺少输入校验 [P2]

所有三个实现类（AKShareDataSource、Jk2btDataAdapter、MockDataSource）在公开 API 方法中均未对以下无效输入进行校验：

| 检查项 | 现状 | 建议 |
|--------|------|------|
| `symbol` 为空字符串 | 静默传给下游 | 抛 `ValueError` |
| `symbol` 格式无效 | 静默传给下游 | 校验格式或记录 warning |
| `start_date > end_date` | 可能返回空数据 | 抛 `ValueError` 或自动交换 |
| `count <= 0` | 静默传给下游 | 抛 `ValueError` |
| `date` 格式无效 | 下游抛不友好错误 | 提前校验格式 |

**示例** (AKShareDataSource.get_stock_daily):
```python
def get_stock_daily(self, symbol: str, start_date=None, end_date=None, count=None, adjust="qfq"):
    self._require_available()
    # 没有检查 symbol 是否为空、日期是否合法、count 是否为正数
```

### 3.2 normalize_date 错误信息不友好 [P3]

**文件**: `analysis_v2/core/utils.py`

`normalize_date()` 对无效日期字符串直接透传 pandas 的 `ValueError`，调用链很长时错误信息不包含参数来源。

此问题在历史审计文档问题 #10 中已记录，未修复。

### 3.3 safe_divide 存在死代码分支 [P3]

**文件**: `analysis_v2/core/utils.py:27-41`

第三个分支 `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` 永远不会被执行（被前两个分支覆盖）。

此问题在历史审计文档问题 #11 中已记录，未修复。

---

## 4. 缓存接口契约审计（附加发现）

### 4.1 FactorStore.merge() 中 .done 标记检查逻辑有误 [P1]

**文件**: `analysis_v2/core/cache/store.py:187-200`

```python
done_files = []
for tf in tmp_files:
    parts = tf.stem.split("_")
    pid = parts[2] if len(parts) >= 3 else parts[1]
    done_path = date_dir / f"_done_{pid}_{category}"
    if done_path.exists():
        done_files.append(tf)
    else:
        logger.warning("Missing .done marker for %s", tf)

if not done_files:
    raise RuntimeError(f"No completed temp files for date={date} category={category}")
```

当所有临时文件都缺少 `.done` 标记时，`done_files` 为空，抛出 `RuntimeError`。但此时 `tmp_files` 非空，意味着数据已写入但标记未写入（可能是进程崩溃）。此时应该尝试合并已有数据而非直接报错。

**建议**: 增加超时重试或降级策略，在 `.done` 标记缺失时仍然尝试合并。

### 4.2 FactorCacheManager.is_ready() 与 FactorStore.is_ready() 行为差异 [P2]

`FactorCacheManager.is_ready()` (manager.py:102-109) 和 `FactorStore.is_ready()` (store.py:394-401) 有两处实现：

- **Manager**: `meta.get("status") != "failed"` -- meta 为 None 时返回 True
- **Store**: `meta.get("status") != "failed"` -- meta 为 None 时返回 True

两者逻辑一致，但 Manager 的 `read_meta` 调用传递了 `date` 而非 `{date, category}`，这意味着元数据是**按日期级别**而非按 category 级别的。如果有多个 category 共享同一 `_meta.json`，状态可能不准确。

---

## 总结

| # | 问题 | 严重程度 | 影响范围 | 历史记录 |
|---|------|---------|---------|---------|
| 1.1 | Jk2btDataAdapter 签名不一致（可选参数） | **P1** | 类型安全 | 部分（问题 #6） |
| 1.2 | Jk2btDataAdapter 有接口外方法 | **P2** | 新数据源完整性 | 已记录（问题 #1） |
| 1.3 | MockDataSource 忽略 adjust 参数 | **P2** | 测试覆盖 | 已记录（问题 #2） |
| 1.4 | Jk2btDataAdapter 日期类型不匹配 | **P1** | 类型安全 | 未记录 |
| 2.1 | compute() 返回类型注解与实际不符 | **P1** | 静态类型检查 | 已记录（问题 #5） |
| 2.2 | 多列因子列名展开规则不一致 | **P2** | 下游解析 | 已记录（问题 #9） |
| 3.1 | 公开 API 缺少输入校验 | **P2** | 错误信息友好性 | 未记录 |
| 3.2 | normalize_date 错误信息不友好 | **P3** | 调试效率 | 已记录（问题 #10） |
| 3.3 | safe_divide 死代码分支 | **P3** | 维护负担 | 已记录（问题 #11） |
| 4.1 | FactorStore.merge .done 标记处理 | **P1** | 多进程可靠性 | 未记录 |
| 4.2 | 缓存元数据粒度问题 | **P2** | 多 category 状态 | 未记录 |

### 修复优先级

- **P0 (无)**: 本次审计未发现破坏性 API 变更
- **P1**: 问题 1.1、1.4、2.1、4.1 -- 影响类型安全和多进程可靠性
- **P2**: 问题 1.2、1.3、2.2、3.1、4.2 -- 影响代码一致性和测试覆盖
- **P3**: 问题 3.2、3.3 -- 维护性问题

### 建议行动

1. 在 `AbstractDataSource` 中补全 `get_ah_premium` 和 `get_limit_list` 的抽象方法声明
2. 统一 `Jk2btDataAdapter` 中 `start_date`/`end_date`/`date` 的类型为 `Optional[str]`
3. 修改 `FactorBase.compute()` 的返回类型注解为 `Union[pd.Series, pd.DataFrame]`
4. 在公开 API 入口处添加基础参数校验（symbol 非空、count > 0、日期格式合法）
5. 改进 `FactorStore.merge()` 中 `.done` 标记缺失时的降级策略
