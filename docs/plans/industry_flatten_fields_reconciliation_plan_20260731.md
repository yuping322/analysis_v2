# Industry 表 flatten_fields 与 schema 不一致修复方案

> 关联日志：`analysis-v2 data field list` 运行时输出
>   `表 'industry' flatten_fields ['industry', 'industry_code'] 不在 schema 中（迁移前既有问题，未在本次迁移中修正）`
> 触发位置：`analysis_v2/data/_registry.py:283-288`（注册阶段校验，仅 warning 不阻断）
> 范围：1 个根因（schema 与 flatten_fields 漂移）+ 4 个跟随改动 + 3 个评估产物失效
> 总工时估算：~3-4h（含 dry-run + 测试 + 回归验证）
> 状态：**方案待用户确认；任何代码改动开工前需先批准 A 阶段红线**

---

## 0. 修复范围矩阵

| 阶段 | 子项 | 类型 | 工时 | 风险 |
|---|---|---|---|---|
| **A. 前置验证** | dry-run + 基线测试 | 不改代码 | 0.3h | 必须先做 |
| **B. 根因修复** | B1 修 `meta.py:46` flatten_fields | 1 行改 | 0.2h | 高 |
|  | B2 修 `Storage.get_stock_industry` 返回 dict key | 3 行改 | 0.2h | 高 |
| **C. 跟随修复** | C1 修 `verify_svr_residual.py:86,92` | 2 行改 | 0.1h | 中 |
|  | C2 修 `build_factors_all_v2.py:137` 注释 | 1 行改 | 0.05h | 低 |
| **D. 回归测试** | D1 跑 `_registry.py` 注册全过 | 0.2h | 0.05h | 低 |
|  | D2 跑 `test_mixin_schema_equivalence.py`（已记录此债） | 0.2h | 0.2h | 低 |
|  | D3 重新生成 factors_raw.parquet 抽样验证 | — | 0.5h | 中 |
| **E. 评估产物处理** | E1 重跑 cond_ic catalog 或标注失效 | — | 1h | 中 |
| **F. 文档同步** | F1 在 `docs/known_issues.md` 标 ✅ 已修复 | — | 0.1h | 低 |
| **不做** | — | — | — | — |
| **已废弃方案** | 仅改 B1 不改 B2（A 方案简化版） | — | — | ❌ 会让所有 adapter 取不到任何 field，比现状更糟糕 |

---

## 1. 根因诊断

### 1.1 不一致现场

`analysis_v2/schemas/meta.py:26-47` 的 `INDUSTRY` 表配置：

```python
INDUSTRY = CacheTable(
    name="industry",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "industry_l1": "string",   # ← schema 实际列名
        "industry_l2": "string",
        "industry_l3": "string",
        "source": "string",
        "fetch_date": "date",
        "_source": "string",
    },
    primary_key=["symbol", "fetch_date"],
    storage_layer="meta",
    frequency="none",
    provider_method="get_industry_classification",
    custom_storage=True,
    flatten_enabled=True,
    flatten_max_lag=0,
    flatten_fields=["industry", "industry_code"],   # ← 与 schema 不一致
)
```

| 项 | 当前值 | 期望（按 schema 一致性） |
|---|---|---|
| `schema` 列 | `industry_l1`, `industry_l2`, `industry_l3`, `source` | — |
| `flatten_fields` | `["industry", "industry_code"]` | `["industry_l1", "industry_l2", "industry_l3"]`（与 schema 三列同名） |

### 1.2 历史脉络

- 早期 `industry` schema 用单列 `industry`。
- 后来改为多级 `industry_l1/l2/l3`，**但 `flatten_fields` 漏改**。
- 2026-07-29 `aedd375e` "refactor(schemas): lift table contracts out of core" 把 schema 包从 `core.schemas` 提到 `analysis_v2.schemas`，迁移过程中**没动 flatten_fields**。
- `tests/data/test_mixin_schema_equivalence.py:37` 已经显式注释 "industry 表的 flatten_fields 早于本次迁移就与 schema 不一致" —— 已被记录但未清理的债。

### 1.3 注册阶段行为

`analysis_v2/data/_registry.py:266-288`：

```python
def _validate_tables(self) -> None:
    for name, td in self._tables.items():
        ...
        if td.flatten_fields is not None:
            missing_flat = [c for c in td.flatten_fields if c not in td.schema]
            if missing_flat:
                # 迁移前既有的数据不一致（如 industry 表 schema 早已改名为
                # industry_l1/l2/l3，flatten_fields 未同步更新）：不静默吞掉，
                # 但也不因为一张表的历史遗留问题挡住整个 registry 构建；
                # 是否修正交给数据/因子负责人评估，这里只如实暴露。
                logger.warning(
                    "表 %r flatten_fields %s 不在 schema 中（迁移前既有问题，"
                    "未在本次迁移中修正）",
                    name, missing_flat,
                )
```

注释明说"不静默吞掉，但也不挡住整个 registry 构建"——`logger.warning` 不抛 `RegistryError`，所有 CLI 命令都能跑完。但这条 warning 每次跑 `data field list` 都会刷出来。

---

## 2. 实际影响（实测 data_cache/factors/2026/2026-05-27）

### 2.1 数据链路

```
analysis_v2/schemas/__init__.py:102  build_flatten_config()
  └→ FLATTEN_CONFIG["industry"]["fields"] = ["industry", "industry_code"]  # ← 来自 flatten_fields

analysis_v2/factors/batch_compute/raw_formatter.py:299-301  _extract_industry
  └→ for field in cfg["fields"]:
         if field in ind:                # ind = ds.get_stock_industry(symbol) 返回的 dict
             row[f"raw_industry_{field}"] = ind[field]
```

### 2.2 18 个 adapter 的 `get_stock_industry` 返回 dict 实测

| Adapter | 返回 dict 形态 | 含 `industry`? | 含 `industry_l1`? | 含 `industry_code`? |
|---|---|---|---|---|
| **StorageDataSource** (生产主路径) | `{industry, industry_l2, industry_l3}` | ✅ | ❌ | ❌ |
| **SessionDataSource** (生产主路径 wrapper) | 透传给 Storage | ✅ | ❌ | ❌ |
| tushare | `{symbol, industry}` | ✅ | ❌ | ❌ |
| akshare | `{symbol, industry, name, concept}` | ✅ | ❌ | ❌ |
| eastmoney | `get_stock_info` 返回，含 `industry`/`name` 等 | ✅ | ❌ | ❌ |
| mock | `{symbol, name, industry, concept}` | ✅ | ❌ | ❌ |
| **lixinger** | `{industry, industry_code, source}` | ✅ | ❌ | ✅ |
| **joinquant** | `{"sw_l1":{industry_name, industry_code}, ...}` | ❌（嵌套） | ❌ | 嵌 |
| joinquant_cli / ricequant | 透传 cli `result["data"]`（黑盒） | ? | ? | ? |
| efinance / bigquant / mootdx | `NotImplementedError` | — | — | — |
| baostock / thsquant / tickflow / jk2bt_data | `{}`（空字典） | — | — | — |

**核心发现**：
- **没一个 adapter 返回 `industry_l1` 这个 key**。
- 只有 `Storage` 主路径返回 `industry_l2 / industry_l3`，但 `industry (l1)` 用的也是字符串 key `"industry"` 而不是 `"industry_l1"`。
- 唯一返回 `industry_code` 的只有 `lixinger`，但它的语义是"该股票在 sw 体系下的 stockCode"，**不是** schema 里 `"industry_code"` 想表达的（schema 早就改名 `industry_l1/l2/l3`，没有 `industry_code` 这一说）。

### 2.3 磁盘上 factors_raw.parquet 实际写了什么

实测 `data_cache/factors/2026/2026-05-27/factors_raw.parquet`：

| 因子列 | 是否存在 | 原因 |
|---|---|---|
| `raw_industry_industry` | ✅ 存在（5513 行 / 31 唯一值 / null 45.7%） | `ind["industry"]` 命中（装的是 L1 行业，"银行"等） |
| `raw_industry_industry_code` | ❌ 不存在 | `get_stock_industry` dict 没 `industry_code` key，`if field in ind:` 跳过 |
| `raw_industry_industry_l1` | ❌ 不存在 | `flatten_fields` 没声明 |
| `raw_industry_industry_l2` | ❌ 不存在 | 同上 |
| `raw_industry_industry_l3` | ❌ 不存在 | 同上 |

**关键观察**：现网 `raw_industry_industry` 这一列实际装的是 **L1 行业**（"银行"、"房地产"等 31 个 SW L1），是现今实际有数据、有评估引用、有下游 SVR 残差分析依赖的因子。这一列等价于 `raw_industry_industry_l1` 的别名，只是 schema 改名时漏改了。

### 2.4 下游硬引用位置

`rg 'raw_industry' --type py --type md --type json` 仅出现 6 个文件：

| 文件 | 行 | 引用形态 | 改动需求 |
|---|---|---|---|
| `analysis_v2/factors/batch_compute/raw_formatter.py` | 301, 445 | `row[f"raw_industry_{field}"] = ind[field]` (f-string 自动用 `flatten_fields` 拼接) | **不改**——A 方案改后自动生成新因子名 |
| `analysis_v2/factors/batch_compute/raw_formatter.py` | 447 | `logger.warning("raw_industry failed for %s: %s", ...)` | **不改**——日志格式串，不是因子名 |
| `analysis_v2/factors/industry.py` | 216, 294, 351 | `raw_industry = industry_map.get(...)` 局部变量 | **不改**——不是因子名引用 |
| `scripts/research/verify_svr_residual.py` | 86, 92 | `pd.read_parquet(fp, columns=["symbol", "raw_industry_industry"])` 直接按列名读 | **改**——按新列名读 |
| `scripts/data/validate_factor_fields.py` | 122 | `"raw_industry_": "industry"` 前缀映射 | **不改**——通用匹配 |
| `scripts/data/build_factors_all_v2.py` | 137 | 注释 `# 3. industry dummy 已在 consolidated_v3 里 (raw_industry_industry 等), 跳过` | **改注释**（可选） |

### 2.5 评估产物指向旧因子名

| 文件 | 引用 | 处理 |
|---|---|---|
| `scripts/cond_commercial/output/catalog.csv:1541` | `raw_industry_industry,1541,0.4191,762665,545451,0.7152,2017-01-03,2026-07-21` | 改名后该行失效，需重跑评估或文档说明改名 |
| `scripts/cond_commercial/output/catalog.json` | 含 `raw_industry_industry` | 同上 |
| `scripts/cond_ic/output/robust_score_v2_fast.csv:612` | `raw_industry_industry,612,5197,0,,,,,,,EMPTY,,,0,,,0,,,0` | 同上 |

---

## 3. A 阶段：前置验证（必须先做，0.3h）

修复前必跑，确认基线绿，否则改完无法归因失败。

```bash
# A1. 当前 warning 复现（确认日志来源是 _registry.py）
uv run analysis-v2 data field list -t industry 2>&1 | grep "flatten_fields"
# 预期：表 'industry' flatten_fields ['industry', 'industry_code'] 不在 schema 中

# A2. 数据相关测试基线
uv run pytest tests/data/test_mixin_schema_equivalence.py -v --no-cov
uv run pytest tests/data/test_auto_registry.py -v --no-cov

# A3. 抽样磁盘 factors_raw.parquet 当前列名快照（修复前对照）
uv run python3 -c "
import pyarrow.parquet as pq
fp = 'data_cache/factors/2026/2026-05-27/factors_raw.parquet'
sch = pq.read_schema(fp)
cols = [f.name for f in sch if f.name.startswith('raw_industry')]
print('before:', cols)
"
# 预期：before: ['raw_industry_industry']

# A4. 抽样数据非空率
uv run python3 -c "
import pyarrow.parquet as pq
fp = 'data_cache/factors/2026/2026-05-27/factors_raw.parquet'
df = pq.read_table(fp, columns=['symbol','raw_industry_industry']).to_pandas()
print('rows:', len(df))
print('null_ratio:', df['raw_industry_industry'].isna().mean())
print('unique:', df['raw_industry_industry'].dropna().nunique())
"
# 预期：rows: 5513, null_ratio: ~0.46, unique: 31（SW L1 数量）
```

**A 阶段退出条件**：A1 看到 warning、A2 全过、A3/A4 拿到对照快照。否则停下排查。

---

## 4. B 阶段：根因修复（~0.4h）

### B1. 修 `analysis_v2/schemas/meta.py:46`

```python
# before
flatten_fields=["industry", "industry_code"],

# after
flatten_fields=["industry_l1", "industry_l2", "industry_l3"],
```

**影响**：
- `build_flatten_config()` 之后 `FLATTEN_CONFIG["industry"]["fields"]` 变成 `["industry_l1", "industry_l2", "industry_l3"]`
- `raw_formatter.py:299-301 / 443-445` 循环 `cfg["fields"]` 时会去找 `ind["industry_l1"]`、`ind["industry_l2"]`、`ind["industry_l3"]`
- 而 `Storage.get_stock_industry` 当前返回 `{industry, industry_l2, industry_l3}`，**没有 `industry_l1` 这个 key**——所以 B1 必须配套 B2，否则三列全部取不到值。

### B2. 修 `analysis_v2/data/storage.py:1242-1252`

```python
# before
def get_stock_industry(self, symbol: str) -> dict:
    where = _add_symbol_where({}, symbol)
    df = self._manager.read("industry", where=where)
    if df.empty:
        return {}
    row = df.iloc[0]
    return {
        "industry": row.get("industry_l1", ""),
        "industry_l2": row.get("industry_l2", ""),
        "industry_l3": row.get("industry_l3", ""),
    }

# after
def get_stock_industry(self, symbol: str) -> dict:
    where = _add_symbol_where({}, symbol)
    df = self._manager.read("industry", where=where)
    if df.empty:
        return {}
    row = df.iloc[0]
    return {
        "industry_l1": row.get("industry_l1", ""),
        "industry_l2": row.get("industry_l2", ""),
        "industry_l3": row.get("industry_l3", ""),
    }
```

**契约影响调研**：
- `rg 'get_stock_industry\(.*\)\s*\[.[''\"]industry'` 无任何匹配——整个仓库**没有代码以 `get_stock_industry(...)["industry"]` 形式直接访问 dict key**。
- 唯一消费方是 `raw_formatter.py:299-301 / 443-445` 的 `for field in cfg["fields"]: if field in ind: row[f"raw_industry_{field}"] = ind[field]`——用 `flatten_fields` 同步驱动 dict key 名，对 B1+B2 改动完全透明。
- `factors/industry.py:216, 294, 351` 的 `raw_industry` 是局部变量名（`raw_industry = industry_map.get(...)`），不是 `get_stock_industry` 返回值，**不受影响**。

**其它 adapter 怎么办？**

主路径只有 `Storage` + `SessionDataSource`（透传给 Storage）。其它 16 个 adapter 的 `get_stock_industry` 只在 `Storage` 无数据时由 `AutoDataSource` fallback 触发，且大多返回 `{}` 或 `NotImplementedError`，本来就装不出 `raw_industry_*` 列。

可保留现状（非主路径，无beiterabweisend 实际依赖）；如需彻底一致，可在后续 PR 中以下 adapter 增量补齐（**不在本次范围**）：
- `tushare_adapter.py:2116-2119`：返回 `{"industry_l1": row.get("industry"), "industry_l2": "", "industry_l3": ""}`
- `akshare_adapter.py:3482-3490`：同样补 `industry_l1` 等三 key
- `mock_adapter.py:2879-2884`：同上
- `lixinger_adapter.py:2610-2622`：把 `industry` key 改为 `industry_l1`，`industry_code` key 删掉（或保留为辅助信息）

**B 阶段验证**：

```bash
# B-V1. _registry warning 消失
uv run analysis-v2 data field list -t industry 2>&1 | grep "flatten_fields"
# 预期：无任何输出（warning 消失）

# B-V2. 注册构建仍OK
uv run python3 -c "
from analysis_v2.data._registry import build_registry
snap = build_registry()
print('tables:', len(snap.cache_tables))
print('industry flatten config:', snap.cache_tables.get('industry').flatten_fields if snap.cache_tables.get('industry') else 'N/A')
"
# 预期：tables: 109+, industry flatten_fields: ['industry_l1', 'industry_l2', 'industry_l3']

# B-V3. schema/flattener 一致性测试
uv run pytest tests/data/test_mixin_schema_equivalence.py -v --no-cov
# 预期：test_mixin_schema_equivalence.py::test_industry_flatten_fields_consistency (新增/更新) 通过
```

---

## 5. C 阶段：跟随修复（~0.15h）

### C1. 修 `scripts/research/verify_svr_residual.py:86, 92`

```python
# before
df = pd.read_parquet(fp, columns=["symbol", "raw_industry_industry"])
...
ind = row["raw_industry_industry"]

# after
df = pd.read_parquet(fp, columns=["symbol", "raw_industry_industry_l1"])
...
ind = row["raw_industry_industry_l1"]
```

**前提**：D3 重跑 factors_raw.parquet 后磁盘才有 `raw_industry_industry_l1` 列。在 D3 之前跑此脚本会 `Column not found`。

### C2. 修 `scripts/data/build_factors_all_v2.py:137`（注释微调）

```python
# before
# 3. industry dummy 已在 consolidated_v3 里 (raw_industry_industry 等), 跳过

# after
# 3. industry dummy 已在 consolidated_v3 里 (raw_industry_industry_l1 等), 跳过
```

可选改动，仅注释不改逻辑。

**C 阶段验证**：

```bash
# C-V1. 脚本可 import 不报错
uv run python3 -c "import ast; ast.parse(open('scripts/research/verify_svr_residual.py').read())"
uv run python3 -c "import ast; ast.parse(open('scripts/data/build_factors_all_v2.py').read())"

# C-V2. grep 无残留旧因子名
rg 'raw_industry_industry[^_l1|_l2|_l3]' scripts/ analysis_v2/ --type py
# 预期：无硬引用残留（注释除外）
```

---

## 6. D 阶段：回归测试（~0.75h）

### D1. _registry.py 注册全过

```bash
uv run pytest tests/data/test_auto_registry.py -v --no-cov
# 预期：全过；test_flatten_fields_warning 之类的用例（如有）应改为期待无 warning
```

### D2. `test_mixin_schema_equivalence.py` 现状适配

`tests/data/test_mixin_schema_equivalence.py:37` 现有注释：

```python
# industry 表的 flatten_fields 早于本次迁移就与 schema 不一致
```

如有用例断言此 warning 存在，改后需更新为断言**不存在**。检查：

```bash
uv run pytest tests/data/test_mixin_schema_equivalence.py -v --no-cov
```

### D3. 重新生成 factors_raw.parquet 抽样验证

选 1 个最近日期重跑因子补算：

```bash
# 抽 1 天 1 chunk 验证新列名落地
uv run analysis-v2 factor factor-batch --start 2026-05-27 --end 2026-05-27 --categories valuation --chunk-days 1 --workers 1
# 完成后检查 parquet
uv run python3 -c "
import pyarrow.parquet as pq
fp = 'data_cache/factors/2026/2026-05-27/factors_raw.parquet'
sch = pq.read_schema(fp)
cols = [f.name for f in sch if f.name.startswith('raw_industry')]
print('after:', cols)
df = pq.read_table(fp, columns=['symbol'] + cols).to_pandas()
for c in cols:
    s = df[c]
    print(f'{c}: rows={len(s)}, non_null={s.notna().sum()}, unique={s.dropna().nunique()}')
"
# 预期：
# after: ['raw_industry_industry_l1', 'raw_industry_industry_l2', 'raw_industry_industry_l3']
# raw_industry_industry_l1: rows=5513, non_null=~3000, unique=31  (与改前 raw_industry_industry 一致)
# raw_industry_industry_l2: rows=5513, non_null=~2900, unique=~150
# raw_industry_industry_l3: rows=5513, non_null=~2800, unique=~300
```

**注意**：全量回算所有历史分区需要数小时，本次修复**只抽样 1 天验证**。历史分区 `raw_industry_industry` 列成为孤儿数据（见 §8 H1），不强制回算；下游评估若需要新列名完整序列，由用户自行触发 `factor factor-batch --start ... --end ...`。

### D 阶段退出条件

D1/D2 测试全过；D3 新列名落地且 `raw_industry_industry_l1` 的 non_null/unique 与改前 `raw_industry_industry` 一致（误差 < 5%）。

---

## 7. E 阶段：评估产物处理（~1h）

### E1. 失效评估产物清单

以下产物包含 `raw_industry_industry` 引用，改名后该因子名不再生成，须重跑或在 README 中标注"已失效"：

| 文件 | 引用 | 处理选项 |
|---|---|---|
| `scripts/cond_commercial/output/catalog.csv:1541` | `raw_industry_industry,1541,0.4191,762665,545451,0.7152,...` | 重跑 OR 标失效 |
| `scripts/cond_commercial/output/catalog.json` | `raw_industry_industry` 节点 | 重跑 OR 标失效 |
| `scripts/cond_ic/output/robust_score_v2_fast.csv:612` | `raw_industry_industry,612,5197,0,...,EMPTY,...` | 重跑 OR 标失效 |

### E2. 处理策略建议

**推荐：先标失效，后重跑**

1. 在 `scripts/cond_commercial/output/` 与 `scripts/cond_ic/output/` 各加一份 `STALE_FACTOR_NAMES.md`：
   ```
   # 失效因子名清单（2026-07-31 修复 industry flatten_fields 后）

   | 旧因子名 | 新因子名 | 失效文件 | 备注 |
   |---|---|---|---|
   | raw_industry_industry | raw_industry_industry_l1 | catalog.csv / catalog.json / robust_score_v2_fast.csv | L1 行业，名字规范化 |
   | (无) | raw_industry_industry_l2 | — | 新增 |
   | (无) | raw_industry_industry_l3 | — | 新增 |
   | raw_industry_industry_code | (无) | — | 从未生成过实际数据 |
   ```
2. 待用户决策是否触发全量重跑评估（耗时数小时～1 天）。

### E3. 重跑命令（可选）

```bash
# 仅做条件 IC 评估重跑示例（实际命令以仓库现有 CLI 为准）
# uv run python3 scripts/cond_commercial/run_explorer.py --start 2017-01-03 --end 2026-07-21
# uv run python3 scripts/cond_ic/run_robust_score_v2.py
```

**E 阶段退出条件**：3 个 csv/json 要么已重跑（含新因子名），要么已标失效（README 指向新名）。

---

## 8. F 阶段：文档同步（~0.1h）

### F1. `docs/known_issues.md` 标 ✅ 已修复

如果 `docs/known_issues.md` 已有 industry flatten_fields 的条目，标 ✅ 已修复（2026-07-31）；如果没有，新增一条：

```markdown
### Industry 表 flatten_fields 与 schema 不一致 ✅ 已修复（2026-07-31）

**症状**：`analysis-v2 data field list` 输出
`表 'industry' flatten_fields ['industry', 'industry_code'] 不在 schema 中`

**根因**：`schemas/meta.py:46` flatten_fields 漏随 schema 改名更新。

**修复**：
1. flatten_fields 改为 `["industry_l1", "industry_l2", "industry_l3"]`
2. `Storage.get_stock_industry` 返回 dict key 同步从 `industry` 改为 `industry_l1`
3. 下游脚本 `verify_svr_residual.py` / `build_factors_all_v2.py` 同步改名

**影响**：
- 因子面板列名 `raw_industry_industry` → `raw_industry_industry_l1`
- 新增列 `raw_industry_industry_l2` / `_l3`
- 列 `raw_industry_industry_code` 从未实际生成，不动
- 历史磁盘数据 `raw_industry_industry` 成为孤儿，不强制回算

回归测试：tests/data/test_mixin_schema_equivalence.py
```

### F2. 更新 `docs/data_download_business_leak_audit_20260730.md` 或 `docs/data_quality_remediation_plan.md`

如这些文档有章节描述 industry 表 schema 漂移，补一句"已于 2026-07-31 修复 flatten_fields 与 schema 一致性"。

---

## 9. H 风险与回滚

### H1. 改名后旧磁盘数据 `raw_industry_industry` 怎么办？

**不强制回算，不删除**。

- 现有 `data_cache/factors/*/factors_raw.parquet` 中 `raw_industry_industry` 列物理保留，无人再写入新数据（`raw_formatter` 改后写 `raw_industry_industry_l1`）。
- 下游读旧列名的代码（如 `verify_svr_residual.py` 在 C1 改之前）会触发 `Column not found`，**这正是期望行为**——倒逼调用方升级到新列名。
- 评估产物中旧因子名失效（见 §7），不影响新数据生成。
- 如需清理旧列，可写一次性脚本 `scripts/migrate/drop_legacy_industry_columns.py`，**不在本次范围**。

### H2. B2 改 `Storage.get_stock_industry` 返回 dict key 名会不会破坏其它下游？

调研结论（见 §4 B2 段）：

- `rg 'get_stock_industry\(.*\)\s*\[.['\"]industry'` 无任何匹配。
- 唯一消费方是 `raw_formatter.py` 用 `for field in flatten_fields` 间接取，对 key 名透明。

剩余风险：`tests/test_concurrency_issues.py:447` 有 mock `def get_stock_industry(self, *args, **kwargs):`，看一眼是否断言具体返回 dict key。

```bash
uv run pytest tests/test_concurrency_issues.py -v --no-cov
```

如有断言旧 key，需同步更新。**这是 D 阶段必跑该测试的原因**。

### H3. 其它 adapter（tushare/akshare 等）不改，会不会走 fallback 时拉不到数据？

会拉不到，但**与现状一致**——现状 `tushare` 返回 `{symbol, industry}` 两个 key，`flatten_fields=["industry", "industry_code"]` 时只有 `industry` 命中；改后 `flatten_fields=["industry_l1", "industry_l2", "industry_l3"]`，tushare 返回的 dict 三个新 key 全不命中，**等于 tushare fallback 路径的 industry 因子从有数据变成无数据**。

风险评估：**低**。

理由：
- 主路径走 `SessionDataSource`-包-`StorageDataSource`（见 `raw_formatter.format_raw_data:55-63` 的 `isinstance(ds, SessionDataSource)` 分支），不走 tushare。
- tushare fallback 仅在 `Storage` 缓存无该 symbol 行业数据时触发，现实中 `industry` 表已 3288 partition / 9.5M 行存量覆盖几乎全市场。
- 如确实担心，可**B 阶段同时改 tushare_adapter**（B3，可选，+0.1h）：

```python
# analysis_v2/data/tushare_adapter.py:2116-2119
# before
return {
    "symbol": symbol,
    "industry": row.get("industry"),
}
# after
return {
    "symbol": symbol,
    "industry_l1": row.get("industry"),
    "industry_l2": "",
    "industry_l3": "",
}
```

**建议本次只做 B1+B2，B3 留给后续 PR**（标识为 known issue）。

### H4. 回滚方案

任一阶段隔离失败 → `git revert <sha>` 即可。

- B1 + B2 必须同提交（独立 revert 会触发 §4 警告的"三列全空"问题）。
- C1 + C2 可独立 revert。
- D/E 互相独立。

---

## 10. 工时与排期

| 阶段 | 子项 | 工时（最乐观） | 工时（含测试 + 自检） |
|---|---|---|---|
| A | dry-run + 基线 | 0.2h | 0.3h |
| B | B1 + B2 | 0.2h | 0.4h |
| C | C1 + C2 | 0.1h | 0.15h |
| D | D1 + D2 + D3 | 0.4h | 0.75h |
| E | E1 + E2 | 0.5h | 1h |
| F | F1 + F2 | 0.05h | 0.1h |
| **合计** | | **1.45h** | **2.7h** |

排期建议：单 PR 提交 B+C+D+F（~1.5h），E 阶段视用户决策是否重跑评估独立 PR。

---

## 11. 用户决策点（开工前需确认）

1. ✅ / ❌ 是否同意 B1 + B2 同改（必绑）？
2. ✅ / ❌ 是否同意 B3 同步改 tushare/akshare/eastmoney/mock 四个 adapter（+0.4h，避免 fallback 路径退化）？
3. ✅ / ❌ 是否同意 C1 改 `verify_svr_residual.py` 后**不**立即重跑 SVR 残差分析（D3 抽样 1 天后即视为通过，全量回算由用户另行触发）？
4. ✅ / ❌ E 阶段处理策略：选 "标失效 + README" 还是 "立即重跑评估"（后者 +N 小时）？
5. ✅ / ❌ 历史磁盘数据 `raw_industry_industry` 列：(a) 保留为孤儿；（b）写一次性脚本删除（+0.5h，独立 PR）？

如 1 + 3 ✅ 即可开工 A 阶段。2/4/5 默认 ❌（保守路线）。

---

## 12. 复跑命令汇总

修复落地后完整复跑：

```bash
# 1) 前置基线
uv run pytest tests/data/test_mixin_schema_equivalence.py tests/data/test_auto_registry.py -v --no-cov

# 2) 应用 B1 + B2 + C1 + C2 改动后
uv run analysis-v2 data field list -t industry 2>&1 | grep "flatten_fields"
# 预期：无输出（warning 消失）

# 3) 抽样 1 天因子补算
uv run analysis-v2 factor factor-batch --start 2026-05-27 --end 2026-05-27 --categories valuation --chunk-days 1 --workers 1

# 4) 验证新列名落地
uv run python3 -c "
import pyarrow.parquet as pq
fp = 'data_cache/factors/2026/2026-05-27/factors_raw.parquet'
sch = pq.read_schema(fp)
cols = [f.name for f in sch if f.name.startswith('raw_industry')]
print('after:', cols)
"

# 5) 回归测试
uv run pytest tests/data/test_mixin_schema_equivalence.py tests/data/test_auto_registry.py tests/test_concurrency_issues.py -v --no-cov

# 6) 全量重算（可选，用户决定）
# uv run analysis-v2 factor factor-batch --start 2017-01-03 --end 2026-07-31
```

---

## 13. 不做事项（明确划界）

- **不改 16 个非主路径 adapter** 的 `get_stock_industry` 返回 dict key（B3 默认 ❌）。
- **不批量回算历史 factors_raw.parquet**——只抽样 1 天，全量回算由用户另行触发。
- **不删除磁盘孤儿列 `raw_industry_industry`**——保留为历史数据，必要时另起迁移脚本。
- **不重写 `industry` schema 文档**——schema 列名 `industry_l1/l2/l3` 早就规范，本次只补 flatten_fields。
- **不引入 `industry_code` 这个 schema 未定义的列**——lixinger adapter 的 `industry_code` 是其私有语义（sw stockCode），与 schema 无关，不动。
- **不修注册阶段 warning 行为**——_registry.py 的不阻断策略保持不变，未来若有其它表类似漂移仍按 warning 处理，不强制改 critical。

---

## 14. 已废弃方案

### 简化版 A 方案（仅改 B1 不改 B2）❌

> 把 `flatten_fields` 改成 `["industry_l1", "industry_l2", "industry_l3"]` 但不改 `Storage.get_stock_industry` 返回 dict 的 key。

**为什么废弃**：

实测所有 18 个 adapter 的 `get_stock_industry` 返回 dict：

| 含 `industry` key | 含 `industry_l1` key |
|---|---|
| 7 个（Storage/tushare/akshare/eastmoney/mock/lixinger/joinquant-嵌套） | **0 个** |

简化 A 方案改后 `flatten_fields=["industry_l1", ...]`，`raw_formatter` 循环 `if field in ind` 时：
- `Storage` 主路径返回 `{industry, industry_l2, industry_l3}` —— 三个新 key 全不命中
- `tushare` fallback 返回 `{symbol, industry}` —— 三个新 key 全不命中
- 所有 adapter —— 三个新 key 全不命中

**结果**：`raw_industry_industry_l1/l2/l3` 三列**全部为空**。比现状（`raw_industry_industry` 有 ~3000 个非空值/31 个 SW L1 行业）**更糟糕**——现状至少 L1 数据有，新方案 L1/L2/L3 全无。

**判定**：简化 A 方案必须配套改 B2（至少改主路径 `Storage`），**B1+B2 是绑定提交**，不可分割。
