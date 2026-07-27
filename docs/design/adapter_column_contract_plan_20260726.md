# Adapter 列契约收敛与回归防线方案

> **状态**: 提案（已经过一轮事实复审） | **类别**: 数据基础设施工整 | **更新**: 2026-07-26

> **复审记录（2026-07-26）**：初稿经逐项代码核查后修正 6 处——
> ① 注册表 108→109 张表；② `QualityGate.run()` 不存在，实为函数式
> `check_quality()`/`enforce_quality_gate()`；③ 契约测试不新建骨架，扩展已有的
> `tests/contract/test_datasource_output_schema.py`（738 行，含 BUG-A~F 台账）；
> ④ `filter_to_schema`/`resolve_date_column` 落点改为激活 `data/normalize.py::OutputNormalizer`
> 死代码（`data/` 无 `data_download/` 方向 import，且 normalize.py 本就是被遗忘的设计）；
> ⑤ vcrpy 不在依赖中，fixture 改 parquet 直存；⑥ tushare `fields=` 实为 3 处 2 种列集合，
> 且 `get_daily_basic` 拉取 schema 外列 → fields 派生必须按多表并集。

> 关联：`docs/reference/adapter_change_retrospective.md`（7 起回归事件复盘）、
> ADR-0006（data adapter vs download 边界）、PR #20（数据质量加固，落地
> `core/store/quality_gate.py` + `data_download/normalizers.py`）
>
> 本方案解决复盘文档识别出的五大系统性根因（§三 模式 A-E），目标是：
> **把"列契约"从 N 处硬编码收敛到 schema 注册表这一个事实源，并用静态检查 +
> 契约测试 + 写侧 quality gate 三层防线锁死，使同类回归在合并前被拦截。**

---

## 1. 背景与现状核查

### 1.1 规模与风险面（2026-07-26 实测）

| 指标 | tushare_adapter | akshare_adapter | 其它 adapter |
|---|---|---|---|
| 行数 | 3,723 | 6,148 | baostock / eastmoney / efinance / lixinger 等 7 个 |
| `get_*` 公共方法 | 122 | 100 | 69 + 79 + 69 |
| `col_map` 出现次数 | 36 | 147 | 未统计，同模式 |
| `if "end_date" in df.columns` | **21 处**（复盘时 15 处，仍在扩散） | 0 | — |
| `except Exception` | 合计 **258 处**（两个文件） | — | — |
| 契约级测试 | `tests/contract/test_datasource_output_schema.py` 已锁 3 个方法的列集合+单位（含 BUG-A~F 台账），**其余 ~436 个方法无列存在性断言**；`tests/data/test_money_flow.py` 等为手写 mock，不验真实列通过性 | 同左 | 16 adapter 中其余 11 个覆盖更薄 |

### 1.2 已有设施（方案只补缺口，不另起炉灶）

| 设施 | 位置 | 现状 | 本方案角色 |
|---|---|---|---|
| Schema 注册表 | `core/schemas/`（`CacheTable.schema: dict[str,str]`，`get_table_schema()`） | 109 张表已注册列定义 | **列契约唯一事实源** |
| 统一列映射入口 | `data_download/normalizers.py`（PR #20，340 行） | 已读 `get_table_schema`，但 adapter 未全面走它 | 日期列 helper 落点 |
| **OutputNormalizer（死代码）** | `data/normalize.py:298` | **已设计好输出归一全套静态方法（`set_datetime_index`/`to_numeric`/`rename_cols`/`fill_optional_cols`），但全项目零调用** | `filter_to_schema` 落点——激活而非另造 |
| 写侧质量门 | `core/store/quality_gate.py`（函数式 API：`check_quality()`:304 / `enforce_quality_gate()`:351） | 已校验 PK 唯一性 / 空值率 / 日期范围 / 单位合理性 | 扩展 `adapter_output` 检查项 |
| **输出 schema 契约测试** | `tests/contract/test_datasource_output_schema.py`（738 行） | **已锁 `get_stock_daily`/`get_valuation`/`get_financial` 的列集合+单位，并显式记录 BUG-A~F 台账**（baostock 缺列、roe 单位 100 倍差等）；其"中期修复路径"即为"激活 normalize.py 死代码"，与本方案一致 | Phase 2 扩展基座，不新建骨架 |
| 反模式扫描 | `cli_commands/doctor.py::_ANTI_PATTERNS`（9 条规则） | 只覆盖脚本层反模式，无 adapter 规则 | 扩展 4 条 adapter 规则 |
| 全表数据审计 | `data_cache/temp/research/audit_20260722/run_audit.py` | 可扫 NaN 比例 / dtype / schema 对齐 | 复用为运行时丢列探测 |

> 注：`tests/data/test_money_flow.py` 用手写 mock（只造了 `net_inflow`/`net_inflow_pct` 等
> 测试想看的列）——这正是模式 E"mock 与真实响应漂移"的活例，佐证 Phase 2 必须用
> 录制 fixture 而非手写 mock。

### 1.3 五大根因模式（复盘 §三，本方案逐一对应）

| 模式 | 本质 | 典型事件 | 本方案对策 |
|---|---|---|---|
| A 新抽象 × 旧配置不全 | universe 路由假设 schema 已标注 | 事件 1（P0） | §5.3 schema 完整性测试 |
| B 复制粘贴 × 不抽 helper | 同一 if/elif 模板复制 21 处 | 事件 2（未修） | §3.1 + §5.2 |
| C 映射 × 过滤两处维护 | col_map 映射了 `*_pct`，白名单丢了 | 事件 3（已修，同款未排查） | §2 审计脚本 + §3.2 + §5.1 |
| D 补丁修复 × 不引用 schema | 硬编码 fields / expected_cols | 事件 4（风险未消除） | §3.2 + §5.1 |
| E 测试打不到真实路径 | 不验列存在性 / 不覆盖非 stocks 宇宙 | 事件 1/3/5 | §4 契约测试 |

---

## 2. Phase 0：全量审计（找出所有同类问题）

> 目标：在动手修之前，先用机械方法把模式 B/C/D/E 的**存量全集**找出来，
> 避免"修一个漏一片"。产出物全部落 `data_cache/temp/research/adapter_audit_<date>/`。

### 2.1 模式 C 静态审计：col_map × 白名单差集（价值最高）

新建 `scripts/data/audit_adapter_column_drops.py`（长期保留，含 docstring + 类型注解）：

**原理**：用 `ast` 解析每个 adapter 文件的每个方法，提取两个字面量集合——

1. `col_map` dict 的 **values**（作者意图保留的存储列名）
2. 同方法内 `standard_cols` / `expected_cols` 列表字面量（实际保留的白名单）

求差集 `mapped - whitelisted` = **"映射了但被静默过滤"的列**，即事件 3 同款 bug。

```
输出格式（CSV）：
file, method, table_hint, dropped_columns, severity
akshare_adapter.py, get_money_flow, money_flow, "net_inflow_pct,large_net_inflow_pct", high   ← 历史案例（已修，用于验证脚本能检出）
```

**验收**：脚本对已知历史案例（事件 3 修复前版本 `git show 583dc57a^:...`）必须检出
`net_inflow_pct` 等列，作为脚本自身的回归测试。

**兜底**：AST 提取失败的方法（动态构造 col_map）列入 `unparseable` 清单人工复核，不静默跳过。

### 2.2 模式 C 运行时审计：schema 有列但存储 100% NaN

复用 `run_audit.py` 的思路，新增一个维度：对每张已注册表，统计
**schema 声明但存储数据非空率 = 0% 的列**。这是"静默丢列"在数据层的最终证据
（复盘附录中 `target_price` / `author` 正是这样发现的）。

```bash
uv run python3 scripts/data/audit_storage_null_columns.py \
  --out data_cache/temp/research/adapter_audit_$(date +%Y%m%d)/null_columns.csv
```

输出三列：`table, column, nonempty_ratio`，按 `nonempty_ratio` 升序。
`nonempty_ratio < 1%` 的列逐个人工定性：① 上游接口本就不返回（改 schema 删列）；
② adapter 丢了（模式 C 实锤，修 adapter）；③ 数据源 NaN 下限（如 dv_ratio，记录为已知限制）。

### 2.3 模式 B 克隆审计

```bash
# 定向：已知模式
grep -c 'if "end_date" in df.columns' analysis_v2/data/*.py

# 全量：引入 jscpd（不污染项目依赖，npx 直接跑）
npx jscpd analysis_v2/data/ --min-lines 10 --min-tokens 50 \
  --reporters consoleFull --output data_cache/temp/research/adapter_audit_$(date +%Y%m%d)/jscpd
```

产出克隆对清单，按"克隆方法数 × 克隆行数"排序。阈值：`≥5 处克隆 且 ≥10 行`
强制抽 helper（事件 2 的 21 处远超此线）。

### 2.4 模式 D 硬编码清单

```bash
grep -n 'fields="\|expected_cols\s*=\|standard_cols\s*=' analysis_v2/data/*.py
```

逐条与 schema 对账，分三类：① 可用 schema 派生（改）；② 确实无对应表（保留 +
注释说明）；③ 表已注册但列名漂移（修 schema 或修 adapter）。

### 2.5 模式 A/E 配置与测试缺口

- **schema 完整性**（同时也是 §5.3 的常驻测试，Phase 0 先当脚本跑一次）：
  遍历 `TABLES.list_all()`，断言 ① universe ∈ 合法集合；② `provider_method`
  在至少一个 adapter 上有实现；③ schema 非空；④ `partition_by` 列 ∈ schema。
- **测试缺口**：`pytest --cov=analysis_v2/data --cov-report=term-missing`，
  列出无测试覆盖的 `get_*` 公共方法清单（5 个主 adapter 合计 439 个；
  全项目共 16 个 adapter——见 `test_datasource_output_schema.py` 文首，
  范围以审计时实际盘点为准）。

---

## 3. Phase 1：存量修复（治本）

> 原则：**所有修复只动"列契约的取数来源"，不改变任何输出语义**；
> 每步配回归测试，先红后绿。

### 3.1 消灭日期列重命名链（模式 B）

落点 `data/normalize.py`（复审修正：原稿写 `data_download/normalizers.py`，但实测
`data/` 全包**无任何** `data_download/` 方向 import，放那边会新建跨模块依赖；
`data/normalize.py` 与 adapter 同包、且本就是输出归一死代码的所在地，两个 helper 同文件
激活）。在 `OutputNormalizer` 新增静态方法：

```python
_DATE_COLUMN_CANDIDATES = ("date", "end_date", "ann_date", "trade_date", "report_date")

@staticmethod
def resolve_date_column(df: pd.DataFrame, *,
                        prefer: tuple[str, ...] = _DATE_COLUMN_CANDIDATES
                        ) -> pd.DataFrame:
    """把上游各种日期列名统一归一为 'date'。

    规则：按 prefer 顺序取第一个存在于 df.columns 的候选列 rename 为 date；
    若 date 已存在则原样返回；多个候选同时存在时，未被选中的列保留不动
    （由调用方决定是否 drop，本函数不做破坏性删除）。
    """
```

- 替换 tushare_adapter 全部 21 处 `if "end_date" in df.columns:` 链为一行调用。
- **回归测试**：`tests/data/test_output_normalizer_date_column.py`，覆盖
  ① 仅 end_date；② 仅 ann_date；③ end_date+ann_date 同时存在（事件 2 场景）；
  ④ date 已在 index（事件 2 的 `df.index.names` 误判场景）；⑤ 无任何候选列。
- 验收：`grep -c 'if "end_date" in df.columns' analysis_v2/data/tushare_adapter.py` → 0。

### 3.2 schema 驱动的输出过滤（模式 C + D）

**落点修正（复审发现）**：不新造 `filter_to_schema`，而是**激活
`data/normalize.py::OutputNormalizer` 死代码**——它已有 `rename_cols`/`to_numeric`/
`set_datetime_index` 等静态方法，只差一个 schema 过滤方法，且
`test_datasource_output_schema.py` 的中期修复路径本就指明"激活 normalize.py"，
两个方案在此合流。在 `OutputNormalizer` 新增：

```python
@staticmethod
def filter_to_schema(df: pd.DataFrame, table_name: str, *,
                     keep_extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """按注册 schema 过滤输出列，被丢弃的映射列记 warning（不再静默）。

    - 白名单 = get_table_schema(table_name).schema.keys() ∪ keep_extra
    - col_map 映射过但不在白名单的列：logger.warning 列名（模式 C 的运行时告警）
    - schema 未注册的表：抛 KeyError，强制先注册再使用（杜绝野表白名单）
    """
```

逐方法替换硬编码 `standard_cols` / `expected_cols` / `fields=`：

| 替换对象 | 位置（2026-07-26 实测） | 改法 |
|---|---|---|
| 财务报表 `standard_cols`（income/balance 等） | akshare_adapter.py:1086-1157 | `filter_to_schema(df, table)` |
| money_flow `standard_cols`（事件 3 已修，仍硬编码） | akshare_adapter.py:1935 | 同上，删除硬编码 numeric_cols 派生 |
| sector fund flow `standard_cols` | akshare_adapter.py:1975 | 同上 |
| daily_basic / valuation `fields=` 硬编码 | tushare_adapter.py:375, 432（`get_valuation`），:2826（`get_daily_basic`）——**3 处 2 种列集合** | fields 由 `provider_field_map` 派生（见下） |
| 其余 grep 出的硬编码点（§2.4 清单） | 各 adapter | 同上 |

**tushare `fields=` 参数的处理（复审细化）**：tushare 接口要求传**上游列名**
（`pe`/`pb`），schema 存的是**存储列名**（`pe_ratio`/`pb_ratio`）。在 `CacheTable`
增加可选字段 `provider_field_map: dict[str, str] | None`（存储名 → tushare 原名），
`fields=` 由 `",".join(provider_field_map.values())` 生成。每张表只需维护这一处映射，
col_map 和 fields 从同一份数据派生，**结构上不可能再不同步**。

**一个调用服务多表的并集问题（复审发现，必须先盘清）**：
`get_daily_basic`:2826 的 fields 列表包含 `turnover_rate_f`/`volume_ratio`/`free_share`
等 **stock_valuation schema 之外的列**，说明该调用的返回值被多个下游消费（可能喂
多张表或中间计算）。因此 fields 派生规则是：**该调用点服务的所有目标表
`provider_field_map` 的并集**，而非单表。动手改之前先 trace 每个 `fields=` 调用点的
全部下游消费者（§2.4 清单加一列"下游表"），避免派生后丢列。
若某列确实无对应表（纯中间量），挂到 `keep_extra` 并加注释。

### 3.3 吞异常治理（模式 E 的一半）

258 处 `except Exception: return pd.DataFrame()` 不一次改完（风险大），分两档：

- **P0（本次做）**：所有 `except Exception` 至少加
  `logger.warning("adapter X method Y failed: %s", e)`——失败从"静默空表"变为
  "空表 + 日志可见"。机械替换，无行为变化。
- **P1（后续迭代）**：对事件型/关键表（money_flow、stock_daily、valuation）
  改为抛结构化 `DataSourceError`，由 router 决定是否 fallback。

### 3.4 schema 完整性修复（模式 A）

按 §2.5 审计结果补齐缺漏的 `universe` 标注和 `provider_method` 注册，
然后由 §5.3 的常驻测试锁死。

---

## 4. Phase 2：契约测试（防静默丢列的合并前拦截）

### 4.1 扩展现有骨架，不新建（复审修正）

`tests/contract/test_datasource_output_schema.py`（738 行）**已经是输出 schema 契约
测试**：锁 `get_stock_daily`/`get_valuation`/`get_financial` 三个方法的列集合 + 单位 +
DatetimeIndex，并显式记录 BUG-A~F 台账（这些已知缺陷直接进 §2 的存量清单，无需等
审计脚本发现）。本 Phase 的工作是**把它从 3 个方法推广到全部关键方法**：

```python
# 在现有文件基础上扩展断言维度（示例）
@pytest.mark.parametrize("adapter,method,table", CONTRACT_MATRIX)
def test_output_columns_cover_schema(adapter, method, table, recorded_response):
    df = invoke_with_fixture(adapter, method, recorded_response)
    required = key_columns_of(table)          # 主键 + 非空约束列，从 schema 派生
    assert set(required) <= set(df.columns)   # ← 事件 3 在此被拦
    assert not df.empty
    assert_dtypes_compatible(df, table)       # 复用 quality_gate._to_float 的 dtype 逻辑
```

现有测试锁的是"当前实际行为"（含缺陷），新增断言锁的是"schema 覆盖"（理想行为），
两者并存：前者防无意漂移，后者防静默丢列。BUG-A~F 中属于"缺列"的条目
（BUG-A/B/D）随 adapter 修复逐条从豁免清单转入正式断言。

### 4.2 响应 fixture：录制而非 mock（复审修正）

- **vcrpy 不在项目依赖中，不新增**。直接存 parquet 到 `tests/data/fixtures/adapter/`：
  每方法一个 `<adapter>__<method>.parquet`，人工触发录制脚本落盘，测试离线 `pd.read_parquet` 回放。
  避免手写 mock 与真实响应漂移（事件 3 + 现存 `tests/data/test_money_flow.py` 的教训）。
- fixture 刷新流程：`uv run python3 scripts/data/refresh_adapter_fixtures.py --method get_money_flow`
  （显式手动触发，不进 CI）。
- 无 token / 无网络的 CI 环境：全部走回放，不触网。

### 4.3 覆盖节奏

5 个主 adapter 439 个方法（全项目 16 adapter 更多）不一蹴而就，按风险排序：

| 批次 | 范围 | 数量 | 触发理由 |
|---|---|---|---|
| 1 | 有下游因子/策略直接消费的方法（money_flow、valuation、daily、limit_up 等） | ~40 | 静默丢列 = 因子静默 NaN |
| 2 | Phase 0 审计出过硬编码/差集的方法 | ~60 | 已有前科 |
| 3 | 其余方法 | ~340 | 骨架已建好，增量补 |

契约矩阵 `CONTRACT_MATRIX` 本身就是 §2.5 测试缺口的反面清单，补一个划一个。

---

## 5. Phase 3：CI / 流程防线（防新引入）

### 5.1 doctor 扩展 4 条 adapter 规则（`cli_commands/doctor.py::_ANTI_PATTERNS`）

| 规则 | 模式 | 级别 | 提示 |
|---|---|---|---|
| adapter 内字面量列白名单 | `(standard\|expected)_cols\s*=\s*\[`（限 `analysis_v2/data/`） | high | Use `normalizers.filter_to_schema(df, table_name)` |
| 日期列 if 链 | `if "(end\|ann\|trade)_date" in df\.columns`（限 adapter） | high | Use `normalizers.resolve_date_column(df)` |
| 吞异常返空表 | `except Exception` 后 150 字符内 `return pd.DataFrame()` | medium | 至少 `logger.warning`，关键表抛 `DataSourceError` |
| tushare 硬编码 fields | `fields\s*=\s*"[\w,]+"`（限 tushare_adapter） | high | fields 由 `CacheTable.provider_field_map` 派生 |

doctor 已接入 CI（AGENTS.md 第零条），新规则合入即生效。
**过渡期**：存量命中先加 per-file baseline 豁免清单，只拦新增，随 Phase 1 推进逐步收缩。

### 5.2 重复代码检测入 CI

ruff 无重复代码规则，CI 加 `jscpd`（npx 零安装）：

```yaml
# 只拦新增：baseline 存当前克隆指纹，diff 中出现新克隆对才失败
npx jscpd analysis_v2/data/ --min-lines 10 --min-tokens 50 --threshold 100 \
  --reporters console --ignore "**/__pycache__/**"
```

阈值语义：允许存量，克隆覆盖率**不得高于 baseline**。事件 2 类"复制到第 22 处"
在 PR 阶段即失败。

### 5.3 schema 完整性常驻测试

`tests/core/test_schema_registry_integrity.py`（§2.5 的审计脚本固化）：

```python
def test_all_tables_have_valid_universe(): ...       # 事件 1 回归锁
def test_provider_method_implemented_somewhere(): ... # 注册表与 adapter 对齐
def test_partition_col_in_schema(): ...
def test_provider_field_map_consistent_with_schema(): ...  # §3.2 新字段的自洽
```

### 5.4 adapter 输出接入写侧 quality_gate（复审修正）

`core/store/quality_gate.py` 是函数式 API（`check_quality()`:304 /
`enforce_quality_gate()`:351，**不存在 `QualityGate.run()`**——原稿引用有误）。
在 `check_quality()` 增加一个可选检查项 `adapter_output`：
写入前比对 adapter 返回列与 schema——

- `missing`：schema 有、输出无 → warning（可能是上游当天无数据，不强制失败）
- `extra`：输出有、schema 无 → **fail**（映射了但没注册，模式 C/D 的写入侧最后闸门）

### 5.5 流程约束（写进 reviewer checklist）

1. 改 `col_map` / `fields` / 列白名单的 PR：必须附契约测试通过记录。
2. 新增抽象层（universe 路由类）的 PR：必须附 §5.3 完整性测试通过 + 
   每个 universe（stocks/futures/bonds/etf）各一条 smoke fetch 记录——
   杜绝"只测 stocks 主路径"（事件 1 教训）。
3. adapter 大重构（>200 行）：必须先在 Phase 0 审计输出上确认无新增差集。

---

## 6. 实施顺序与验收标准

| 阶段 | 内容 | 预估 | 验收（可机械执行） |
|---|---|---|---|
| P0-1 | §2.1 col_map 差集审计脚本 | 0.5d | 对 `583dc57a^` 历史版本检出事件 3 的 `*_pct` 列 |
| P0-2 | §2.2~2.5 其余三项审计 | 0.5d | 4 份清单落盘，人工定性完毕 |
| P1-1 | §3.1 `resolve_date_column` + 21 处替换 | 1d | grep 计数 21→0；5 个单测通过；`pytest tests/data` 全绿 |
| P1-2 | §3.2 `filter_to_schema` + money_flow/daily_basic 试点 | 1d | 两方法走 schema 白名单；契约测试批次 1 同步落地 |
| P1-3 | §3.3 吞异常加日志（P0 档） | 0.5d | `except Exception` 无日志处计数 → 0 |
| P2 | §4 契约测试批次 1（~40 方法） | 2d | 批次 1 全绿；故意删一列 col_map 值测试变红（变异验证） |
| P3 | §5.1~5.4 四条 CI 防线 | 1d | 故意提交含 `standard_cols = [...]` 的 PR 被 doctor 拦 |
| P3 | §3.2 全量推广 + §4 批次 2/3 | 持续 | 硬编码清单（§2.4）逐条清零 |

**全局 Definition of Done**：

- [ ] `grep -c 'if "end_date" in df.columns' analysis_v2/data/*.py` = 0
- [ ] `scripts/data/audit_adapter_column_drops.py` 输出差集为空（或全部有豁免注释）
- [ ] 存储 100% NaN 列清单每条有定性结论
- [ ] doctor 4 条新规则、jscpd、schema 完整性测试、quality_gate adapter_output 全部进 CI
- [ ] 批次 1 契约测试覆盖全部"有下游因子消费"的 adapter 方法

---

## 7. 风险与回滚

| 风险 | 评估 | 缓解 |
|---|---|---|
| `filter_to_schema` 误删了某调用方依赖的 schema 外列 | 中 | `keep_extra` 参数显式豁免 + 替换时全量跑 `pytest tests/` + 下游因子重算抽查 |
| `provider_field_map` 维护成本转嫁到 schema | 低 | 每张表一次映射，且有 §5.3 自洽测试；不改 schema 就编译不过 |
| fixture 录制响应过期 | 低 | fixture 只验"列结构"不验数值；上游真改列名时契约测试红 = 正确告警 |
| 21 处替换引入行为差异 | 低 | 事件 2 场景（end_date+ann_date 共存）有专项单测锁定现有语义后再改 |
| jscpd/doctor 误报阻塞开发 | 低 | 全部规则先"只拦新增"（baseline 豁免），稳定一个月后再收紧 |

回滚：每个 Phase 独立提交，helper 抽取为纯重构（测试锁定语义），可单点 revert。

---

## 8. 复跑命令汇总

```bash
# Phase 0 审计
uv run python3 scripts/data/audit_adapter_column_drops.py
uv run python3 scripts/data/audit_storage_null_columns.py --out <dir>/null_columns.csv
npx jscpd analysis_v2/data/ --min-lines 10 --min-tokens 50
grep -n 'fields="\|expected_cols\s*=\|standard_cols\s*=' analysis_v2/data/*.py
uv run pytest tests/core/test_schema_registry_integrity.py -v --no-cov

# Phase 1 验证
uv run pytest tests/data/test_output_normalizer_date_column.py -v --no-cov
grep -c 'if "end_date" in df.columns' analysis_v2/data/tushare_adapter.py   # 期望 0

# Phase 2/3 验证
uv run pytest tests/contract/test_datasource_output_schema.py -v --no-cov
analysis-v2 doctor analysis_v2/data/
uv run pytest tests/test_data_quality_fixes.py -v --no-cov   # PR #20 回归保护不应破
```
