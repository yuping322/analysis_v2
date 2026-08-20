# T5 · PIT Provider 层

> **依赖**: 无 | **可并行**: 是 | **规模**: M（工作量在数据不在代码） | **层**: Layer 0
> **一句话**: 实现 `StrategyContext` 里已经声明但一直空着的三个 PIT 协议，再补第四个基准协议。

---

## 1. 问题

`analysis_v2/strategies/context.py:42-64` 已经声明了三个协议，注释写着：

```python
# Provider protocols (M5 prerequisites — stubbed here, real impl deferred)

class UniverseProvider(Protocol):
    def members(self, date, universe_name) -> set[str]: ...
class SecurityStatusProvider(Protocol):
    def at(self, date) -> pd.Series: ...
class IndustryProvider(Protocol):
    def at(self, date, level) -> pd.Series: ...
```

`StrategyContext` 里对应字段的注释：`M5 PIT data contracts (None if not yet landed)`。

**接口设计已完成，实现是空的。** 后果：
- 一切"相对基准"的约束都无从谈起（无成分权重）；
- 回测用今日成分算历史 = 幸存者偏差，指增里这个错误**直接虚增超额**；
- 行业只有申万一级，蒙玺用的是中信一级，且都没有历史版本。

---

## 2. 目标与非目标

**目标**：四个 Provider 的实现类 + 对应 PIT 数据落库。

**非目标**
- 不改协议定义（协议已在，本任务只补实现）；
- 不做数据采购决策（用现有数据源能覆盖多少做多少，缺口列清单）；
- 不做分钟级数据。

---

## 3. 设计

### 3.1 四个实现类

落位 `analysis_v2/data/providers/`（Layer 0）。

```python
AShareUniverse       实现 UniverseProvider
AShareStatus         实现 SecurityStatusProvider
MultiIndustry        实现 IndustryProvider（支持 sw_l1 / sw_l2 / citic_l1）
IndexWeights         新增 BenchmarkProvider 协议：
                         weights(date, index_code) -> Series[symbol -> w]
                         buckets(date, index_code) -> Series[symbol -> bucket]
```

`BenchmarkProvider` 协议加到 `strategies/context.py`，与既有三个同构；`StrategyContext` 增加 `benchmark_provider` 字段（默认 None，向后兼容）。

`buckets` 服务衍复式分桶约束：中证全指返回 {csi300, csi500, csi1000, other}；其他指数返回 {in, out} 二值，退化为成分内外。

### 3.2 三条语义规则（不可违反）

| # | 规则 | 理由 |
|---|---|---|
| 1 | **as-of 语义** | 给定日期返回当日快照，绝不返回"最新"。防幸存者偏差的唯一手段 |
| 2 | **缺失即失败** | 查询超出数据范围抛 `ProviderDataMissing`，**不返回最近可得值**。静默回退是幸存者偏差的主要来源 |
| 3 | **只读** | Provider 不写入、不触发缓存失效 |

### 3.3 universe_name 取值

`all` · `top{N}`（按当日总市值）· `csi300/csi500/csi1000/csi2000/csiA500/csi_all` · `wind_smallcap` · `star_chinext`

统一叠加的可配置排除项：ST/\*ST · 上市未满 N 日 · 退市整理期 · 市值上下限 · 显式黑名单。

（九家用到的：聚宽 25 亿不买/20 亿卖出、衍复小市值线排除 50 亿甚至 30 亿以下、诚奇持仓不超 100 亿市值、龙旗剔市值后 10% 微盘。）

### 3.4 PIT 数据落库

| 表 | 粒度 | 优先级 | 备注 |
|---|---|---|---|
| `index_constituent_weight` | (date, index_code, symbol) | **P0** | A500/中证全指/万得小市值必须覆盖 |
| `security_status` | (date, symbol) | **P0** | ST/停牌/退市/涨跌停 |
| `industry_map` | (date, symbol, scheme, level) | P1 | scheme ∈ {sw, citic}，带历史版本 |
| `index_total_return` | (date, index_code) | P2 | 全收益口径（红利指增对标必需） |

存储复用 `factor_batch/store.py` 的分区与写入路径，**不新建存储层**。

---

## 4. 实施步骤

1. 补 `BenchmarkProvider` 协议 + `StrategyContext` 字段（纯声明，5 行）；
2. 盘点现有数据源对四张表的覆盖度，产出缺口清单；
3. 落库 P0 两张表（`index_constituent_weight` / `security_status`）；
4. 实现 `IndexWeights` + `AShareStatus`；
5. 落库 P1 `industry_map`，实现 `MultiIndustry`；
6. 实现 `AShareUniverse`（依赖前三者）；
7. 回归验证。

**建议按此顺序**：基准权重和可交易状态是 T4 的硬前置，行业其次，全收益口径最后。

---

## 5. 验收判据

| # | 检查 | 判据 |
|---|---|---|
| 1 | as-of 正确性 | 任取历史日期 D，`members(D, "csi300")` 返回的成分与当日实际一致；抽查一个已知调仓日前后成分不同 |
| 2 | 缺失即失败 | 查询早于数据起点/晚于终点/非交易日 → 抛 `ProviderDataMissing`，**不返回值** |
| 3 | **回归保护** | 用 Provider 跑一遍现有策略，结果与接入前**逐值一致**（防止 Provider 引入意外过滤） |
| 4 | 分桶 | `buckets(D, "csi_all")` 返回四类，各类权重和与基准子指数权重吻合 |
| 5 | 向后兼容 | `benchmark_provider=None` 时既有代码路径不变 |

---

## 6. 测试计划

- **契约测试**：四个实现类满足对应 Protocol（`isinstance` + runtime_checkable）；
- **as-of 测试**：构造跨调仓日的查询，断言结果随日期变化；
- **失败路径测试**：越界查询抛异常，且**断言没有返回值**；
- **回归测试**：现有策略结果快照对比（判据 3）；
- **架构测试**：新增一条——禁止 Provider 实现中出现 `ffill`/`fillna(method=)`/"取最近一条"的模式（静态扫描），这是防规则 2 被绕过。

---

## 7. 风险与回滚

| 风险 | 应对 |
|---|---|
| **数据源不覆盖某些指数的历史成分权重** | 这是本任务最大的不确定性。第 2 步的缺口盘点要尽早做，缺口若涉及 A500/中证全指，需要单独决策（采购或替代方案） |
| 回归测试发现结果变了 | 大概率是发现了既有的幸存者偏差——**这是有价值的发现**，需逐个分析而非直接接受新结果 |
| 落库工作量超预期 | P0/P1/P2 分级已考虑此点，P0 两张表就能解锁 T4 的主要能力 |

**回滚**：Provider 字段默认 None，不注入即回到原路径。数据表为新增，不影响既有表。
