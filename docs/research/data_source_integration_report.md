# 数据源接入调研报告

> 生成: 2026-07-03
> 调研范围: 北向资金（总量+个股持仓）、两融、期指
> 方法: 代码追踪 + 实际数据校验（Parquet分区分析）
> 状态: 调研完成，待确认修复方案

---

## 一、北向资金（Northbound Money）

### 1.1 总量数据 `north_money` ✅ **可用**

| 指标 | 值 |
|------|------|
| 数据分区数 | 2718天 |
| 日期范围 | 2014-11-17 ~ 2026-07-02 |
| API 来源 | Tushare `moneyflow_hsgt` |
| 数据源 | ✅ Tushare (正确API) |
| 关键字段 | `north_net_inflow`, `sh_north_net_inflow`, `sz_north_net_inflow` |
| 最新数据 | `north_net_inflow=424018` (2026-07-02) |

**结论**: 不需要修改。直接可用。

### 1.2 个股持仓数据 `north_holdings` ❌ **根本性错误**

#### 问题确认

| 指标 | 值 |
|------|------|
| 数据分区数 | 2043天 |
| 日期范围 | 2016-06-29 ~ 2026-06-30 |
| API 来源 | Tushare `hk_hold` |
| 数据源 | ❌ **错误API**（应改为 `moneyflow_hsgt` 或切换数据源） |

#### 根因

代码 `/analysis_v2/data/tushare_adapter.py:979-1015`：

```python
def get_north_money_holdings(self, symbol, ...):
    df = self._pro.hk_hold(ts_code=ts_symbol, ...)  # ← 错误的API
```

Tushare `hk_hold` 接口返回的是**港股通(南向)持股数据**（内地→港股），不是北向（外资→A股）。当传入 A 股代码时：

- 返回的 `hold_amount` 字段**全部为 0**（2043天中 2024 天确认）
- 19 天返回了港股代码（`.HK` 后缀）
- 但返回值**非空**（有 0 值的 DataFrame），所以路由器不触发 eastmoney backup

#### 路由器配置矛盾

路由器 `_SOURCE_STRATEGY` 配置：

```python
"get_north_money_holdings": {
    "primary": ["tushare"],
    "backup": ["eastmoney"],
    "degrade_gracefully": True,
}
```

但 merge 配置 `NORTH_HOLDINGS_MERGE` 的 `trust_order=("akshare", "eastmoney")` **完全不包含 tushare**。

**实际流程：**
1. Router 先调 Tushare → 返回空值 DataFrame（非空，不空但无效）
2. Router 认为"成功了" → **不调 backup EastMoney**
3. 2043 天全部存储了 tushare 的空数据
4. EastMoney/AKShare 的正确数据从未被使用

#### 影响范围

| 依赖方 | 文件 | 影响 |
|--------|------|------|
| NorthNetInflowFactor | `factors/northbound.py` | 全零数据，因子值=0 |
| NorthFlowRatioFactor | `factors/northbound.py` | 分母为0 → NaN |
| NorthMomentumFactor | `factors/northbound.py` | pct_change(20) → 0 |
| NorthStockFlowFactor | `factors/northbound.py` | diff() → 0 |
| smart_money.py | `signals/smart_money.py` | 如果依赖北向信号 → 受影响 |

#### 修复方案对比

| 方案 | 做法 | 优点 | 缺点 |
|------|------|------|------|
| **A** 改路由优先级 | `primary: ["eastmoney"]`, `backup: ["tushare"]` | 即改即用，数据源正确 | AKShare北向数据停更于2024-08-16 |
| **B** Tushare换API | 改为 `moneyflow_hsgt(ts_code=...)` | 可获取资金流向非持仓 | 字段不同（buy/sell/net vs hold_shares/amount），需改schema |
| **C** Tushare `moneyflow` 替代 | 个股大单/小单资金流作代理 | 数据全（全历史） | 不是精确北向，是总资金流 |
| **D** 接受停更 | 改用AKShare/eastmoney，接受2024-08-16截止 | 简单，无需开发 | 数据不新鲜 |

**推荐:** 方案A（路由优先级交换） + 方案D（接受2024-08-16截止）。原因：
- EastMoney adapter 已经正确调用了 `ak.stock_hsgt_individual_em()`
- AKShare 虽停更但已有 2016-2024 历史数据，因子计算够用
- 如需最新数据，补充商业源（BigQuant/JQData）

---

## 二、两融（Margin Trading）

### 2.1 数据质量评估 ✅ 近期数据好

| 指标 | 值 |
|------|------|
| 数据分区数 | 281天 |
| 日期范围 | 2025-05-08 ~ 2026-07-02 |
| 数据源 | Tushare `margin`（_source字段确认） |
| 近期质量 | ~4372只股票/天，NaN率 < 0.1%（2026-06-26 ~ 07-01） |

### 2.2 存在的问题

#### 问题A: 路由器配置与实际数据源不符

**配置** (`router.py:220`):

```python
"get_margin_trading": ["akshare", "eastmoney"]
```

**实际数据** (`_source='tushare'`): 全部来自 Tushare。

这意味着 akshare 和 eastmoney 对于 margin_trading 方法都返回空了，系统 fallback 到了 tushare。

**修复**: 在 `_METHOD_SOURCE_STRATEGY` 中加入 tushare 作为 primary：

```python
"get_margin_trading": {
    "primary": ["tushare"],
    "backup": ["akshare", "eastmoney"],
    "degrade_gracefully": True,
}
```

#### 问题B: 2026-07-02 全量失败

| 日期 | 行数 | NaN 率 |
|------|------|--------|
| 2026-07-01 | 4372 | 0.0% |
| **2026-07-02** | **3** | **100.0%** |

只有 3 只 ETF 被返回，所有 `margin_balance` 为 NaN。

**原因推测**: 断路器（circuit breaker threshold=3）在并行抓取时被触发。单只股票抓取连续失败 3 次后断路，后续股票全部跳过。

**修复**: `get_margin_trading` 方法内部加退避重试（已在 `router.py:176` 有配置 `max_retries=3, backoff=2.0`，但适配器方法里没有实现重试逻辑）。

#### 问题C: 早期数据稀疏

| 时段 | 典型行数 | 原因 |
|------|---------|------|
| 2025-05-08 ~ 2026-05-08 | 8只/天 | 仅测试用股票列表 |
| 2026-05-09 ~ 2026-07-01 | ~4372只/天 | 完整 A 股 |
| 2026-07-02 | 3只 | 故障 |

早期 262 天（~93%）数据只有 8 只股票，基本不可用。两融因子的有效窗口实际上只有 **2026-05-09 起的 ~39 天**。

**判断**: 这 262 天是否值得补取决于使用场景。如果两融用于信号（非因子计算），39 天的信号密度可能已够用。

### 2.3 依赖关系

| 依赖方 | 文件 | 影响 |
|--------|------|------|
| S4 两融择时信号 | `signals/smart_money.py` | 依赖 margin 数据做分析 |
| 4个表达式因子 | factor 表达式引擎 | 基于两融数据计算 |
| 数据质量监控 | `core/quality.py` | 检查 margin 数据 |

---

## 三、期指（Index Futures）

### 3.1 现状 ❌ 完全不存在

| 检查项 | 结果 |
|--------|------|
| `data_cache/` 中的期指数据 | ❌ 无任何分区 |
| Schema/merge config | ❌ 无 `index_futures` 定义 |
| storage.py 中的表定义 | ❌ 无 |
| 专用 fetcher | ❌ 无 |

### 3.2 可用基础设施

**已有但未接入**:

```python
# tushare_adapter.py:2011
def get_commodity_futures_daily(self, symbol, start_date, end_date):
    """国内商品期货日线数据
    使用 Tushare futures_daily API
    symbol 格式: ts_code 如 "RB9999.XDCE"
    """ 
```

Tushare `futures_daily` API 已支持 CFFEX 品种（`IF9999.CCFX`、`IC9999.CCFX`、`IH9999.CCFX`、`IO9999.CCFX`），但从未被调用过。

**路由器已有配置** (`router.py:268`):

```python
"get_commodity_futures_daily": ["akshare", "tushare"],
```

### 3.3 需新增内容

| 项 | 说明 |
|------|------|
| Schema 定义 | 新建 `index_futures_daily` schema（字段：open, high, low, close, volume, open_interest） |
| Merge config | `index_futures` 的 TableMergeConfig |
| Storage 注册 | 在 storage.py 中注册表 |
| Fetcher | 新建 `_fetch_index_futures` handler |
| 品种列表 | IF(沪深300), IC(中证500), IH(上证50), IM(中证1000) |

**Tushare 合约代码格式**:

```
IF9999.CCFX — IF主力连续
IC9999.CCFX — IC主力连续
IH9999.CCFX — IH主力连续
IM9999.CCFX — IM主力连续
```

### 3.4 接入工作量估计

| 任务 | 估计人时 | 风险 |
|------|---------|------|
| Schema + storage 定义 | 1h | 低 |
| Fetcher 实现 | 2h | 低 |
| 数据同步接入 CLI | 1h | 低 |
| 数据校验 | 1h | 中（API配额） |

总工作量：**~5 人时**

---

## 四、影响矩阵

### 4.1 因子层面

| 数据源 | 依赖的因子 | 当前状态 | 修复后预期 |
|--------|----------|---------|----------|
| north_money | 无（仅总量指标） | ✅ 可用 | — |
| north_holdings | 4个北向因子 | ❌ 全为零 | 历史数据(2016-2024)可用 |
| margin_trading | 4个表达式因子 + S4信号 | ⚠️ 近期可用 | 需修复2026-07-02故障 |
| index_futures | 无 | ❌ 不存在 | 新增后可构建对冲信号 |

### 4.2 策略层面

| 信号 | 依赖 | 影响 |
|------|------|------|
| S4 龙虎榜择时 | 两融 | 近期数据(39天)已够验证，不受早期影响 |
| S5 杠杆拐点 | 两融 | 依赖全量数据，262天缺失=无法用 |
| 北向资金流因子 | north_holdings + north_money | north_money 总量可用，但个股因子全为零 |
| 日历效应 | 北向总量 | 不受影响（north_money已可用） |

---

## 五、推荐修复优先级

| 优先级 | 修复项 | 影响 | 工作量 | 依赖决策 |
|--------|--------|------|--------|---------|
| **P0** | north_holdings 路由交换 primary→eastmoney | 激活4个北向因子 | 30min | 你确认方案A |
| **P1** | margin_trading 路由加 tushare primary | 修正数据源配置 | 15min | 无 |
| **P1** | margin_trading get_margin_trading 内加重试 | 防止2026-07-02再次发生 | 30min | 无 |
| **P2** | north_holdings 可选：Tushare换API | 扩展数据来源 | 2h | 你确认是否要 |
| **P3** | index_futures 完整接入 | 增加期指信号 | 5h | 你确认需要 |

### 决策依赖清单（等你确认）

1. **北向个股持仓修复方案**: 路由交换 primary？还是同时改 tushare API？还是接受2024-08-16截止？
2. **margin_trading 早期数据**: 262天仅8只股票的数据要不要补？还是接受39天可用窗口？
3. **期指接入**: 要不要接入？优先哪几个品种？

---

*附: 数据校验脚本*
```bash
# 检查 north_holdings 数据质量
python3 -c "
import pyarrow.parquet as pq, os
base = 'data_cache/market_data/daily/north_holdings'
for p in sorted(os.listdir(base))[-3:]:
    path = os.path.join(base, p)
    f = [f for f in os.listdir(path) if f.endswith('.parquet')][0]
    df = pq.read_table(os.path.join(path, f)).to_pandas()
    print(f'{p}: {df.shape[0]} rows, {df[\"_source\"].value_counts().to_dict()}, hold_amount_zero%={ (df[\"hold_amount\"]==0).mean():.0%}')
"

# 检查 margin_trading 近期数据
python3 -c "
import pyarrow.parquet as pq, os
base = 'data_cache/market_data/daily/margin_trading'
for p in sorted(os.listdir(base))[-5:]:
    path = os.path.join(base, p)
    f = [f for f in os.listdir(path) if f.endswith('.parquet')][0]
    df = pq.read_table(os.path.join(path, f)).to_pandas()
    print(f'{p}: {df.shape[0]} rows, NaN%={df[\"margin_balance\"].isna().mean():.0%}')
"
```
