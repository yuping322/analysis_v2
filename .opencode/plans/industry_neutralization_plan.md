# 行业中性化与全市场回归方案

> 日期: 2026-04-26
> 状态: 待评审

---

## 1. 背景

### 1.1 当前实现

项目已完成中性化的基础架构：
- `factors/preprocess.py` — 截面中性化核心逻辑（OLS 回归）
- `factors/pipeline.py` — 因子管道，中性化自动执行
- `daily_job/factor_computer.py` — 批量因子计算器，集成中性化
- 移除了 `NEUTRALIZE_ENABLED` 死配置，中性化成为标准流程

**当前中性化范围：仅在传入的股票池内做截面回归。**

### 1.2 问题

| 场景 | 问题 |
|------|------|
| 股票池小（50-200只） | 回归样本不足，申万一级28个行业，很多行业只有1-2只股票，行业系数估计不稳定 |
| 股票池不均衡 | 某些行业占比过高，回归结果有偏 |
| 与 Barra 标准不一致 | Barra CNE5/CNE6 使用全市场回归，得到统一的行业/市值暴露系数 |

### 1.3 目标

1. **全市场回归**：中性化使用全市场5000+只股票做截面回归，对齐 Barra 标准
2. **行业数据缓存**：解决行业分类数据获取慢的问题（当前逐只调 API，0.1秒/只，5000只要500秒）
3. **增量更新**：每日只更新新增/变更股票的行业数据，避免重复拉取

---

## 2. 方案设计

### 2.1 整体架构

```
┌──────────────────────────────────────────────────────────────────┐
│                        使用层                                      │
│  FactorPipeline / FactorComputer                                 │
│  中性化时请求全市场行业 + 市值数据                                  │
└────────────────────────────┬─────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────┐
│                     数据获取层                                     │
│                                                                  │
│  行业数据: IndustryCache (新建)                                   │
│    - 首次: 全量拉取 → Parquet 缓存                                │
│    - 日常: 增量更新 → 只查新增股票                                 │
│    - 读取: 毫秒级                                                  │
│                                                                  │
│  市值数据: get_market_spot()                                     │
│    - 一次 API 调用，返回全市场快照                                 │
│    - 包含 market_cap 列                                          │
└────────────────────────────┬─────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────┐
│                     数据源层                                       │
│  AKShareDataSource                                               │
│    - stock_profile_cninfo (行业分类，逐只)                         │
│    - stock_zh_a_spot (行情快照，全市场一次)                         │
└──────────────────────────────────────────────────────────────────┘
```

### 2.2 行业数据缓存 (`core/industry_cache.py`)

#### 2.2.1 存储格式

```
data_cache/raw/industry_cache.parquet

列:
  - symbol: str       # 股票代码，如 "000001.SZ"
  - industry: str     # 行业名称，如 "银行"
  - industry_code: str  # 行业代码（如有）
  - name: str         # 公司名称（如有）
  - updated_at: str   # 最后更新日期，ISO 格式
```

#### 2.2.2 核心接口

```python
class IndustryCache:
    """行业分类缓存

    职责:
    1. 首次全量加载行业数据并缓存
    2. 每日增量更新（只查询新增股票）
    3. 提供快速读取接口
    """

    def __init__(self, cache_dir: Path):
        self.cache_path = cache_dir / "raw" / "industry_cache.parquet"

    def get_all(self) -> pd.DataFrame:
        """获取全市场行业分类
        - 缓存存在: 直接读取
        - 缓存不存在: 全量拉取 → 缓存 → 返回
        """

    def update(self, symbols: List[str], data_source) -> pd.DataFrame:
        """增量更新行业数据
        1. 加载缓存
        2. 对比 symbols，找出不在缓存中的股票
        3. 只查询新增股票的行业
        4. 合并到缓存并保存
        5. 返回全量数据
        """

    def refresh(self, data_source) -> pd.DataFrame:
        """全量刷新（可选，定期执行）
        重新拉取全市场行业数据，覆盖缓存
        """

    def is_fresh(self, date: str) -> bool:
        """检查缓存是否在有效期内（默认7天）"""

    def get_symbols(self) -> List[str]:
        """返回缓存中的所有股票代码"""
```

#### 2.2.3 更新策略

```
首次运行:
  ┌─────────────────────────────────────────────┐
  │ 1. 获取全市场股票列表 (get_market_spot)       │
  │ 2. 逐只查询行业分类 (5000+ × 0.1秒 ≈ 500秒)  │
  │ 3. 存入 industry_cache.parquet               │
  │ 4. 记录 updated_at                           │
  └─────────────────────────────────────────────┘

日常运行 (每天):
  ┌─────────────────────────────────────────────┐
  │ 1. 获取今日全市场股票列表                     │
  │ 2. 对比缓存，找出新增股票 (通常 < 10只)        │
  │ 3. 只查询新增股票的行业 (< 1秒)               │
  │ 4. 合并到缓存                                 │
  │ 5. 移除已退市股票 (可选)                      │
  └─────────────────────────────────────────────┘

定期全量刷新 (每月):
  ┌─────────────────────────────────────────────┐
  │ 1. 重新拉取全市场行业数据                     │
  │ 2. 覆盖缓存                                  │
  │ 3. 修正可能的行业变更                         │
  └─────────────────────────────────────────────┘
```

### 2.3 市值数据获取

使用 `get_market_spot(date)` 行情快照：

```python
# 一次 API 调用，返回全市场快照
snapshot = data_source.get_market_spot(date)
# 返回 DataFrame, index=symbol, 包含 market_cap 列
```

**优势**：一次调用拿到全市场市值数据，无需逐只查询。

### 2.4 中性化流程改造

#### 2.4.1 `daily_job/factor_computer.py`

```python
def _neutralize_cs(self, df, factor_cols, symbols, date):
    """截面中性化（全市场回归）"""

    # 1. 获取全市场行业数据（从缓存）
    industry_cache = IndustryCache(CACHE_DIR)
    all_industry = industry_cache.update(symbols, data_source)

    # 2. 获取全市场市值数据（行情快照）
    market_spot = data_source.get_market_spot(date)
    all_market_cap = market_spot["market_cap"]

    # 3. 构建全市场因子矩阵（用于回归）
    #    注意：这里只用当前日期、当前股票池的因子值做回归
    #    但行业/市值系数是基于全市场的

    # 4. 对每个因子做中性化
    #    factor ~ industry_dummies + log(market_cap)
    #    取残差作为中性化后的值
```

**关键设计决策**：

| 选项 | 方案 | 理由 |
|------|------|------|
| 回归样本 | 全市场5000+只 | 对齐 Barra 标准，行业系数稳定 |
| 行业缓存 | Parquet 文件 | 首次慢，后续快 |
| 市值数据 | 行情快照 | 一次调用拿全市场 |
| 刷新周期 | 每日增量 + 每月全量 | 平衡准确性和性能 |

#### 2.4.2 `factors/pipeline.py`

与 `factor_computer.py` 类似，但面向实时查询场景：

```python
def _prepare_neutralize_data(self, results):
    """准备中性化数据（全市场）"""
    # 1. 从缓存获取全市场行业
    industry_cache = IndustryCache(CACHE_DIR)
    all_industry = industry_cache.get_all()

    # 2. 获取全市场市值
    #    实时场景下，取最近一个交易日的快照
    all_market_cap = self._get_latest_market_cap()

    return industry_series, size_df
```

### 2.5 数据流

```
daily_job runner
    │
    ├── 1. DataLoader.load_all(date, symbols=全市场)
    │     │
    │     ├── 日线: get_stock_daily_batch(全市场) → 5000只 × 250天
    │     ├── 估值: get_market_spot(date) → 一次调用
    │     ├── 行业: IndustryCache.update() → 增量更新
    │     ├── 指数: get_index_daily()
    │     └── 财务: get_financial() (按需)
    │
    ├── 2. FactorComputer.compute(date, symbols=全市场)
    │     │
    │     ├── 计算原始因子值
    │     ├── winsorize (全市场截面)
    │     ├── neutralize (全市场回归)
    │     │     ├── 行业: 从缓存读取
    │     │     └── 市值: 从 DataLoader 读取
    │     └── standardize (全市场截面)
    │
    └── 3. FactorStore.write() → Parquet 缓存
```

---

## 3. 改动清单

### 3.1 新建文件

| 文件 | 职责 |
|------|------|
| `analysis_v2/core/industry_cache.py` | 行业数据缓存层 |
| `tests/test_industry_cache.py` | 行业缓存单元测试 |

### 3.2 修改文件

| 文件 | 改动内容 |
|------|---------|
| `analysis_v2/daily_job/data_loader.py` | `_load_industry` 改为从 IndustryCache 加载 |
| `analysis_v2/daily_job/factor_computer.py` | `_neutralize_cs` 使用全市场数据，`_get_industry_data` 和 `_get_size_data` 改为从缓存/快照获取 |
| `analysis_v2/factors/pipeline.py` | `_prepare_neutralize_data` 使用 IndustryCache |
| `analysis_v2/data/fetcher.py` | 新增 `get_market_all_symbols()` 便捷函数 |
| `analysis_v2/core/config.py` | 新增行业缓存配置（缓存路径、刷新周期） |

### 3.3 配置新增

```python
# core/config.py

# 行业缓存配置
INDUSTRY_CACHE_ENABLED = True
INDUSTRY_CACHE_PATH = RAW_CACHE_DIR / "industry_cache.parquet"
INDUSTRY_CACHE_TTL_DAYS = 7  # 缓存有效期（天），超过则全量刷新
INDUSTRY_FULL_REFRESH_INTERVAL = 30  # 全量刷新周期（天）
```

---

## 4. 性能评估

### 4.1 首次运行

| 步骤 | 耗时 | 说明 |
|------|------|------|
| 获取全市场股票列表 | ~2秒 | `get_market_spot()` |
| 查询5000只股票行业 | ~500秒 | 0.1秒/只 |
| 写入缓存 | <1秒 | Parquet |
| **总计** | **~8分钟** | 一次性成本 |

### 4.2 日常运行

| 步骤 | 耗时 | 说明 |
|------|------|------|
| 读取行业缓存 | <1秒 | Parquet 读取 |
| 增量更新（<10只） | <1秒 | 只查新增股票 |
| 获取全市场市值 | ~2秒 | `get_market_spot()` |
| **总计** | **<5秒** | 几乎无感 |

### 4.3 对比

| 场景 | 改造前 | 改造后 |
|------|--------|--------|
| 首次全市场中性化 | 500秒（每次） | 500秒（仅首次） |
| 日常全市场中性化 | 500秒 | <5秒 |
| 小股票池中性化 | 快但不准确 | 快且准确（用全市场回归） |

---

## 5. 风险与应对

| 风险 | 影响 | 应对 |
|------|------|------|
| 行业分类 API 变更 | 缓存无法更新 | 监控 API 返回格式，异常时 fallback 到旧缓存 |
| 缓存文件损坏 | 无法读取行业数据 | 启动时校验，损坏则自动全量刷新 |
| 股票行业变更未及时更新 | 中性化结果有偏 | 每月全量刷新，修正行业变更 |
| 内存占用 | 5000只股票行业数据约 1MB | 可忽略 |

---

## 6. 后续优化方向

1. **行业变更检测**：通过对比 `stock_info` 中的行业字段，自动检测行业变更的股票，只更新这些
2. **多分类支持**：同时缓存申万一级、二级、三级行业分类，支持不同级别的中性化
3. **分布式缓存**：多机部署时，行业缓存可共享（如 Redis）
4. **中性化因子存储**：将中性化后的因子值单独存储，支持快速回溯

---

## 7. 附录

### 7.1 Barra CNE6 中性化方法

```
对于每个风格因子 (beta, momentum, volatility, ...):

1. 截面回归:
   factor_i = α + Σ(β_k × industry_k_i) + γ × ln(market_cap_i) + ε_i

2. 取残差:
   neutralized_factor_i = ε_i = factor_i - (α + Σ(β_k × industry_k_i) + γ × ln(market_cap_i))

3. 标准化:
   standardized_factor_i = (neutralized_factor_i - mean) / std

注意:
- size 因子本身不做中性化（它是自变量）
- non_linear_size 对 size 回归后取残差
```

### 7.2 当前代码中的中性化实现

- `preprocess.py:239-291` — `neutralize_cross_section()`
- 使用 `sklearn.linear_model.LinearRegression` 或 `np.linalg.lstsq`
- 行业 dummy 通过 `pd.get_dummies()` 生成
- 市值取对数后作为连续变量

### 7.3 相关数据源

| 数据 | AKShare 函数 | 返回格式 |
|------|-------------|---------|
| 行业分类 | `stock_profile_cninfo` | DataFrame (巨潮资讯) |
| 行情快照 | `stock_zh_a_spot` | DataFrame (新浪) |
| 行业列表 | `stock_board_industry_name_ths` | DataFrame (同花顺) |
