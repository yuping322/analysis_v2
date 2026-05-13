# 因子存储分层方案

> 日期：2026-05-13
> 状态：草稿

## 目标

支持同一日期下多个因子文件，通过优先级覆盖机制实现：
- 成熟因子与实验因子隔离
- 研究过程不影响生产数据
- 手动合并/丢弃实验因子

## 核心概念

### 优先级层级

```
高优先级（最终生效）
  └── custom/          # 自定义/研究因子（最高优先级，会覆盖其他）
  └── ml/              # ML因子
  └── fundamentals/   # 基本面因子
  └── technicals/      # 技术因子（最低优先级）
低优先级（被覆盖）
```

### 读取逻辑

读取时按优先级**从高到低**合并，相同列名高优先级覆盖低优先级。

```
读取顺序：custom → ml → fundamentals → technicals
合并方式：outer merge，相同列名取高优先级值
```

## 目录结构

```
data_cache/factors/
└── {year}/
    └── {date}/
        ├── _meta.json                    # 全局元数据
        ├── technicals.parquet            # 技术因子（基础层）
        ├── fundamentals.parquet          # 基本面因子
        ├── ml.parquet                   # ML因子
        ├── custom.parquet               # 自定义/研究因子（最高层）
        └── _write.lock                  # 写锁文件
```

### 文件说明

| 文件 | 优先级 | 说明 |
|------|--------|------|
| `technicals.parquet` | 0（最低） | 技术指标因子，基础层 |
| `fundamentals.parquet` | 1 | 基本面因子 |
| `ml.parquet` | 2 | 机器学习因子 |
| `custom.parquet` | 3（最高） | 研究/自定义因子，最新成果 |

## 写入规则

### 增量写入

1. 每个桶独立写入，不影响其他桶
2. 失败/缺失的桶不影响已存在的桶
3. `--force` 标志覆盖该桶的已有数据

### 因子分类

根据因子注册时的 `category` 自动路由到对应桶：

```python
CATEGORY_TO_BUCKET = {
    # 技术因子 → technicals
    "technical", "volume", "momentum", "volatility" → technicals
    # 基本面因子 → fundamentals
    "financials", "style_value", "style_growth", "style_quality" → fundamentals
    # ML因子 → ml
    "ml", "ai_gen" → ml
    # 自定义/研究 → custom
    "custom", "research", "expression", "champion" → custom
}
```

## 读取 API

```python
def read_factors(date: str, buckets: list[str] | None = None) -> pd.DataFrame:
    """
    按优先级读取因子

    Args:
        date: 日期
        buckets: 指定桶列表，默认全部（按优先级排序）

    Returns:
        合并后的 DataFrame
    """
    # 默认读取顺序
    default_buckets = ["technicals", "fundamentals", "ml", "custom"]

    dfs = []
    for bucket in buckets or default_buckets:
        path = date_dir / f"{bucket}.parquet"
        if path.exists():
            dfs.append(pd.read_parquet(path))

    # 按顺序合并，高优先级覆盖低优先级
    return merge_with_priority(dfs)
```

## 合并逻辑

```python
def merge_with_priority(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """按优先级合并，相同列名取后面（高优先级）的值"""

    if not dfs:
        return pd.DataFrame()

    result = dfs[0]
    for df in dfs[1:]:
        for col in df.columns:
            if col in result.columns:
                # 已有列：用高优先级值填充 NaN
                result[col] = result[col].fillna(df[col])
            else:
                # 新增列：直接添加
                result[col] = df[col]

    return result
```

## 向后兼容

### 旧格式检测

```python
def read_with_compatibility(date: str) -> pd.DataFrame:
    """读取时兼容旧格式（单一 factors.parquet）"""

    date_dir = get_date_dir(date)

    # 情况1：新格式（桶文件存在）
    bucket_files = ["technicals.parquet", "fundamentals.parquet",
                    "ml.parquet", "custom.parquet"]
    if any((date_dir / f).exists() for f in bucket_files):
        return read_factors(date)  # 使用新逻辑

    # 情况2：旧格式（只有 factors.parquet）
    legacy_path = date_dir / "factors.parquet"
    if legacy_path.exists():
        return pd.read_parquet(legacy_path)

    return pd.DataFrame()
```

### 迁移脚本

```bash
# 将旧格式迁移到新格式
python scripts/migrate_factor_buckets.py --start 2024-01-01 --end 2025-12-31
```

## 使用场景

### 场景1：生产计算

```bash
# 正常计算，技术因子、基本面因子写入对应桶
analysis-v2 compute --date 2026-01-05
```

### 场景2：研究探索

```bash
# 研究环境，新因子写入 custom 桶
analysis-v2 compute --date 2026-01-05 --category custom --force

# 或使用研究目录
export ANALYSIS_FACTOR_ENV=research
analysis-v2 compute --date 2026-01-05
```

### 场景3：因子成熟后合并

```bash
# custom 中的因子成熟后，复制到对应桶
cp data_cache/factors/2026/2026-01-05/custom.parquet \
   data_cache/factors/2026/2026-01-05/fundamentals.parquet

# 或直接删除 custom（如果不需要了）
rm data_cache/factors/2026/2026-01-05/custom.parquet
```

### 场景4：研究因子验证

```bash
# 读取时自动合并，看最终效果
analysis-v2 eval --date 2026-01-05  # 读取时自动按优先级合并
```

## 优缺点

### 优点

1. **简单**：无需额外依赖，不改核心逻辑
2. **灵活**：实验因子和成熟因子共存，互不影响
3. **可控**：手动合并，粒度可控
4. **兼容**：自动检测旧格式

### 缺点

1. **无事务**：不像 Iceberg 那样有 ACID 事务
2. **无时间旅行**：无法查看历史版本
3. **手动合并**：需要人工介入

## 实现计划

| 步骤 | 内容 | 工作量 |
|------|------|--------|
| 1 | 在 `FactorStore` 新增 `merge_and_write_bucketed()` 方法 | 中 |
| 2 | 新增 `_categorize_factors()` 分类逻辑 | 小 |
| 3 | 修改 `read()` 方法支持优先级合并 + 旧格式兼容 | 小 |
| 4 | 修改 `compute_factors()` 调用新写入方法 | 小 |
| 5 | 新增迁移脚本 | 小 |

## 开放问题

1. **桶的数量**：目前 4 个桶（technicals/fundamentals/ml/custom）是否够用？
2. **命名规范**：是否需要强制因子命名规范来自动分类？
3. **默认优先级**：custom 是否应该是最高优先级？还是有其他考量？
4. **删除策略**：实验因子长期不合并，是否需要自动清理？