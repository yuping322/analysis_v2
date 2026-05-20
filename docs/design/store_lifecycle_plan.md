# 数据生命周期管理 — 技术方案

> Status: living

> 对应 alt_data_pipeline `lake/lifecycle.py` → `analysis_v2/store/lifecycle.py`

---

## 1. 为什么需要数据生命周期管理

当前 `analysis_v2` 的 Parquet 数据**只增不删**：

```
data_cache/market_data/daily/
  ├── stock_daily/
  │   ├── date=2025-09-01/data.parquet   ← 2 年前的数据
  │   ├── date=2025-09-02/data.parquet
  │   └── ...
  ├── money_flow/
  │   ├── date=2025-09-15/data.parquet
  │   └── ...
  └── bond_yield/...
```

按 5000+ A 股 + 5 年回看计算：

| 表 | 5 年分区数 | 每分区大小(估) | 总大小 |
|---------|-----------|---------------|--------|
| stock_daily | ~1250 | ~15 MB | ~19 GB |
| stock_valuation | ~1250 | ~3 MB | ~4 GB |
| money_flow | ~1250 | ~2 MB | ~2.5 GB |
| finance_indicators | ~20 | ~5 MB | ~100 MB |

5 年后单表 1250 个分区，DuckDB `read_parquet()` 加载全部 → **查询越来越慢**。大部分在完全回测时使用，日常因子计算只需要最近 1-2 年。

**目标**：允许自由配置保留期限，过期数据自动清理或归档。

---

## 2. 设计目标

1. **安全** — 干跑模式（dry-run）预览、实际删除有日志、可回滚（走 git 不现实，但归档可恢复）
2. **轻量** — 不引入后台线程/定时器，用 CLI + cron 触发，或写入时概率性触发
3. **精准** — 按表、按分区值（日期）精确清理，不做模糊匹配
4. **渐进** — 不对现有代码产生侵入，实施后现有功能零修改

---

## 3. 架构

### 3.1 核心数据模型

```python
@dataclass
class RetentionPolicy:
    """分区保留策略

    决定哪些分区应该被删除。
    原则：超过 cutoff_date 的分区进入待清理列表。
    """
    table_name: str         # 表名，如 "stock_daily"
    keep_days: int          # 保留天数，超过则视为过期
    storage_layers: list[str] = field(default_factory=lambda: ["daily"])
    """检查的 storage_layer。默认只检查 "daily"，"meta" 和 "snapshot" 通常永久保留"""

    def cutoff_date(self) -> str:
        return (datetime.now() - timedelta(days=self.keep_days)).strftime("%Y-%m-%d")

    def is_expired(self, partition_value: str) -> bool:
        """分区值 < cutoff → 过期"""
        try:
            return partition_value < self.cutoff_date()
        except (ValueError, TypeError):
            return False
```

### 3.2 `LifecycleManager` 核心 API

```python
class LifecycleManager:
    """Parquet 分区保留管理器

    直接操作 data_cache/market_data/ 下的分区目录。
    不做存储后端抽象 — 保持简单。
    """

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self._policies: dict[str, RetentionPolicy] = {}
        self._default_policy: RetentionPolicy | None = None

    # ---- 配置 ----

    def set_policy(self, policy: RetentionPolicy):
        """设置某张表的保留策略"""
        self._policies[policy.table_name] = policy

    def set_default_policy(self, policy: RetentionPolicy):
        """设置默认策略（未单独配置的表使用此策略）"""
        self._default_policy = policy

    def get_policy(self, table_name: str) -> RetentionPolicy | None:
        """获取某张表的策略（优先精确匹配，次选默认）"""
        return self._policies.get(table_name) or self._default_policy

    # ---- 执行 ----

    def run_cleanup(self, dry_run: bool = False,
                    table_filter: set[str] | None = None) -> dict:
        """执行一轮清理

        Args:
            dry_run: True = 只打印不删除
            table_filter: 只处理这些表（None = 所有配置了策略的表）

        Returns:
            清理统计: {
                "dry_run": bool,
                "tables": {
                    "stock_daily": {"partitions_removed": 30, "size_mb": 450.2},
                    ...
                },
                "total": {"partitions_removed": 50, "size_mb": 780.5}
            }
        """
        pass

    def cleanup_table(self, table: str, dry_run: bool = False) -> dict:
        """清理单张表的过期分区"""
        pass

    # ---- 查询 ----

    def list_expired_partitions(self, table: str) -> list[dict]:
        """列出某张表的所有过期分区（不执行删除）"""
        pass

    def get_stats(self) -> dict:
        """查看所有表的分区统计（分区数、总大小、最早/最新分区）"""
        pass
```

### 3.3 目录扫描逻辑

`cleanup_table()` 的扫描流程：

```
输入: table = "stock_daily", policy = RetentionPolicy(keep_days=730)

1. 读取配置获取 storage_layers → ["daily"]
   （"meta" 层不参与清理，"snapshot" 按表单独配置）

2. 对每个 storage_layer:
   path = base_dir / layer / table
   if not path.exists(): continue

3. 遍历 path.iterdir()，过滤出分区目录:
   - 必须是目录
   - 目录名必须包含 "="（如 "date=2025-09-01"）
   - 提取分区值（"=" 后的部分）

4. 对每个分区值:
   if policy.is_expired(分区值):
       if dry_run:
           记录到日志
       else:
           计算目录大小 → 记录 stats
           shutil.rmtree(分区目录)   ← 直接删除

5. 返回 stats
```

---

## 4. 使用方式

### 4.1 自定义策略（推荐）

在 `core/config.py` 中配置：

```python
# 数据保留周期（天）
# 按表名精确配置
LIFECYCLE_POLICIES = {
    # 日线行情 — 因子计算通常需要 2-3 年回看
    "stock_daily":       {"keep_days": 365 * 3},
    "stock_valuation":   {"keep_days": 365 * 3},
    "index_daily":       {"keep_days": 365 * 5},
    # 资金流 — 时效性高，2 年足够
    "money_flow":        {"keep_days": 365 * 2},
    "north_money":       {"keep_days": 365 * 2},
    "north_holdings":    {"keep_days": 365 * 2},
    # 财报 — 长期有效，保留 10 年
    "finance_indicators": {"keep_days": 365 * 10},
    "financial_income":  {"keep_days": 365 * 10},
    "financial_balance": {"keep_days": 365 * 10},
    "financial_cashflow":{"keep_days": 365 * 10},
    # event 类 — 高时效
    "limit_data":        {"keep_days": 365},
    "block_trade":       {"keep_days": 365},
    "dragon_tiger":      {"keep_days": 365},
}

# 未在以上列表中的表使用的默认策略（避免配置遗漏）
LIFECYCLE_DEFAULT_KEEP_DAYS = 365 * 2

# 是否在每次 fetch 写入后概率性触发清理
LIFECYCLE_AUTO_CLEANUP_PROBABILITY = 0.05   # 5% 概率
```

### 4.2 CLI 使用

```bash
# 查看当前磁盘使用情况和分区统计
python -m analysis_v2.store.lifecycle --stats

# 输出样例:
# Table                Partitions    Size      Oldest       Newest
# ────────────────────────────────────────────────────────────────
# stock_daily          185          2.8 GB    2025-09-01   2026-05-04
# stock_valuation      185          650 MB    2025-09-01   2026-05-04
# money_flow           155          310 MB    2025-09-15   2026-05-04
# finance_indicators   8            80 MB     2023-12-31   2025-12-31

# 干跑 — 预览将要清理的内容
python -m analysis_v2.store.lifecycle --cleanup --dry-run

# 输出样例:
# [DRY-RUN] Would delete: daily/stock_daily/date=2025-09-01 (15.2 MB)
# [DRY-RUN] Would delete: daily/stock_daily/date=2025-09-02 (14.8 MB)
# ...
# [DRY-RUN] Total: 30 partitions, 450.2 MB would be freed

# 实际执行
python -m analysis_v2.store.lifecycle --cleanup

# 只清理特定表
python -m analysis_v2.store.lifecycle --cleanup --table stock_daily

# 查看过期分区详情（不删，只看）
python -m analysis_v2.store.lifecycle --list-expired
```

### 4.3 自动化 — cron 配置

```bash
# crontab -e
# 每周日凌晨 2:00 执行清理
0 2 * * 0 cd /path/to/project && /path/to/.venv/bin/python -m analysis_v2.store.lifecycle --cleanup >> logs/lifecycle.log 2>&1
```

或者用 `apscheduler` 集成到现有服务中。

---

## 5. 涉及修改的文件

| 文件 | 改动 |
|------|------|
| **新建** `analysis_v2/store/lifecycle.py` | ~250 行，`RetentionPolicy` + `LifecycleManager` + `__main__` CLI |
| **修改** `analysis_v2/core/config.py` | 加 `LIFECYCLE_POLICIES`, `LIFECYCLE_DEFAULT_KEEP_DAYS`, `LIFECYCLE_AUTO_CLEANUP_PROBABILITY` |
| **修改** `analysis_v2/store/__init__.py` | 导出 `LifecycleManager`, `RetentionPolicy` |
| **可选** `analysis_v2/data_fetch/fetcher.py` | 写入成功后调用 `lifecycle.run_cleanup()`（按概率触发） |

---

## 6. 正确处理边界情况

| 边界 | 处理方式 |
|------|---------|
| 表不存在 | `cleanup_table()` 直接返回空 stats，不抛异常 |
| 非日期分区 | `is_expired()` 无法解析时返回 `False`，不删除 |
| 空目录 | `shutil.rmtree` 会删除空目录（无害） |
| 当前日期分区 | 分区值 = 今天 → 肯定不过期 | 不删除 |
| 并行 fetch + cleanup | 正在写入的分区被 rmtree 删除 → 概率极小（写入是 atomic write + os.replace，分区目录创建后 1 秒内完成写入）。额外用 `_locks` 目录锁保护 |
| 配置变更后 | 变更 `keep_days` 后，下一次 cleanup 按新策略执行。`keep_days` 变大 → 已删除的数据不会自动恢复（需要重新 fetch） |
| 全量回填 (`--backfill`) 期间 | 自动清理会并发删数据。方案：backfill 模式下停用 auto cleanup，或增加 `--no-cleanup` 标志 |

---

## 7. 替代方案比较

| 方案 | 优点 | 缺点 |
|------|------|------|
| **shutil.rmtree 删目录（本方案）** | 简单直接，零依赖，原子操作 | 删除后不可恢复（除非有归档） |
| DuckDB `DELETE FROM` | 精准，SQL 可控 | 需要 DuckDB 索引所有 Parquet 文件，DuckDB 不管理物理文件生命周期 |
| 归档到冷存储 (S3/OSS) | 可恢复，成本低 | 需要云存储 SDK |
| 按时间分区使用 Hive 分区裁剪 | 查询时自动跳过无关分区 | 不解决存储空间问题（分区目录还在） |

---

## 8. 验收标准

- [ ] `--dry-run` 正确列出过期分区，不实际删除
- [ ] `--cleanup` 删除后目录不在了，`table_info()` 中分区数减少
- [ ] 未配置策略的表不会被清理（或使用默认策略）
- [ ] 清理时产生详细日志（哪些分区被删、大小、耗时）
- [ ] 同时读写和清理同一张表不发生冲突
- [ ] 已删除的表不会再出现在 `--stats` 中
