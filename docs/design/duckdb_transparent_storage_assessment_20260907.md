# DuckDB 透明存储层（"S3 当无限大本地磁盘"）方案评估

> **状态**: 评估结论 —— 不建议现在实施 | **类别**: 存储基础设施 | **创建**: 2026-09-07
>
> **被评估对象**: 外部提出的 "DuckDB 透明缓存协议"（S3 存 Parquet + 轻量 manifest，
> 本地存 DuckDB 缓存，用户只感知一张表），以及追问 "底层直接用 Iceberg 行不行"。
>
> **关联文档**:
> - `parquet_read_consolidation_20260720.md`（三套读取体系并存）
> - `data_read_write_convergence_plan_20260730.md`（直读 parquet 为何不能靠静态改写收敛）
> - `factor-storage-layers.md`（因子写侧分层与目录布局）
> - `data_bulk_corruption_postmortem_20260725.md`（写坏数据事故复盘 —— §5.2 会引用）
>
> **本文只做评估与选型建议，未改任何代码。**

---

## 0. 摘要：五条结论

1. **该方案技术上成立，但它就是一个精简版 Iceberg。** manifest + 不可变文件 +
   条件提交 + tombstone + 本地缓存，正是 Iceberg metadata layer 的组成。自研省下的
   不是运行时开销，是依赖；付出的是逐条重新发现原子提交、快照隔离、schema 演进、
   小文件合并、GC 这些已解决问题。

2. **方案的核心前提在 analysis_v2 上不成立**：它的全部优雅性建立在"时间分区不可变、
   只追加"上，而 `StoreManager.upsert_write`（`core/store/manager.py:209`）默认就是
   **读整分区 → 列级 coalesce → 覆写**，专为"回补历史字段"设计。前提一破，
   "缓存永不失效 / 无需锁 / 无需协调"三条推论同时失效（§2.1）。

3. **有 7 项代码级 blocker**，每一项在本地 FS 上无害、在远端对象存储上是数量级劣化。
   其中最致命的是 `core/store/duckdb.py:230-243` 的**逐文件探测查询**：每次查询对每个
   parquet 先发一条 `SELECT 1 … LIMIT 1`，本地 μs 级，远端是每文件 ≥2 次 HTTP 往返（§3）。

4. **比"选哪种表格式"更前置的问题是读写根本没有收口**：`analysis_v2/` 内 81 个文件
   触碰 parquet 读取，其中 79 个在 `core/store/` 之外（§4）。不收口，换什么底层都会有
   一半代码打不通；收口了，换底座只是一个 adapter。**这件事是唯一无论选哪条路都必须做、
   且现在做一定不亏的。**

5. **Iceberg 作为底座可行且比自研省心，但你们能真正用上的只有"原子提交 + 快照回滚"一条**
   （§5）。考虑到有过批量写坏数据的事故，这一条并不便宜 —— 但它也能用远比 Iceberg 轻的
   手段拿到。

**建议**：先做 §8 档 A（两件不换存储的优化），同时回答 §9 的决策问题；只有当答案是
"多机共享/异地协作"且数据量实测超出本地盘时，才进入档 C。

---

## 1. 被评估方案的要点复述

| 层 | 设计 |
|---|---|
| 存储协议（S3 侧） | Parquet + Hive 时间分区 + 文件内按主键排序 + 轻量 manifest（记录路径、分区值、行数、id 范围、checksum、版本号） |
| 缓存协议（本地） | manifest 全量缓存；从 S3 读到的 row group 解压后存入本地 DuckDB 表；缓存键 `s3_path + etag + byte_range`；LRU 淘汰 |
| 一致性协议 | 写：新 Parquet → 条件写更新 manifest → 本地 manifest 标记过期；删：tombstone + 异步清理 |
| 用户界面 | `CREATE EXTERNAL TABLE … USING duckdb_s3_protocol`，之后 INSERT/SELECT 完全透明 |
| 关键约束 | 用户只需提供**时间列**（→ 分区）和**主键**（→ 文件内排序） |

方案中三个正确的判断，本文不再重复论证，直接采纳：

- **不要走 FUSE**（s3fs/goofys）：DuckDB 的随机 I/O 模式会被放大成成百上千次 HTTP 请求。
- **不要用 S3 Select**：只支持简单过滤投影，Parquet footer 统计 + Range 请求 + 列裁剪
  三级下推严格更强。
- **对象存储 + httpfs 优于文件系统抽象**：让 DuckDB 直接发 Range 请求。

分歧不在这三点，在下面三节。

---

## 2. 评估一：方案的前提与收益，在本仓库的实际形态下如何

### 2.1 致命项：历史分区不是不可变的

方案的推论链条是：

```
时间分区不可变 → 旧数据永不改 → 本地缓存永不失效 → 无需锁 → 无需分布式协调 → 协议可以极简
```

本仓库的写路径直接否定第一环。`core/store/manager.py:209 upsert_write` 的默认
`merge_policy="column_coalesce"`，其 docstring 写得很直白：

> 按主键逐列 coalesce —— 新数据某列为 NaN 时保留旧值，只有非空新值才覆盖，
> 防止部分字段回写把已有行的其余列静默清空。

这是为**财务数据修正、复权因子重算、单字段回补**这类"改历史"场景专门设计的。实现上是
锁内 read-merge-write（`manager.py:255` 的 `FileLock` + `manager.py:256` 的 `self.read`），
即：**每一次 upsert 都在重写一个历史分区的全部文件**。

后果：

| 方案推论 | 在本仓库 |
|---|---|
| 缓存永不失效 | ✗ 任何历史分区都可能被改，缓存必须带版本 |
| 无需锁 | ✗ 现在就有 `FileLock`，换到远端后需要等价机制 |
| 无需协调 | ✗ read-merge-write 是典型的需要 CAS 的模式 |
| 协议可以极简 | ✗ 一旦要处理上面三条，就是一个完整的表格式 |

**这才是方案的真正裂缝**，不是 S3 Select 那类细节。二选一：

- **接受不可变前提** → 写路径改成 append-only + 读时 merge（delta 文件 + 定期 compaction）。
  这是一次不小的语义改造，且改完之后你需要的东西**恰好就是 Iceberg**。
- **不接受** → 方案的"轻量"卖点消失，退化成"自己维护一个表格式"。

### 2.2 "主键排序 → row group 统计当索引"对本仓库收益 ≈ 0

方案主张：文件内按主键排序后，Parquet 的 row group 统计成为高效索引，`WHERE id=?` 可跳过
99% 的 row group。

本仓库的实际查询形态是 `WHERE symbol = ? AND date BETWEEN ? AND ?`（见
`factor_batch/duckdb_parquet.py:55 query_long_ohlcv`），主键通常是 `(date, symbol)`：

- `date` **已经是分区键**（`TableDef.partition_by` 默认 `"date"`，`schemas/base.py:103`），
  裁剪发生在目录级，轮不到 row group 统计。
- 剩下的 `symbol` 在单个日分区内只有 5000 多行，通常就是一个 row group。zone map 无从跳过。

真正能提速的排序/布局是**按 symbol 组织**（对应"一只票 13 年"的时序读取模式），但它与时间
分区直接冲突 —— **这才是本仓库该做的布局取舍**（§8 档 A-1），而方案没有触及。

### 2.3 双层缓存重复

方案设计的本地缓存是"从 S3 读到的 row group 解压后存入本地 DuckDB 表"。但 DuckDB 自身
已有远端文件缓存（内存态 external file cache，以及磁盘态的社区扩展），本仓库 pin 的是
`duckdb>=1.5.2`（`pyproject.toml:20`），落地前需按实际版本核实开关名与行为。叠两层的代价是
**数据解码两次、落两份**。

结论：要缓存就做**本地 parquet 镜像目录**（能被 `read_parquet` 直接吃，也能被现有 80 处
`pd.read_parquet` 直接吃），不要自建 block cache。

### 2.4 方案中依然成立的部分

不是全盘否定。以下三条即便不上 S3 也值得吸收：

- **manifest 取代目录 glob**：把"有哪些文件、覆盖哪些日期/symbol、多少行、checksum"落成
  一张表。本地也能立刻受益（§8 档 A-2）。
- **缓存键带数据版本**：现在 `manager.py:929 _make_cache_key` 只哈希查询参数，**不含任何
  数据版本/mtime/etag**。单进程尚可，多进程或远端存储下必然读到过期结果。这是一个
  **与 S3 无关的现存缺陷**。
- **写入语义显式化**：新文件 + 提交指针，比"就地覆写分区"更容易回滚。

---

## 3. 评估二：代码级 blocker 清单

以下每一项在本地 FS 上无害，在远端对象存储上是数量级劣化或直接不可用。**换任何远端底座
（自研协议或 Iceberg）都要先过这一关。**

| # | 位置 | 现状 | 远端存储上的后果 | 改造 |
|---|---|---|---|---|
| 1 | `core/store/duckdb.py:230-243` | 每次查询对**每个** parquet 先发 `SELECT 1 … LIMIT 1` 探测坏文件 | 每文件 ≥2 次 HTTP Range。查 300 个日分区 = 600+ 次往返，**发生在读数据之前**；跨境 RTT 下是分钟级 | 删除，改为 manifest 里的 checksum + 查询失败时才降级逐个排查 |
| 2 | `core/store/parquet.py:208/222/236` | 文件发现靠 `glob`/`rglob` | 变成 LIST 分页请求；同前缀高频写时列表可能滞后 | 用 manifest 取代目录列举（这正是 manifest / Iceberg 存在的理由） |
| 3 | `core/store/parquet.py:138`、`manager.py:671` | 原子性靠 `os.replace` | 对象存储没有 rename，只有单对象 PUT 原子 | 改为"写新 key + 提交 manifest 指针" |
| 4 | `core/store/manager.py:150/190/255/500` + `core/lock.py` | 跨进程互斥靠 `fcntl.flock` 文件锁 | 远端无共享 flock 语义 | 改为 manifest 的 CAS 提交 —— **这一段就是 Iceberg 的乐观并发控制** |
| 5 | `core/store/duckdb.py:88-97` `_resolve_cached` | `Path.resolve()`，全链路 pathlib | S3 URI 不能 resolve；`PartitionManager` 整体是 Path 运算 | 引入 URI 抽象（fsspec，或 DuckDB secret + `s3://` 前缀），不是换个 `base_dir` 能了事 |
| 6 | `manager.py:791-810`、`parquet.py:286-298`、`duckdb.py:463-465`、`CacheTable.ttl_hours` | 增量/TTL/跳过近期文件依赖 `st_mtime` | 每次要 LIST 拿 LastModified，从 `stat()` 变网络调用 | 版本号/提交时间写进 manifest |
| 7 | `manager.py:929-949` `_make_cache_key` | 内存缓存键**不含数据版本** | 多进程/远端下读到过期结果（见 §2.4） | key 里并入 manifest 版本号 |

补充：`DuckDBEngine` 默认 `memory_limit="128MB"`（`duckdb.py:83`），全局 `DUCKDB_MEMORY`
默认 `1GB`（`core/config.py:673`）。远端存储会把更多解压/缓存压力放进 DuckDB，这两个默认值
需要重新标定。

---

## 4. 评估三：前置条件 —— 读写没有收口

透明层要成立，前提是**只有一个入口**。现状（本次统计，`analysis_v2/` 下，不含 `tests/`）：

| 口径 | 数量 |
|---|---:|
| `pd.read_parquet(...)` 调用点 | 132（分布在 66 个文件） |
| SQL 内 `read_parquet(...)`（DuckDB） | 71 行（23 个文件） |
| `.to_parquet(...)` 写调用点 | 34（24 个文件） |
| 直接 `glob/rglob("*.parquet")` | 52 处（24 个文件） |
| 局部或顶层 `import duckdb` | 26 个文件 |
| **触碰 parquet 读取的文件合计** | **81，其中 79 个在 `core/store/` 之外** |

> **口径说明**：`data_read_write_convergence_plan_20260730.md` §1.1 用 AST 精确统计得到
> 156 个 `read_parquet` 调用点 / 45 个 `to_parquet`。本表是 grep 行级口径且时点不同
> （2026-09-07），两者不矛盾，但**引用时务必带口径**。0730 文档同时给出了一个关键结论，
> 本文完全采纳：**81% 的调用点路径来自函数参数或局部变量，静态不可解析**，所以
> "grep 出来批量替换"在源头就不成立；且绕行有正当性能理由
> （`StorageDataSource` 覆盖不了主流的 panel 读法）。

再叠加 `parquet_read_consolidation_20260720.md` 的结论：仓库里同时存在**三套互不知情的
读取体系** —— `core/cache/store.py:43 FactorStore`（自封装 DuckDB）、
`core/store/duckdb.py DuckDBEngine`+`StoreManager`（新存储层）、
`core/factor_cache.py FactorCache`（**完全不用 DuckDB**，纯 `pd.read_parquet` 逐文件遍历）。

**含义**：所谓"用户只感知一张表"的透明层，前置条件是全仓库只通过一个入口拿数据。现在是
三个入口 + 79 个文件的旁路。**在此之上叠远端存储，等于给一栋没有承重墙的房子加两层。**

---

## 5. Iceberg 作为底座：行，但要看清能用上什么

### 5.1 先把 Iceberg 拆成两半

| 组成 | 内容 | 你需要吗 |
|---|---|---|
| **表格式** | metadata 文件 + manifest list + manifest + snapshot + 数据文件 | 是 —— 这正是自研方案要手搓的东西 |
| **Catalog** | REST / Glue / Nessie / Hive / 文件系统 catalog，负责"当前 snapshot 指针"的原子切换 | 最简形态即可（文件系统 catalog：一个指针文件） |

对"重量级"的印象大多来自 catalog 与其服务化部署。只用表格式 + 文件系统 catalog 时，
运行时开销主要是读一次 metadata/manifest —— 和自研方案读一次 manifest 是同一量级。

### 5.2 你们能用上 / 用不上的

| Iceberg 能力 | 对本仓库 |
|---|---|
| 多写者乐观并发 | ✗ 单机单写者（多进程写因子已由 `FactorStore` 的 tmp+done+merge 流程解决，`core/cache/store.py:43` docstring） |
| 时间旅行 / 分支标签 | △ 研究场景偶有价值（"用 3 个月前的因子重跑一次"），非刚需 |
| Schema 演进 | △ 现在靠 `schemas/` 契约 + `compat_after_read` 读侧回填，已能工作 |
| 隐藏分区 / 分区演进 | ✗ 分区规则稳定（`date`），没有演进需求 |
| **原子提交 + 快照回滚** | **✓ 唯一真正用得上的一条** |
| 文件级统计 / 清单裁剪 | ✓ 但等价于 §2.4 的 manifest，不必然要 Iceberg |

关于最后那条"原子提交 + 快照回滚"的价值，`data_bulk_corruption_postmortem_20260725.md`
是现成的证据：一次批量写坏数据后，**能否一条命令回到上一个快照**，和"逐分区排查+重跑"
是两种量级的恢复成本。这是本次讨论中 Iceberg 侧最有说服力的论据。

但同一收益也可以用远比 Iceberg 轻的手段拿到（按投入排序）：

1. 写前对目标分区做一次带时间戳的副本（最土，但当天就能上线）；
2. 用 §2.4 的 manifest 保留最近 N 个版本的文件指针（新文件不覆盖旧文件 → 回滚 = 改指针）；
3. 上 Iceberg。

**没有先做 1/2 就直接跳 3，是用最贵的方案买最便宜的收益。**

### 5.3 生态现实（落地前必须实测）

- DuckDB 的 `iceberg` 扩展**读**较成熟，**写**支持较新，能力随版本变化很快。本仓库 pin
  `duckdb>=1.5.2`，**需要按实际安装版本做一次写路径实测**，不要按文档假定。
- 若写侧要走 PyIceberg，最可能的落地形态是 **PyIceberg 写 + DuckDB 读**，即引入第二套栈。
  这个复杂度必须算进成本 —— 它同时意味着写侧的 `normalize_for_storage` / `quality_gate` /
  `enforce_row_count_guard` 这套既有防护要重新接一遍
  （`core/store/normalize.py`、`core/store/quality_gate.py`，合计 1600 余行）。
- 本仓库大量依赖 `union_by_name=true` 读跨分区列不齐的数据
  （`duckdb.py:196/255`、`cache/store.py:275` 等）。Iceberg 是强 schema 的，
  **列不齐会从"读侧自动 union"变成"写侧必须先演进 schema"** —— 这是行为变化，不是配置项。

### 5.4 自研协议 vs Iceberg 对照

| 维度 | 自研 "透明缓存协议" | Iceberg（表格式 + 文件 catalog） |
|---|---|---|
| 初始实现量 | manifest 格式 + CAS 提交 + 缓存 + GC + compaction，**全自己写** | 依赖成熟实现 |
| 正确性风险 | 高：并发提交、部分失败、孤儿文件、缓存失效都要自己踩 | 低：这些是 Iceberg 的既有解 |
| 依赖 | 无新增 | pyiceberg / duckdb-iceberg（可能两套栈） |
| 读路径开销 | 读一个 manifest | 读 metadata + manifest（同量级） |
| Schema 灵活性 | 可以继续 `union_by_name` 宽松模式 | 强 schema，行为变化（§5.3） |
| 供应商锁定 | 无 | 无（开源标准） |
| 契合本仓库的写语义（列级 coalesce 覆写历史分区） | 需自行实现 | `MERGE INTO`/overwrite 语义存在，但要按版本核实 |

**结论**：如果最终真要上远端表格式，**用 Iceberg，不要自研**；自研省下的依赖，会以正确性
调试的形式加倍还回来。但两者都排在 §8 档 A 之后。

---

## 6. 先量数据：容量真的不够吗

方案的出发点是"S3 当无限大的本地磁盘"。这个出发点成立与否，取决于一个**尚未测量的数字**。

粗估（口径写明，非实测）：

| 数据集 | 估算 | 依据 |
|---|---|---|
| 全市场日频 OHLCV（13 年） | ~1700 万行；Parquet 压缩后 **数百 MB** | 5400 只 × 13 年 × ~243 交易日 |
| 因子面板（长表中间态） | **~17 GB 内存态** | 代码内注释实测：`core/factor_cache.py:937` `del raw  # 释放中间数据（约 17 GB）` |
| 因子面板落盘 | 压缩后 **GB ~ 十 GB 量级** | float32 + 列式压缩，需实测 |
| 107 张契约表合计 | **十 GB 量级** | `schemas/contracts/` 共 107 个 `TableDef` |

**判据**：若实测总量在数十 GB，本地 NVMe 在延迟、吞吐、成本、复杂度四项上全面胜过任何
对象存储方案，S3 化是**负收益**。只有当出现下列之一，才谈得上换底座：

- 上分钟线 / tick（数据量跃升 1~2 个数量级）；
- 多机/多人共享同一份数据（这时痛点是**共享**，不是**容量**）；
- 需要异地备份/灾备（这时最优解是 §8 档 B，不是把主存搬走）。

**实测方法**（在有数据的机器上执行，结果建议回填本节）：

```bash
du -sh data_cache/
du -sh data_cache/*/ | sort -h | tail -20
find data_cache -name '*.parquet' | wc -l
find data_cache/factors -name '*.parquet' | wc -l
# 小文件分布
find data_cache -name '*.parquet' -size -1M | wc -l
```

---

## 7. 国内落地的额外约束

若最终走远端存储，以下四点在原方案中未被覆盖：

1. **RTT 决定一切**。方案的所有开销分析隐含"同区域内网 RTT < 1ms"。开发机经公网访问对象
   存储（尤其跨境）RTT 是 20–100ms，§3 blocker #1 的固定成本会被放大 2 个数量级。
   **要么计算与存储同区域，要么这个方案不成立。**
2. **S3 兼容 ≠ S3**。阿里云 OSS / 腾讯 COS 提供 S3 兼容端点，但条件写、分段上传、
   LIST 一致性行为存在差异。DuckDB httpfs 面向 S3 API，需要逐项实测。
3. **条件写（CAS）是 manifest 提交的地基**。S3 支持基于 `If-None-Match` / `If-Match` 的
   条件写，但**语义、可用区域、以及各家兼容实现的支持度需按当前 API 文档核实**。
   若目标存储不支持条件写，自研方案的"原子提交"就没有地基 —— 这一条要在设计前而不是
   实现后确认。
4. **成本模型是请求数，不是容量**。数十 GB 的存储费用可以忽略，但 §3 blocker #1 那种
   O(文件数) 的请求放大会让账单和延迟同时爆炸。**先修请求放大，再谈搬家。**

---

## 8. 建议路径

### 档 A：不换存储就能拿到的收益（建议现在做）

**A-1. 因子小文件合并 / 布局调整**

现状（`factor-storage-layers.md` + `core/cache/store.py`）：因子按
`data_cache/factors/{year}/{date}/` 存放，每个日期目录下 4 个桶文件
（`factors` / `qlib` / `other` / `macro_factors`）。13 年 ≈ 3200 个交易日 × 4 ≈ **1.3 万个
小文件**。

读路径的实际成本（`core/factor_cache.py:877 _load_panels` → `:998 _load_date_parquet`）：
**逐日期目录、逐文件**执行 `pq.read_schema(fp)`（读 footer）+ `pd.read_parquet(fp, columns=…)`，
且是**串行 for 循环**。一次全历史加载 ≈ 2.5 万次文件打开。本地是几分钟，远端存储上是
5 万次以上 HTTP 请求。

值得注意的是，仓库里**已经存在一条更扁平的旁路**：`data_cache/factors/consolidated_v3/YYYY/`
（`strategies/legacy/loader.py:164 _load_yearly_flat`、`core/factor_cache.py:412` 的 fallback），
重读取路径已经在用它。**这说明扁平布局的收益已被验证，只是没成为主路径。**
（`consolidated_v3` 究竟是"年度合并文件"还是"年目录下的逐日文件"，两处代码表述不一致，
需对实际数据核实后再定合并方案。）

建议：按月或按年合并因子文件，或改为按 symbol 的时序布局；两种布局的取舍见 §2.2。
**收益立竿见影，且与是否换存储完全正交。**

**A-2. 删除逐文件探测查询**

`core/store/duckdb.py:230-243`：改为"正常查询，失败时才降级逐个排查坏文件"。现在每次
查询都付 O(文件数) 的固定成本 —— **在本地也是纯浪费**，只是被本地 I/O 的低延迟掩盖了。

**A-3.（可选，低成本）为缓存键加数据版本**

`manager.py:929 _make_cache_key` 并入分区的 mtime 或版本号，修掉 §2.4 指出的过期读风险。

### 档 B：只要"共享/备份"，不要"远端主存"（零代码）

`rclone sync` / `aws s3 sync` 把 `data_cache/` 全量镜像到对象存储，本地读写照旧。
**零代码改动**，当天可用，覆盖"异地备份"和"另一台机器拉一份"两个最常见诉求。

如果诉求是"多人共享且各自都要写"，档 B 不够 —— 但那时真正的问题是**并发写协调**，
应该直接看档 C 第 4 步（Iceberg），不要自研。

### 档 C：真·远端主存（仅在 §9 决策为"是"时启动）

```
(a) 读写收口到 StoreManager / FactorStore —— 清掉 79 个文件的旁路      ← 大头，与档 A 重合
(b) 引入 URI 抽象（fsspec，或 DuckDB secret + s3:// 前缀）              ← blocker #5
(c) manifest 取代 glob + 干掉逐文件探测 + 缓存键带版本                  ← blocker #1/2/6/7
(d) 当"并发写 / 快照回滚"真的成为问题时，再上 Iceberg                   ← blocker #3/4
```

关键点：

- **(a) 无论选哪条路都要做**，且 `data_read_write_convergence_plan_20260730.md` 已经证明
  它不能靠静态改写完成 —— 需要先让 `StoreManager` 覆盖 panel 读这类主流用法，否则绕行
  会持续产生。
- **(d) 可以一直推迟**。(a)(b)(c) 做完后，底座是 S3 上的 hive parquet + 一个 manifest 表，
  已经能满足"当无限磁盘"的诉求；(d) 只是把 manifest 换成标准实现。
- **不要在 (a) 完成前动 (b)(c)(d)**。

---

## 9. 需要先回答的决策问题

本文所有建议的分叉都挂在这几个问题上，**它们不是我能替你回答的**：

1. **动机到底是哪一个？**
   - 「本地磁盘不够」→ 先做 §6 实测。若只有数十 GB，结论是不做。
   - 「多机/多人共享」→ 先看档 B 是否够；不够再进档 C。
   - 「异地备份/灾备」→ 档 B，零代码。
   - 「未来要上分钟线/tick」→ 这是唯一天然需要档 C 的场景，但那时布局设计要重来
     （§2.2 的 symbol 维度取舍会变成主要矛盾）。
2. **计算是否与存储同区域？** 若开发机在本地、存储在云上（尤其跨境），§7-1 会直接否掉方案。
3. **目标对象存储是哪一家？是否支持条件写？**（§7-2、§7-3）
4. **是否愿意接受"写路径改成 append-only + 读时 merge"？** 若不愿意，方案的轻量前提不成立（§2.1）。
5. **`consolidated_v3` 的实际布局与使用范围？** 这决定 A-1 是"推广既有做法"还是"新建一套"。

---

## 10. 一句话结论

> **要的不是把 S3 变成无限大的本地磁盘，是把本地磁盘用对。**
> 当前存储的瓶颈在**小文件数量**、**逐文件探测**和**读写未收口**，不在容量。
> 先修这三样；修完之后如果还需要远端底座，用 Iceberg，别自研 manifest。

---

## 附录 A：本文事实来源与复查方法

| 断言 | 来源 | 复查 |
|---|---|---|
| upsert 是读-合并-覆写，会改历史分区 | `core/store/manager.py:209-300` | 读 `upsert_write` 与 `_coalesce_merge` |
| 逐文件探测查询 | `core/store/duckdb.py:230-243` | 读 `query_by_paths` 开头的 for 循环 |
| 原子性依赖 `os.replace` | `core/store/parquet.py:138`、`manager.py:671` | grep `os.replace` |
| 跨进程锁是 `fcntl.flock` | `core/lock.py:1-60` | 读 `FileLock` |
| 缓存键不含数据版本 | `core/store/manager.py:929-949` | 读 `_make_cache_key` 的 json 字段 |
| mtime 依赖 | `manager.py:791-810`、`parquet.py:286-298`、`duckdb.py:463-465` | grep `st_mtime` / `getmtime` |
| 因子面板中间态 ~17 GB | `core/factor_cache.py:937` 代码注释 | 读该行 |
| 因子读路径串行逐文件 | `core/factor_cache.py:877-1060` | 读 `_load_panels` → `_load_date_parquet` |
| `consolidated_v3` 旁路 | `strategies/legacy/loader.py:164/232`、`core/factor_cache.py:412` | grep `consolidated_v3` |
| 81 文件触碰 parquet 读，79 在 store 外 | 本次 grep（2026-09-07） | 见 §4 口径说明 |
| 107 张契约表 | `analysis_v2/schemas/contracts/*.py` | `grep -c "TableDef("` |
| duckdb pin | `pyproject.toml:20` | — |
| 三套读取体系并存 | `parquet_read_consolidation_20260720.md` §1.1 | — |
| 81% 调用点静态不可解析 | `data_read_write_convergence_plan_20260730.md` §1.2 | — |

## 附录 B：若最终决定实施，第一个 PR 应该是什么

不是 S3，不是 Iceberg，而是：

1. `core/store/duckdb.py` 删除逐文件探测，加降级路径 + 一个覆盖"损坏文件"场景的测试；
2. `core/factor_cache.py` 的日期循环改成 DuckDB 一次 `read_parquet([...])` 或并行化，
   附带一个全历史加载耗时的 before/after 数字。

这两项完成后再重新评估本文 §8 的档位选择 —— 很可能届时容量之外的痛点已经消失。
